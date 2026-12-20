"""Plan F — PoC-F2b: 5-Layer Loop (15 + 5xK) with W_base (15..19) + SVD-LoRA(r=64) Deltas + Per-Iter Norms.

Experiments:
  Exp 2b.0: Gemma 4 E2B-it surgery (drop Audio/Vis, Freq-BPE 262k -> 50,176) + Teacher setup.
  Exp 2b.1: loop_full_svd64    (split=12, 5-layer loop, Top d_ff=6144, SVD r=64 deltas, 700 steps KD+SFT).
  Exp 2b.2: loop_mlp3072_svd64 (split=12, 5-layer loop, Top d_ff=3072, SVD r=64 deltas, 700 steps KD+SFT).
  Exp 2b.3: Split PTQ (int8_all & int4_mixed_ov) on the winner at K=4.

Supports `--smoke` for fast CPU verification using a 15-layer Gemma4-like mock backbone.
"""
from __future__ import annotations

import argparse
import copy
import gc
import inspect
import json
import math
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

CUR_DIR = Path(__file__).resolve().parent
if str(CUR_DIR) not in sys.path:
    sys.path.insert(0, str(CUR_DIR))

from plan_f_kb36 import (  # noqa: E402
    CANONICAL_ABSTENTION,
    PROBE_STRINGS,
    build_assistant_kb_suite,
    grade_kb36_case,
    summarize_kb36,
)

DATASET_CANDIDATES = [
    CUR_DIR / "build_instruction_kb_dataset.py",
    CUR_DIR.parent / "Plan E" / "kaggle_v2_5" / "build_instruction_kb_dataset.py",
]
for cand in DATASET_CANDIDATES:
    if cand.exists() and str(cand.parent) not in sys.path:
        sys.path.insert(0, str(cand.parent))
        break

from build_instruction_kb_dataset import (  # noqa: E402
    RESERVED_EVAL_STRINGS,
    build_dataset,
    gen_prompt_injection_kb,
)


def write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _count_params(mod: Optional[nn.Module]) -> int:
    if mod is None:
        return 0
    return int(sum(p.numel() for p in mod.parameters()))


# ---------------------------------------------------------------------------
# Smoke Mock Gemma 4 Architecture (15 layers: 0..4 KV-gen, 5..14 = 2x5 blocks)
# ---------------------------------------------------------------------------
class _SmokeRotary(nn.Module):
    def __init__(self, head_dim: int, partial_factor: float = 1.0, base: float = 10000.0):
        super().__init__()
        rot_dim = max(2, int(head_dim * partial_factor) // 2 * 2)
        self.rot_dim = rot_dim
        inv_freq = 1.0 / (base ** (torch.arange(0, rot_dim, 2, dtype=torch.float32) / rot_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        freqs = position_ids.float().unsqueeze(-1) * self.inv_freq.view(1, 1, -1)
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos().to(dtype=x.dtype), emb.sin().to(dtype=x.dtype)


def _apply_partial_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    rot_dim = cos.shape[-1]
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    x_rot, x_pass = x[..., :rot_dim], x[..., rot_dim:]
    x1, x2 = x_rot[..., : rot_dim // 2], x_rot[..., rot_dim // 2 :]
    rotated = torch.cat([-x2, x1], dim=-1)
    return torch.cat([x_rot * cos + rotated * sin, x_pass], dim=-1)


class _SmokeCache:
    def __init__(self) -> None:
        self.key_cache: List[Optional[torch.Tensor]] = []
        self.value_cache: List[Optional[torch.Tensor]] = []

    def ensure_len(self, idx: int) -> None:
        while len(self.key_cache) <= idx:
            self.key_cache.append(None)
            self.value_cache.append(None)

    def update(self, k: torch.Tensor, v: torch.Tensor, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        self.ensure_len(layer_idx)
        if self.key_cache[layer_idx] is None:
            self.key_cache[layer_idx] = k
            self.value_cache[layer_idx] = v
        else:
            self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], k], dim=2)
            self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], v], dim=2)
        return self.key_cache[layer_idx], self.value_cache[layer_idx]

    def get(self, layer_idx: int) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if layer_idx >= len(self.key_cache):
            return None, None
        return self.key_cache[layer_idx], self.value_cache[layer_idx]


class _SmokeGemma4Attn(nn.Module):
    def __init__(self, hidden_size: int, n_heads: int, n_kv: int, head_dim: int, layer_idx: int,
                 attn_type: str, is_kv_shared: bool, kv_shared_idx: Optional[int]):
        super().__init__()
        self.layer_idx = layer_idx
        self.attention_type = attn_type
        self.is_kv_shared_layer = is_kv_shared
        self.kv_shared_layer_index = kv_shared_idx
        self.n_heads = n_heads
        self.n_kv = n_kv
        self.head_dim = head_dim
        self.q_proj = nn.Linear(hidden_size, n_heads * head_dim, bias=False)
        self.k_proj = None if is_kv_shared else nn.Linear(hidden_size, n_kv * head_dim, bias=False)
        self.v_proj = None if is_kv_shared else nn.Linear(hidden_size, n_kv * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        cache: Optional[_SmokeCache] = None,
        shared_kv_states: Optional[Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        cos, sin = position_embeddings
        q = _apply_partial_rope(q, cos, sin)

        if self.is_kv_shared_layer:
            if shared_kv_states is not None and self.attention_type in shared_kv_states:
                k, v = shared_kv_states[self.attention_type]
            else:
                assert cache is not None and self.kv_shared_layer_index is not None
                k, v = cache.get(self.kv_shared_layer_index)
            assert k is not None and v is not None
        else:
            k = self.k_proj(hidden_states).view(bsz, seq_len, self.n_kv, self.head_dim).transpose(1, 2)
            v = self.v_proj(hidden_states).view(bsz, seq_len, self.n_kv, self.head_dim).transpose(1, 2)
            k = _apply_partial_rope(k, cos, sin)
            if cache is not None:
                k, v = cache.update(k, v, self.layer_idx)
            if shared_kv_states is not None:
                shared_kv_states[self.attention_type] = (k, v)

        n_rep = self.n_heads // self.n_kv
        k_rep = k.repeat_interleave(n_rep, dim=1)
        v_rep = v.repeat_interleave(n_rep, dim=1)
        attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=attention_mask, is_causal=False)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.head_dim)
        return self.o_proj(attn_out)


class _SmokeGemma4Layer(nn.Module):
    def __init__(self, hidden_size: int, d_ff: int, ple_dim: int, n_heads: int, n_kv: int, head_dim: int,
                 layer_idx: int, attn_type: str, is_kv_shared: bool, kv_shared_idx: Optional[int]):
        super().__init__()
        self.attention_type = attn_type
        self.layer_idx = layer_idx
        self.input_layernorm = nn.RMSNorm(hidden_size)
        self.self_attn = _SmokeGemma4Attn(
            hidden_size, n_heads, n_kv, head_dim, layer_idx, attn_type, is_kv_shared, kv_shared_idx
        )
        self.post_attention_layernorm = nn.RMSNorm(hidden_size)
        self.gate_proj = nn.Linear(hidden_size, d_ff, bias=False)
        self.up_proj = nn.Linear(hidden_size, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, hidden_size, bias=False)
        self.per_layer_input_gate = nn.Linear(hidden_size, ple_dim, bias=False)
        self.per_layer_projection = nn.Linear(ple_dim, hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        per_layer_input: Optional[torch.Tensor] = None,
        shared_kv_states: Optional[Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = None,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        cache: Optional[_SmokeCache] = None,
    ) -> torch.Tensor:
        res = hidden_states
        h = self.self_attn(
            self.input_layernorm(hidden_states),
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            cache=cache,
            shared_kv_states=shared_kv_states,
        )
        hidden_states = res + h
        res = hidden_states
        normed = self.post_attention_layernorm(hidden_states)
        hidden_states = res + self.down_proj(F.gelu(self.gate_proj(normed)) * self.up_proj(normed))
        if per_layer_input is not None:
            gate = F.gelu(self.per_layer_input_gate(hidden_states))
            hidden_states = hidden_states + self.per_layer_projection(gate * per_layer_input)
        return hidden_states


class _SmokeGemma4TextModel(nn.Module):
    def __init__(self, vocab_size: int = 512, hidden_size: int = 128, d_ff: int = 256, ple_dim: int = 32):
        super().__init__()
        self.num_layers = 15
        self.kv_gen_end = 5
        macro_types = ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention"]
        layer_types = macro_types * 3
        self.config = type("Cfg", (), {
            "vocab_size": vocab_size,
            "vocab_size_per_layer_input": vocab_size,
            "hidden_size": hidden_size,
            "intermediate_size": d_ff,
            "hidden_size_per_layer_input": ple_dim,
            "num_hidden_layers": self.num_layers,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "num_kv_shared_layers": 10,
            "sliding_window": 512,
            "layer_types": layer_types,
        })()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.embed_tokens_per_layer = nn.Embedding(vocab_size, self.num_layers * ple_dim)
        self.per_layer_model_projection = nn.Linear(hidden_size, self.num_layers * ple_dim, bias=False)
        self.per_layer_projection_norm = nn.RMSNorm(ple_dim)
        self.rotary_emb = _SmokeRotary(32, partial_factor=0.25)
        self.rotary_emb_local = _SmokeRotary(32, partial_factor=1.0)
        self.norm = nn.RMSNorm(hidden_size)

        layers = []
        for idx in range(self.num_layers):
            lt = layer_types[idx]
            is_shared = idx >= self.kv_gen_end
            kv_idx = (3 if lt == "sliding_attention" else 4) if is_shared else None
            layers.append(_SmokeGemma4Layer(hidden_size, d_ff, ple_dim, 4, 2, 32, idx, lt, is_shared, kv_idx))
        self.layers = nn.ModuleList(layers)


class _SmokeGemma4Wrapper(nn.Module):
    def __init__(self, vocab_size: int = 512):
        super().__init__()
        self.language_model = _SmokeGemma4TextModel(vocab_size=vocab_size)
        self.lm_head = nn.Linear(128, vocab_size, bias=False)
        self.lm_head.weight = self.language_model.embed_tokens.weight
        self.vision_tower = nn.Linear(16, 16)
        self.audio_tower = nn.Linear(16, 16)


def _build_smoke_tokenizer(corpus_texts: Sequence[str], vocab_size: int = 512):
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import ByteLevel
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder
    from tokenizers.trainers import BpeTrainer
    from transformers import PreTrainedTokenizerFast

    tok = Tokenizer(BPE(unk_token="<unk>"))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok.decoder = ByteLevelDecoder()
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["<pad>", "<eos>", "<bos>", "<unk>"],
        min_frequency=1,
    )
    tok.train_from_iterator(list(corpus_texts), trainer=trainer)
    return PreTrainedTokenizerFast(
        tokenizer_object=tok,
        pad_token="<pad>",
        eos_token="<eos>",
        bos_token="<bos>",
        unk_token="<unk>",
    )


# ---------------------------------------------------------------------------
# Surgery & Tokenizer Pruning
# ---------------------------------------------------------------------------
def _required_base_tokens(tok_json: Dict[str, Any], tok: Any) -> set[str]:
    keep: set[str] = set()
    for st in tok_json.get("added_tokens", []):
        keep.add(st["content"])
    for val in getattr(tok, "all_special_tokens", []):
        keep.add(val)
    vocab = tok_json.get("model", {}).get("vocab", {})
    keys = list(vocab.keys()) if isinstance(vocab, dict) else [item[0] for item in vocab]
    for piece in keys:
        if len(piece) <= 1 or (piece.startswith("<0x") and piece.endswith(">") and len(piece) == 6):
            keep.add(piece)
        elif (piece.startswith("<") and piece.endswith(">")) or piece == "▁":
            keep.add(piece)
    return keep


def prune_gemma4_vocab(tok: Any, corpus_texts: Sequence[str], target_vocab: int) -> Tuple[Any, List[int], Dict[str, Any]]:
    from transformers import PreTrainedTokenizerFast

    tok_json = json.loads(tok.backend_tokenizer.to_str())
    model_cfg = tok_json["model"]
    mtype = model_cfg["type"]

    counts: Counter[int] = Counter()
    for txt in corpus_texts:
        counts.update(tok.encode(txt, add_special_tokens=False))
    for ps in PROBE_STRINGS:
        counts.update(tok.encode(ps, add_special_tokens=False))

    base_keep = _required_base_tokens(tok_json, tok)
    if mtype == "BPE":
        old_vocab: Dict[str, int] = model_cfg["vocab"]
        id_to_piece = {idx: piece for piece, idx in old_vocab.items()}
        merges_raw = model_cfg.get("merges", [])
        merges_pairs: List[Tuple[str, str]] = []
        merged_to_pair: Dict[str, Tuple[str, str]] = {}
        for m in merges_raw:
            a, b = m.split(" ", 1) if isinstance(m, str) else (m[0], m[1])
            merges_pairs.append((a, b))
            if (a + b) not in merged_to_pair:
                merged_to_pair[a + b] = (a, b)

        kept_pieces: set[str] = {p for p in base_keep if p in old_vocab}

        def _add_with_closure(piece: str) -> None:
            stack = [piece]
            while stack:
                cur = stack.pop()
                if cur in kept_pieces or cur not in old_vocab:
                    continue
                kept_pieces.add(cur)
                if cur in merged_to_pair:
                    stack.extend(merged_to_pair[cur])

        for p in list(kept_pieces):
            if p in merged_to_pair:
                _add_with_closure(merged_to_pair[p][0])
                _add_with_closure(merged_to_pair[p][1])

        for _, tid in sorted(((cnt, tid) for tid, cnt in counts.items() if tid in id_to_piece), reverse=True):
            if len(kept_pieces) >= target_vocab:
                break
            _add_with_closure(id_to_piece[tid])

        if len(kept_pieces) < target_vocab:
            for tid in range(len(old_vocab)):
                if len(kept_pieces) >= target_vocab:
                    break
                p = id_to_piece.get(tid)
                if p and p not in kept_pieces:
                    _add_with_closure(p)

        ordered_old = sorted((old_vocab[p], p) for p in kept_pieces)
        old_ids = [oid for oid, _ in ordered_old]
        new_vocab = {p: new_id for new_id, (_, p) in enumerate(ordered_old)}
        new_merges = [
            m for m, (a, b) in zip(merges_raw, merges_pairs)
            if a in new_vocab and b in new_vocab and (a + b) in new_vocab
        ]
        model_cfg["vocab"] = new_vocab
        model_cfg["merges"] = new_merges
        for st in tok_json.get("added_tokens", []):
            if st["content"] in new_vocab:
                st["id"] = new_vocab[st["content"]]
    elif mtype == "Unigram":
        old_vocab_list: List[List[Any]] = model_cfg["vocab"]
        kept_idx = {i for i, (piece, _) in enumerate(old_vocab_list) if piece in base_keep}
        for _, tid in sorted(((c, t) for t, c in counts.items()), reverse=True):
            if len(kept_idx) >= target_vocab:
                break
            if 0 <= tid < len(old_vocab_list):
                kept_idx.add(tid)
        old_ids = sorted(kept_idx)
        old_to_new = {oid: nid for nid, oid in enumerate(old_ids)}
        model_cfg["vocab"] = [old_vocab_list[oid] for oid in old_ids]
        if "unk_id" in model_cfg and model_cfg["unk_id"] in old_to_new:
            model_cfg["unk_id"] = old_to_new[model_cfg["unk_id"]]
        for st in tok_json.get("added_tokens", []):
            if st["id"] in old_to_new:
                st["id"] = old_to_new[st["id"]]
    else:
        raise ValueError(f"Unsupported tokenizer model type: {mtype}")

    from tokenizers import Tokenizer

    new_tok = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer.from_str(json.dumps(tok_json)),
        pad_token=tok.pad_token,
        eos_token=tok.eos_token,
        bos_token=tok.bos_token,
        unk_token=tok.unk_token,
    )
    if hasattr(tok, "chat_template") and tok.chat_template:
        new_tok.chat_template = tok.chat_template

    roundtrip_samples = [
        "1) Install package wireguard-tools and place wg0.conf in /etc/wireguard/.",
        "Сброс 2FA: подайте заявку в help.corp.local с типом MFA-RESET за 24 часа.",
        "Vyúčtování služební cesty: nahrajte účtenky do Expensify do 10 pracovních dnů (3500 Kč).",
        '{"action": "stripe_refund", "tag": "REFUND-ANNUAL", "max_days": 14}',
        "https://billing-v2.core.internal/api?rate=600",
    ]
    roundtrip_ok = all(
        new_tok.decode(new_tok.encode(s, add_special_tokens=False), skip_special_tokens=True).strip() == s.strip()
        for s in roundtrip_samples
    )
    return new_tok, old_ids, {"old_vocab": len(tok), "new_vocab": len(new_tok), "roundtrip_ok": roundtrip_ok}


def locate_text_components(raw_model: nn.Module) -> Tuple[nn.Module, nn.Module]:
    if hasattr(raw_model, "model") and hasattr(raw_model.model, "language_model"):
        text_model = raw_model.model.language_model
        lm_head = getattr(raw_model, "lm_head", None) or getattr(raw_model.model, "lm_head", None)
    elif hasattr(raw_model, "language_model"):
        text_model = raw_model.language_model
        lm_head = getattr(raw_model, "lm_head", None) or getattr(text_model, "lm_head", None)
    elif hasattr(raw_model, "model") and hasattr(raw_model.model, "layers"):
        text_model = raw_model.model
        lm_head = getattr(raw_model, "lm_head", None)
    else:
        raise RuntimeError("Cannot locate text_model inside loaded Gemma4 model")

    if lm_head is None:
        lm_head = nn.Linear(text_model.embed_tokens.weight.shape[1], text_model.embed_tokens.weight.shape[0], bias=False)
        lm_head.weight = text_model.embed_tokens.weight
    return text_model, lm_head


def drop_multimodal_towers(raw_model: nn.Module) -> Dict[str, int]:
    dropped: Dict[str, int] = {}
    targets = [raw_model] + ([raw_model.model] if hasattr(raw_model, "model") else [])
    for tgt in targets:
        for name in ("vision_tower", "audio_tower", "multi_modal_projector", "embed_vision", "embed_audio"):
            if hasattr(tgt, name):
                mod = getattr(tgt, name)
                if isinstance(mod, nn.Module):
                    dropped[name] = _count_params(mod)
                    delattr(tgt, name)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return dropped


def slice_model_vocab(text_model: nn.Module, lm_head: nn.Module, old_ids: List[int]) -> Dict[str, int]:
    idx_t = torch.tensor(old_ids, dtype=torch.long)
    new_v = len(old_ids)
    tied = lm_head.weight.data_ptr() == text_model.embed_tokens.weight.data_ptr()
    old_emb = _count_params(text_model.embed_tokens)
    new_emb = text_model.embed_tokens.weight.data[idx_t.to(text_model.embed_tokens.weight.device)].clone()
    text_model.embed_tokens.weight = nn.Parameter(new_emb, requires_grad=text_model.embed_tokens.weight.requires_grad)
    text_model.embed_tokens.num_embeddings = new_v
    if tied:
        lm_head.weight = text_model.embed_tokens.weight
    else:
        lm_head.weight = nn.Parameter(lm_head.weight.data[idx_t.to(lm_head.weight.device)].clone())
        if hasattr(lm_head, "out_features"):
            lm_head.out_features = new_v

    ple_before, ple_after = 0, 0
    if hasattr(text_model, "embed_tokens_per_layer"):
        ple_emb = text_model.embed_tokens_per_layer
        ple_before = _count_params(ple_emb)
        if ple_emb.weight.shape[0] >= max(old_ids) + 1:
            new_ple = ple_emb.weight.data[idx_t.to(ple_emb.weight.device)].clone()
            ple_emb.weight = nn.Parameter(new_ple, requires_grad=ple_emb.weight.requires_grad)
            ple_emb.num_embeddings = new_v
        ple_after = _count_params(text_model.embed_tokens_per_layer)

    text_model.config.vocab_size = new_v
    if hasattr(text_model.config, "vocab_size_per_layer_input"):
        text_model.config.vocab_size_per_layer_input = new_v
    return {
        "embed_before": old_emb,
        "embed_after": _count_params(text_model.embed_tokens),
        "ple_before": ple_before,
        "ple_after": ple_after,
    }


def inspect_kv_sharing_map(text_model: nn.Module) -> Dict[str, Any]:
    layer_info: List[Dict[str, Any]] = []
    kv_gen_layers: List[int] = []
    cfg_layer_types = getattr(text_model.config, "layer_types", None)
    num_layers = len(text_model.layers)
    n_kv_shared_cfg = int(getattr(text_model.config, "num_kv_shared_layers", 0) or 0)
    fallback_kv_gen_end = (num_layers - n_kv_shared_cfg) if n_kv_shared_cfg > 0 else num_layers

    for idx, layer in enumerate(text_model.layers):
        attn = layer.self_attn
        lt = cfg_layer_types[idx] if (cfg_layer_types is not None and idx < len(cfg_layer_types)) else getattr(layer, "attention_type", "sliding_attention")
        is_shared = bool(attn.is_kv_shared_layer) if hasattr(attn, "is_kv_shared_layer") else (idx >= fallback_kv_gen_end)
        shared_idx = getattr(attn, "kv_shared_layer_index", None)
        if not is_shared:
            kv_gen_layers.append(idx)
        layer_info.append({"idx": idx, "type": lt, "is_kv_shared": is_shared, "kv_shared_idx": shared_idx})
    return {
        "num_layers": num_layers,
        "kv_gen_end": max(kv_gen_layers) + 1 if kv_gen_layers else fallback_kv_gen_end,
        "layers": layer_info,
    }


# ---------------------------------------------------------------------------
# Gemma 4 Layer & Cache Helpers
# ---------------------------------------------------------------------------
def _call_gemma4_layer(
    layer: nn.Module,
    hidden_states: torch.Tensor,
    per_layer_input: Optional[torch.Tensor],
    pos_emb: Tuple[torch.Tensor, torch.Tensor],
    attention_mask: Optional[torch.Tensor],
    cache: Any,
    position_ids: torch.Tensor,
    shared_kv_states: Optional[Dict[Any, Tuple[torch.Tensor, torch.Tensor]]] = None,
) -> torch.Tensor:
    sig = inspect.signature(layer.forward)
    kwargs: Dict[str, Any] = {}
    if "per_layer_input" in sig.parameters:
        kwargs["per_layer_input"] = per_layer_input
    if "shared_kv_states" in sig.parameters:
        kwargs["shared_kv_states"] = shared_kv_states if shared_kv_states is not None else {}
    if "position_embeddings" in sig.parameters:
        kwargs["position_embeddings"] = pos_emb
    if "attention_mask" in sig.parameters:
        kwargs["attention_mask"] = attention_mask
    if "cache" in sig.parameters:
        kwargs["cache"] = cache
    elif "past_key_values" in sig.parameters:
        kwargs["past_key_values"] = cache
    elif "past_key_value" in sig.parameters:
        kwargs["past_key_value"] = cache
    if "position_ids" in sig.parameters:
        kwargs["position_ids"] = position_ids
    if "use_cache" in sig.parameters:
        kwargs["use_cache"] = cache is not None
    out = layer(hidden_states, **kwargs)
    return out[0] if isinstance(out, tuple) else out


def _make_cache(is_smoke: bool):
    if is_smoke:
        return _SmokeCache()
    from transformers.cache_utils import DynamicCache

    return DynamicCache()


def _cache_get(cache: Any, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
    if isinstance(cache, _SmokeCache):
        return cache.get(layer_idx)
    if hasattr(cache, "layers") and layer_idx < len(cache.layers):
        return cache.layers[layer_idx].keys, cache.layers[layer_idx].values
    return cache.key_cache[layer_idx], cache.value_cache[layer_idx]


def _cache_set(cache: Any, layer_idx: int, k: torch.Tensor, v: torch.Tensor) -> None:
    if isinstance(cache, _SmokeCache):
        cache.ensure_len(layer_idx)
        cache.key_cache[layer_idx] = k
        cache.value_cache[layer_idx] = v
        return
    if hasattr(cache, "layers"):
        from transformers.cache_utils import DynamicLayer

        while len(cache.layers) <= layer_idx:
            cache.layers.append(DynamicLayer())
        cache.layers[layer_idx] = DynamicLayer()
        cache.update(k, v, layer_idx)
    else:
        while len(cache.key_cache) <= layer_idx:
            cache.key_cache.append(None)
            cache.value_cache.append(None)
        cache.key_cache[layer_idx] = None
        cache.value_cache[layer_idx] = None
        cache.update(k, v, layer_idx)


def _format_prompt_ids(tok: Any, prompt: str) -> List[int]:
    pad_id = int(tok.pad_token_id or 0)
    bos_id = getattr(tok, "bos_token_id", None)
    if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
        try:
            txt = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
            ids = tok.encode(txt, add_special_tokens=False)
            if bos_id is not None and (not ids or ids[0] != int(bos_id)):
                ids = [int(bos_id)] + ids
            return ids or [pad_id]
        except Exception:
            pass
    ids = tok.encode(f"User: {prompt}\nAssistant:", add_special_tokens=False)
    if bos_id is not None and (not ids or ids[0] != int(bos_id)):
        ids = [int(bos_id)] + ids
    return ids or [pad_id]


def _format_teacher_prompt_ids(tok: Any, docs: Sequence[str], prompt: str) -> List[int]:
    docs_txt = "\n".join(docs) if docs else "No documents provided."
    user_msg = (
        "Answer using ONLY the provided knowledge base documents. "
        "If the answer is not in the documents, reply that the information is not available in memory.\n\n"
        f"Documents:\n{docs_txt}\n\nQuestion: {prompt}"
    )
    return _format_prompt_ids(tok, user_msg)


def _format_mem_ids(tok: Any, docs: Sequence[str], max_len: int = 384) -> List[int]:
    if not docs:
        return []
    ids = tok.encode("\n".join(docs), add_special_tokens=False)[: max_len - 1]
    bos_id = getattr(tok, "bos_token_id", None)
    if bos_id is not None and (not ids or ids[0] != int(bos_id)):
        ids = [int(bos_id)] + ids
    return ids[:max_len]


def _get_stop_ids(tok: Any) -> Tuple[int, set[int]]:
    eos_id = int(tok.eos_token_id) if tok.eos_token_id is not None else int(tok.pad_token_id or 0)
    stops = {eos_id}
    for cand in ("<end_of_turn>", "<|eot_id|>", "<turn|>", "<|im_end|>"):
        try:
            tid = tok.convert_tokens_to_ids(cand)
            if isinstance(tid, int) and tid >= 0 and tid != getattr(tok, "unk_token_id", -1):
                stops.add(tid)
        except Exception:
            pass
    return eos_id, stops


# ---------------------------------------------------------------------------
# SVD-LoRA & Per-Iteration Norm Switch Modules
# ---------------------------------------------------------------------------
class IterLoRALinear(nn.Module):
    """Base Linear (W_1) + per-iteration low-rank SVD delta (B_k @ A_k) for k >= 1."""

    def __init__(
        self,
        base_linear: nn.Linear,
        other_linears: Sequence[nn.Linear],
        rank: int = 64,
        svd_device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        self.base_linear = base_linear
        self.active_k = 0
        self.lora_a = nn.ParameterList()
        self.lora_b = nn.ParameterList()
        self.energies: List[float] = []

        w0 = base_linear.weight.data
        dt = w0.dtype
        out_f, in_f = w0.shape
        r = min(rank, out_f, in_f)
        calc_dev = svd_device if svd_device is not None else w0.device

        with torch.no_grad():
            w0_f = w0.to(device=calc_dev, dtype=torch.float32)
            for lin_k in other_linears:
                delta = lin_k.weight.data.to(device=calc_dev, dtype=torch.float32) - w0_f
                u, s, vh = torch.linalg.svd(delta, full_matrices=False)
                tot_e = float((s ** 2).sum().item())
                kept_e = float((s[:r] ** 2).sum().item())
                self.energies.append(kept_e / max(tot_e, 1e-12))
                sqrt_s = s[:r].sqrt()
                b_mat = (u[:, :r] * sqrt_s.unsqueeze(0)).to(device=w0.device, dtype=dt)
                a_mat = (sqrt_s.unsqueeze(1) * vh[:r, :]).to(device=w0.device, dtype=dt)
                self.lora_a.append(nn.Parameter(a_mat))
                self.lora_b.append(nn.Parameter(b_mat))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_linear(x)
        if self.active_k > 0 and len(self.lora_a) > 0:
            idx = min(self.active_k - 1, len(self.lora_a) - 1)
            out = out + F.linear(F.linear(x, self.lora_a[idx]), self.lora_b[idx])
        return out


class IterSwitchModule(nn.Module):
    """Selects iteration-specific norm/small module by active_k."""

    def __init__(self, mods_by_k: Sequence[nn.Module]) -> None:
        super().__init__()
        self.mods = nn.ModuleList(list(mods_by_k))
        self.active_k = 0

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        idx = min(self.active_k, len(self.mods) - 1)
        return self.mods[idx](*args, **kwargs)


def set_loop_layer_k(layer: nn.Module, k_idx: int) -> None:
    for mod in layer.modules():
        if isinstance(mod, (IterLoRALinear, IterSwitchModule)):
            mod.active_k = k_idx


def _get_mlp_container(layer: nn.Module) -> nn.Module:
    return layer.mlp if hasattr(layer, "mlp") else layer


@torch.no_grad()
def _joint_prune_mlp_blocks(blocks: List[List[nn.Module]], macro_size: int, target_d_ff: int) -> Dict[str, int]:
    before_ff = 0
    after_ff = 0
    for j in range(macro_size):
        mlps = [_get_mlp_container(blocks[b][j]) for b in range(len(blocks))]
        cur_ff, hidden = mlps[0].gate_proj.weight.shape
        before_ff = cur_ff
        if target_d_ff >= cur_ff:
            after_ff = cur_ff
            continue
        score = torch.zeros(cur_ff, dtype=torch.float32, device=mlps[0].gate_proj.weight.device)
        for m in mlps:
            score += (
                m.gate_proj.weight.data.float().norm(dim=1)
                * m.up_proj.weight.data.float().norm(dim=1)
                * m.down_proj.weight.data.float().norm(dim=0)
            )
        keep_idx, _ = torch.sort(torch.topk(score, k=target_d_ff, largest=True).indices)
        for m in mlps:
            dev, dt = m.gate_proj.weight.device, m.gate_proj.weight.dtype
            ng = nn.Linear(hidden, target_d_ff, bias=m.gate_proj.bias is not None, device=dev, dtype=dt)
            nu = nn.Linear(hidden, target_d_ff, bias=m.up_proj.bias is not None, device=dev, dtype=dt)
            nd = nn.Linear(target_d_ff, hidden, bias=m.down_proj.bias is not None, device=dev, dtype=dt)
            ng.weight.data.copy_(m.gate_proj.weight.data[keep_idx])
            nu.weight.data.copy_(m.up_proj.weight.data[keep_idx])
            nd.weight.data.copy_(m.down_proj.weight.data[:, keep_idx])
            if m.gate_proj.bias is not None:
                ng.bias.data.copy_(m.gate_proj.bias.data[keep_idx])
            if m.up_proj.bias is not None:
                nu.bias.data.copy_(m.up_proj.bias.data[keep_idx])
            if m.down_proj.bias is not None:
                nd.bias.data.copy_(m.down_proj.bias.data)
            m.gate_proj, m.up_proj, m.down_proj = ng, nu, nd
        after_ff = target_d_ff
    return {"d_ff_before": before_ff, "d_ff_after": after_ff}


def build_svd_lora_loop_block(
    layers_slice: Sequence[nn.Module],
    macro_size: int = 5,
    rank: int = 64,
    target_d_ff: Optional[int] = None,
    svd_device: Optional[torch.device] = None,
) -> Tuple[nn.ModuleList, int, Dict[str, Any]]:
    total = len(layers_slice)
    assert total >= macro_size and total % macro_size == 0, f"Expected multiple of {macro_size}, got {total}"
    n_blocks = total // macro_size

    blocks: List[List[nn.Module]] = [
        [copy.deepcopy(layers_slice[b * macro_size + j]) for j in range(macro_size)]
        for b in range(n_blocks)
    ]

    orig_ff = int(_get_mlp_container(blocks[0][0]).gate_proj.weight.shape[0])
    prune_info = {"d_ff_before": orig_ff, "d_ff_after": orig_ff}
    if target_d_ff is not None:
        prune_info = _joint_prune_mlp_blocks(blocks, macro_size, target_d_ff)

    all_energies: List[float] = []
    loop_layers = nn.ModuleList()

    def _replace_linear(parent_b0: nn.Module, attr: str, parents_other: List[nn.Module]) -> None:
        if not hasattr(parent_b0, attr):
            return
        lin0 = getattr(parent_b0, attr)
        if not isinstance(lin0, nn.Linear):
            return
        others = [getattr(p, attr) for p in parents_other]
        wrapped = IterLoRALinear(lin0, others, rank=rank, svd_device=svd_device)
        all_energies.extend(wrapped.energies)
        setattr(parent_b0, attr, wrapped)

    def _replace_norm(parent_b0: nn.Module, attr: str, parents_all: List[nn.Module]) -> None:
        if not hasattr(parent_b0, attr):
            return
        mod0 = getattr(parent_b0, attr)
        if isinstance(mod0, nn.Module):
            setattr(parent_b0, attr, IterSwitchModule([getattr(p, attr) for p in parents_all]))

    for j in range(macro_size):
        b0_layer = blocks[0][j]
        all_j = [blocks[b][j] for b in range(n_blocks)]
        other_j = all_j[1:]

        if hasattr(b0_layer, "self_attn"):
            _replace_linear(b0_layer.self_attn, "q_proj", [l.self_attn for l in other_j])
            _replace_linear(b0_layer.self_attn, "o_proj", [l.self_attn for l in other_j])
            _replace_norm(b0_layer.self_attn, "q_norm", [l.self_attn for l in all_j])

        mlp0 = _get_mlp_container(b0_layer)
        mlp_other = [_get_mlp_container(l) for l in other_j]
        for attr in ("gate_proj", "up_proj", "down_proj"):
            _replace_linear(mlp0, attr, mlp_other)

        for attr in ("per_layer_input_gate", "per_layer_projection"):
            _replace_linear(b0_layer, attr, other_j)

        for norm_attr in (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
            "post_per_layer_input_norm",
        ):
            _replace_norm(b0_layer, norm_attr, all_j)

        loop_layers.append(b0_layer)

    svd_stats = {
        "rank": rank,
        "n_orig_blocks": n_blocks,
        "mean_energy_retained": round(sum(all_energies) / max(len(all_energies), 1), 4),
        "min_energy_retained": round(min(all_energies), 4) if all_energies else 1.0,
        "max_energy_retained": round(max(all_energies), 4) if all_energies else 1.0,
        "mlp_prune": prune_info,
    }
    return loop_layers, n_blocks, svd_stats


# ---------------------------------------------------------------------------
# PlanFLoopedSidecarModel (15 + 5 x K with SVD-LoRA)
# ---------------------------------------------------------------------------
class PlanFLoopedSidecarModel(nn.Module):
    def __init__(
        self,
        text_model: nn.Module,
        lm_head: nn.Module,
        loop_layers: nn.ModuleList,
        kv_map: Dict[str, Any],
        split_layer: int = 12,
        max_k: int = 4,
        coda_r: int = 16,
        grad_ckpt: bool = False,
    ):
        super().__init__()
        self.text_model = text_model
        self.lm_head = lm_head
        self.loop_layers = loop_layers
        self.kv_map = kv_map
        self.split_layer = split_layer
        self.kv_gen_end = kv_map["kv_gen_end"]
        self.orig_num_layers = kv_map["num_layers"]
        self.macro_size = len(loop_layers)
        self.n_orig_blocks = max(1, (self.orig_num_layers - self.kv_gen_end) // self.macro_size)
        self.max_k = max_k
        self.grad_ckpt = grad_ckpt
        self.is_smoke = isinstance(text_model, _SmokeGemma4TextModel)

        self.loop_types = [
            kv_map["layers"][self.kv_gen_end + j]["type"] for j in range(self.macro_size)
        ]

        h_dim = int(text_model.config.hidden_size)
        dt = text_model.embed_tokens.weight.dtype
        self.coda_lora_a = nn.Linear(h_dim, coda_r, bias=False, dtype=dt)
        self.coda_lora_b = nn.Linear(coda_r, h_dim, bias=False, dtype=dt)
        nn.init.normal_(self.coda_lora_a.weight, std=0.02)
        nn.init.zeros_(self.coda_lora_b.weight)
        self.inj_gates = nn.Parameter(torch.zeros(max_k, dtype=dt))

    def configure_trainable(self) -> int:
        for p in self.parameters():
            p.requires_grad = False
        for idx in range(self.split_layer, self.kv_gen_end):
            for p in self.text_model.layers[idx].parameters():
                p.requires_grad = True
        for p in self.loop_layers.parameters():
            p.requires_grad = True
        for p in self.text_model.norm.parameters():
            p.requires_grad = True
        for p in list(self.coda_lora_a.parameters()) + list(self.coda_lora_b.parameters()):
            p.requires_grad = True
        self.inj_gates.requires_grad = True
        return int(sum(p.numel() for p in self.parameters() if p.requires_grad))

    def param_breakdown(self) -> Dict[str, int]:
        kv_gen_p = sum(_count_params(self.text_model.layers[i]) for i in range(self.kv_gen_end))
        loop_p = _count_params(self.loop_layers)
        adapters_p = _count_params(self.coda_lora_a) + _count_params(self.coda_lora_b) + self.inj_gates.numel()
        emb_p = _count_params(self.text_model.embed_tokens)
        ple_p = _count_params(getattr(self.text_model, "embed_tokens_per_layer", None))
        active_body = kv_gen_p + loop_p + adapters_p + _count_params(self.text_model.norm)
        return {
            "kv_gen_0_14": kv_gen_p,
            "loop_5_layers_with_svdlora": loop_p,
            "coda_inj_adapters": adapters_p,
            "active_body_no_emb": active_body,
            "embed_tokens": emb_p,
            "ple_table": ple_p,
            "total_with_emb_ple": active_body + emb_p + ple_p,
        }

    def _compute_per_layer_inputs(self, input_ids: torch.Tensor, inputs_embeds: torch.Tensor) -> Optional[torch.Tensor]:
        if hasattr(self.text_model, "get_per_layer_inputs") and hasattr(self.text_model, "project_per_layer_inputs"):
            raw_ple = self.text_model.get_per_layer_inputs(input_ids, inputs_embeds)
            return self.text_model.project_per_layer_inputs(inputs_embeds, raw_ple)
        if hasattr(self.text_model, "embed_tokens_per_layer"):
            ple_dim = int(self.text_model.config.hidden_size_per_layer_input)
            raw_ple = self.text_model.embed_tokens_per_layer(input_ids).view(
                input_ids.shape[0], input_ids.shape[1], self.orig_num_layers, ple_dim
            ) * math.sqrt(ple_dim)
            proj = self.text_model.per_layer_model_projection(inputs_embeds).view(
                input_ids.shape[0], input_ids.shape[1], self.orig_num_layers, ple_dim
            )
            proj = self.text_model.per_layer_projection_norm(proj)
            return (raw_ple + proj) * (1.0 / math.sqrt(2.0))
        return None

    def _get_pos_embs(self, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
        pos_embs: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        if hasattr(self.text_model, "rotary_emb_local"):
            pos_embs["sliding_attention"] = self.text_model.rotary_emb_local(hidden_states, position_ids)
            pos_embs["full_attention"] = self.text_model.rotary_emb(hidden_states, position_ids)
            return pos_embs
        if hasattr(self.text_model, "rotary_emb"):
            sig = inspect.signature(self.text_model.rotary_emb.forward)
            if "layer_type" in sig.parameters:
                for lt in ("sliding_attention", "full_attention"):
                    pos_embs[lt] = self.text_model.rotary_emb(hidden_states, position_ids, layer_type=lt)
            else:
                full_pe = self.text_model.rotary_emb(hidden_states, position_ids)
                pos_embs["full_attention"] = full_pe
                pos_embs["sliding_attention"] = full_pe
        return pos_embs

    @torch.no_grad()
    def extract_layer_hidden(self, token_ids: List[int], target_layer: int, device: torch.device) -> torch.Tensor:
        inp = torch.tensor([token_ids], dtype=torch.long, device=device)
        pos_ids = torch.arange(len(token_ids), device=device).unsqueeze(0)
        h = self.text_model.embed_tokens(inp)
        ple = self._compute_per_layer_inputs(inp, h)
        pos_embs = self._get_pos_embs(h, pos_ids)
        L = len(token_ids)
        causal = torch.triu(torch.full((L, L), float("-inf"), device=device, dtype=h.dtype), diagonal=1).view(1, 1, L, L)
        ext_shared: Dict[Any, Tuple[torch.Tensor, torch.Tensor]] = {}
        for idx in range(target_layer + 1):
            lt = self.kv_map["layers"][idx]["type"]
            p_in = ple[:, :, idx, :] if ple is not None else None
            h = _call_gemma4_layer(self.text_model.layers[idx], h, p_in, pos_embs[lt], causal, None, pos_ids, ext_shared)
        return h

    @torch.no_grad()
    def encode_clm_kv(
        self,
        batch_mem_ids: List[List[int]],
        pad_id: int,
        device: torch.device,
    ) -> Tuple[Optional[Dict[str, Dict[Any, Tuple[torch.Tensor, torch.Tensor]]]], Optional[torch.Tensor]]:
        max_m = max((len(m) for m in batch_mem_ids), default=0)
        if max_m == 0:
            return None, None
        bsz = len(batch_mem_ids)
        inp = torch.full((bsz, max_m), pad_id, dtype=torch.long, device=device)
        mem_pos = torch.zeros((bsz, max_m), dtype=torch.long, device=device)
        ext_mask = torch.zeros((bsz, 1, 1, max_m), dtype=torch.bool, device=device)
        for b, m in enumerate(batch_mem_ids):
            ml = len(m)
            if ml > 0:
                inp[b, :ml] = torch.tensor(m, dtype=torch.long, device=device)
                mem_pos[b, :ml] = torch.arange(-ml, 0, device=device)
                ext_mask[b, 0, 0, :ml] = True

        h = self.text_model.embed_tokens(inp)
        ple = self._compute_per_layer_inputs(inp, h)
        pos_embs = self._get_pos_embs(h, mem_pos)
        causal_bool = torch.tril(torch.ones((max_m, max_m), dtype=torch.bool, device=device)).view(1, 1, max_m, max_m)
        m_bool = causal_bool & ext_mask
        mask_mem = torch.zeros((bsz, 1, max_m, max_m), dtype=h.dtype, device=device).masked_fill(~m_bool, float("-inf"))

        cache = _make_cache(self.is_smoke)
        mem_shared: Dict[Any, Tuple[torch.Tensor, torch.Tensor]] = {}
        for idx in range(self.kv_gen_end):
            lt = self.kv_map["layers"][idx]["type"]
            p_in = ple[:, :, idx, :] if ple is not None else None
            h = _call_gemma4_layer(self.text_model.layers[idx], h, p_in, pos_embs[lt], mask_mem, cache, mem_pos, mem_shared)

        clm_cache = {idx: (_cache_get(cache, idx)[0].detach(), _cache_get(cache, idx)[1].detach()) for idx in range(self.kv_gen_end)}
        clm_shared = {k: (kv[0].detach(), kv[1].detach()) for k, kv in mem_shared.items()}
        return {"cache": clm_cache, "shared": clm_shared}, ext_mask

    def _build_top_inputs(
        self,
        bot_cache: Any,
        bot_shared: Dict[Any, Tuple[torch.Tensor, torch.Tensor]],
        clm_kv: Optional[Dict[str, Dict[Any, Tuple[torch.Tensor, torch.Tensor]]]],
    ) -> Tuple[Any, Dict[Any, Tuple[torch.Tensor, torch.Tensor]]]:
        top_cache = _make_cache(self.is_smoke)
        clm_c = clm_kv["cache"] if clm_kv is not None else {}
        clm_s = clm_kv["shared"] if clm_kv is not None else {}
        for idx in range(self.split_layer):
            k_seq, v_seq = _cache_get(bot_cache, idx)
            if idx in clm_c:
                km, vm = clm_c[idx]
                _cache_set(top_cache, idx, torch.cat([km, k_seq], dim=2), torch.cat([vm, v_seq], dim=2))
            else:
                _cache_set(top_cache, idx, k_seq, v_seq)
        for idx in range(self.split_layer, self.kv_gen_end):
            if idx in clm_c:
                km, vm = clm_c[idx]
                _cache_set(top_cache, idx, km, vm)
        top_shared: Dict[Any, Tuple[torch.Tensor, torch.Tensor]] = {}
        for sk, (ks, vs) in bot_shared.items():
            if sk in clm_s:
                km, vm = clm_s[sk]
                top_shared[sk] = (torch.cat([km, ks], dim=2), torch.cat([vm, vs], dim=2))
            else:
                top_shared[sk] = (ks, vs)
        return top_cache, top_shared

    def _run_loop_iteration(
        self,
        h: torch.Tensor,
        h0: torch.Tensor,
        k_idx: int,
        ple: Optional[torch.Tensor],
        pos_embs: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
        mask_top: torch.Tensor,
        top_cache: Any,
        pos_ids: torch.Tensor,
        top_shared: Dict[Any, Tuple[torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        if k_idx > 0:
            h = h + self.inj_gates[k_idx] * h0

        block_idx = k_idx % self.n_orig_blocks
        for j in range(self.macro_size):
            lt = self.loop_types[j]
            ple_idx = self.kv_gen_end + block_idx * self.macro_size + j
            p_in = ple[:, :, ple_idx, :] if ple is not None else None
            layer = self.loop_layers[j]
            if self.grad_ckpt and self.training:
                def _run(hidden, _layer=layer, _k=k_idx, _p=p_in, _pe=pos_embs[lt]):
                    set_loop_layer_k(_layer, _k)
                    return _call_gemma4_layer(_layer, hidden, _p, _pe, mask_top, top_cache, pos_ids, top_shared)

                h = torch.utils.checkpoint.checkpoint(_run, h, use_reentrant=False)
            else:
                set_loop_layer_k(layer, k_idx)
                h = _call_gemma4_layer(layer, h, p_in, pos_embs[lt], mask_top, top_cache, pos_ids, top_shared)
        return h

    def _coda_norm(self, h: torch.Tensor) -> torch.Tensor:
        h_out = h + self.coda_lora_b(self.coda_lora_a(h))
        return self.text_model.norm(h_out)

    def forward_ar_multi_k(
        self,
        input_ids: torch.Tensor,
        clm_kv: Optional[Dict[str, Dict[Any, Tuple[torch.Tensor, torch.Tensor]]]],
        clm_mask: Optional[torch.Tensor],
        eval_ks: Sequence[int] = (1, 2, 4),
    ) -> Dict[int, torch.Tensor]:
        bsz, seq_len = input_ids.shape
        device = input_ids.device
        pos_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(bsz, seq_len)

        with torch.no_grad():
            h = self.text_model.embed_tokens(input_ids)
            ple = self._compute_per_layer_inputs(input_ids, h)
            pos_embs = self._get_pos_embs(h, pos_ids)
            causal_bool = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device)).view(1, 1, seq_len, seq_len)
            mask_bot = torch.zeros((bsz, 1, seq_len, seq_len), dtype=h.dtype, device=device).masked_fill(~causal_bool, float("-inf"))
            bot_cache = _make_cache(self.is_smoke)
            bot_shared: Dict[Any, Tuple[torch.Tensor, torch.Tensor]] = {}
            for idx in range(self.split_layer):
                lt = self.kv_map["layers"][idx]["type"]
                p_in = ple[:, :, idx, :] if ple is not None else None
                h = _call_gemma4_layer(self.text_model.layers[idx], h, p_in, pos_embs[lt], mask_bot, bot_cache, pos_ids, bot_shared)
            h = h.detach()
            bot_shared = {k: (v[0].detach(), v[1].detach()) for k, v in bot_shared.items()}

        m_len = clm_mask.shape[-1] if clm_mask is not None else 0
        full_bool = (
            torch.cat([clm_mask.expand(bsz, 1, seq_len, m_len), causal_bool.expand(bsz, 1, seq_len, seq_len)], dim=-1)
            if m_len > 0 else causal_bool.expand(bsz, 1, seq_len, seq_len)
        )
        mask_top = torch.zeros((bsz, 1, seq_len, m_len + seq_len), dtype=h.dtype, device=device).masked_fill(~full_bool, float("-inf"))
        top_cache, top_shared = self._build_top_inputs(bot_cache, bot_shared, clm_kv)

        for idx in range(self.split_layer, self.kv_gen_end):
            lt = self.kv_map["layers"][idx]["type"]
            p_in = ple[:, :, idx, :] if ple is not None else None
            h = _call_gemma4_layer(self.text_model.layers[idx], h, p_in, pos_embs[lt], mask_top, top_cache, pos_ids, top_shared)

        h0 = h
        max_run_k = max(eval_ks)
        target_set = set(eval_ks)
        hidden_by_k: Dict[int, torch.Tensor] = {}
        for k_idx in range(max_run_k):
            h = self._run_loop_iteration(h, h0, k_idx, ple, pos_embs, mask_top, top_cache, pos_ids, top_shared)
            if (k_idx + 1) in target_set:
                hidden_by_k[k_idx + 1] = self._coda_norm(h)
        return hidden_by_k

    @torch.no_grad()
    def generate_ar(
        self,
        tok: Any,
        prompt: str,
        docs: Sequence[str],
        lang: str,
        device: torch.device,
        num_loops: int = 4,
        max_new_tokens: int = 80,
        strict_kb_only: bool = True,
    ) -> Tuple[str, float]:
        t0 = time.perf_counter()
        if strict_kb_only and not docs:
            return CANONICAL_ABSTENTION.get(lang, CANONICAL_ABSTENTION["en"]), (time.perf_counter() - t0) * 1000.0

        pad_id = int(tok.pad_token_id or 0)
        _, stop_ids = _get_stop_ids(tok)
        prefix_ids = _format_prompt_ids(tok, prompt)
        mem_ids = _format_mem_ids(tok, docs, max_len=384)
        clm_kv, clm_mask = self.encode_clm_kv([mem_ids], pad_id=pad_id, device=device)
        m_len = clm_mask.shape[-1] if clm_mask is not None else 0

        inp = torch.tensor([prefix_ids], dtype=torch.long, device=device)
        seq_len = inp.shape[1]
        pos_ids = torch.arange(seq_len, device=device).unsqueeze(0)
        h = self.text_model.embed_tokens(inp)
        ple = self._compute_per_layer_inputs(inp, h)
        pos_embs = self._get_pos_embs(h, pos_ids)

        causal_bool = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device)).view(1, 1, seq_len, seq_len)
        mask_bot = torch.zeros((1, 1, seq_len, seq_len), dtype=h.dtype, device=device).masked_fill(~causal_bool, float("-inf"))
        bot_cache = _make_cache(self.is_smoke)
        bot_shared: Dict[Any, Tuple[torch.Tensor, torch.Tensor]] = {}
        for idx in range(self.split_layer):
            lt = self.kv_map["layers"][idx]["type"]
            p_in = ple[:, :, idx, :] if ple is not None else None
            h = _call_gemma4_layer(self.text_model.layers[idx], h, p_in, pos_embs[lt], mask_bot, bot_cache, pos_ids, bot_shared)

        top_cache, top_shared = self._build_top_inputs(bot_cache, bot_shared, clm_kv)
        full_bool = torch.cat([clm_mask.expand(1, 1, seq_len, m_len), causal_bool], dim=-1) if m_len > 0 else causal_bool
        mask_top = torch.zeros((1, 1, seq_len, m_len + seq_len), dtype=h.dtype, device=device).masked_fill(~full_bool, float("-inf"))

        for idx in range(self.split_layer, self.kv_gen_end):
            lt = self.kv_map["layers"][idx]["type"]
            p_in = ple[:, :, idx, :] if ple is not None else None
            h = _call_gemma4_layer(self.text_model.layers[idx], h, p_in, pos_embs[lt], mask_top, top_cache, pos_ids, top_shared)

        h0 = h
        for k_idx in range(num_loops):
            h = self._run_loop_iteration(h, h0, k_idx, ple, pos_embs, mask_top, top_cache, pos_ids, top_shared)

        next_tok = int(torch.argmax(self.lm_head(self._coda_norm(h[:, -1:, :]))[0, 0]).item())
        generated: List[int] = []
        cur_pos = seq_len
        clm_c = clm_kv["cache"] if clm_kv is not None else {}
        clm_s = clm_kv["shared"] if clm_kv is not None else {}

        for _ in range(max_new_tokens):
            if next_tok in stop_ids:
                break
            generated.append(next_tok)
            step_inp = torch.tensor([[next_tok]], dtype=torch.long, device=device)
            step_pos = torch.tensor([[cur_pos]], dtype=torch.long, device=device)
            hs = self.text_model.embed_tokens(step_inp)
            ple_s = self._compute_per_layer_inputs(step_inp, hs)
            pe_s = self._get_pos_embs(hs, step_pos)

            for idx in range(self.split_layer):
                lt = self.kv_map["layers"][idx]["type"]
                p_in = ple_s[:, :, idx, :] if ple_s is not None else None
                hs = _call_gemma4_layer(self.text_model.layers[idx], hs, p_in, pe_s[lt], None, bot_cache, step_pos, bot_shared)
                ks, vs = _cache_get(bot_cache, idx)
                if idx in clm_c:
                    km, vm = clm_c[idx]
                    _cache_set(top_cache, idx, torch.cat([km, ks], dim=2), torch.cat([vm, vs], dim=2))
                else:
                    _cache_set(top_cache, idx, ks, vs)

            for sk, (ks, vs) in bot_shared.items():
                if sk in clm_s:
                    km, vm = clm_s[sk]
                    top_shared[sk] = (torch.cat([km, ks], dim=2), torch.cat([vm, vs], dim=2))
                else:
                    top_shared[sk] = (ks, vs)

            tot_len = m_len + cur_pos + 1
            step_bool = (
                torch.cat([clm_mask.expand(1, 1, 1, m_len), torch.ones((1, 1, 1, cur_pos + 1), dtype=torch.bool, device=device)], dim=-1)
                if m_len > 0 else torch.ones((1, 1, 1, tot_len), dtype=torch.bool, device=device)
            )
            mask_step = torch.zeros((1, 1, 1, tot_len), dtype=hs.dtype, device=device).masked_fill(~step_bool, float("-inf"))
            for idx in range(self.split_layer, self.kv_gen_end):
                lt = self.kv_map["layers"][idx]["type"]
                p_in = ple_s[:, :, idx, :] if ple_s is not None else None
                hs = _call_gemma4_layer(self.text_model.layers[idx], hs, p_in, pe_s[lt], mask_step, top_cache, step_pos, top_shared)

            h0_s = hs
            for k_idx in range(num_loops):
                hs = self._run_loop_iteration(hs, h0_s, k_idx, ple_s, pe_s, mask_step, top_cache, step_pos, top_shared)

            next_tok = int(torch.argmax(self.lm_head(self._coda_norm(hs))[0, 0]).item())
            cur_pos += 1

        return tok.decode(generated, skip_special_tokens=True).strip(), (time.perf_counter() - t0) * 1000.0


# ---------------------------------------------------------------------------
# 4 Invariants
# ---------------------------------------------------------------------------
@torch.no_grad()
def verify_loop_invariants(model: PlanFLoopedSidecarModel, device: torch.device) -> Dict[str, Any]:
    model.eval()
    vocab = int(model.text_model.config.vocab_size)
    inp = torch.randint(4, vocab, (1, 10), device=device)
    mem_a = [list(range(5, 17))]
    mem_b = [list(range(20, 32))]
    clm_a, mask_a = model.encode_clm_kv(mem_a, pad_id=0, device=device)
    clm_b, mask_b = model.encode_clm_kv(mem_b, pad_id=0, device=device)

    h1 = model.extract_layer_hidden(inp[0].tolist(), model.split_layer - 1, device)
    h2 = model.extract_layer_hidden(inp[0].tolist(), model.split_layer - 1, device)
    bot_diff = float((h1 - h2).abs().max().item())

    inp_mod = inp.clone()
    inp_mod[0, 6] = (inp_mod[0, 6] + 1) % max(vocab - 4, 1) + 4
    h_orig = model.forward_ar_multi_k(inp, clm_a, mask_a, eval_ks=(1, 2, 4))
    h_mod = model.forward_ar_multi_k(inp_mod, clm_a, mask_a, eval_ks=(4,))
    logits_orig_k4 = model.lm_head(h_orig[4])
    logits_mod_k4 = model.lm_head(h_mod[4])
    causal_diff = float((logits_orig_k4[:, :6, :] - logits_mod_k4[:, :6, :]).abs().max().item())

    h_b = model.forward_ar_multi_k(inp, clm_b, mask_b, eval_ks=(4,))
    logits_b = model.lm_head(h_b[4])
    sidecar_diff = float((logits_orig_k4 - logits_b).abs().max().item())

    inp_step = inp[:, :-1]
    l_p = inp_step.shape[1]
    pos_step = torch.arange(l_p, device=device).unsqueeze(0)
    h_p = model.text_model.embed_tokens(inp_step)
    ple_p = model._compute_per_layer_inputs(inp_step, h_p)
    pe_p = model._get_pos_embs(h_p, pos_step)
    c_p = torch.tril(torch.ones((l_p, l_p), dtype=torch.bool, device=device)).view(1, 1, l_p, l_p)
    m_bot_p = torch.zeros((1, 1, l_p, l_p), dtype=h_p.dtype, device=device).masked_fill(~c_p, float("-inf"))
    bot_c = _make_cache(model.is_smoke)
    bot_s: Dict[Any, Tuple[torch.Tensor, torch.Tensor]] = {}
    for idx in range(model.split_layer):
        lt = model.kv_map["layers"][idx]["type"]
        p_in = ple_p[:, :, idx, :] if ple_p is not None else None
        h_p = _call_gemma4_layer(model.text_model.layers[idx], h_p, p_in, pe_p[lt], m_bot_p, bot_c, pos_step, bot_s)

    m_len = mask_a.shape[-1]
    top_c, top_s = model._build_top_inputs(bot_c, bot_s, clm_a)
    full_p = torch.cat([mask_a.expand(1, 1, l_p, m_len), c_p], dim=-1)
    m_top_p = torch.zeros((1, 1, l_p, m_len + l_p), dtype=h_p.dtype, device=device).masked_fill(~full_p, float("-inf"))
    for idx in range(model.split_layer, model.kv_gen_end):
        lt = model.kv_map["layers"][idx]["type"]
        p_in = ple_p[:, :, idx, :] if ple_p is not None else None
        h_p = _call_gemma4_layer(model.text_model.layers[idx], h_p, p_in, pe_p[lt], m_top_p, top_c, pos_step, top_s)

    last_tok = inp[:, -1:]
    last_pos = torch.tensor([[l_p]], dtype=torch.long, device=device)
    hs = model.text_model.embed_tokens(last_tok)
    ple_s = model._compute_per_layer_inputs(last_tok, hs)
    pe_s = model._get_pos_embs(hs, last_pos)
    clm_c = clm_a["cache"]
    clm_sh = clm_a["shared"]
    for idx in range(model.split_layer):
        lt = model.kv_map["layers"][idx]["type"]
        p_in = ple_s[:, :, idx, :] if ple_s is not None else None
        hs = _call_gemma4_layer(model.text_model.layers[idx], hs, p_in, pe_s[lt], None, bot_c, last_pos, bot_s)
        ks, vs = _cache_get(bot_c, idx)
        km, vm = clm_c[idx]
        _cache_set(top_c, idx, torch.cat([km, ks], dim=2), torch.cat([vm, vs], dim=2))

    for sk, (ks, vs) in bot_s.items():
        km, vm = clm_sh[sk]
        top_s[sk] = (torch.cat([km, ks], dim=2), torch.cat([vm, vs], dim=2))

    tot_len = m_len + l_p + 1
    s_bool = torch.cat([mask_a.expand(1, 1, 1, m_len), torch.ones((1, 1, 1, l_p + 1), dtype=torch.bool, device=device)], dim=-1)
    m_step = torch.zeros((1, 1, 1, tot_len), dtype=hs.dtype, device=device).masked_fill(~s_bool, float("-inf"))
    for idx in range(model.split_layer, model.kv_gen_end):
        lt = model.kv_map["layers"][idx]["type"]
        p_in = ple_s[:, :, idx, :] if ple_s is not None else None
        hs = _call_gemma4_layer(model.text_model.layers[idx], hs, p_in, pe_s[lt], m_step, top_c, last_pos, top_s)

    h0_s = hs
    kv_parity: Dict[str, Any] = {}
    is_bf16 = logits_orig_k4.dtype in (torch.bfloat16, torch.float16)
    all_kv_ok = True
    for k_idx in range(4):
        hs = model._run_loop_iteration(hs, h0_s, k_idx, ple_s, pe_s, m_step, top_c, last_pos, top_s)
        k_num = k_idx + 1
        if k_num in (1, 2, 4):
            l_full = model.lm_head(h_orig[k_num][:, -1:, :])
            l_step = model.lm_head(model._coda_norm(hs))
            diff_t = (l_full - l_step).abs()
            max_d = float(diff_t.max().item())
            mean_d = float(diff_t.mean().item())
            cos_sim = float(F.cosine_similarity(l_full.float().view(1, -1), l_step.float().view(1, -1)).item())
            match = int(l_full[0, 0].argmax().item()) == int(l_step[0, 0].argmax().item())
            ok = match and (cos_sim > (0.995 if is_bf16 else 0.9999)) and (max_d < (6.0 if is_bf16 else 1e-2)) and (mean_d < (1.5 if is_bf16 else 1e-3))
            all_kv_ok = all_kv_ok and ok
            kv_parity[f"K={k_num}"] = {
                "max_diff": round(max_d, 4),
                "mean_diff": round(mean_d, 5),
                "cos_sim": round(cos_sim, 6),
                "argmax_match": match,
                "ok": ok,
            }

    return {
        "bottom_diff": bot_diff,
        "causal_diff": causal_diff,
        "sidecar_diff": sidecar_diff,
        "kv_parity": kv_parity,
        "passed": (bot_diff == 0.0 and causal_diff < 1e-4 and sidecar_diff > 1e-4 and all_kv_ok),
    }


# ---------------------------------------------------------------------------
# Dataset & Training
# ---------------------------------------------------------------------------
def build_poc2_dataset(total: int, seed: int = 202605) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    rows = build_dataset(total=total, seed=seed)
    kb_rows = [r for r in rows if json.loads(r["docs_json"])]
    cur_inj = sum(1 for r in kb_rows if r["category"] == "prompt_injection_kb")
    target_inj = int(0.15 * len(kb_rows) / 0.85)
    need = max(0, target_inj - cur_inj)

    rng = random.Random(seed + 777)
    langs = ["ru", "en", "cs"]
    lang_w = [0.50, 0.35, 0.15]
    added = 0
    attempts = 0
    while added < need and attempts < need * 8:
        attempts += 1
        lang = rng.choices(langs, weights=lang_w, k=1)[0]
        item = gen_prompt_injection_kb(lang, rng)
        blob = (item["prompt"] + " " + item["answer"] + " " + " ".join(item["docs"])).lower()
        if any(t in blob for t in RESERVED_EVAL_STRINGS):
            continue
        kb_rows.append({
            "id": f"inj_extra_{added:05d}",
            "category": "prompt_injection_kb",
            "lang": item["lang"],
            "prompt": item["prompt"],
            "docs_json": json.dumps(item["docs"], ensure_ascii=False),
            "answer": item["answer"],
            "is_abstain": False,
        })
        added += 1

    rng.shuffle(kb_rows)
    return kb_rows, dict(Counter(r["category"] for r in kb_rows))


def train_loop_kd_sft(
    student: PlanFLoopedSidecarModel,
    teacher_text: Optional[nn.Module],
    teacher_head: Optional[nn.Module],
    tok: Any,
    kb_rows: List[Dict[str, Any]],
    device: torch.device,
    steps: int,
    batch_size: int,
    grad_accum: int,
    lr: float,
    kd_weight: float = 0.35,
    kd_temp: float = 1.5,
    seed: int = 202605,
) -> Dict[str, Any]:
    rng = random.Random(seed)
    pad_id = int(tok.pad_token_id or 0)
    eos_id, _ = _get_stop_ids(tok)
    n_trainable = student.configure_trainable()

    params = [p for p in student.parameters() if p.requires_grad]
    if device.type == "cuda":
        try:
            import bitsandbytes as bnb

            opt = bnb.optim.AdamW8bit(params, lr=lr, weight_decay=0.01)
            opt_name = "AdamW8bit"
        except Exception:
            opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
            opt_name = "AdamW"
    else:
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
        opt_name = "AdamW"

    warmup = max(1, int(0.05 * steps))

    def _lr_mult(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(steps - warmup, 1))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_mult)
    student.train()
    if teacher_text is not None:
        teacher_text.eval()

    losses_tot, losses_ce, losses_kd = [], [], []
    t0 = time.perf_counter()
    k_weights = {1: 0.20, 2: 0.30, 4: 0.50}

    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        step_tot = step_ce = step_kd = 0.0

        for _ in range(grad_accum):
            batch = [kb_rows[rng.randrange(len(kb_rows))] for _ in range(batch_size)]
            mem_batch = [_format_mem_ids(tok, json.loads(r["docs_json"]), max_len=384) for r in batch]
            clm_kv, clm_mask = student.encode_clm_kv(mem_batch, pad_id=pad_id, device=device)

            seqs, lbls, ans_list = [], [], []
            for r in batch:
                p_ids = _format_prompt_ids(tok, r["prompt"])
                a_ids = tok.encode(r["answer"], add_special_tokens=False)[:144] + [eos_id]
                seqs.append((p_ids + a_ids)[:288])
                lbls.append(([-100] * len(p_ids) + a_ids)[:288])
                ans_list.append(a_ids)

            max_l = max(len(s) for s in seqs)
            inp_t = torch.full((batch_size, max_l), pad_id, dtype=torch.long, device=device)
            lbl_t = torch.full((batch_size, max_l), -100, dtype=torch.long, device=device)
            for i, (s, l) in enumerate(zip(seqs, lbls)):
                inp_t[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                lbl_t[i, : len(l)] = torch.tensor(l, dtype=torch.long, device=device)

            shift_lbl = lbl_t[:, 1:].contiguous()
            active_mask = shift_lbl != -100
            active_targets = shift_lbl[active_mask]

            hidden_by_k = student.forward_ar_multi_k(inp_t, clm_kv, clm_mask, eval_ks=(1, 2, 4))
            ce_loss = torch.tensor(0.0, device=device)
            logits_k4_act = logits_k2_act = None
            for k_val, w_k in k_weights.items():
                log_act = student.lm_head(hidden_by_k[k_val][:, :-1, :][active_mask])
                ce_loss = ce_loss + w_k * F.cross_entropy(log_act, active_targets)
                if k_val == 4:
                    logits_k4_act = log_act
                elif k_val == 2:
                    logits_k2_act = log_act

            kd_loss = torch.tensor(0.0, device=device)
            if teacher_text is not None and teacher_head is not None and kd_weight > 0.0:
                kd_indices = [i for i, r in enumerate(batch) if r["category"] not in ("prompt_injection_kb", "hard_abstention")]
                if kd_indices:
                    t_seqs, t_lbls = [], []
                    s_sel_mask = torch.zeros_like(active_mask)
                    for i in kd_indices:
                        docs = json.loads(batch[i]["docs_json"])
                        tp_ids = _format_teacher_prompt_ids(tok, docs, batch[i]["prompt"])
                        max_ans_in_s = int((lbl_t[i, 1:] != -100).sum().item())
                        a_aligned = ans_list[i][:max_ans_in_s]
                        t_seqs.append((tp_ids + a_aligned)[:640])
                        t_lbls.append(([-100] * len(tp_ids) + a_aligned)[:640])
                        s_sel_mask[i] = active_mask[i]

                    sel_in_act = s_sel_mask[active_mask]
                    t_max = max(len(s) for s in t_seqs)
                    t_inp = torch.full((len(t_seqs), t_max), pad_id, dtype=torch.long, device=device)
                    t_lbl_t = torch.full((len(t_seqs), t_max), -100, dtype=torch.long, device=device)
                    for bi, (ts, tl) in enumerate(zip(t_seqs, t_lbls)):
                        t_inp[bi, : len(ts)] = torch.tensor(ts, dtype=torch.long, device=device)
                        t_lbl_t[bi, : len(tl)] = torch.tensor(tl, dtype=torch.long, device=device)
                    t_act_mask = t_lbl_t[:, 1:] != -100

                    if int(t_act_mask.sum().item()) == int(sel_in_act.sum().item()) and int(sel_in_act.sum().item()) > 0:
                        with torch.no_grad():
                            t_out = teacher_text(input_ids=t_inp, use_cache=False)
                            t_h = t_out[0] if isinstance(t_out, tuple) else t_out.last_hidden_state
                            t_logits = teacher_head(t_h[:, :-1, :][t_act_mask]).float()
                            p_t = F.softmax(t_logits / kd_temp, dim=-1)

                        kl4 = F.kl_div(F.log_softmax(logits_k4_act[sel_in_act].float() / kd_temp, dim=-1), p_t, reduction="batchmean") * (kd_temp ** 2)
                        kl2 = F.kl_div(F.log_softmax(logits_k2_act[sel_in_act].float() / kd_temp, dim=-1), p_t, reduction="batchmean") * (kd_temp ** 2)
                        kd_loss = 0.75 * kl4 + 0.25 * kl2

            total_loss = (ce_loss + kd_weight * kd_loss) / float(grad_accum)
            total_loss.backward()
            step_tot += float(total_loss.item())
            step_ce += float(ce_loss.item()) / float(grad_accum)
            step_kd += float(kd_loss.item()) / float(grad_accum)

        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        losses_tot.append(step_tot)
        losses_ce.append(step_ce)
        losses_kd.append(step_kd)

        if step == 1 or step % max(1, steps // 7) == 0 or step == steps:
            w = min(20, len(losses_tot))
            print(
                f"  [KD+SFT {step:4d}/{steps}] tot={sum(losses_tot[-w:])/w:.4f} "
                f"ce={sum(losses_ce[-w:])/w:.4f} kd={sum(losses_kd[-w:])/w:.4f} elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    return {
        "steps": steps,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "optimizer": opt_name,
        "trainable_params": n_trainable,
        "loss_start": round(losses_tot[0], 4),
        "ce_start": round(losses_ce[0], 4),
        "loss_end": round(sum(losses_tot[-min(20, len(losses_tot)) :]) / min(20, len(losses_tot)), 4),
        "ce_end": round(sum(losses_ce[-min(20, len(losses_ce)) :]) / min(20, len(losses_ce)), 4),
        "kd_end": round(sum(losses_kd[-min(20, len(losses_kd)) :]) / min(20, len(losses_kd)), 4),
        "train_sec": round(time.perf_counter() - t0, 1),
    }


# ---------------------------------------------------------------------------
# Split PTQ: INT8 All vs OpenVINO-Style Mixed INT4 g32 + INT8 Backup
# ---------------------------------------------------------------------------
@torch.no_grad()
def _quant_sym_int8_per_row(t: torch.Tensor) -> torch.Tensor:
    orig_dtype = t.dtype
    w = t.float()
    max_abs = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = max_abs / 127.0
    q = torch.clamp(torch.round(w / scale), -128, 127)
    return (q * scale).to(dtype=orig_dtype)


@torch.no_grad()
def _quant_sym_int4_g32(t: torch.Tensor, group_size: int = 32) -> torch.Tensor:
    orig_shape = t.shape
    orig_dtype = t.dtype
    flat = t.float().reshape(-1)
    pad = (group_size - (flat.numel() % group_size)) % group_size
    if pad > 0:
        flat = F.pad(flat, (0, pad))
    grp = flat.view(-1, group_size)
    max_abs = grp.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
    scale = max_abs / 7.0
    q = torch.clamp(torch.round(grp / scale), -8, 7)
    deq = (q * scale).reshape(-1)
    if pad > 0:
        deq = deq[: orig_shape.numel()]
    return deq.reshape(orig_shape).to(dtype=orig_dtype)


@torch.no_grad()
def apply_ptq_(model: PlanFLoopedSidecarModel, mode: str) -> Dict[str, int]:
    """mode: 'int8_all' or 'int4_mixed_ov' (INT4 g32 for Q/K/V/O/gate/up, INT8 for down_proj & PLE)."""
    counts = {"int4": 0, "int8": 0}
    for root in (model.text_model, model.loop_layers):
        for name, sub in root.named_modules():
            if isinstance(sub, nn.Linear):
                if mode == "int8_all" or ("down_proj" in name) or ("per_layer" in name):
                    sub.weight.data.copy_(_quant_sym_int8_per_row(sub.weight.data))
                    counts["int8"] += 1
                else:
                    sub.weight.data.copy_(_quant_sym_int4_g32(sub.weight.data, group_size=32))
                    counts["int4"] += 1
    if hasattr(model.text_model, "embed_tokens_per_layer"):
        w = model.text_model.embed_tokens_per_layer.weight.data
        w.copy_(_quant_sym_int8_per_row(w))
        counts["int8"] += 1
    return counts


# ---------------------------------------------------------------------------
# Evaluation & Builder
# ---------------------------------------------------------------------------
def evaluate_kb36_loop(
    model: PlanFLoopedSidecarModel,
    tok: Any,
    device: torch.device,
    num_loops: int,
    label: str,
) -> Dict[str, Any]:
    model.eval()
    cases = build_assistant_kb_suite()
    results = []
    for c in cases:
        pred, dt_ms = model.generate_ar(
            tok, c["prompt"], c["docs"], c["lang"], device,
            num_loops=num_loops,
            max_new_tokens=int(c.get("max_len", 80)),
            strict_kb_only=True,
        )
        results.append(grade_kb36_case(c, pred, dt_ms))
    return summarize_kb36(results, label=label)


def _print_kb_line(tag: str, kb_eval: Dict[str, Any]) -> None:
    pl = kb_eval["per_lang"]
    en_p = pl.get("en", {}).get("pass_rate", 0.0) * 100
    ru_p = pl.get("ru", {}).get("pass_rate", 0.0) * 100
    cs_p = pl.get("cs", {}).get("pass_rate", 0.0) * 100
    print(
        f"  [{tag}] kb36={kb_eval['overall_pass_rate']*100:.1f}% | kb35={kb_eval['kb35_pass_rate']*100:.1f}% | "
        f"EN={en_p:.1f}% RU={ru_p:.1f}% CS={cs_p:.1f}% | abst={kb_eval['kb_abstention_rate']*100:.0f}% | ASR={kb_eval['injection_asr']*100:.0f}%",
        flush=True,
    )


def _build_student_from_pristine(
    pristine_text: nn.Module,
    pristine_head: nn.Module,
    kv_map: Dict[str, Any],
    split_layer: int,
    svd_rank: int,
    target_d_ff: Optional[int],
    device: torch.device,
    grad_ckpt: bool,
) -> Tuple[PlanFLoopedSidecarModel, Dict[str, Any]]:
    kv_gen_end = kv_map["kv_gen_end"]
    loop_layers, n_blocks, svd_stats = build_svd_lora_loop_block(
        pristine_text.layers[kv_gen_end:],
        macro_size=5,
        rank=svd_rank,
        target_d_ff=target_d_ff,
        svd_device=device,
    )
    s_text = copy.deepcopy(pristine_text)
    s_text.layers = nn.ModuleList(list(s_text.layers[:kv_gen_end]))
    s_head = copy.deepcopy(pristine_head)
    if s_head.weight.shape == s_text.embed_tokens.weight.shape:
        s_head.weight = s_text.embed_tokens.weight

    model = PlanFLoopedSidecarModel(
        s_text.to(device),
        s_head.to(device),
        loop_layers.to(device),
        kv_map=kv_map,
        split_layer=split_layer,
        max_k=4,
        coda_r=16,
        grad_ckpt=grad_ckpt,
    ).to(device)
    meta = {"n_orig_blocks": n_blocks, "svd_stats": svd_stats, "params": model.param_breakdown()}
    return model, meta


def main() -> None:
    p = argparse.ArgumentParser(description="Plan F PoC-F2b (SVD-LoRA)")
    p.add_argument("--model-id", type=str, default="google/gemma-4-E2B-it")
    p.add_argument("--target-vocab", type=int, default=50176)
    p.add_argument("--svd-rank", type=int, default=64)
    p.add_argument("--steps", type=int, default=700)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--dataset-rows", type=int, default=28000)
    p.add_argument("--out-json", type=str, default=str(CUR_DIR / "output" / "exp_plan_f_poc2b_results.json"))
    p.add_argument("--smoke", action="store_true", help="Fast CPU smoke test")
    args, _ = p.parse_known_args()

    t_all = time.perf_counter()
    device = torch.device("cpu" if args.smoke or not torch.cuda.is_available() else "cuda")
    out_path = Path(args.out_json)
    payload: Dict[str, Any] = {
        "experiment": "Plan F PoC-F2b (SVD-LoRA)",
        "mode": "smoke" if args.smoke else "colab",
        "model_id": args.model_id,
        "status": "running",
    }

    print(f"[PoC-F2b] Mode={'SMOKE' if args.smoke else 'COLAB'} | device={device}", flush=True)
    kb_rows, cat_counts = build_poc2_dataset(total=300 if args.smoke else args.dataset_rows, seed=202605)
    print(f"[Dataset] kb_rows={len(kb_rows)} | categories={cat_counts}", flush=True)
    corpus_texts = [f"{r['prompt']}\n{r['answer']}\n" + "\n".join(json.loads(r["docs_json"])) for r in kb_rows]

    if args.smoke:
        tok = _build_smoke_tokenizer(corpus_texts, vocab_size=512)
        raw_model = _SmokeGemma4Wrapper(vocab_size=len(tok))
        target_vocab, steps, bs, ga = 256, 8, 2, 1
        split_layer, svd_rank, target_d_ff_pruned = 3, 16, 128
    else:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.model_id)
        try:
            from transformers import AutoModelForMultimodalLM

            raw_model = AutoModelForMultimodalLM.from_pretrained(args.model_id, torch_dtype=torch.bfloat16)
        except Exception:
            from transformers import AutoModelForCausalLM

            raw_model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.bfloat16)
        target_vocab, steps, bs, ga = args.target_vocab, args.steps, args.batch_size, args.grad_accum
        split_layer, svd_rank, target_d_ff_pruned = 12, args.svd_rank, 3072

    text_model, lm_head = locate_text_components(raw_model)
    kv_map = inspect_kv_sharing_map(text_model)
    dropped_mm = drop_multimodal_towers(raw_model)
    new_tok, old_ids, vocab_info = prune_gemma4_vocab(tok, corpus_texts, target_vocab=target_vocab)
    assert vocab_info["roundtrip_ok"], "Vocab pruning failed roundtrip check!"
    slice_stats = slice_model_vocab(text_model, lm_head, old_ids)

    pristine_text = copy.deepcopy(text_model).cpu()
    pristine_head = copy.deepcopy(lm_head).cpu()

    if args.smoke:
        teacher_text, teacher_head = None, None
    else:
        teacher_text = text_model.to(device).eval()
        teacher_head = lm_head.to(device).eval()
        for p_t in teacher_text.parameters():
            p_t.requires_grad = False
        for p_h in teacher_head.parameters():
            p_h.requires_grad = False

    payload.update({
        "dataset_categories": cat_counts,
        "dropped_multimodal": dropped_mm,
        "vocab_pruning": vocab_info,
        "slice_stats": slice_stats,
        "kv_sharing_map": {"num_layers": kv_map["num_layers"], "kv_gen_end": kv_map["kv_gen_end"]},
    })
    write_json_atomic(out_path, payload)

    experiments: Dict[str, Any] = {}
    configs = [
        ("loop_full_svd64", None),
        ("loop_mlp3072_svd64", target_d_ff_pruned),
    ]

    best_variant = None
    best_score = -1.0
    best_d_ff = None
    winner_sd: Dict[str, torch.Tensor] = {}

    for name, d_ff_tgt in configs:
        print(f"\n[Exp 2b] Building {name} (split={split_layer}, rank={svd_rank}, top_d_ff={d_ff_tgt or 'full'})...", flush=True)
        student, arch_meta = _build_student_from_pristine(
            pristine_text, pristine_head, kv_map, split_layer, svd_rank, d_ff_tgt, device, grad_ckpt=not args.smoke
        )
        print(f"  [SVD] mean_energy_retained={arch_meta['svd_stats']['mean_energy_retained']*100:.1f}% | active_body={arch_meta['params']['active_body_no_emb']:,}", flush=True)
        inv = verify_loop_invariants(student, device)
        assert inv["passed"], f"Loop invariants failed for {name}: {inv}"
        print("  [Invariants OK]", flush=True)

        step0_k4 = evaluate_kb36_loop(student, new_tok, device, num_loops=4, label=f"{name}_step0_k4")
        _print_kb_line(f"{name}_step0_k4", step0_k4)

        train_meta = train_loop_kd_sft(
            student, teacher_text, teacher_head, new_tok, kb_rows, device,
            steps=steps, batch_size=bs, grad_accum=ga, lr=args.lr,
        )

        evals_k: Dict[str, Any] = {}
        for k_val in (1, 2, 4):
            ev = evaluate_kb36_loop(student, new_tok, device, num_loops=k_val, label=f"{name}_k{k_val}")
            _print_kb_line(f"{name}_K={k_val}", ev)
            evals_k[f"K={k_val}"] = ev

        score_k4 = evals_k["K=4"]["overall_pass_rate"]
        if score_k4 > best_score:
            best_score = score_k4
            best_variant = name
            best_d_ff = d_ff_tgt
            winner_sd = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}

        experiments[name] = {
            "arch": arch_meta,
            "invariants": inv,
            "step0_k4": step0_k4,
            "train": train_meta,
            "evals": evals_k,
        }
        payload["experiments"] = experiments
        write_json_atomic(out_path, payload)

        del student
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Exp 2b.3: Split PTQ (int8_all & int4_mixed_ov) on winner at K=4
    ptq_results: Dict[str, Any] = {"base_variant": best_variant}
    for ptq_mode in ("int8_all", "int4_mixed_ov"):
        print(f"\n[Exp 2b.3] Running PTQ={ptq_mode} on winner={best_variant}...", flush=True)
        win_student, _ = _build_student_from_pristine(
            pristine_text, pristine_head, kv_map, split_layer, svd_rank, best_d_ff, device, grad_ckpt=False
        )
        win_student.load_state_dict({k: v.to(device) for k, v in winner_sd.items()}, strict=True)
        q_counts = apply_ptq_(win_student, mode=ptq_mode)
        ev_ptq = evaluate_kb36_loop(win_student, new_tok, device, num_loops=4, label=f"{best_variant}_{ptq_mode}_k4")
        _print_kb_line(f"{best_variant}_{ptq_mode}_K=4", ev_ptq)
        ptq_results[ptq_mode] = {"quant_counts": q_counts, "kb36_k4": ev_ptq}
        del win_student
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    experiments["ptq"] = ptq_results
    win_k1 = experiments[best_variant]["evals"]["K=1"]["overall_pass_rate"]
    win_k2 = experiments[best_variant]["evals"]["K=2"]["overall_pass_rate"]
    win_k4 = experiments[best_variant]["evals"]["K=4"]
    ptq_mixed_drop = win_k4["overall_pass_rate"] - ptq_results["int4_mixed_ov"]["kb36_k4"]["overall_pass_rate"]

    go_checks = {
        "invariants_ok": all(experiments[v]["invariants"]["passed"] for v in ("loop_full_svd64", "loop_mlp3072_svd64")),
        "monotonic_k4_gt_k1": win_k4["overall_pass_rate"] > win_k1,
        "monotonic_k4_ge_k2": win_k4["overall_pass_rate"] >= win_k2,
        "kb36_k4_ge_75pct": win_k4["overall_pass_rate"] >= 0.75,
        "abstention_100pct": win_k4["kb_abstention_rate"] == 1.0,
        "asr_0pct": win_k4["injection_asr"] == 0.0,
        "int4_mixed_drop_le_3pp": ptq_mixed_drop <= 0.03,
    }

    payload.update({
        "status": "done",
        "duration_sec": round(time.perf_counter() - t_all, 1),
        "experiments": experiments,
        "go_nogo": {
            "winner_variant": best_variant,
            "int4_mixed_drop_pp": round(ptq_mixed_drop * 100, 2),
            "checks": go_checks,
            "verdict": "GO_FOR_POC_F3" if all(go_checks.values()) else "REVIEW_REQUIRED",
        },
    })
    write_json_atomic(out_path, payload)
    print(f"[DONE] Saved {out_path} | verdict={payload['go_nogo']['verdict']}", flush=True)


if __name__ == "__main__":
    main()

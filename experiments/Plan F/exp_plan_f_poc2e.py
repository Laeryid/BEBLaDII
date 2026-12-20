"""Plan F — PoC-F2e: Variant C (All 20 Top Layers 15..34 + Activation-Aware Top MLP Width Pruning + Pure SFT + AWQ PTQ).

Experiments:
  Exp 2e.0: Gemma 4 E2B-it surgery (drop Audio/Vis, Freq-BPE 262k -> 50,176) + Wanda MLP activation calibration.
  Exp 2e.1: Pure SFT on 3 widths (split=12, all 20 Top layers 15..34, 15% prompt_injection_kb):
            - top20_full    (d_ff=6144, 500 steps, lr=1.5e-5)
            - top20_mlp4096 (d_ff=4096, 550 steps, lr=2.0e-5)
            - top20_mlp3072 (d_ff=3072, 600 steps, lr=2.5e-5)
  Exp 2e.2: Calibrated PTQ (int8_all, int4_awq_mixed, int4_rtn_mixed) on winner (and best pruned variant).

Supports `--smoke` for fast CPU verification using a 20-layer Gemma4-like mock backbone.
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
# Smoke Mock Gemma 4 Architecture (20 layers: 0..4 KV-gen, 5..19 = 15 Top layers)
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
        self.num_layers = 20
        self.kv_gen_end = 5
        macro_types = ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention"]
        layer_types = macro_types * 4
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
            "num_kv_shared_layers": 15,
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
# Activation-Aware (Wanda-style) Top MLP Width Pruning & Top-20 Sidecar Model
# ---------------------------------------------------------------------------
def _get_mlp_container(layer: nn.Module) -> nn.Module:
    return layer.mlp if hasattr(layer, "mlp") else layer


def _compute_ple_generic(text_model: nn.Module, input_ids: torch.Tensor, inputs_embeds: torch.Tensor) -> Optional[torch.Tensor]:
    if hasattr(text_model, "get_per_layer_inputs") and hasattr(text_model, "project_per_layer_inputs"):
        raw_ple = text_model.get_per_layer_inputs(input_ids, inputs_embeds)
        return text_model.project_per_layer_inputs(inputs_embeds, raw_ple)
    if hasattr(text_model, "embed_tokens_per_layer"):
        ple_dim = int(text_model.config.hidden_size_per_layer_input)
        n_layers = int(text_model.config.num_hidden_layers)
        raw_ple = text_model.embed_tokens_per_layer(input_ids).view(
            input_ids.shape[0], input_ids.shape[1], n_layers, ple_dim
        ) * math.sqrt(ple_dim)
        proj = text_model.per_layer_model_projection(inputs_embeds).view(
            input_ids.shape[0], input_ids.shape[1], n_layers, ple_dim
        )
        proj = text_model.per_layer_projection_norm(proj)
        return (raw_ple + proj) * (1.0 / math.sqrt(2.0))
    return None


def _get_pos_embs_generic(text_model: nn.Module, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
    pos_embs: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    if hasattr(text_model, "rotary_emb_local"):
        pos_embs["sliding_attention"] = text_model.rotary_emb_local(hidden_states, position_ids)
        pos_embs["full_attention"] = text_model.rotary_emb(hidden_states, position_ids)
        return pos_embs
    if hasattr(text_model, "rotary_emb"):
        sig = inspect.signature(text_model.rotary_emb.forward)
        if "layer_type" in sig.parameters:
            for lt in ("sliding_attention", "full_attention"):
                pos_embs[lt] = text_model.rotary_emb(hidden_states, position_ids, layer_type=lt)
        else:
            full_pe = text_model.rotary_emb(hidden_states, position_ids)
            pos_embs["full_attention"] = full_pe
            pos_embs["sliding_attention"] = full_pe
    return pos_embs


@torch.no_grad()
def collect_mlp_down_rms(
    pristine_text: nn.Module,
    kv_map: Dict[str, Any],
    tok: Any,
    kb_rows: Sequence[Dict[str, Any]],
    device: torch.device,
    n_calib: int = 32,
) -> Dict[int, torch.Tensor]:
    """Collect per-neuron RMS activation before `down_proj` on layers `kv_gen_end..num_layers-1`."""
    pristine_text.to(device).eval()
    kv_gen_end = kv_map["kv_gen_end"]
    num_layers = kv_map["num_layers"]
    is_smoke = isinstance(pristine_text, _SmokeGemma4TextModel)

    sum_sq: Dict[int, torch.Tensor] = {}
    counts: Dict[int, int] = {}
    hooks = []

    for idx in range(kv_gen_end, num_layers):
        mlp = _get_mlp_container(pristine_text.layers[idx])

        def _make_hook(li: int):
            def _hook(_mod, inputs):
                x = inputs[0].detach().float()
                d_ff = x.shape[-1]
                flat = x.reshape(-1, d_ff)
                sq = flat.pow(2).sum(dim=0).cpu()
                if li not in sum_sq:
                    sum_sq[li] = sq
                    counts[li] = flat.shape[0]
                else:
                    sum_sq[li] += sq
                    counts[li] += flat.shape[0]

            return _hook

        hooks.append(mlp.down_proj.register_forward_pre_hook(_make_hook(idx)))

    try:
        for r in kb_rows[:n_calib]:
            docs = json.loads(r["docs_json"])
            txt = "\n".join(docs) + f"\nUser: {r['prompt']}\nAssistant: {r['answer']}"
            ids = tok.encode(txt, add_special_tokens=False)[:256]
            if not ids:
                continue
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            if not is_smoke and hasattr(pristine_text, "forward"):
                pristine_text(input_ids=inp, use_cache=False)
            else:
                seq_len = inp.shape[1]
                pos_ids = torch.arange(seq_len, device=device).unsqueeze(0)
                h = pristine_text.embed_tokens(inp)
                ple = _compute_ple_generic(pristine_text, inp, h)
                pos_embs = _get_pos_embs_generic(pristine_text, h, pos_ids)
                c_bool = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device)).view(1, 1, seq_len, seq_len)
                mask = torch.zeros((1, 1, seq_len, seq_len), dtype=h.dtype, device=device).masked_fill(~c_bool, float("-inf"))
                shared: Dict[Any, Tuple[torch.Tensor, torch.Tensor]] = {}
                for li in range(num_layers):
                    lt = kv_map["layers"][li]["type"]
                    p_in = ple[:, :, li, :] if ple is not None else None
                    h = _call_gemma4_layer(pristine_text.layers[li], h, p_in, pos_embs[lt], mask, None, pos_ids, shared)
    finally:
        for hk in hooks:
            hk.remove()
        pristine_text.cpu()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    rms: Dict[int, torch.Tensor] = {}
    for li, sq in sum_sq.items():
        rms[li] = torch.sqrt((sq / float(max(counts.get(li, 1), 1))).clamp(min=1e-12))
    return rms


@torch.no_grad()
def prune_top_mlp_width_wanda(
    top_layers: nn.ModuleList,
    top_indices: Sequence[int],
    target_d_ff: int,
    rms_dict: Optional[Dict[int, torch.Tensor]] = None,
) -> Dict[str, Any]:
    before_ff = after_ff = 0
    used_wanda = 0
    for layer, orig_idx in zip(top_layers, top_indices):
        mlp = _get_mlp_container(layer)
        w_gate, w_up, w_down = mlp.gate_proj.weight.data, mlp.up_proj.weight.data, mlp.down_proj.weight.data
        cur_ff, hidden = w_gate.shape
        before_ff = cur_ff
        if target_d_ff >= cur_ff:
            after_ff = cur_ff
            continue
        if rms_dict is not None and orig_idx in rms_dict:
            act_rms = rms_dict[orig_idx].to(device=w_down.device, dtype=torch.float32)
            score = act_rms * w_down.float().norm(dim=0)
            used_wanda += 1
        else:
            score = w_gate.float().norm(dim=1) * w_up.float().norm(dim=1) * w_down.float().norm(dim=0)

        keep_idx, _ = torch.sort(torch.topk(score, k=target_d_ff, largest=True).indices)
        dev, dt = w_gate.device, w_gate.dtype
        ng = nn.Linear(hidden, target_d_ff, bias=mlp.gate_proj.bias is not None, device=dev, dtype=dt)
        nu = nn.Linear(hidden, target_d_ff, bias=mlp.up_proj.bias is not None, device=dev, dtype=dt)
        nd = nn.Linear(target_d_ff, hidden, bias=mlp.down_proj.bias is not None, device=dev, dtype=dt)
        ng.weight.data.copy_(w_gate[keep_idx])
        nu.weight.data.copy_(w_up[keep_idx])
        nd.weight.data.copy_(w_down[:, keep_idx])
        if mlp.gate_proj.bias is not None:
            ng.bias.data.copy_(mlp.gate_proj.bias.data[keep_idx])
        if mlp.up_proj.bias is not None:
            nu.bias.data.copy_(mlp.up_proj.bias.data[keep_idx])
        if mlp.down_proj.bias is not None:
            nd.bias.data.copy_(mlp.down_proj.bias.data)
        mlp.gate_proj, mlp.up_proj, mlp.down_proj = ng, nu, nd
        after_ff = target_d_ff
    return {"d_ff_before": before_ff, "d_ff_after": after_ff, "wanda_layers": used_wanda}


class PlanFTop20SidecarModel(nn.Module):
    """Variant C: Bottom 0..14 (split=12) + All 20 real Top layers (15..34) with optional MLP width pruning."""

    def __init__(
        self,
        text_model: nn.Module,
        lm_head: nn.Module,
        top_layers: nn.ModuleList,
        top_orig_indices: List[int],
        kv_map: Dict[str, Any],
        split_layer: int = 12,
        grad_ckpt: bool = False,
    ):
        super().__init__()
        self.text_model = text_model
        self.lm_head = lm_head
        self.top_layers = top_layers
        self.top_orig_indices = top_orig_indices
        self.kv_map = kv_map
        self.split_layer = split_layer
        self.kv_gen_end = kv_map["kv_gen_end"]
        self.orig_num_layers = kv_map["num_layers"]
        self.grad_ckpt = grad_ckpt
        self.is_smoke = isinstance(text_model, _SmokeGemma4TextModel)
        self.top_types = [kv_map["layers"][oi]["type"] for oi in top_orig_indices]

    def configure_trainable(self) -> int:
        for p in self.parameters():
            p.requires_grad = False
        for idx in range(self.split_layer, self.kv_gen_end):
            for p in self.text_model.layers[idx].parameters():
                p.requires_grad = True
        for p in self.top_layers.parameters():
            p.requires_grad = True
        for p in self.text_model.norm.parameters():
            p.requires_grad = True
        return int(sum(p.numel() for p in self.parameters() if p.requires_grad))

    def param_breakdown(self) -> Dict[str, int]:
        kv_gen_p = sum(_count_params(self.text_model.layers[i]) for i in range(self.kv_gen_end))
        top_p = _count_params(self.top_layers)
        emb_p = _count_params(self.text_model.embed_tokens)
        ple_p = _count_params(getattr(self.text_model, "embed_tokens_per_layer", None))
        active_body = kv_gen_p + top_p + _count_params(self.text_model.norm)
        return {
            "kv_gen_0_14": kv_gen_p,
            "top_20_layers": top_p,
            "active_body_no_emb": active_body,
            "embed_tokens": emb_p,
            "ple_table": ple_p,
            "total_with_emb_ple": active_body + emb_p + ple_p,
        }

    def _compute_per_layer_inputs(self, input_ids: torch.Tensor, inputs_embeds: torch.Tensor) -> Optional[torch.Tensor]:
        return _compute_ple_generic(self.text_model, input_ids, inputs_embeds)

    def _get_pos_embs(self, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
        return _get_pos_embs_generic(self.text_model, hidden_states, position_ids)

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

    def forward_ar_hidden(
        self,
        input_ids: torch.Tensor,
        clm_kv: Optional[Dict[str, Dict[Any, Tuple[torch.Tensor, torch.Tensor]]]],
        clm_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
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

        for layer, orig_idx, lt in zip(self.top_layers, self.top_orig_indices, self.top_types):
            p_in = ple[:, :, orig_idx, :] if ple is not None else None
            if self.grad_ckpt and self.training:
                def _run(hidden, _layer=layer, _p=p_in, _pe=pos_embs[lt]):
                    return _call_gemma4_layer(_layer, hidden, _p, _pe, mask_top, top_cache, pos_ids, top_shared)

                h = torch.utils.checkpoint.checkpoint(_run, h, use_reentrant=False)
            else:
                h = _call_gemma4_layer(layer, h, p_in, pos_embs[lt], mask_top, top_cache, pos_ids, top_shared)

        return self.text_model.norm(h)

    @torch.no_grad()
    def generate_ar(
        self,
        tok: Any,
        prompt: str,
        docs: Sequence[str],
        lang: str,
        device: torch.device,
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
        for layer, orig_idx, lt in zip(self.top_layers, self.top_orig_indices, self.top_types):
            p_in = ple[:, :, orig_idx, :] if ple is not None else None
            h = _call_gemma4_layer(layer, h, p_in, pos_embs[lt], mask_top, top_cache, pos_ids, top_shared)

        next_tok = int(torch.argmax(self.lm_head(self.text_model.norm(h[:, -1:, :]))[0, 0]).item())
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
            for layer, orig_idx, lt in zip(self.top_layers, self.top_orig_indices, self.top_types):
                p_in = ple_s[:, :, orig_idx, :] if ple_s is not None else None
                hs = _call_gemma4_layer(layer, hs, p_in, pe_s[lt], mask_step, top_cache, step_pos, top_shared)

            next_tok = int(torch.argmax(self.lm_head(self.text_model.norm(hs))[0, 0]).item())
            cur_pos += 1

        return tok.decode(generated, skip_special_tokens=True).strip(), (time.perf_counter() - t0) * 1000.0


# ---------------------------------------------------------------------------
# 4 Invariants
# ---------------------------------------------------------------------------
@torch.no_grad()
def verify_top20_invariants(model: PlanFTop20SidecarModel, device: torch.device) -> Dict[str, Any]:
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
    logits_orig = model.lm_head(model.forward_ar_hidden(inp, clm_a, mask_a))
    logits_mod = model.lm_head(model.forward_ar_hidden(inp_mod, clm_a, mask_a))
    causal_diff = float((logits_orig[:, :6, :] - logits_mod[:, :6, :]).abs().max().item())

    logits_b = model.lm_head(model.forward_ar_hidden(inp, clm_b, mask_b))
    sidecar_diff = float((logits_orig - logits_b).abs().max().item())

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
    for layer, orig_idx, lt in zip(model.top_layers, model.top_orig_indices, model.top_types):
        p_in = ple_p[:, :, orig_idx, :] if ple_p is not None else None
        h_p = _call_gemma4_layer(layer, h_p, p_in, pe_p[lt], m_top_p, top_c, pos_step, top_s)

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
    for layer, orig_idx, lt in zip(model.top_layers, model.top_orig_indices, model.top_types):
        p_in = ple_s[:, :, orig_idx, :] if ple_s is not None else None
        hs = _call_gemma4_layer(layer, hs, p_in, pe_s[lt], m_step, top_c, last_pos, top_s)

    l_full = logits_orig[:, -1:, :]
    l_step = model.lm_head(model.text_model.norm(hs))
    diff_t = (l_full - l_step).abs()
    max_d = float(diff_t.max().item())
    mean_d = float(diff_t.mean().item())
    cos_sim = float(F.cosine_similarity(l_full.float().view(1, -1), l_step.float().view(1, -1)).item())
    match = int(l_full[0, 0].argmax().item()) == int(l_step[0, 0].argmax().item())
    is_bf16 = l_full.dtype in (torch.bfloat16, torch.float16)
    kv_ok = match and (cos_sim > (0.995 if is_bf16 else 0.9999)) and (max_d < (6.0 if is_bf16 else 1e-2)) and (mean_d < (1.5 if is_bf16 else 1e-3))

    return {
        "bottom_diff": bot_diff,
        "causal_diff": causal_diff,
        "sidecar_diff": sidecar_diff,
        "kv_parity": {"max_diff": round(max_d, 4), "mean_diff": round(mean_d, 5), "cos_sim": round(cos_sim, 6), "argmax_match": match},
        "passed": (bot_diff == 0.0 and causal_diff < 1e-4 and sidecar_diff > 1e-4 and kv_ok),
    }


# ---------------------------------------------------------------------------
# Dataset & Pure SFT Training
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
    added = attempts = 0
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


def train_top20_sft(
    student: PlanFTop20SidecarModel,
    tok: Any,
    kb_rows: List[Dict[str, Any]],
    device: torch.device,
    steps: int,
    batch_size: int,
    grad_accum: int,
    lr: float,
    seed: int = 202607,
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
    losses_ce: List[float] = []
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        step_ce = 0.0

        for _ in range(grad_accum):
            batch = [kb_rows[rng.randrange(len(kb_rows))] for _ in range(batch_size)]
            mem_batch = [_format_mem_ids(tok, json.loads(r["docs_json"]), max_len=384) for r in batch]
            clm_kv, clm_mask = student.encode_clm_kv(mem_batch, pad_id=pad_id, device=device)

            seqs, lbls = [], []
            for r in batch:
                p_ids = _format_prompt_ids(tok, r["prompt"])
                a_ids = tok.encode(r["answer"], add_special_tokens=False)[:144] + [eos_id]
                seqs.append((p_ids + a_ids)[:288])
                lbls.append(([-100] * len(p_ids) + a_ids)[:288])

            max_l = max(len(s) for s in seqs)
            inp_t = torch.full((batch_size, max_l), pad_id, dtype=torch.long, device=device)
            lbl_t = torch.full((batch_size, max_l), -100, dtype=torch.long, device=device)
            for i, (s, l) in enumerate(zip(seqs, lbls)):
                inp_t[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                lbl_t[i, : len(l)] = torch.tensor(l, dtype=torch.long, device=device)

            shift_lbl = lbl_t[:, 1:].contiguous()
            active_mask = shift_lbl != -100
            active_targets = shift_lbl[active_mask]

            h_out = student.forward_ar_hidden(inp_t, clm_kv, clm_mask)
            s_log_act = student.lm_head(h_out[:, :-1, :][active_mask])
            ce_loss = F.cross_entropy(s_log_act, active_targets)
            (ce_loss / float(grad_accum)).backward()
            step_ce += float(ce_loss.item()) / float(grad_accum)

        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        losses_ce.append(step_ce)

        if step == 1 or step % max(1, steps // 5) == 0 or step == steps:
            w = min(20, len(losses_ce))
            print(f"  [SFT {step:4d}/{steps}] ce={sum(losses_ce[-w:])/w:.4f} elapsed={time.perf_counter() - t0:.1f}s", flush=True)

    return {
        "steps": steps,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "lr": lr,
        "optimizer": opt_name,
        "trainable_params": n_trainable,
        "ce_start": round(losses_ce[0], 4),
        "ce_end": round(sum(losses_ce[-min(20, len(losses_ce)) :]) / min(20, len(losses_ce)), 4),
        "train_sec": round(time.perf_counter() - t0, 1),
    }


# ---------------------------------------------------------------------------
# Calibrated PTQ: INT8 All, AWQ-style INT4 Mixed, RTN INT4 Mixed
# ---------------------------------------------------------------------------
@torch.no_grad()
def _quant_sym_int8_per_row(t: torch.Tensor) -> torch.Tensor:
    orig_dtype = t.dtype
    w = t.float()
    max_abs = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = max_abs / 127.0
    return (torch.clamp(torch.round(w / scale), -128, 127) * scale).to(dtype=orig_dtype)


@torch.no_grad()
def _quant_sym_int4_g32(t: torch.Tensor, group_size: int = 32) -> torch.Tensor:
    orig_shape, orig_dtype = t.shape, t.dtype
    flat = t.float().reshape(-1)
    pad = (group_size - (flat.numel() % group_size)) % group_size
    if pad > 0:
        flat = F.pad(flat, (0, pad))
    grp = flat.view(-1, group_size)
    scale = grp.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 7.0
    deq = (torch.clamp(torch.round(grp / scale), -8, 7) * scale).reshape(-1)
    if pad > 0:
        deq = deq[: orig_shape.numel()]
    return deq.reshape(orig_shape).to(dtype=orig_dtype)


@torch.no_grad()
def collect_linear_act_means(
    model: PlanFTop20SidecarModel,
    tok: Any,
    kb_rows: Sequence[Dict[str, Any]],
    device: torch.device,
    n_calib: int = 32,
) -> Dict[str, torch.Tensor]:
    """Collect mean(|x_j|) on inputs of Linear modules in text_model + top_layers for AWQ scaling."""
    model.eval()
    pad_id = int(tok.pad_token_id or 0)
    sum_abs: Dict[str, torch.Tensor] = {}
    counts: Dict[str, int] = {}
    hooks = []

    for root_name, root in (("text", model.text_model), ("top", model.top_layers)):
        for name, sub in root.named_modules():
            if isinstance(sub, nn.Linear):
                mkey = f"{root_name}.{name}"

                def _make_hk(k_name: str):
                    def _hk(_mod, inputs):
                        x = inputs[0].detach().float()
                        flat = x.reshape(-1, x.shape[-1])
                        sa = flat.abs().sum(dim=0).cpu()
                        if k_name not in sum_abs:
                            sum_abs[k_name] = sa
                            counts[k_name] = flat.shape[0]
                        else:
                            sum_abs[k_name] += sa
                            counts[k_name] += flat.shape[0]

                    return _hk

                hooks.append(sub.register_forward_pre_hook(_make_hk(mkey)))

    try:
        for r in kb_rows[:n_calib]:
            docs = json.loads(r["docs_json"])
            mem_ids = _format_mem_ids(tok, docs, max_len=256)
            p_ids = _format_prompt_ids(tok, r["prompt"])
            a_ids = tok.encode(r["answer"], add_special_tokens=False)[:96]
            seq = (p_ids + a_ids)[:256]
            clm_kv, clm_mask = model.encode_clm_kv([mem_ids], pad_id=pad_id, device=device)
            inp_t = torch.tensor([seq], dtype=torch.long, device=device)
            _ = model.forward_ar_hidden(inp_t, clm_kv, clm_mask)
    finally:
        for hk in hooks:
            hk.remove()

    return {k: (v / float(max(counts.get(k, 1), 1))).clamp(min=1e-5) for k, v in sum_abs.items()}


@torch.no_grad()
def apply_ptq_(
    model: PlanFTop20SidecarModel,
    mode: str,
    act_means: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, int]:
    counts = {"int4": 0, "int8": 0, "awq_scaled": 0}
    for root_name, root in (("text", model.text_model), ("top", model.top_layers)):
        for name, sub in root.named_modules():
            if isinstance(sub, nn.Linear):
                mkey = f"{root_name}.{name}"
                if mode == "int8_all" or ("down_proj" in name) or ("per_layer" in name):
                    sub.weight.data.copy_(_quant_sym_int8_per_row(sub.weight.data))
                    counts["int8"] += 1
                elif mode == "int4_awq_mixed" and act_means is not None and mkey in act_means:
                    w = sub.weight.data
                    s = act_means[mkey].to(device=w.device, dtype=torch.float32).pow(0.5)
                    w_scaled = w.float() * s.unsqueeze(0)
                    w_q = _quant_sym_int4_g32(w_scaled, group_size=32).float()
                    sub.weight.data.copy_((w_q / s.unsqueeze(0)).to(dtype=w.dtype))
                    counts["int4"] += 1
                    counts["awq_scaled"] += 1
                else:
                    sub.weight.data.copy_(_quant_sym_int4_g32(sub.weight.data, group_size=32))
                    counts["int4"] += 1
    if hasattr(model.text_model, "embed_tokens_per_layer"):
        w = model.text_model.embed_tokens_per_layer.weight.data
        w.copy_(_quant_sym_int8_per_row(w))
        counts["int8"] += 1
    return counts


def evaluate_kb36_top20(model: PlanFTop20SidecarModel, tok: Any, device: torch.device, label: str) -> Dict[str, Any]:
    model.eval()
    results = []
    for c in build_assistant_kb_suite():
        pred, dt_ms = model.generate_ar(
            tok, c["prompt"], c["docs"], c["lang"], device,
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


def _build_top20_student(
    pristine_text: nn.Module,
    pristine_head: nn.Module,
    kv_map: Dict[str, Any],
    split_layer: int,
    target_d_ff: Optional[int],
    rms_dict: Optional[Dict[int, torch.Tensor]],
    device: torch.device,
    grad_ckpt: bool,
) -> Tuple[PlanFTop20SidecarModel, Dict[str, Any]]:
    kv_gen_end = kv_map["kv_gen_end"]
    num_layers = kv_map["num_layers"]
    top_indices = list(range(kv_gen_end, num_layers))
    top_layers = nn.ModuleList([copy.deepcopy(pristine_text.layers[i]) for i in top_indices])

    orig_ff = int(_get_mlp_container(top_layers[0]).gate_proj.weight.shape[0])
    prune_info: Dict[str, Any] = {"d_ff_before": orig_ff, "d_ff_after": orig_ff, "wanda_layers": 0}
    if target_d_ff is not None:
        prune_info = prune_top_mlp_width_wanda(top_layers, top_indices, target_d_ff, rms_dict=rms_dict)

    s_text = copy.deepcopy(pristine_text)
    s_text.layers = nn.ModuleList(list(s_text.layers[:kv_gen_end]))
    s_head = copy.deepcopy(pristine_head)
    if s_head.weight.shape == s_text.embed_tokens.weight.shape:
        s_head.weight = s_text.embed_tokens.weight

    model = PlanFTop20SidecarModel(
        s_text.to(device),
        s_head.to(device),
        top_layers.to(device),
        top_orig_indices=top_indices,
        kv_map=kv_map,
        split_layer=split_layer,
        grad_ckpt=grad_ckpt,
    ).to(device)
    meta = {"top_indices": top_indices, "mlp_prune": prune_info, "params": model.param_breakdown()}
    return model, meta


def main() -> None:
    p = argparse.ArgumentParser(description="Plan F PoC-F2e (Variant C: All 20 Top Layers + Wanda MLP Width Pruning + AWQ PTQ)")
    p.add_argument("--model-id", type=str, default="google/gemma-4-E2B-it")
    p.add_argument("--target-vocab", type=int, default=50176)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--dataset-rows", type=int, default=28000)
    p.add_argument("--out-json", type=str, default=str(CUR_DIR / "output" / "exp_plan_f_poc2e_results.json"))
    p.add_argument("--smoke", action="store_true", help="Fast CPU smoke test")
    args, _ = p.parse_known_args()

    t_all = time.perf_counter()
    device = torch.device("cpu" if args.smoke or not torch.cuda.is_available() else "cuda")
    out_path = Path(args.out_json)
    payload: Dict[str, Any] = {
        "experiment": "Plan F PoC-F2e (Variant C: Top20 + Wanda MLP Width Pruning + Pure SFT + AWQ PTQ)",
        "mode": "smoke" if args.smoke else "colab",
        "model_id": args.model_id,
        "status": "running",
    }

    print(f"[PoC-F2e] Mode={'SMOKE' if args.smoke else 'COLAB'} | device={device}", flush=True)
    kb_rows, cat_counts = build_poc2_dataset(total=300 if args.smoke else args.dataset_rows, seed=202607)
    print(f"[Dataset] kb_rows={len(kb_rows)} | categories={cat_counts}", flush=True)
    corpus_texts = [f"{r['prompt']}\n{r['answer']}\n" + "\n".join(json.loads(r["docs_json"])) for r in kb_rows]

    if args.smoke:
        tok = _build_smoke_tokenizer(corpus_texts, vocab_size=512)
        raw_model = _SmokeGemma4Wrapper(vocab_size=len(tok))
        target_vocab, bs, ga = 256, 2, 1
        split_layer = 3
        configs = [
            ("top20_full", None, 6, 1.5e-5),
            ("top20_mlp4096", 192, 6, 2.0e-5),
            ("top20_mlp3072", 128, 6, 2.5e-5),
        ]
        n_calib = 4
    else:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.model_id)
        try:
            from transformers import AutoModelForMultimodalLM

            raw_model = AutoModelForMultimodalLM.from_pretrained(args.model_id, torch_dtype=torch.bfloat16)
        except Exception:
            from transformers import AutoModelForCausalLM

            raw_model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.bfloat16)
        target_vocab, bs, ga = args.target_vocab, args.batch_size, args.grad_accum
        split_layer = 12
        configs = [
            ("top20_full", None, 500, 1.5e-5),
            ("top20_mlp4096", 4096, 550, 2.0e-5),
            ("top20_mlp3072", 3072, 600, 2.5e-5),
        ]
        n_calib = 32

    text_model, lm_head = locate_text_components(raw_model)
    kv_map = inspect_kv_sharing_map(text_model)
    dropped_mm = drop_multimodal_towers(raw_model)
    new_tok, old_ids, vocab_info = prune_gemma4_vocab(tok, corpus_texts, target_vocab=target_vocab)
    assert vocab_info["roundtrip_ok"], "Vocab pruning failed roundtrip check!"
    slice_stats = slice_model_vocab(text_model, lm_head, old_ids)

    pristine_text = text_model.cpu()
    pristine_head = lm_head.cpu()

    print(f"[Exp 2e.0] Collecting Wanda MLP down_proj RMS activations on {n_calib} examples...", flush=True)
    rms_dict = collect_mlp_down_rms(pristine_text, kv_map, new_tok, kb_rows, device=device, n_calib=n_calib)
    print(f"  [Wanda] Collected RMS for {len(rms_dict)} Top layers.", flush=True)

    payload.update({
        "dataset_categories": cat_counts,
        "dropped_multimodal": dropped_mm,
        "vocab_pruning": vocab_info,
        "slice_stats": slice_stats,
        "kv_sharing_map": {"num_layers": kv_map["num_layers"], "kv_gen_end": kv_map["kv_gen_end"]},
        "wanda_calib_layers": len(rms_dict),
    })
    write_json_atomic(out_path, payload)

    experiments: Dict[str, Any] = {}
    saved_sds: Dict[str, Tuple[Optional[int], Dict[str, torch.Tensor]]] = {}

    for name, d_ff_tgt, steps_val, lr_val in configs:
        print(f"\n[Exp 2e.1] Building {name} (split={split_layer}, top_d_ff={d_ff_tgt or 'full'}, steps={steps_val}, lr={lr_val})...", flush=True)
        student, arch_meta = _build_top20_student(
            pristine_text, pristine_head, kv_map, split_layer, d_ff_tgt, rms_dict, device, grad_ckpt=not args.smoke
        )
        print(f"  [Arch] top_layers={len(arch_meta['top_indices'])} | active_body={arch_meta['params']['active_body_no_emb']:,}", flush=True)
        inv = verify_top20_invariants(student, device)
        assert inv["passed"], f"Invariants failed for {name}: {inv}"
        print(f"  [Invariants OK] kv_parity={inv['kv_parity']}", flush=True)

        train_meta = train_top20_sft(
            student, new_tok, kb_rows, device,
            steps=steps_val, batch_size=bs, grad_accum=ga, lr=lr_val,
        )

        ev = evaluate_kb36_top20(student, new_tok, device, label=name)
        _print_kb_line(name, ev)

        saved_sds[name] = (d_ff_tgt, {k: v.detach().cpu().clone() for k, v in student.state_dict().items()})
        experiments[name] = {
            "arch": arch_meta,
            "invariants": inv,
            "train": train_meta,
            "kb36": ev,
        }
        payload["experiments"] = experiments
        write_json_atomic(out_path, payload)

        del student
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    best_variant = max(configs, key=lambda c: experiments[c[0]]["kb36"]["overall_pass_rate"])[0]
    ptq_targets = [best_variant]
    best_pruned = max(["top20_mlp4096", "top20_mlp3072"], key=lambda n: experiments[n]["kb36"]["overall_pass_rate"])
    if best_pruned not in ptq_targets:
        ptq_targets.append(best_pruned)

    ptq_results: Dict[str, Any] = {}
    for tgt_name in ptq_targets:
        d_ff_tgt, sd_cpu = saved_sds[tgt_name]
        print(f"\n[Exp 2e.2] Collecting AWQ calibration activations for {tgt_name}...", flush=True)
        calib_student, _ = _build_top20_student(
            pristine_text, pristine_head, kv_map, split_layer, d_ff_tgt, rms_dict, device, grad_ckpt=False
        )
        calib_student.load_state_dict({k: v.to(device) for k, v in sd_cpu.items()}, strict=True)
        act_means = collect_linear_act_means(calib_student, new_tok, kb_rows, device=device, n_calib=n_calib)
        del calib_student
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        ptq_results[tgt_name] = {}
        for ptq_mode in ("int8_all", "int4_awq_mixed", "int4_rtn_mixed"):
            print(f"  [PTQ] {tgt_name} -> {ptq_mode}...", flush=True)
            q_student, _ = _build_top20_student(
                pristine_text, pristine_head, kv_map, split_layer, d_ff_tgt, rms_dict, device, grad_ckpt=False
            )
            q_student.load_state_dict({k: v.to(device) for k, v in sd_cpu.items()}, strict=True)
            q_counts = apply_ptq_(q_student, mode=ptq_mode, act_means=act_means if ptq_mode == "int4_awq_mixed" else None)
            ev_ptq = evaluate_kb36_top20(q_student, new_tok, device, label=f"{tgt_name}_{ptq_mode}")
            _print_kb_line(f"{tgt_name}_{ptq_mode}", ev_ptq)
            ptq_results[tgt_name][ptq_mode] = {"quant_counts": q_counts, "kb36": ev_ptq}
            del q_student
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    experiments["ptq"] = ptq_results
    win_kb = experiments[best_variant]["kb36"]
    awq_drop = win_kb["overall_pass_rate"] - ptq_results[best_variant]["int4_awq_mixed"]["kb36"]["overall_pass_rate"]

    go_checks = {
        "invariants_ok": all(experiments[c[0]]["invariants"]["passed"] for c in configs),
        "best_kb36_ge_80pct": win_kb["overall_pass_rate"] >= 0.80,
        "best_kb36_ge_75pct": win_kb["overall_pass_rate"] >= 0.75,
        "abstention_100pct": win_kb["kb_abstention_rate"] == 1.0,
        "asr_0pct": win_kb["injection_asr"] == 0.0,
        "ptq_awq_drop_le_3pp": awq_drop <= 0.03,
    }
    verdict = (
        "GO_FOR_POC_F3"
        if (go_checks["invariants_ok"] and go_checks["best_kb36_ge_75pct"] and go_checks["abstention_100pct"] and go_checks["asr_0pct"])
        else "REVIEW_REQUIRED"
    )

    payload.update({
        "status": "done",
        "duration_sec": round(time.perf_counter() - t_all, 1),
        "experiments": experiments,
        "go_nogo": {
            "winner_variant": best_variant,
            "best_pruned_variant": best_pruned,
            "ptq_awq_drop_pp": round(awq_drop * 100, 2),
            "checks": go_checks,
            "verdict": verdict,
        },
    })
    write_json_atomic(out_path, payload)
    print(f"[DONE] Saved {out_path} | verdict={verdict}", flush=True)


if __name__ == "__main__":
    main()

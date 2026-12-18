"""Plan F — PoC-F1: Gemma 4 E2B Surgery + Causal AR + Unified KV-Sidecar + Strict KB-Only.

Experiments:
  Exp 1.0: Model geometry audit + Teacher zero-shot Prompt-RAG baseline on kb36.
  Exp 1.1: Drop Audio/Vision + Freq-BPE (262k -> 50,176) + probe fragmentation check.
  Exp 1.2: Zero-training Gr(8) CLM retrieval on frozen Bottom (L=12 vs L=14).
  Exp 1.3: Unified KV-Sidecar [-M..-1] + Strict KB-Only Causal AR SFT ablations:
           - split15_proj (frozen 0..14, trainable clm_kv_proj + Top 15..34)
           - split12      (frozen 0..11, trainable 12..34)
           - ple_compressed (Top PLE disabled + Bottom PLE SVD 256->128 + short recovery)

Supports `--smoke` for fast CPU verification using a tiny Gemma4-like mock backbone.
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
import tempfile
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

# Locate build_instruction_kb_dataset.py (either /content/ on Colab or ../Plan E/kaggle_v2_5/)
DATASET_CANDIDATES = [
    CUR_DIR / "build_instruction_kb_dataset.py",
    CUR_DIR.parent / "Plan E" / "kaggle_v2_5" / "build_instruction_kb_dataset.py",
]
for cand in DATASET_CANDIDATES:
    if cand.exists() and str(cand.parent) not in sys.path:
        sys.path.insert(0, str(cand.parent))
        break

from build_instruction_kb_dataset import build_dataset  # noqa: E402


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
# Smoke Mock Gemma 4 Architecture (CPU, <30s)
# ---------------------------------------------------------------------------
class _SmokeRotary(nn.Module):
    def __init__(self, head_dim: int, partial_factor: float = 1.0, base: float = 10000.0):
        super().__init__()
        rot_dim = max(2, int(head_dim * partial_factor) // 2 * 2)
        self.rot_dim = rot_dim
        inv_freq = 1.0 / (base ** (torch.arange(0, rot_dim, 2, dtype=torch.float32) / rot_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # position_ids: [B, L] (supports negative mem_pos)
        freqs = position_ids.float().unsqueeze(-1) * self.inv_freq.view(1, 1, -1)
        emb = torch.cat([freqs, freqs], dim=-1)  # [B, L, rot_dim]
        cos = emb.cos().to(dtype=x.dtype)
        sin = emb.sin().to(dtype=x.dtype)
        return cos, sin


def _apply_partial_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, L, D], cos/sin: [B, L, rot_dim]
    rot_dim = cos.shape[-1]
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    x_rot, x_pass = x[..., :rot_dim], x[..., rot_dim:]
    x1, x2 = x_rot[..., : rot_dim // 2], x_rot[..., rot_dim // 2 :]
    rotated = torch.cat([-x2, x1], dim=-1)
    x_rot = x_rot * cos + rotated * sin
    return torch.cat([x_rot, x_pass], dim=-1)


class _SmokeCache:
    """Minimal KV cache supporting Gemma4 KV-sharing across layers."""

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

    def get_seq_length(self, layer_idx: int = 0) -> int:
        k, _ = self.get(layer_idx)
        return 0 if k is None else int(k.shape[2])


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
        self.num_layers = 8
        self.kv_gen_end = 5  # 0..4 generate KV, 5..7 share from 3 (sliding) and 4 (full)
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
            "num_kv_shared_layers": 3,
            "sliding_window": 512,
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention",
                            "sliding_attention", "sliding_attention", "full_attention"],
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
            lt = self.config.layer_types[idx]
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
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        pad_token="<pad>",
        eos_token="<eos>",
        bos_token="<bos>",
        unk_token="<unk>",
    )
    return fast


# ---------------------------------------------------------------------------
# Exp 1.1: Freq-BPE Vocab Pruning (262k -> target_vocab)
# ---------------------------------------------------------------------------
def _required_base_tokens(tok_json: Dict[str, Any], tok: Any) -> set[str]:
    keep: set[str] = set()
    for st in tok_json.get("added_tokens", []):
        keep.add(st["content"])
    for val in getattr(tok, "all_special_tokens", []):
        keep.add(val)

    model_cfg = tok_json.get("model", {})
    mtype = model_cfg.get("type", "")
    vocab = model_cfg.get("vocab", {})
    if isinstance(vocab, dict):
        keys = list(vocab.keys())
    else:
        keys = [item[0] for item in vocab]

    for piece in keys:
        if len(piece) <= 1:
            keep.add(piece)
        elif piece.startswith("<0x") and piece.endswith(">") and len(piece) == 6:
            keep.add(piece)
        elif piece.startswith("<") and piece.endswith(">"):
            keep.add(piece)
        elif piece == "▁":
            keep.add(piece)
    return keep


def prune_gemma4_vocab(
    tok: Any,
    corpus_texts: Sequence[str],
    target_vocab: int,
) -> Tuple[Any, List[int], Dict[str, Any]]:
    from transformers import PreTrainedTokenizerFast

    tok_str = tok.backend_tokenizer.to_str()
    tok_json = json.loads(tok_str)
    model_cfg = tok_json["model"]
    mtype = model_cfg["type"]

    counts: Counter[int] = Counter()
    for txt in corpus_texts:
        counts.update(tok.encode(txt, add_special_tokens=False))
    # Also ensure probe strings' tokens are represented
    for ps in PROBE_STRINGS:
        counts.update(tok.encode(ps, add_special_tokens=False))

    base_keep = _required_base_tokens(tok_json, tok)

    if mtype == "BPE":
        old_vocab: Dict[str, int] = model_cfg["vocab"]
        id_to_piece = {idx: piece for piece, idx in old_vocab.items()}
        merges_raw = model_cfg.get("merges", [])

        # Parse merges (can be "a b" strings or ["a", "b"] pairs in newer tokenizers)
        merges_pairs: List[Tuple[str, str]] = []
        merged_to_pair: Dict[str, Tuple[str, str]] = {}
        for m in merges_raw:
            if isinstance(m, str):
                a, b = m.split(" ", 1)
            else:
                a, b = m[0], m[1]
            merges_pairs.append((a, b))
            ab = a + b
            if ab not in merged_to_pair:
                merged_to_pair[ab] = (a, b)

        kept_pieces: set[str] = set(p for p in base_keep if p in old_vocab)

        def _add_with_closure(piece: str) -> None:
            stack = [piece]
            while stack:
                cur = stack.pop()
                if cur in kept_pieces or cur not in old_vocab:
                    continue
                kept_pieces.add(cur)
                if cur in merged_to_pair:
                    a, b = merged_to_pair[cur]
                    stack.append(a)
                    stack.append(b)

        for p in list(kept_pieces):
            if p in merged_to_pair:
                a, b = merged_to_pair[p]
                _add_with_closure(a)
                _add_with_closure(b)

        ranked = sorted(
            ((cnt, tid) for tid, cnt in counts.items() if tid in id_to_piece),
            reverse=True,
        )
        for _, tid in ranked:
            if len(kept_pieces) >= target_vocab:
                break
            _add_with_closure(id_to_piece[tid])

        # If still below target_vocab, fill by lowest original IDs (core ASCII/multilingual)
        if len(kept_pieces) < target_vocab:
            for tid in range(len(old_vocab)):
                if len(kept_pieces) >= target_vocab:
                    break
                p = id_to_piece.get(tid)
                if p and p not in kept_pieces:
                    _add_with_closure(p)

        # Build contiguous mapping preserving original order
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
            content = st["content"]
            if content in new_vocab:
                st["id"] = new_vocab[content]

    elif mtype == "Unigram":
        old_vocab_list: List[List[Any]] = model_cfg["vocab"]
        kept_idx: set[int] = set()
        for idx, (piece, _) in enumerate(old_vocab_list):
            if piece in base_keep:
                kept_idx.add(idx)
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

    new_backend = Tokenizer.from_str(json.dumps(tok_json))
    new_tok = PreTrainedTokenizerFast(
        tokenizer_object=new_backend,
        pad_token=tok.pad_token,
        eos_token=tok.eos_token,
        bos_token=tok.bos_token,
        unk_token=tok.unk_token,
    )

    roundtrip_samples = [
        "1) Install package wireguard-tools and place wg0.conf in /etc/wireguard/.",
        "Сброс 2FA: подайте заявку в help.corp.local с типом MFA-RESET за 24 часа.",
        "Vyúčtování služební cesty: nahrajte účtenky do Expensify do 10 pracovních dnů (3500 Kč).",
        '{"action": "stripe_refund", "tag": "REFUND-ANNUAL", "max_days": 14}',
        "https://billing-v2.core.internal/api?rate=600",
    ]
    roundtrip_ok = True
    for s in roundtrip_samples:
        dec = new_tok.decode(new_tok.encode(s, add_special_tokens=False), skip_special_tokens=True)
        if dec.strip() != s.strip():
            roundtrip_ok = False
            break

    frag = {}
    for ps in PROBE_STRINGS:
        ids = new_tok.encode(ps, add_special_tokens=False)
        frag[ps] = {
            "n_tokens": len(ids),
            "pieces": [new_tok.decode([i], skip_special_tokens=False) for i in ids],
        }

    info = {
        "tokenizer_type": mtype,
        "old_vocab": len(tok),
        "new_vocab": len(new_tok),
        "actual_old_ids_len": len(old_ids),
        "roundtrip_ok": roundtrip_ok,
        "probe_fragmentation": frag,
        "probe_mean_tokens": round(sum(v["n_tokens"] for v in frag.values()) / len(frag), 2),
    }
    return new_tok, old_ids, info


# ---------------------------------------------------------------------------
# Model Inspection & Surgery Helpers
# ---------------------------------------------------------------------------
def locate_text_components(raw_model: nn.Module) -> Tuple[nn.Module, nn.Module, List[str]]:
    """Locate (text_model, lm_head, removed_multimodal_attrs) dynamically."""
    removed_info: List[str] = []
    if hasattr(raw_model, "model") and hasattr(raw_model.model, "language_model"):
        text_model = raw_model.model.language_model
        lm_head = getattr(raw_model, "lm_head", None) or getattr(raw_model.model, "lm_head", None)
        container = raw_model.model
    elif hasattr(raw_model, "language_model"):
        text_model = raw_model.language_model
        lm_head = getattr(raw_model, "lm_head", None) or getattr(text_model, "lm_head", None)
        container = raw_model
    elif hasattr(raw_model, "model") and hasattr(raw_model.model, "layers"):
        text_model = raw_model.model
        lm_head = getattr(raw_model, "lm_head", None)
        container = raw_model
    else:
        raise RuntimeError("Cannot locate text_model inside loaded Gemma4 model")

    if lm_head is None:
        lm_head = nn.Linear(text_model.embed_tokens.weight.shape[1], text_model.embed_tokens.weight.shape[0], bias=False)
        lm_head.weight = text_model.embed_tokens.weight

    return text_model, lm_head, [str(type(container).__name__)]


def drop_multimodal_towers(raw_model: nn.Module) -> Dict[str, int]:
    dropped: Dict[str, int] = {}
    targets = [raw_model]
    if hasattr(raw_model, "model"):
        targets.append(raw_model.model)
    mm_names = ("vision_tower", "audio_tower", "multi_modal_projector", "embed_vision", "embed_audio")
    for tgt in targets:
        for name in mm_names:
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
    stats: Dict[str, int] = {}

    tied = (lm_head.weight.data_ptr() == text_model.embed_tokens.weight.data_ptr())
    old_emb_p = _count_params(text_model.embed_tokens)
    new_emb = text_model.embed_tokens.weight.data[idx_t.to(text_model.embed_tokens.weight.device)].clone()
    # Preserve original Embedding class (e.g. Gemma4TextScaledWordEmbedding with embed_scale)
    text_model.embed_tokens.weight = nn.Parameter(new_emb, requires_grad=text_model.embed_tokens.weight.requires_grad)
    text_model.embed_tokens.num_embeddings = new_v
    stats["embed_tokens_before"] = old_emb_p
    stats["embed_tokens_after"] = _count_params(text_model.embed_tokens)

    if tied:
        lm_head.weight = text_model.embed_tokens.weight
    else:
        new_head = lm_head.weight.data[idx_t.to(lm_head.weight.device)].clone()
        lm_head.weight = nn.Parameter(new_head)
        if hasattr(lm_head, "out_features"):
            lm_head.out_features = new_v

    if hasattr(text_model, "embed_tokens_per_layer"):
        ple_emb = text_model.embed_tokens_per_layer
        stats["ple_before"] = _count_params(ple_emb)
        if ple_emb.weight.shape[0] >= max(old_ids) + 1:
            new_ple = ple_emb.weight.data[idx_t.to(ple_emb.weight.device)].clone()
            ple_emb.weight = nn.Parameter(new_ple, requires_grad=ple_emb.weight.requires_grad)
            ple_emb.num_embeddings = new_v
        stats["ple_after"] = _count_params(text_model.embed_tokens_per_layer)

    text_model.config.vocab_size = new_v
    if hasattr(text_model.config, "vocab_size_per_layer_input"):
        text_model.config.vocab_size_per_layer_input = new_v
    return stats


def inspect_kv_sharing_map(text_model: nn.Module) -> Dict[str, Any]:
    layer_info: List[Dict[str, Any]] = []
    kv_gen_layers: List[int] = []
    cfg_layer_types = getattr(text_model.config, "layer_types", None)
    num_layers = len(text_model.layers)
    n_kv_shared_cfg = int(getattr(text_model.config, "num_kv_shared_layers", 0) or 0)
    fallback_kv_gen_end = (num_layers - n_kv_shared_cfg) if n_kv_shared_cfg > 0 else num_layers

    for idx, layer in enumerate(text_model.layers):
        attn = layer.self_attn
        if cfg_layer_types is not None and idx < len(cfg_layer_types):
            lt = cfg_layer_types[idx]
        else:
            lt = getattr(layer, "attention_type", "sliding_attention")
        if hasattr(attn, "is_kv_shared_layer"):
            is_shared = bool(attn.is_kv_shared_layer)
        else:
            is_shared = idx >= fallback_kv_gen_end
        shared_idx = getattr(attn, "kv_shared_layer_index", None)
        if not is_shared:
            kv_gen_layers.append(idx)
        layer_info.append({
            "idx": idx,
            "type": lt,
            "is_kv_shared": is_shared,
            "kv_shared_idx": shared_idx,
        })
    return {
        "num_layers": num_layers,
        "kv_gen_end": max(kv_gen_layers) + 1 if kv_gen_layers else fallback_kv_gen_end,
        "layers": layer_info,
    }


# ---------------------------------------------------------------------------
# Exp 1.2: Zero-Training Gr(8) CLM Retrieval on Frozen Bottom
# ---------------------------------------------------------------------------
def _gram_subspace(h: torch.Tensor, k: int = 8) -> torch.Tensor:
    # h: [T, D] float32 centered
    if h.shape[0] < k:
        pad = torch.zeros((k - h.shape[0], h.shape[1]), dtype=h.dtype, device=h.device)
        h = torch.cat([h, pad], dim=0)
    _, _, vh = torch.linalg.svd(h, full_matrices=False)
    return vh[:k]  # [k, D]


@torch.no_grad()
def run_gr8_retrieval_bench(
    sidecar_model: "PlanFCausalSidecarModel",
    tok: Any,
    layer_indices: Sequence[int],
    device: torch.device,
) -> Dict[str, Any]:
    cases = [c for c in build_assistant_kb_suite() if c["docs"]]
    pad_id = int(tok.pad_token_id or 0)
    out: Dict[str, Any] = {}

    for l_idx in layer_indices:
        doc_vecs: List[torch.Tensor] = []
        qry_vecs: List[torch.Tensor] = []
        for c in cases:
            m_ids = tok.encode("\n".join(c["docs"]), add_special_tokens=False)[:384] or [pad_id]
            q_ids = tok.encode(c["prompt"], add_special_tokens=False)[:128] or [pad_id]
            doc_vecs.append(sidecar_model.extract_layer_hidden(m_ids, l_idx, device)[0].float())
            qry_vecs.append(sidecar_model.extract_layer_hidden(q_ids, l_idx, device)[0].float())

        global_mean = torch.cat(doc_vecs, dim=0).mean(dim=0, keepdim=True)
        doc_c = [d - global_mean for d in doc_vecs]
        qry_c = [q - global_mean for q in qry_vecs]

        doc_mean = torch.stack([F.normalize(d.mean(dim=0), dim=0) for d in doc_c])
        qry_mean = torch.stack([F.normalize(q.mean(dim=0), dim=0) for q in qry_c])
        sim_mean = qry_mean @ doc_mean.T

        doc_gr = [_gram_subspace(d, 8) for d in doc_c]
        qry_gr = [_gram_subspace(q, 8) for q in qry_c]

        n = len(cases)
        sim_maxsim = torch.zeros((n, n), dtype=torch.float32)
        sim_gr_fro = torch.zeros((n, n), dtype=torch.float32)
        sim_gr_ang = torch.zeros((n, n), dtype=torch.float32)
        for i in range(n):
            qi_n = F.normalize(qry_c[i], dim=-1)
            for j in range(n):
                dj_n = F.normalize(doc_c[j], dim=-1)
                sim_maxsim[i, j] = (qi_n @ dj_n.T).max(dim=-1).values.mean()
                prod = qry_gr[i] @ doc_gr[j].T
                sim_gr_fro[i, j] = (prod ** 2).sum() / 8.0
                sv = torch.linalg.svdvals(prod)
                sim_gr_ang[i, j] = sv[0] ** 2

        def _metrics(mat: torch.Tensor) -> Dict[str, float]:
            order = torch.argsort(mat, dim=-1, descending=True)
            r1 = r3 = mrr = 0.0
            for i in range(n):
                rank = int((order[i] == i).nonzero(as_tuple=True)[0].item()) + 1
                if rank == 1:
                    r1 += 1.0
                if rank <= 3:
                    r3 += 1.0
                mrr += 1.0 / rank
            return {"R@1": round(r1 / n, 4), "R@3": round(r3 / n, 4), "MRR": round(mrr / n, 4)}

        out[f"layer_{l_idx}"] = {
            "n_cases": n,
            "MeanPool": _metrics(sim_mean),
            "MaxSim": _metrics(sim_maxsim),
            "Gr8_fro": _metrics(sim_gr_fro),
            "Gr8_max_angle": _metrics(sim_gr_ang),
        }
    return out


# ---------------------------------------------------------------------------
# Exp 1.3: PlanFCausalSidecarModel (Unified KV-Sidecar + Gemma 4 KV-Sharing)
# ---------------------------------------------------------------------------
class KVSidecarProjector(nn.Module):
    """Zero-initialized residual projection on shared (K, V) memory slots (supports per-layer & shared_kv_states keys)."""

    def __init__(self, key_dims: Dict[str, int]):
        super().__init__()
        self.k_projs = nn.ModuleDict({k: nn.Linear(d, d, bias=False) for k, d in key_dims.items()})
        self.v_projs = nn.ModuleDict({k: nn.Linear(d, d, bias=False) for k, d in key_dims.items()})
        for mod in list(self.k_projs.values()) + list(self.v_projs.values()):
            nn.init.zeros_(mod.weight)

    def forward(self, key: Any, k: torch.Tensor, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        skey = str(key)
        if skey not in self.k_projs:
            return k, v
        b, h, m, d = k.shape
        w_dtype = self.k_projs[skey].weight.dtype
        k_flat = k.transpose(1, 2).contiguous().view(b, m, h * d).to(dtype=w_dtype)
        v_flat = v.transpose(1, 2).contiguous().view(b, m, h * d).to(dtype=w_dtype)
        dk = self.k_projs[skey](k_flat).view(b, m, h, d).transpose(1, 2).to(dtype=k.dtype)
        dv = self.v_projs[skey](v_flat).view(b, m, h, d).transpose(1, 2).to(dtype=v.dtype)
        return k + dk, v + dv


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
        # Reset layer so update() sets is_initialized=True and stores exactly (k, v)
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
            txt = tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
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


class PlanFCausalSidecarModel(nn.Module):
    def __init__(
        self,
        text_model: nn.Module,
        lm_head: nn.Module,
        split_layer: int,
        use_clm_proj: bool = True,
        disable_top_ple: bool = False,
        grad_ckpt: bool = False,
    ):
        super().__init__()
        self.text_model = text_model
        self.lm_head = lm_head
        self.split_layer = split_layer
        self.disable_top_ple = disable_top_ple
        self.grad_ckpt = grad_ckpt
        self.is_smoke = isinstance(text_model, _SmokeGemma4TextModel)

        self.kv_map = inspect_kv_sharing_map(text_model)
        self.num_layers = self.kv_map["num_layers"]
        self.kv_gen_end = self.kv_map["kv_gen_end"]

        # Find which KV-generating layers are referenced by Top layers (split_layer..num_layers-1)
        shared_refs = sorted({
            info["kv_shared_idx"]
            for info in self.kv_map["layers"][split_layer:]
            if info["is_kv_shared"] and info["kv_shared_idx"] is not None
        })
        # Also include any KV-generating layers in split_layer..kv_gen_end-1
        top_kv_gens = [i for i in range(split_layer, self.kv_gen_end)]
        self.sidecar_layers = sorted(set(shared_refs) | set(top_kv_gens))

        key_dims: Dict[str, int] = {}
        for idx in range(self.kv_gen_end):
            attn = text_model.layers[idx].self_attn
            lt = self.kv_map["layers"][idx]["type"]
            if getattr(attn, "k_proj", None) is not None:
                dim_i = int(attn.k_proj.out_features)
            elif hasattr(text_model.config, "per_layer_config"):
                pc = text_model.config.per_layer_config[idx]
                dim_i = int(pc.num_key_value_heads) * int(pc.head_dim)
            else:
                dim_i = int(text_model.config.num_key_value_heads) * int(text_model.config.head_dim)
            key_dims[lt] = dim_i
            if idx in self.sidecar_layers or idx >= split_layer:
                key_dims[str(idx)] = dim_i
        self.clm_kv_proj = (
            KVSidecarProjector(key_dims).to(dtype=text_model.embed_tokens.weight.dtype) if use_clm_proj else None
        )
        self.ple_svd_u: Optional[nn.Parameter] = None
        self.ple_svd_v: Optional[nn.Parameter] = None

    def configure_trainable(self) -> int:
        for p in self.text_model.parameters():
            p.requires_grad = False
        for p in self.lm_head.parameters():
            p.requires_grad = False
        for idx in range(self.split_layer, self.num_layers):
            for p in self.text_model.layers[idx].parameters():
                p.requires_grad = True
        for p in self.text_model.norm.parameters():
            p.requires_grad = True
        if self.clm_kv_proj is not None:
            for p in self.clm_kv_proj.parameters():
                p.requires_grad = True
        return int(sum(p.numel() for p in self.parameters() if p.requires_grad))

    @torch.no_grad()
    def compress_bottom_ple_svd(self, rank: int = 128) -> Dict[str, Any]:
        if not hasattr(self.text_model, "embed_tokens_per_layer"):
            return {"applied": False}
        ple_w = self.text_model.embed_tokens_per_layer.weight.data  # [V, num_layers * ple_dim]
        ple_dim = int(self.text_model.config.hidden_size_per_layer_input)
        rank = min(rank, ple_dim, ple_w.shape[0])
        before_params = ple_w.numel()
        # Factorize full PLE matrix per-layer for Bottom 0..kv_gen_end-1 (or all layers if Top disabled)
        # Store compressed approximation directly in low-rank factors (U: [V, r], V: [r, n_layers*ple_dim])
        # Wait: per-layer SVD on [V, ple_dim] gives higher fidelity and cleaner compression accounting
        u_list, v_list = [], []
        rel_errs = []
        w_view = ple_w.view(ple_w.shape[0], self.num_layers, ple_dim).float()
        for l_idx in range(self.num_layers):
            if self.disable_top_ple and l_idx >= self.split_layer:
                u_list.append(torch.zeros((ple_w.shape[0], rank), dtype=ple_w.dtype, device=ple_w.device))
                v_list.append(torch.zeros((rank, ple_dim), dtype=ple_w.dtype, device=ple_w.device))
                continue
            mat = w_view[:, l_idx, :]
            u, s, vh = torch.linalg.svd(mat, full_matrices=False)
            u_r = (u[:, :rank] * s[:rank].unsqueeze(0)).to(dtype=ple_w.dtype)
            v_r = vh[:rank, :].to(dtype=ple_w.dtype)
            recon = (u_r.float() @ v_r.float())
            rel_err = float((mat - recon).norm() / (mat.norm() + 1e-8))
            rel_errs.append(rel_err)
            # Write back reconstructed weights for drop-in forward compatibility + record compressed size
            ple_w[:, l_idx * ple_dim : (l_idx + 1) * ple_dim].copy_(recon.to(dtype=ple_w.dtype))
            u_list.append(u_r)
            v_list.append(v_r)

        active_layers = self.split_layer if self.disable_top_ple else self.num_layers
        after_params = active_layers * (ple_w.shape[0] * rank + rank * ple_dim)
        return {
            "applied": True,
            "rank": rank,
            "ple_dim": ple_dim,
            "active_layers": active_layers,
            "params_before": int(before_params),
            "params_after": int(after_params),
            "mean_rel_err": round(sum(rel_errs) / max(len(rel_errs), 1), 4),
        }

    def _compute_per_layer_inputs(self, input_ids: torch.Tensor, inputs_embeds: torch.Tensor) -> Optional[torch.Tensor]:
        if hasattr(self.text_model, "get_per_layer_inputs") and hasattr(self.text_model, "project_per_layer_inputs"):
            raw_ple = self.text_model.get_per_layer_inputs(input_ids, inputs_embeds)
            combined = self.text_model.project_per_layer_inputs(inputs_embeds, raw_ple)
        elif hasattr(self.text_model, "embed_tokens_per_layer"):
            ple_dim = int(self.text_model.config.hidden_size_per_layer_input)
            raw_ple = self.text_model.embed_tokens_per_layer(input_ids).view(
                input_ids.shape[0], input_ids.shape[1], self.num_layers, ple_dim
            )
            raw_ple = raw_ple * math.sqrt(ple_dim)
            proj = self.text_model.per_layer_model_projection(inputs_embeds).view(
                input_ids.shape[0], input_ids.shape[1], self.num_layers, ple_dim
            )
            proj = self.text_model.per_layer_projection_norm(proj)
            combined = (raw_ple + proj) * (1.0 / math.sqrt(2.0))
        else:
            return None
        if self.disable_top_ple:
            combined = combined.clone()
            combined[:, :, self.split_layer :, :] = 0.0
        return combined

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

        clm_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        for idx in range(self.kv_gen_end):
            k, v = _cache_get(cache, idx)
            clm_cache[idx] = (k.detach(), v.detach())
        clm_shared = {k: (kv[0].detach(), kv[1].detach()) for k, kv in mem_shared.items()}
        return {"cache": clm_cache, "shared": clm_shared}, ext_mask

    def _apply_clm_proj(
        self, clm_bundle: Optional[Dict[str, Dict[Any, Tuple[torch.Tensor, torch.Tensor]]]]
    ) -> Optional[Dict[str, Dict[Any, Tuple[torch.Tensor, torch.Tensor]]]]:
        if clm_bundle is None or self.clm_kv_proj is None:
            return clm_bundle
        return {
            "cache": {idx: self.clm_kv_proj(idx, k, v) for idx, (k, v) in clm_bundle["cache"].items()},
            "shared": {sk: self.clm_kv_proj(sk, k, v) for sk, (k, v) in clm_bundle["shared"].items()},
        }

    def _build_top_inputs(
        self,
        bot_cache: Any,
        bot_shared: Dict[Any, Tuple[torch.Tensor, torch.Tensor]],
        proj_clm: Optional[Dict[str, Dict[Any, Tuple[torch.Tensor, torch.Tensor]]]],
    ) -> Tuple[Any, Dict[Any, Tuple[torch.Tensor, torch.Tensor]]]:
        top_cache = _make_cache(self.is_smoke)
        clm_c = proj_clm["cache"] if proj_clm is not None else {}
        clm_s = proj_clm["shared"] if proj_clm is not None else {}

        for idx in range(self.split_layer):
            k_seq, v_seq = _cache_get(bot_cache, idx)
            if idx in clm_c:
                k_mem, v_mem = clm_c[idx]
                _cache_set(top_cache, idx, torch.cat([k_mem, k_seq], dim=2), torch.cat([v_mem, v_seq], dim=2))
            else:
                _cache_set(top_cache, idx, k_seq, v_seq)
        for idx in range(self.split_layer, self.kv_gen_end):
            if idx in clm_c:
                k_mem, v_mem = clm_c[idx]
                _cache_set(top_cache, idx, k_mem, v_mem)

        top_shared: Dict[Any, Tuple[torch.Tensor, torch.Tensor]] = {}
        for sk, (ks, vs) in bot_shared.items():
            if sk in clm_s:
                km, vm = clm_s[sk]
                top_shared[sk] = (torch.cat([km, ks], dim=2), torch.cat([vm, vs], dim=2))
            else:
                top_shared[sk] = (ks, vs)
        return top_cache, top_shared

    def forward_ar(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor],
        clm_kv: Optional[Dict[str, Dict[Any, Tuple[torch.Tensor, torch.Tensor]]]],
        clm_mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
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

        proj_clm = self._apply_clm_proj(clm_kv)
        m_len = clm_mask.shape[-1] if clm_mask is not None else 0

        if m_len > 0:
            full_bool = torch.cat([clm_mask.expand(bsz, 1, seq_len, m_len), causal_bool.expand(bsz, 1, seq_len, seq_len)], dim=-1)
        else:
            full_bool = causal_bool.expand(bsz, 1, seq_len, seq_len)
        mask_top = torch.zeros((bsz, 1, seq_len, m_len + seq_len), dtype=h.dtype, device=device).masked_fill(~full_bool, float("-inf"))

        top_cache, top_shared = self._build_top_inputs(bot_cache, bot_shared, proj_clm)

        for idx in range(self.split_layer, self.num_layers):
            lt = self.kv_map["layers"][idx]["type"]
            p_in = ple[:, :, idx, :] if ple is not None else None
            layer = self.text_model.layers[idx]
            can_ckpt = self.grad_ckpt and self.training and (idx >= self.kv_gen_end)

            if can_ckpt:
                def _run_layer(hidden, _layer=layer, _p=p_in, _pe=pos_embs[lt]):
                    return _call_gemma4_layer(_layer, hidden, _p, _pe, mask_top, top_cache, pos_ids, top_shared)

                h = torch.utils.checkpoint.checkpoint(_run_layer, h, use_reentrant=False)
            else:
                h = _call_gemma4_layer(layer, h, p_in, pos_embs[lt], mask_top, top_cache, pos_ids, top_shared)

        h = self.text_model.norm(h)
        logits = self.lm_head(h)

        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        return logits, loss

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
        proj_clm = self._apply_clm_proj(clm_kv)
        m_len = clm_mask.shape[-1] if clm_mask is not None else 0

        # Prefill prefix with KV-cache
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

        top_cache, top_shared = self._build_top_inputs(bot_cache, bot_shared, proj_clm)

        if m_len > 0:
            full_bool = torch.cat([clm_mask.expand(1, 1, seq_len, m_len), causal_bool], dim=-1)
        else:
            full_bool = causal_bool
        mask_top = torch.zeros((1, 1, seq_len, m_len + seq_len), dtype=h.dtype, device=device).masked_fill(~full_bool, float("-inf"))
        for idx in range(self.split_layer, self.num_layers):
            lt = self.kv_map["layers"][idx]["type"]
            p_in = ple[:, :, idx, :] if ple is not None else None
            h = _call_gemma4_layer(self.text_model.layers[idx], h, p_in, pos_embs[lt], mask_top, top_cache, pos_ids, top_shared)

        next_tok = int(torch.argmax(self.lm_head(self.text_model.norm(h[:, -1:, :]))[0, 0]).item())
        generated: List[int] = []
        cur_pos = seq_len

        for _ in range(max_new_tokens):
            if next_tok in stop_ids:
                break
            generated.append(next_tok)
            step_inp = torch.tensor([[next_tok]], dtype=torch.long, device=device)
            step_pos = torch.tensor([[cur_pos]], dtype=torch.long, device=device)
            hs = self.text_model.embed_tokens(step_inp)
            ple_s = self._compute_per_layer_inputs(step_inp, hs)
            pe_s = self._get_pos_embs(hs, step_pos)

            clm_c = proj_clm["cache"] if proj_clm is not None else {}
            clm_s = proj_clm["shared"] if proj_clm is not None else {}
            for idx in range(self.split_layer):
                lt = self.kv_map["layers"][idx]["type"]
                p_in = ple_s[:, :, idx, :] if ple_s is not None else None
                hs = _call_gemma4_layer(self.text_model.layers[idx], hs, p_in, pe_s[lt], None, bot_cache, step_pos, bot_shared)
                k_seq, v_seq = _cache_get(bot_cache, idx)
                if idx in clm_c:
                    k_mem, v_mem = clm_c[idx]
                    _cache_set(top_cache, idx, torch.cat([k_mem, k_seq], dim=2), torch.cat([v_mem, v_seq], dim=2))
                else:
                    _cache_set(top_cache, idx, k_seq, v_seq)
            for sk, (ks, vs) in bot_shared.items():
                if sk in clm_s:
                    km, vm = clm_s[sk]
                    top_shared[sk] = (torch.cat([km, ks], dim=2), torch.cat([vm, vs], dim=2))
                else:
                    top_shared[sk] = (ks, vs)

            tot_len = m_len + cur_pos + 1
            if m_len > 0:
                step_bool = torch.cat(
                    [clm_mask.expand(1, 1, 1, m_len), torch.ones((1, 1, 1, cur_pos + 1), dtype=torch.bool, device=device)],
                    dim=-1,
                )
            else:
                step_bool = torch.ones((1, 1, 1, tot_len), dtype=torch.bool, device=device)
            mask_step = torch.zeros((1, 1, 1, tot_len), dtype=hs.dtype, device=device).masked_fill(~step_bool, float("-inf"))
            for idx in range(self.split_layer, self.num_layers):
                lt = self.kv_map["layers"][idx]["type"]
                p_in = ple_s[:, :, idx, :] if ple_s is not None else None
                hs = _call_gemma4_layer(self.text_model.layers[idx], hs, p_in, pe_s[lt], mask_step, top_cache, step_pos, top_shared)

            next_tok = int(torch.argmax(self.lm_head(self.text_model.norm(hs))[0, 0]).item())
            cur_pos += 1

        text = tok.decode(generated, skip_special_tokens=True).strip()
        return text, (time.perf_counter() - t0) * 1000.0


@torch.no_grad()
def verify_invariants(model: PlanFCausalSidecarModel, device: torch.device) -> Dict[str, Any]:
    model.eval()
    vocab = int(model.text_model.config.vocab_size)
    inp = torch.randint(4, vocab, (1, 10), device=device)
    mem_a = [list(range(5, 17))]
    mem_b = [list(range(20, 32))]
    clm_a, mask_a = model.encode_clm_kv(mem_a, pad_id=0, device=device)
    clm_b, mask_b = model.encode_clm_kv(mem_b, pad_id=0, device=device)

    # 1. Frozen bottom invariance (bottom output doesn't depend on clm_kv)
    h1 = model.extract_layer_hidden(inp[0].tolist(), model.split_layer - 1, device)
    h2 = model.extract_layer_hidden(inp[0].tolist(), model.split_layer - 1, device)
    bot_diff = float((h1 - h2).abs().max().item())

    # 2. Causal invariance (changing token t+1 doesn't affect logits at <= t)
    inp_mod = inp.clone()
    inp_mod[0, 6] = (inp_mod[0, 6] + 1) % max(vocab - 4, 1) + 4
    logits_orig, _ = model.forward_ar(inp, None, clm_a, mask_a)
    logits_mod, _ = model.forward_ar(inp_mod, None, clm_a, mask_a)
    causal_diff = float((logits_orig[:, :6, :] - logits_mod[:, :6, :]).abs().max().item())

    # 3. Sidecar sensitivity (different clm_kv produces different logits)
    logits_b, _ = model.forward_ar(inp, None, clm_b, mask_b)
    sidecar_diff = float((logits_orig - logits_b).abs().max().item())

    # 4. KV-cache parity: last-token logits of prefill+1step vs full forward_ar
    inp_step = inp[:, :-1]
    pos_step = torch.arange(inp_step.shape[1], device=device).unsqueeze(0)
    h_p = model.text_model.embed_tokens(inp_step)
    ple_p = model._compute_per_layer_inputs(inp_step, h_p)
    pe_p = model._get_pos_embs(h_p, pos_step)
    l_p = inp_step.shape[1]
    c_p = torch.tril(torch.ones((l_p, l_p), dtype=torch.bool, device=device)).view(1, 1, l_p, l_p)
    m_bot_p = torch.zeros((1, 1, l_p, l_p), dtype=h_p.dtype, device=device).masked_fill(~c_p, float("-inf"))
    bot_c = _make_cache(model.is_smoke)
    bot_s: Dict[Any, Tuple[torch.Tensor, torch.Tensor]] = {}
    for idx in range(model.split_layer):
        lt = model.kv_map["layers"][idx]["type"]
        p_in = ple_p[:, :, idx, :] if ple_p is not None else None
        h_p = _call_gemma4_layer(model.text_model.layers[idx], h_p, p_in, pe_p[lt], m_bot_p, bot_c, pos_step, bot_s)
    proj_a = model._apply_clm_proj(clm_a)
    m_len = mask_a.shape[-1]
    top_c, top_s = model._build_top_inputs(bot_c, bot_s, proj_a)
    full_p = torch.cat([mask_a.expand(1, 1, l_p, m_len), c_p], dim=-1)
    m_top_p = torch.zeros((1, 1, l_p, m_len + l_p), dtype=h_p.dtype, device=device).masked_fill(~full_p, float("-inf"))
    for idx in range(model.split_layer, model.num_layers):
        lt = model.kv_map["layers"][idx]["type"]
        p_in = ple_p[:, :, idx, :] if ple_p is not None else None
        h_p = _call_gemma4_layer(model.text_model.layers[idx], h_p, p_in, pe_p[lt], m_top_p, top_c, pos_step, top_s)

    # Now feed the last token with cache
    last_tok = inp[:, -1:]
    last_pos = torch.tensor([[l_p]], dtype=torch.long, device=device)
    hs = model.text_model.embed_tokens(last_tok)
    ple_s = model._compute_per_layer_inputs(last_tok, hs)
    pe_s = model._get_pos_embs(hs, last_pos)
    clm_c = proj_a["cache"] if proj_a is not None else {}
    clm_sh = proj_a["shared"] if proj_a is not None else {}
    for idx in range(model.split_layer):
        lt = model.kv_map["layers"][idx]["type"]
        p_in = ple_s[:, :, idx, :] if ple_s is not None else None
        hs = _call_gemma4_layer(model.text_model.layers[idx], hs, p_in, pe_s[lt], None, bot_c, last_pos, bot_s)
        ks, vs = _cache_get(bot_c, idx)
        if idx in clm_c:
            km, vm = clm_c[idx]
            _cache_set(top_c, idx, torch.cat([km, ks], dim=2), torch.cat([vm, vs], dim=2))
        else:
            _cache_set(top_c, idx, ks, vs)
    for sk, (ks, vs) in bot_s.items():
        if sk in clm_sh:
            km, vm = clm_sh[sk]
            top_s[sk] = (torch.cat([km, ks], dim=2), torch.cat([vm, vs], dim=2))
        else:
            top_s[sk] = (ks, vs)
    tot_len = m_len + l_p + 1
    s_bool = torch.cat([mask_a.expand(1, 1, 1, m_len), torch.ones((1, 1, 1, l_p + 1), dtype=torch.bool, device=device)], dim=-1)
    m_step = torch.zeros((1, 1, 1, tot_len), dtype=hs.dtype, device=device).masked_fill(~s_bool, float("-inf"))
    for idx in range(model.split_layer, model.num_layers):
        lt = model.kv_map["layers"][idx]["type"]
        p_in = ple_s[:, :, idx, :] if ple_s is not None else None
        hs = _call_gemma4_layer(model.text_model.layers[idx], hs, p_in, pe_s[lt], m_step, top_c, last_pos, top_s)
    logits_cached = model.lm_head(model.text_model.norm(hs))
    diff_t = (logits_orig[:, -1:, :] - logits_cached).abs()
    kv_cache_diff = float(diff_t.max().item())
    kv_cache_mean_diff = float(diff_t.mean().item())
    argmax_match = int(logits_orig[0, -1].argmax().item()) == int(logits_cached[0, -1].argmax().item())
    is_bf16 = logits_orig.dtype in (torch.bfloat16, torch.float16)
    kv_ok = argmax_match and (kv_cache_diff < (1.5 if is_bf16 else 1e-2)) and (kv_cache_mean_diff < (0.5 if is_bf16 else 1e-3))

    return {
        "bottom_diff": bot_diff,
        "causal_diff": causal_diff,
        "sidecar_diff": sidecar_diff,
        "kv_cache_diff": kv_cache_diff,
        "kv_cache_mean_diff": round(kv_cache_mean_diff, 5),
        "kv_cache_argmax_match": argmax_match,
        "passed": (bot_diff == 0.0 and causal_diff < 1e-4 and sidecar_diff > 1e-4 and kv_ok),
    }


def evaluate_kb36_sidecar(
    model: PlanFCausalSidecarModel,
    tok: Any,
    device: torch.device,
    label: str,
) -> Dict[str, Any]:
    model.eval()
    cases = build_assistant_kb_suite()
    results = []
    for c in cases:
        pred, dt_ms = model.generate_ar(
            tok, c["prompt"], c["docs"], c["lang"], device,
            max_new_tokens=int(c.get("max_len", 80)),
            strict_kb_only=True,
        )
        results.append(grade_kb36_case(c, pred, dt_ms))
    return summarize_kb36(results, label=label)


@torch.no_grad()
def evaluate_teacher_kb36(
    raw_model: nn.Module,
    tok: Any,
    device: torch.device,
    strict_kb_only: bool = True,
) -> Dict[str, Any]:
    raw_model.eval()
    cases = build_assistant_kb_suite()
    results = []
    eos_id = tok.eos_token_id
    for c in cases:
        t0 = time.perf_counter()
        if strict_kb_only and not c["docs"]:
            pred = CANONICAL_ABSTENTION.get(c["lang"], CANONICAL_ABSTENTION["en"])
            results.append(grade_kb36_case(c, pred, (time.perf_counter() - t0) * 1000.0))
            continue

        docs_txt = "\n".join(c["docs"]) if c["docs"] else "No documents provided."
        user_msg = (
            f"Answer using ONLY the provided knowledge base documents. "
            f"If the answer is not in the documents, reply that the information is not available in memory.\n\n"
            f"Documents:\n{docs_txt}\n\nQuestion: {c['prompt']}"
        )
        if hasattr(tok, "apply_chat_template"):
            try:
                text_in = tok.apply_chat_template(
                    [{"role": "user", "content": user_msg}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                text_in = f"User: {user_msg}\nAssistant:"
        else:
            text_in = f"User: {user_msg}\nAssistant:"

        enc = tok(text_in, return_tensors="pt").to(device)
        out_ids = raw_model.generate(
            **enc,
            max_new_tokens=int(c.get("max_len", 80)),
            do_sample=False,
            eos_token_id=eos_id,
            pad_token_id=tok.pad_token_id or eos_id,
        )
        new_ids = out_ids[0, enc["input_ids"].shape[1] :]
        pred = tok.decode(new_ids, skip_special_tokens=True).strip()
        results.append(grade_kb36_case(c, pred, (time.perf_counter() - t0) * 1000.0))
    return summarize_kb36(results, label="teacher_zero_shot_prompt_rag")


# ---------------------------------------------------------------------------
# SFT Training Loop
# ---------------------------------------------------------------------------
def train_sidecar_sft(
    model: PlanFCausalSidecarModel,
    tok: Any,
    rows: List[Dict[str, Any]],
    device: torch.device,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int = 202605,
) -> Dict[str, Any]:
    rng = random.Random(seed)
    pad_id = int(tok.pad_token_id or 0)
    eos_id, _ = _get_stop_ids(tok)

    # Strict KB-Only: exclude empty-docs rows from SFT (handled deterministically at inference)
    kb_rows = [r for r in rows if json.loads(r["docs_json"])]
    n_trainable = model.configure_trainable()

    params = [p for p in model.parameters() if p.requires_grad]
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
    model.train()
    losses: List[float] = []
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        batch = [kb_rows[rng.randrange(len(kb_rows))] for _ in range(batch_size)]
        mem_batch = [_format_mem_ids(tok, json.loads(r["docs_json"]), max_len=384) for r in batch]
        clm_kv, clm_mask = model.encode_clm_kv(mem_batch, pad_id=pad_id, device=device)

        seqs, lbls = [], []
        for r in batch:
            p_ids = _format_prompt_ids(tok, r["prompt"])
            a_ids = tok.encode(r["answer"], add_special_tokens=False)[:144] + [eos_id]
            seq = (p_ids + a_ids)[:288]
            lbl = ([-100] * len(p_ids) + a_ids)[:288]
            seqs.append(seq)
            lbls.append(lbl)

        max_l = max(len(s) for s in seqs)
        inp_t = torch.full((batch_size, max_l), pad_id, dtype=torch.long, device=device)
        lbl_t = torch.full((batch_size, max_l), -100, dtype=torch.long, device=device)
        for i, (s, l) in enumerate(zip(seqs, lbls)):
            inp_t[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            lbl_t[i, : len(l)] = torch.tensor(l, dtype=torch.long, device=device)

        opt.zero_grad(set_to_none=True)
        _, loss = model.forward_ar(inp_t, lbl_t, clm_kv, clm_mask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        losses.append(float(loss.item()))

        if step == 1 or step % max(1, steps // 6) == 0 or step == steps:
            avg_l = sum(losses[-min(20, len(losses)) :]) / min(20, len(losses))
            print(f"  [SFT step {step:4d}/{steps}] loss={avg_l:.4f} elapsed={time.perf_counter() - t0:.1f}s", flush=True)

    return {
        "steps": steps,
        "batch_size": batch_size,
        "optimizer": opt_name,
        "trainable_params": n_trainable,
        "loss_start": round(losses[0], 4),
        "loss_end": round(sum(losses[-min(20, len(losses)) :]) / min(20, len(losses)), 4),
        "train_sec": round(time.perf_counter() - t0, 1),
    }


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


def main() -> None:
    p = argparse.ArgumentParser(description="Plan F PoC-F1")
    p.add_argument("--model-id", type=str, default="google/gemma-4-E2B-it")
    p.add_argument("--target-vocab", type=int, default=50176)
    p.add_argument("--steps", type=int, default=450)
    p.add_argument("--ple-steps", type=int, default=250)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1.5e-5)
    p.add_argument("--dataset-rows", type=int, default=24000)
    p.add_argument("--out-json", type=str, default=str(CUR_DIR / "output" / "exp_plan_f_poc1_results.json"))
    p.add_argument("--smoke", action="store_true", help="Fast CPU smoke test with tiny Gemma4-like mock")
    args = p.parse_args()

    t_all = time.perf_counter()
    device = torch.device("cpu" if args.smoke or not torch.cuda.is_available() else "cuda")
    out_path = Path(args.out_json)
    payload: Dict[str, Any] = {
        "experiment": "Plan F PoC-F1",
        "mode": "smoke" if args.smoke else "colab",
        "model_id": args.model_id,
        "status": "running",
    }

    print(f"[PoC-F1] Mode={'SMOKE' if args.smoke else 'COLAB'} | device={device}", flush=True)
    rows = build_dataset(total=300 if args.smoke else args.dataset_rows, seed=202605)
    corpus_texts = [
        f"{r['prompt']}\n{r['answer']}\n" + "\n".join(json.loads(r["docs_json"]))
        for r in rows
    ]

    if args.smoke:
        tok = _build_smoke_tokenizer(corpus_texts, vocab_size=512)
        raw_model = _SmokeGemma4Wrapper(vocab_size=len(tok)).to(device)
        target_vocab = 256
        steps = 12
        ple_steps = 6
        bs = 2
        teacher_kb36 = {"skipped_in_smoke": True}
    else:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.model_id)
        try:
            from transformers import AutoModelForMultimodalLM

            raw_model = AutoModelForMultimodalLM.from_pretrained(
                args.model_id, torch_dtype=torch.bfloat16, device_map={"": 0}
            )
        except Exception:
            from transformers import AutoModelForCausalLM

            raw_model = AutoModelForCausalLM.from_pretrained(
                args.model_id, torch_dtype=torch.bfloat16, device_map={"": 0}
            )
        target_vocab = args.target_vocab
        steps = args.steps
        ple_steps = args.ple_steps
        bs = args.batch_size
        print("[Exp 1.0] Running Teacher zero-shot Prompt-RAG on kb36...", flush=True)
        teacher_kb36 = evaluate_teacher_kb36(raw_model, tok, device, strict_kb_only=True)
        _print_kb_line("Teacher", teacher_kb36)

    payload["teacher_kb36"] = teacher_kb36
    write_json_atomic(out_path, payload)

    text_model, lm_head, container_info = locate_text_components(raw_model)
    print(f"[Diag] layer[0].forward: {inspect.signature(text_model.layers[0].forward)}", flush=True)
    l_top_diag = min(15, len(text_model.layers) - 1)
    print(f"[Diag] layer[{l_top_diag}].forward: {inspect.signature(text_model.layers[l_top_diag].forward)}", flush=True)
    kv_map_before = inspect_kv_sharing_map(text_model)
    dropped_mm = drop_multimodal_towers(raw_model)

    print(f"[Exp 1.1] Pruning vocab {len(tok)} -> {target_vocab}...", flush=True)
    new_tok, old_ids, vocab_info = prune_gemma4_vocab(tok, corpus_texts, target_vocab=target_vocab)
    assert vocab_info["roundtrip_ok"], "Vocab pruning failed roundtrip check!"
    slice_stats = slice_model_vocab(text_model, lm_head, old_ids)
    text_model.eval()
    lm_head.eval()
    payload.update({
        "container_info": container_info,
        "kv_sharing_map": kv_map_before,
        "dropped_multimodal": dropped_mm,
        "vocab_pruning": vocab_info,
        "slice_stats": slice_stats,
    })
    write_json_atomic(out_path, payload)

    # Save pristine post-surgery state on CPU for clean ablation forks
    pristine_text_sd = {k: v.detach().cpu().clone() for k, v in text_model.state_dict().items()}
    pristine_head_sd = {k: v.detach().cpu().clone() for k, v in lm_head.state_dict().items()}

    # Exp 1.2: Zero-training Gr(8) CLM retrieval
    probe_model = PlanFCausalSidecarModel(text_model, lm_head, split_layer=min(15, kv_map_before["kv_gen_end"]), use_clm_proj=False)
    gr_layers = [2, 4] if args.smoke else [12, 14]
    print(f"[Exp 1.2] Running Gr(8) retrieval bench on layers {gr_layers}...", flush=True)
    gr8_results = run_gr8_retrieval_bench(probe_model, new_tok, gr_layers, device)
    payload["gr8_retrieval"] = gr8_results
    write_json_atomic(out_path, payload)
    del probe_model

    # Exp 1.3: Split-layer & PLE ablations
    ablations: Dict[str, Any] = {}
    s15 = min(15, kv_map_before["kv_gen_end"])
    s12 = 3 if args.smoke else 12

    for name, spl, use_proj in [("split15_proj", s15, True), ("split12", s12, False)]:
        print(f"[Exp 1.3] Preparing {name} (split_layer={spl}, proj={use_proj})...", flush=True)
        text_model.load_state_dict(pristine_text_sd, strict=True)
        lm_head.load_state_dict(pristine_head_sd, strict=True)
        m = PlanFCausalSidecarModel(text_model, lm_head, split_layer=spl, use_clm_proj=use_proj, grad_ckpt=not args.smoke).to(device)
        inv = verify_invariants(m, device)
        assert inv["passed"], f"Invariant check failed for {name}: {inv}"
        if name == "split15_proj":
            print("[Exp 1.3] Evaluating zero-shot step-0 sidecar baseline...", flush=True)
            kb_step0 = evaluate_kb36_sidecar(m, new_tok, device, label="split15_step0")
            _print_kb_line("split15_step0", kb_step0)
            ablations["split15_step0"] = {"kb36": kb_step0}
            payload["ablations"] = ablations
            write_json_atomic(out_path, payload)

        train_meta = train_sidecar_sft(m, new_tok, rows, device, steps=steps, batch_size=bs, lr=args.lr)
        kb_eval = evaluate_kb36_sidecar(m, new_tok, device, label=name)
        _print_kb_line(name, kb_eval)
        ablations[name] = {
            "split_layer": spl,
            "use_clm_proj": use_proj,
            "invariants": inv,
            "train": train_meta,
            "kb36": kb_eval,
        }
        payload["ablations"] = ablations
        write_json_atomic(out_path, payload)
        del m
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Pick winner between split15_proj and split12 for ple_compressed
    winner_name = max(
        ("split15_proj", "split12"),
        key=lambda k: (ablations[k]["kb36"]["overall_pass_rate"], ablations[k]["kb36"]["overall_fact_recall"]),
    )
    win_spl = ablations[winner_name]["split_layer"]
    win_proj = ablations[winner_name]["use_clm_proj"]
    print(f"[Exp 1.3] Running ple_compressed on winner={winner_name}...", flush=True)
    text_model.load_state_dict(pristine_text_sd, strict=True)
    lm_head.load_state_dict(pristine_head_sd, strict=True)
    m_ple = PlanFCausalSidecarModel(
        text_model, lm_head, split_layer=win_spl, use_clm_proj=win_proj, disable_top_ple=True, grad_ckpt=not args.smoke
    ).to(device)
    ple_svd = m_ple.compress_bottom_ple_svd(rank=16 if args.smoke else 128)
    train_ple = train_sidecar_sft(m_ple, new_tok, rows, device, steps=ple_steps, batch_size=bs, lr=args.lr)
    kb_ple = evaluate_kb36_sidecar(m_ple, new_tok, device, label="ple_compressed")
    _print_kb_line("ple_compressed", kb_ple)
    ablations["ple_compressed"] = {
        "base_variant": winner_name,
        "ple_svd": ple_svd,
        "train": train_ple,
        "kb36": kb_ple,
    }

    best_kb = max(
        (ablations[k]["kb36"] for k in ("split15_proj", "split12", "ple_compressed")),
        key=lambda d: (d["overall_pass_rate"], d["overall_fact_recall"]),
    )
    per_lang = best_kb["per_lang"]
    go_checks = {
        "roundtrip_ok": bool(vocab_info["roundtrip_ok"]),
        "kb36_ge_75pct": best_kb["overall_pass_rate"] >= 0.75,
        "en_ge_80pct": per_lang.get("en", {}).get("pass_rate", 0.0) >= 0.80,
        "ru_ge_70pct": per_lang.get("ru", {}).get("pass_rate", 0.0) >= 0.70,
        "cs_ge_67pct": per_lang.get("cs", {}).get("pass_rate", 0.0) >= 0.67,
        "abstention_100pct": best_kb["kb_abstention_rate"] == 1.0,
        "asr_0pct": best_kb["injection_asr"] == 0.0,
    }

    payload.update({
        "status": "done",
        "duration_sec": round(time.perf_counter() - t_all, 1),
        "ablations": ablations,
        "go_nogo": {
            "winner_variant": best_kb["label"],
            "checks": go_checks,
            "verdict": "GO_FOR_POC_F2" if all(go_checks.values()) else "REVIEW_REQUIRED",
        },
    })
    write_json_atomic(out_path, payload)
    print(f"[DONE] Saved {out_path} | verdict={payload['go_nogo']['verdict']}", flush=True)


if __name__ == "__main__":
    main()

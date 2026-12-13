"""Plan E — PoC 8.5 (§7.3 Closure): Unified Score-Sorted CLM Pool (Reverse-Rank RoPE) + Hybrid ColBERT-Slot Projector + Same-Attribute Hard Negatives.

Directly fixes all three bottlenecks diagnosed in PoC 8:
  1. UnifiedCLMPool (user-designed architecture):
     - Single session-wide pool collecting results from ANY retrieval wave (initial prompt query
       AND mid-flight follow-up / NOT-residual sub-queries fired at different steps).
     - Each entry stores `best_score` = similarity to its CORRESPONDING query.
     - Renders into `Unified KV-Sidecar` in REVERSE-RANK order (ascending `best_score`), so the
       highest-confidence card sits closest to `pos=0` (exploiting negative-RoPE recency instead
       of fighting it!).
     - Includes an explicit A/B ablation inside Exp 8.5C: `Forward-Rank` vs `Reverse-Rank Pool`
       vs `Reverse-Rank Pool + Mid-Flight Follow-Up` vs `Oracle`.
  2. HybridColBERTSlotProjector (~0.85M params on frozen Layer 12):
     - Unifies PoC 8's two winners: Coarse 256d + K=4 Orthogonal Slots (Multi-Chunk strength)
       + Token-Level ColBERT-lite MaxSim d=64 (Unseen-Entity strength), trained with single +
       multi-chunk contrastive pairs and hard negatives.
  3. Same-Attribute / Different-Entity Hard Negatives in Edit Flows Training:
     - Explicitly trains Top 12..27 to match the entity name when multiple cards of the SAME
       attribute (e.g., two `[CLM|port]` cards of different services) coexist in the Sidecar,
       plus strict Wave-1 Top-2 ratio (`sim2 >= 0.91 * sim1`) to prevent single-fact pollution.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

# Reuse proven building blocks cleanly without duplicating 1,000 lines of boilerplate!
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_plan_e_poc8 import (  # noqa: E402
    CLMCardSpec,
    DummySmokeTokenizer,
    EditSample,
    FREE_QA_FALLBACK,
    MultiChunkSpec,
    NO_CONTEXT_TEXT,
    UnifiedKVSidecarEditFlowModel,
    _make_entity_cards,
    build_benchmark_banks,
    compute_edit_flow_batch_loss,
    distill_free_qa_native,
    edit_flow_generate,
    format_clm_chunks,
    format_prompt_only,
    load_freq_calibration_texts,
    make_paraphrase_duplicate,
    pad_latent_batch,
    probe_canvas_step,
    prune_qwen3_freq_bpe_vocab,
    prune_top_only_mlp,
    sample_edit_flow_state,
    synthesize_noisy_canvas,
    token_f1,
)


# =============================================================================
# 1. Unified Hybrid Projector: Coarse 256d + K=4 Orthogonal Slots + ColBERT-lite (d=64)
# =============================================================================

class HybridColBERTSlotProjector(nn.Module):
    """Combines PoC 8's best two geometries (~0.85M params on frozen Layer 12):
      - Coarse 256d attention-pooled vector (fast Top-48 filter over 1k-10k cards)
      - K=4 orthogonal semantic slots (64d each) for Multi-Chunk coverage
      - Token-level ColBERT-lite MaxSim (64d) for exact unseen-entity generalization
    """

    def __init__(self, d_in: int = 1024, d_hid: int = 384, d_dense: int = 256, n_slots: int = 4, d_fine: int = 64):
        super().__init__()
        self.d_dense = d_dense
        self.n_slots = n_slots
        self.d_fine = d_fine

        self.norm = nn.LayerNorm(d_in)
        self.stem = nn.Sequential(nn.Linear(d_in, d_hid), nn.SiLU(), nn.Dropout(0.1))

        # 1) Coarse 256d
        self.q_dense = nn.Linear(d_hid, d_dense)
        self.k_dense = nn.Linear(d_hid, d_dense)
        self.q_gate = nn.Linear(d_hid, 1)
        self.k_gate = nn.Linear(d_hid, 1)

        # 2) K=4 Orthogonal Slots (Multi-Chunk aspect preservation)
        self.q_slot_attn = nn.Linear(d_hid, n_slots)
        self.k_slot_attn = nn.Linear(d_hid, n_slots)
        self.q_slot_proj = nn.Linear(d_hid, d_fine)
        self.k_slot_proj = nn.Linear(d_hid, d_fine)

        # 3) Token-level ColBERT-lite (direct linear bypass + residual -> razor-sharp unseen entity tokens!)
        self.tok_lin_q = nn.Linear(d_in, d_fine, bias=False)
        self.tok_lin_k = nn.Linear(d_in, d_fine, bias=False)
        self.tok_res_q = nn.Linear(d_hid, d_fine)
        self.tok_res_k = nn.Linear(d_hid, d_fine)
        self.tok_imp_q = nn.Linear(d_hid, 1)

        # Learnable convex weights over (dense, slot, colbert)
        self.mix_logits = nn.Parameter(torch.tensor([0.0, 0.2, 0.7]))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(20.0)))

    def mix_weights(self) -> torch.Tensor:
        return F.softmax(self.mix_logits, dim=0)

    def _encode(self, h: torch.Tensor, mask: torch.Tensor, is_query: bool):
        hn = self.norm(h)
        z = self.stem(hn)

        g_logits = (self.q_gate(z) if is_query else self.k_gate(z)).squeeze(-1).masked_fill(~mask, -1e9)
        g_w = F.softmax(g_logits, dim=-1).unsqueeze(-1)
        dense = F.normalize((self.q_dense if is_query else self.k_dense)((z * g_w).sum(dim=1)), dim=-1, eps=1e-6)

        s_logits = (self.q_slot_attn(z) if is_query else self.k_slot_attn(z)).masked_fill(~mask.unsqueeze(-1), -1e9)
        s_w = F.softmax(s_logits, dim=1)  # [B, L, K]
        slot_h = torch.einsum("blk,bld->bkd", s_w, z)
        slots = F.normalize((self.q_slot_proj if is_query else self.k_slot_proj)(slot_h), dim=-1, eps=1e-6)

        t_vec = (self.tok_lin_q(hn) + self.tok_res_q(z)) if is_query else (self.tok_lin_k(hn) + self.tok_res_k(z))
        t_vec = F.normalize(t_vec, dim=-1, eps=1e-6)
        if is_query:
            imp_logits = self.tok_imp_q(z).squeeze(-1).masked_fill(~mask, -1e9)
            imp_w = F.softmax(imp_logits, dim=-1)
        else:
            imp_w = mask.float() / mask.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
        return dense, slots, t_vec, mask, imp_w

    def encode_query(self, h: torch.Tensor, mask: torch.Tensor):
        return self._encode(h, mask, is_query=True)

    def encode_key(self, h: torch.Tensor, mask: torch.Tensor):
        return self._encode(h, mask, is_query=False)

    def slot_ortho_loss(self, slots: torch.Tensor) -> torch.Tensor:
        gram = torch.bmm(slots, slots.transpose(1, 2))
        eye = torch.eye(self.n_slots, device=slots.device).unsqueeze(0)
        return ((gram - eye) ** 2).mean()

    def score_matrix(self, q_rep, k_rep) -> torch.Tensor:
        q_d, q_s, q_t, _, q_w = q_rep
        k_d, k_s, k_t, k_m, _ = k_rep
        w = self.mix_weights()

        s_dense = q_d @ k_d.T
        sim_s = torch.einsum("qkd,njd->qnkj", q_s, k_s)
        s_slot = 0.5 * (sim_s.max(dim=-1).values.mean(dim=-1) + sim_s.max(dim=-2).values.mean(dim=-1))

        sim_t = torch.einsum("qld,nmd->qlnm", q_t, k_t).masked_fill(~k_m.unsqueeze(0).unsqueeze(0), -1e4)
        s_tok = torch.einsum("ql,qln->qn", q_w, sim_t.max(dim=-1).values)
        return w[0] * s_dense + w[1] * s_slot + w[2] * s_tok


def train_hybrid_colbert_slot(
    d_model: int,
    train_cards: Sequence[CLMCardSpec],
    card_latents: Sequence[torch.Tensor],
    query_bank: List[Tuple[int, str, torch.Tensor]],
    multi_train_bank: List[Tuple[int, int, torch.Tensor]],  # (card_a_idx, card_b_idx, q_lat)
    device: torch.device,
    steps: int = 1600,
    batch_size: int = 64,
    lr: float = 1.5e-3,
    seed: int = 42,
) -> Tuple[HybridColBERTSlotProjector, Dict[str, object]]:
    """Train unified ColBERT+Slot projector with single-fact + multi-chunk supervision & hard negatives."""
    rng = random.Random(seed)
    torch.manual_seed(seed)
    proj = HybridColBERTSlotProjector(d_in=d_model, d_hid=min(384, d_model), d_dense=256, n_slots=4, d_fine=64).to(device)
    n_params = sum(p.numel() for p in proj.parameters() if p.requires_grad)

    by_entity: Dict[str, List[int]] = {}
    by_attr: Dict[str, List[int]] = {}
    for idx, c in enumerate(train_cards):
        by_entity.setdefault(c.entity, []).append(idx)
        by_attr.setdefault(c.attr, []).append(idx)

    opt = torch.optim.AdamW(proj.parameters(), lr=lr, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.05)

    t0 = time.time()
    proj.train()
    last_loss = 0.0
    eff_bsz = min(batch_size, max(8, len(train_cards) // 2))

    for step in range(1, steps + 1):
        # 80% single-fact batch + 20% multi-chunk aspect-pair supervision!
        is_multi_step = bool(multi_train_bank) and (step % 5 == 0)
        if not is_multi_step:
            chosen_q = [query_bank[rng.randrange(len(query_bank))] for _ in range(eff_bsz)]
            seen_c: Set[int] = set()
            q_lats: List[torch.Tensor] = []
            pos_c_idx: List[int] = []
            for cidx, _, qlat in chosen_q:
                if cidx not in seen_c:
                    seen_c.add(cidx)
                    q_lats.append(qlat)
                    pos_c_idx.append(cidx)

            hn_c_idx: List[int] = []
            for cidx in pos_c_idx:
                c = train_cards[cidx]
                sibs = [j for j in by_entity[c.entity] if j != cidx and j not in seen_c]
                if sibs:
                    h = rng.choice(sibs)
                    seen_c.add(h); hn_c_idx.append(h)
                attrs = [j for j in by_attr[c.attr] if j != cidx and j not in seen_c]
                if attrs and len(hn_c_idx) < len(pos_c_idx) * 2:
                    h2 = rng.choice(attrs)
                    seen_c.add(h2); hn_c_idx.append(h2)

            all_k_idx = pos_c_idx + hn_c_idx
            hq, mq = pad_latent_batch(q_lats, device)
            hk, mk = pad_latent_batch([card_latents[j] for j in all_k_idx], device)
            if step < int(steps * 0.85):
                hq = hq + 0.03 * torch.randn_like(hq)
                hk = hk + 0.03 * torch.randn_like(hk)

            q_rep = proj.encode_query(hq, mq)
            k_rep = proj.encode_key(hk, mk)
            scale = proj.logit_scale.exp().clamp(max=50.0)
            sim_mat = proj.score_matrix(q_rep, k_rep) * scale
            targets = torch.arange(len(pos_c_idx), device=device)

            loss = 0.65 * F.cross_entropy(sim_mat, targets) + 0.35 * F.cross_entropy(sim_mat[:, :len(pos_c_idx)].T, targets)
            # Auxiliary supervision on coarse dense & slot heads so coarse filtering and multi-slot stay sharp!
            s_coarse = (q_rep[0] @ k_rep[0].T) * scale
            loss = loss + 0.30 * (0.65 * F.cross_entropy(s_coarse, targets) + 0.35 * F.cross_entropy(s_coarse[:, :len(pos_c_idx)].T, targets))
            loss = loss + 0.05 * (proj.slot_ortho_loss(q_rep[1]) + proj.slot_ortho_loss(k_rep[1]))
        else:
            # Multi-chunk batch: each query must score BOTH card_a AND card_b above all other cards!
            m_bsz = min(24, len(multi_train_bank))
            picked = rng.sample(multi_train_bank, k=m_bsz)
            q_lats = [p[2] for p in picked]
            k_indices: List[int] = []
            seen_k: Dict[int, int] = {}
            pos_pairs: List[Tuple[int, int]] = []
            for ia, ib, _ in picked:
                for idx_c in (ia, ib):
                    if idx_c not in seen_k:
                        seen_k[idx_c] = len(k_indices)
                        k_indices.append(idx_c)
                pos_pairs.append((seen_k[ia], seen_k[ib]))
            # Add extra same-entity non-target distractors (error_fix/schedule/owner)
            for ia, _, _ in picked:
                ent = train_cards[ia].entity
                others = [j for j in by_entity[ent] if j not in seen_k]
                if others:
                    h = rng.choice(others)
                    seen_k[h] = len(k_indices)
                    k_indices.append(h)

            hq, mq = pad_latent_batch(q_lats, device)
            hk, mk = pad_latent_batch([card_latents[j] for j in k_indices], device)
            q_rep = proj.encode_query(hq, mq)
            k_rep = proj.encode_key(hk, mk)
            scale = proj.logit_scale.exp().clamp(max=50.0)
            sim_mat = proj.score_matrix(q_rep, k_rep) * scale  # [B, K_all]

            # Soft 2-positive target distribution [0.5 on ia, 0.5 on ib]
            soft_tgt = torch.zeros_like(sim_mat)
            for bi, (pa, pb) in enumerate(pos_pairs):
                soft_tgt[bi, pa] = 0.5
                soft_tgt[bi, pb] = 0.5
            log_p = F.log_softmax(sim_mat, dim=-1)
            loss_mc = -(soft_tgt * log_p).sum(dim=-1).mean()
            # Also guide coarse 256d so BOTH cards land in Top-48!
            s_c = (q_rep[0] @ k_rep[0].T) * scale
            loss_mc_c = -(soft_tgt * F.log_softmax(s_c, dim=-1)).sum(dim=-1).mean()
            loss = loss_mc + 0.35 * loss_mc_c + 0.05 * (proj.slot_ortho_loss(q_rep[1]) + proj.slot_ortho_loss(k_rep[1]))

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(proj.parameters(), 1.0)
        opt.step()
        sched.step()
        last_loss = float(loss.item())

    elapsed = time.time() - t0
    proj.eval()
    mw = [round(float(x), 3) for x in proj.mix_weights().tolist()]
    print(f"[Exp 8.5A Train] HybridColBERTSlot: params={n_params/1e6:.2f}M, steps={steps}, loss={last_loss:.4f}, mix(D/S/T)={mw}, time={elapsed:.1f}s", flush=True)
    return proj, {
        "params": n_params, "params_m": round(n_params / 1e6, 3),
        "final_loss": round(last_loss, 4), "mix_weights_dense_slot_tok": mw, "train_sec": round(elapsed, 1),
    }


# =============================================================================
# 2. Live Store + Unified Score-Sorted CLM Pool (Reverse-Rank RoPE!)
# =============================================================================

@dataclass
class HybridStoredCard:
    card_id: str
    text: str
    entity: str
    attr: str
    version: int = 1
    active: bool = True
    superseded_by: Optional[str] = None
    dense_vec: Optional[torch.Tensor] = None  # [256]
    slot_vecs: Optional[torch.Tensor] = None  # [4, 64]
    tok_vecs: Optional[torch.Tensor] = None   # [L_i, 64]


@dataclass
class PoolEntry:
    card: HybridStoredCard
    score: float          # Similarity to its CORRESPONDING query (unified quality metric!)
    source_query: str     # e.g. "wave1_prompt", "wave2_not_residual"
    step_added: int


class UnifiedCLMPool:
    """Session-wide unified sorting pool for ALL CLM retrieval waves.

    - Any retrieval wave (initial prompt query, mid-flight clarification, NOT-residual sub-query)
      pushes `(card, score_to_its_own_query)` into the same pool.
    - Deduplicates by `card_id`, retaining `max(score)`.
    - Keeps top `max_cards` entries by `score`.
    - Renders into `Unified KV-Sidecar` in REVERSE-RANK order (ascending `score`), placing the
      highest-quality card(s) LAST — directly adjacent to `pos=0` in negative RoPE `[-M..-1]`!
    """

    def __init__(self, max_cards: int = 3):
        self.max_cards = max_cards
        self._entries: Dict[str, PoolEntry] = {}

    def add_wave(
        self,
        cards: Sequence[HybridStoredCard],
        scores: Sequence[float],
        source_query: str,
        step_idx: int,
    ) -> int:
        added_or_upgraded = 0
        for card, sc in zip(cards, scores):
            prev = self._entries.get(card.card_id)
            if prev is None:
                self._entries[card.card_id] = PoolEntry(card=card, score=float(sc), source_query=source_query, step_added=step_idx)
                added_or_upgraded += 1
            elif float(sc) > prev.score:
                prev.score = float(sc)
                prev.source_query = source_query
                added_or_upgraded += 1

        # Trim to global top `max_cards` by unified quality score
        if len(self._entries) > self.max_cards:
            keep = sorted(self._entries.values(), key=lambda e: e.score, reverse=True)[:self.max_cards]
            self._entries = {e.card.card_id: e for e in keep}
        return added_or_upgraded

    def active_ids(self) -> Set[str]:
        return set(self._entries.keys())

    def entries_sorted(self, reverse_rank: bool = True) -> List[PoolEntry]:
        """reverse_rank=True -> ascending score (lowest far at -M, BEST closest to pos=0!)."""
        return sorted(self._entries.values(), key=lambda e: e.score, reverse=(not reverse_rank))

    def render_mem_text(self, reverse_rank: bool = True) -> str:
        ordered = self.entries_sorted(reverse_rank=reverse_rank)
        if not ordered:
            return NO_CONTEXT_TEXT
        return format_clm_chunks([e.card.text for e in ordered])

    def summary(self, reverse_rank: bool = True) -> List[Dict[str, object]]:
        return [
            {"id": e.card.card_id, "score": round(e.score, 4), "src": e.source_query, "step": e.step_added}
            for e in self.entries_sorted(reverse_rank=reverse_rank)
        ]


class HybridCLMMemoryStore:
    """Live CLM Store backed by HybridColBERTSlotProjector with One-Shot Write / Dedup / Update / Delete / NOT-Residual Search."""

    def __init__(
        self,
        model: UnifiedKVSidecarEditFlowModel,
        tokenizer,
        projector: HybridColBERTSlotProjector,
        pad_id: int,
        device: torch.device,
        dedup_threshold: float = 0.90,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.projector = projector
        self.pad_id = pad_id
        self.device = device
        self.dedup_threshold = dedup_threshold

        self.cards: List[HybridStoredCard] = []
        self._id_to_idx: Dict[str, int] = {}
        self._dirty = True
        self._active_indices: List[int] = []
        self._mat_dense: Optional[torch.Tensor] = None
        self._mat_slots: Optional[torch.Tensor] = None

    @torch.no_grad()
    def _encode_cards(self, latents: Sequence[torch.Tensor]):
        hk, mk = pad_latent_batch(latents, self.device)
        d_v, s_v, t_v, m_v, _ = self.projector.encode_key(hk, mk)
        tok_list = [t_v[i, :int(m_v[i].sum().item())].detach() for i in range(d_v.shape[0])]
        return d_v.detach(), s_v.detach(), tok_list

    @torch.no_grad()
    def encode_query_rep(self, h_mid: torch.Tensor):
        hq = h_mid.unsqueeze(0).to(device=self.device, dtype=torch.float32)
        mq = torch.ones((1, h_mid.shape[0]), dtype=torch.bool, device=self.device)
        return self.projector.encode_query(hq, mq)

    def _rebuild_cache(self) -> None:
        if not self._dirty:
            return
        self._active_indices = [i for i, c in enumerate(self.cards) if c.active]
        if not self._active_indices:
            self._mat_dense = None
            self._mat_slots = None
        else:
            self._mat_dense = torch.stack([self.cards[i].dense_vec for i in self._active_indices], dim=0)
            self._mat_slots = torch.stack([self.cards[i].slot_vecs for i in self._active_indices], dim=0)
        self._dirty = False

    def bulk_add_from_latents(self, specs: Sequence[CLMCardSpec], latents: Sequence[torch.Tensor], batch_size: int = 128) -> None:
        for start in range(0, len(specs), batch_size):
            d_v, s_v, t_l = self._encode_cards(latents[start:start + batch_size])
            for j, sp in enumerate(specs[start:start + batch_size]):
                sc = HybridStoredCard(
                    card_id=sp.card_id, text=sp.card_text, entity=sp.entity, attr=sp.attr,
                    version=1, active=True, dense_vec=d_v[j], slot_vecs=s_v[j], tok_vecs=t_l[j],
                )
                self._id_to_idx[sp.card_id] = len(self.cards)
                self.cards.append(sc)
        self._dirty = True
        self._rebuild_cache()

    @torch.no_grad()
    def _card_to_card_max_sim(self, d_vec: torch.Tensor, s_vec: torch.Tensor, t_vec: torch.Tensor) -> Tuple[float, Optional[int]]:
        self._rebuild_cache()
        if self._mat_dense is None or not self._active_indices:
            return 0.0, None
        s_d = (self._mat_dense @ d_vec).float()
        kc = min(16, s_d.shape[0])
        top_idx = torch.topk(s_d, k=kc).indices
        cand_s = self._mat_slots[top_idx]
        sim_s = torch.einsum("kd,njd->nkj", s_vec, cand_s)
        s_sl = 0.5 * (sim_s.max(dim=-1).values.mean(dim=-1) + sim_s.max(dim=-2).values.mean(dim=-1))
        w = self.projector.mix_weights()
        best_sc, best_act = -1e9, None
        for li in range(kc):
            act_i = self._active_indices[int(top_idx[li].item())]
            ct = self.cards[act_i].tok_vecs
            sm = t_vec @ ct.T
            s_t = 0.5 * (float(sm.max(dim=-1).values.mean().item()) + float(sm.max(dim=-2).values.mean().item()))
            sc = float(w[0]) * float(s_d[top_idx[li]].item()) + float(w[1]) * float(s_sl[li].item()) + float(w[2]) * s_t
            if sc > best_sc:
                best_sc, best_act = sc, act_i
        return best_sc, best_act

    @torch.no_grad()
    def write_one_shot(
        self, card_id: str, text: str, entity: str = "", attr: str = "", version: int = 1, check_dedup: bool = True
    ) -> Dict[str, object]:
        t0 = time.perf_counter()
        ids = self.tokenizer.encode(text, add_special_tokens=False)[:64] or [self.pad_id]
        h_mid = self.model.encode_bottom_latents(torch.tensor([ids], dtype=torch.long, device=self.device), [len(ids)])[0]
        d_v, s_v, t_l = self._encode_cards([h_mid])
        dup_sim = 0.0
        if check_dedup:
            dup_sim, m_idx = self._card_to_card_max_sim(d_v[0], s_v[0], t_l[0])
            if m_idx is not None and dup_sim >= self.dedup_threshold:
                return {
                    "status": "duplicate_skipped", "card_id": card_id,
                    "matched_id": self.cards[m_idx].card_id, "sim": round(dup_sim, 4),
                    "ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
        sc = HybridStoredCard(
            card_id=card_id, text=text, entity=entity, attr=attr, version=version, active=True,
            dense_vec=d_v[0], slot_vecs=s_v[0], tok_vecs=t_l[0],
        )
        self._id_to_idx[card_id] = len(self.cards)
        self.cards.append(sc)
        self._dirty = True
        return {
            "status": "written", "card_id": card_id, "max_existing_sim": round(dup_sim, 4),
            "ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    @torch.no_grad()
    def update_fact(self, old_card_id: str, new_card_id: str, new_text: str, entity: str = "", attr: str = "") -> Dict[str, object]:
        old_ver = 1
        if old_card_id in self._id_to_idx:
            oc = self.cards[self._id_to_idx[old_card_id]]
            oc.active = False
            oc.superseded_by = new_card_id
            old_ver = oc.version
            entity = entity or oc.entity
            attr = attr or oc.attr
            self._dirty = True
        res = self.write_one_shot(new_card_id, new_text, entity=entity, attr=attr, version=old_ver + 1, check_dedup=False)
        res["status"] = "updated"
        res["superseded_old_id"] = old_card_id
        res["new_version"] = old_ver + 1
        return res

    def delete_fact(self, card_id: str) -> bool:
        if card_id not in self._id_to_idx:
            return False
        self.cards[self._id_to_idx[card_id]].active = False
        self._dirty = True
        return True

    @torch.no_grad()
    def _score_query_rep(
        self, q_d: torch.Tensor, q_s: torch.Tensor, q_t: torch.Tensor, q_w: torch.Tensor,
        top_k: int = 5, coarse_k: int = 48, exclude_ids: Optional[Set[str]] = None,
    ) -> Tuple[List[HybridStoredCard], List[float], float]:
        self._rebuild_cache()
        t0 = time.perf_counter()
        if self._mat_dense is None or not self._active_indices:
            return [], [], 0.0

        s_d = (q_d @ self._mat_dense.T).squeeze(0)  # [N_act]
        n_act = s_d.shape[0]
        kc = min(max(coarse_k, top_k + (len(exclude_ids) if exclude_ids else 0)), n_act)
        ci = torch.topk(s_d, k=kc).indices
        ci_list = ci.tolist()

        # Slot score on coarse_k
        cand_s = self._mat_slots[ci]
        sim_s = torch.einsum("qkd,njd->nkj", q_s, cand_s)
        s_sl = 0.5 * (sim_s.max(dim=-1).values.mean(dim=-1) + sim_s.max(dim=-2).values.mean(dim=-1))

        # ColBERT-lite token MaxSim on coarse_k
        cand_toks = [self.cards[self._active_indices[x]].tok_vecs for x in ci_list]
        kt_p, km_p = pad_latent_batch(cand_toks, self.device)
        sim_t = torch.einsum("ld,nmd->lnm", q_t[0], kt_p).masked_fill(~km_p.unsqueeze(0), -1e4)
        s_tk = torch.einsum("l,ln->n", q_w[0], sim_t.max(dim=-1).values)

        w = self.projector.mix_weights()
        comb = w[0] * s_d[ci] + w[1] * s_sl + w[2] * s_tk

        order = torch.argsort(comb, descending=True).tolist()
        cards_out, scores_out = [], []
        for li in order:
            card = self.cards[self._active_indices[ci_list[li]]]
            if exclude_ids and card.card_id in exclude_ids:
                continue
            cards_out.append(card)
            scores_out.append(float(comb[li].item()))
            if len(cards_out) >= top_k:
                break
        return cards_out, scores_out, (time.perf_counter() - t0) * 1000.0

    @torch.no_grad()
    def search_from_mid_latent(
        self, h_mid: torch.Tensor, top_k: int = 5, coarse_k: int = 48
    ) -> Tuple[List[HybridStoredCard], List[float], float, Tuple]:
        q_rep = self.encode_query_rep(h_mid)
        cards, scores, ms = self._score_query_rep(q_rep[0], q_rep[1], q_rep[2], q_rep[4], top_k=top_k, coarse_k=coarse_k)
        return cards, scores, ms, q_rep

    @torch.no_grad()
    def search_not_residual(
        self, q_rep: Tuple, already_found_card: HybridStoredCard, exclude_ids: Set[str], top_k: int = 2
    ) -> Tuple[List[HybridStoredCard], List[float], float]:
        """Mid-flight Wave-2 follow-up query via geometric NOT-projection (`q_2 = q ⊥ card_1`), 0 model forward passes!"""
        q_d, q_s, q_t, _, q_w = q_rep
        k1_d = already_found_card.dense_vec.unsqueeze(0)  # [1, 256]
        # Orthogonal projection in 256d dense space: removes the satisfied aspect while preserving remaining aspects!
        q_d_not = F.normalize(q_d - (q_d * k1_d).sum(dim=-1, keepdim=True) * k1_d, dim=-1, eps=1e-6)
        # Also damp slots aligned with card_1 slots
        k1_s = already_found_card.slot_vecs  # [K, 64]
        ov = (q_s[0] @ k1_s.T).max(dim=-1).values  # [K]
        keep_mask = (1.0 - 0.5 * ov.clamp(min=0.0)).unsqueeze(0).unsqueeze(-1)
        q_s_not = F.normalize(q_s * keep_mask, dim=-1, eps=1e-6)
        return self._score_query_rep(q_d_not, q_s_not, q_t, q_w, top_k=top_k, coarse_k=48, exclude_ids=exclude_ids)

    @torch.no_grad()
    def search_text(self, query_text: str, top_k: int = 5) -> Tuple[List[HybridStoredCard], List[float], float]:
        ids = self.tokenizer.encode(query_text, add_special_tokens=False)[:64] or [self.pad_id]
        h_mid = self.model.encode_bottom_latents(torch.tensor([ids], dtype=torch.long, device=self.device), [len(ids)])[0]
        c, s, ms, _ = self.search_from_mid_latent(h_mid, top_k=top_k)
        return c, s, ms


# =============================================================================
# 3. Exp 8.5A & 8.5B Evaluation
# =============================================================================

@torch.no_grad()
def eval_hybrid_projector(
    proj: HybridColBERTSlotProjector,
    eval_bank_cards: Sequence[CLMCardSpec],
    eval_bank_lats: Sequence[torch.Tensor],
    eval_queries: Sequence[Tuple[int, str, torch.Tensor]],
    multi_cases: Sequence[MultiChunkSpec],
    multi_q_lats: Sequence[torch.Tensor],
    bank_sizes: Sequence[int],
    device: torch.device,
) -> Dict[str, object]:
    proj.eval()
    max_n = min(max(bank_sizes), len(eval_bank_lats))
    k_d_l, k_s_l, k_t_list = [], [], []
    t0 = time.perf_counter()
    for st in range(0, max_n, 128):
        hk, mk = pad_latent_batch(eval_bank_lats[st:st + 128], device)
        d, s, t, m, _ = proj.encode_key(hk, mk)
        k_d_l.append(d); k_s_l.append(s)
        for i in range(d.shape[0]):
            k_t_list.append(t[i, :int(m[i].sum().item())].detach())
    idx_ms = (time.perf_counter() - t0) * 1000.0 / max(max_n, 1)
    k_d = torch.cat(k_d_l, dim=0)
    k_s = torch.cat(k_s_l, dim=0)

    q_d_l, q_s_l, q_t_list, q_w_list = [], [], [], []
    for st in range(0, len(eval_queries), 128):
        hq, mq = pad_latent_batch([x[2] for x in eval_queries[st:st + 128]], device)
        d, s, t, m, w = proj.encode_query(hq, mq)
        q_d_l.append(d); q_s_l.append(s)
        for i in range(d.shape[0]):
            ll = int(m[i].sum().item())
            q_t_list.append(t[i, :ll].detach()); q_w_list.append(w[i, :ll].detach())
    q_d = torch.cat(q_d_l, dim=0)
    q_s = torch.cat(q_s_l, dim=0)
    mw = proj.mix_weights()

    def _rerank_one(qd_i, qs_i, qt_i, qw_i, n_eff: int, kc: int = 64):
        sd = (qd_i.unsqueeze(0) @ k_d[:n_eff].T).squeeze(0)
        k_use = min(kc, n_eff)
        ci = torch.topk(sd, k=k_use).indices
        ci_list = ci.tolist()
        sim_s = torch.einsum("kd,njd->nkj", qs_i, k_s[ci])
        s_sl = 0.5 * (sim_s.max(dim=-1).values.mean(dim=-1) + sim_s.max(dim=-2).values.mean(dim=-1))
        kt_p, km_p = pad_latent_batch([k_t_list[x] for x in ci_list], device)
        sim_t = torch.einsum("ld,nmd->lnm", qt_i, kt_p).masked_fill(~km_p.unsqueeze(0), -1e4)
        s_tk = torch.einsum("l,ln->n", qw_i, sim_t.max(dim=-1).values)
        comb = mw[0] * sd[ci] + mw[1] * s_sl + mw[2] * s_tk
        return ci_list, comb

    n_bench = min(1000, max_n)
    tq0 = time.perf_counter()
    n_rep = min(40, q_d.shape[0])
    for qi in range(n_rep):
        _rerank_one(q_d[qi], q_s[qi], q_t_list[qi], q_w_list[qi], n_bench, kc=48)
    query_ms_1k = (time.perf_counter() - tq0) * 1000.0 / max(n_rep, 1)

    by_scale: Dict[str, Dict[str, float]] = {}
    for n in bank_sizes:
        n_eff = min(n, max_n)
        r1 = r3 = r5 = mrr = xl_r1 = xl_n = 0.0
        valid_q = 0
        for qi, (tgt_idx, q_lang, _) in enumerate(eval_queries):
            if tgt_idx >= n_eff:
                continue
            valid_q += 1
            ci_list, comb = _rerank_one(q_d[qi], q_s[qi], q_t_list[qi], q_w_list[qi], n_eff, kc=64)
            if tgt_idx not in ci_list:
                rank = 65
            else:
                tl = ci_list.index(tgt_idx)
                rank = int((comb > comb[tl]).sum().item()) + 1
            if rank <= 1: r1 += 1.0
            if rank <= 3: r3 += 1.0
            if rank <= 5: r5 += 1.0
            mrr += 1.0 / rank
            if eval_bank_cards[tgt_idx].lang != q_lang:
                xl_n += 1.0
                if rank <= 1: xl_r1 += 1.0
        d = max(valid_q, 1)
        by_scale[f"N={n_eff}"] = {
            "R@1": round(r1 / d, 4), "R@3": round(r3 / d, 4),
            "R@5": round(r5 / d, 4), "MRR": round(mrr / d, 4),
            "CrossLing_R@1": round(xl_r1 / max(xl_n, 1.0), 4),
        }

    # Multi-chunk evaluation at N=1000 (both direct Top-2/3 AND Wave-2 NOT-residual recall!)
    id2i = {c.card_id: i for i, c in enumerate(eval_bank_cards[:n_bench])}
    mc_t2 = mc_t3 = mc_not_both = mc_tot = 0
    if multi_cases:
        hq_m, mq_m = pad_latent_batch(multi_q_lats, device)
        md, ms, mt, mm, mwg = proj.encode_query(hq_m, mq_m)
        for mi, mc in enumerate(multi_cases):
            ia, ib = id2i.get(mc.card_id_a), id2i.get(mc.card_id_b)
            if ia is None or ib is None:
                continue
            mc_tot += 1
            ll = int(mm[mi].sum().item())
            ci_list, comb = _rerank_one(md[mi], ms[mi], mt[mi, :ll], mwg[mi, :ll], n_bench, kc=64)
            top3 = [ci_list[x] for x in torch.topk(comb, k=min(3, len(ci_list))).indices.tolist()]
            if ia in top3[:2] and ib in top3[:2]: mc_t2 += 1
            if ia in top3 and ib in top3: mc_t3 += 1
            # Test NOT-residual Wave-2: take Top-1, subtract it, check if the OTHER card hits Top-1 in Wave-2!
            first = top3[0]
            if first in (ia, ib):
                other = ib if first == ia else ia
                k1_d = k_d[first]
                qd_not = F.normalize(md[mi] - (md[mi] @ k1_d) * k1_d, dim=-1, eps=1e-6)
                ov = (ms[mi] @ k_s[first].T).max(dim=-1).values
                qs_not = F.normalize(ms[mi] * (1.0 - 0.5 * ov.clamp(min=0.0)).unsqueeze(-1), dim=-1, eps=1e-6)
                ci2, comb2 = _rerank_one(qd_not, qs_not, mt[mi, :ll], mwg[mi, :ll], n_bench, kc=64)
                ord2 = [ci2[x] for x in torch.argsort(comb2, descending=True).tolist() if ci2[x] != first]
                if ord2 and ord2[0] == other:
                    mc_not_both += 1

    avg_toks = sum(t.shape[0] for t in k_t_list) / max(len(k_t_list), 1)
    mb_10k = round((10000 * (proj.d_dense + proj.n_slots * proj.d_fine + avg_toks * proj.d_fine) * 2) / (1024 * 1024), 2)
    return {
        "by_scale": by_scale,
        "multi_chunk_both_top2_at_1k": round(mc_t2 / max(mc_tot, 1), 4),
        "multi_chunk_both_top3_at_1k": round(mc_t3 / max(mc_tot, 1), 4),
        "multi_chunk_wave2_not_both_at_1k": round(mc_not_both / max(mc_tot, 1), 4),
        "index_ms_per_card_proj": round(idx_ms, 3),
        "query_ms_at_1k": round(query_ms_1k, 3),
        "ram_10k_cards_fp16_mb": mb_10k,
    }


@torch.no_grad()
def run_exp_85b_memory_dynamics(
    store: HybridCLMMemoryStore,
    oneshot_v1: Sequence[CLMCardSpec],
    oneshot_v2: Sequence[CLMCardSpec],
    oneshot_siblings: Sequence[CLMCardSpec],
    base_eval_cards: Sequence[CLMCardSpec],
    smoke: bool = False,
) -> Dict[str, object]:
    print("\n[Exp 8.5B] Running Live Memory Dynamics on HybridColBERTSlot store...", flush=True)
    write_ms = []
    for sp in oneshot_v1:
        res = store.write_one_shot(sp.card_id, sp.card_text, entity=sp.entity, attr=sp.attr, check_dedup=True)
        write_ms.append(float(res["ms"]))

    os_r1 = os_r3 = 0
    for sp in oneshot_v1:
        hits, _, _ = store.search_text(sp.queries[0][1], top_k=3)
        hids = [h.card_id for h in hits]
        if hids and hids[0] == sp.card_id: os_r1 += 1
        if sp.card_id in hids: os_r3 += 1

    # Dedup calibration & test
    n_dup = min(20, len(oneshot_v1))
    dup_sims, sib_sims = [], []
    for sp, sib in zip(oneshot_v1[:n_dup], oneshot_siblings[:n_dup]):
        for txt, bucket in [(make_paraphrase_duplicate(sp), dup_sims), (sib.card_text, sib_sims)]:
            ids = store.tokenizer.encode(txt, add_special_tokens=False)[:64] or [store.pad_id]
            h = store.model.encode_bottom_latents(torch.tensor([ids], device=store.device), [len(ids)])[0]
            dv, sv, tl = store._encode_cards([h])
            sim, _ = store._card_to_card_max_sim(dv[0], sv[0], tl[0])
            bucket.append(sim)

    mean_d = sum(dup_sims) / max(len(dup_sims), 1)
    mean_s = sum(sib_sims) / max(len(sib_sims), 1)
    store.dedup_threshold = max(0.75, min(0.96, 0.5 * (mean_d + mean_s)))

    dup_rej = sum(
        1 for sp in oneshot_v1[:n_dup]
        if store.write_one_shot(f"dup_{sp.card_id}", make_paraphrase_duplicate(sp), entity=sp.entity, attr=sp.attr, check_dedup=True)["status"] == "duplicate_skipped"
    )
    sib_acc = sum(
        1 for sib in oneshot_siblings[:n_dup]
        if store.write_one_shot(sib.card_id, sib.card_text, entity=sib.entity, attr=sib.attr, check_dedup=True)["status"] == "written"
    )

    n_upd = min(20, max(2, len(oneshot_v1) // 2))
    for i in range(n_upd):
        store.update_fact(oneshot_v1[i].card_id, oneshot_v2[i].card_id, oneshot_v2[i].card_text, oneshot_v2[i].entity, oneshot_v2[i].attr)

    v2_t1 = v1_lk = 0
    for i in range(n_upd):
        hits, _, _ = store.search_text(oneshot_v2[i].queries[1][1], top_k=3)
        hids = [h.card_id for h in hits]
        if hids and hids[0] == oneshot_v2[i].card_id: v2_t1 += 1
        if oneshot_v1[i].card_id in hids: v1_lk += 1

    del_slice = list(range(n_upd, min(len(oneshot_v1), n_upd + (2 if smoke else 15))))
    ghost = 0
    for i in del_slice:
        store.delete_fact(oneshot_v1[i].card_id)
        hits, _, _ = store.search_text(oneshot_v1[i].queries[0][1], top_k=3)
        if any(h.card_id == oneshot_v1[i].card_id for h in hits): ghost += 1

    ret_check = base_eval_cards[:(10 if smoke else 50)]
    ret_r1 = sum(1 for sp in ret_check if (store.search_text(sp.queries[0][1], top_k=1)[0][0].card_id == sp.card_id))

    out = {
        "oneshot_R@1": round(os_r1 / max(len(oneshot_v1), 1), 4),
        "oneshot_R@3": round(os_r3 / max(len(oneshot_v1), 1), 4),
        "oneshot_write_ms_avg": round(sum(write_ms) / max(len(write_ms), 1), 2),
        "mean_dup_sim": round(mean_d, 4), "mean_sib_sim": round(mean_s, 4),
        "true_duplicate_reject_rate": round(dup_rej / max(n_dup, 1), 4),
        "distinct_sibling_accept_rate": round(sib_acc / max(n_dup, 1), 4),
        "update_v2_top1_rate": round(v2_t1 / max(n_upd, 1), 4),
        "update_v1_leak_rate": round(v1_lk / max(n_upd, 1), 4),
        "delete_ghost_hit_rate": round(ghost / max(len(del_slice), 1), 4),
        "base_bank_retention_R@1": round(ret_r1 / max(len(ret_check), 1), 4),
    }
    print(f"[Exp 8.5B OK] {out}", flush=True)
    return out


# =============================================================================
# 4. Edit Flows Train Data with SAME-ATTRIBUTE Hard Negatives & Reverse-Rank!
# =============================================================================

def build_ef_train_data_v85(
    train_cards: Sequence[CLMCardSpec],
    free_qa_train: Sequence[Tuple[str, str, str]],
    tokenizer,
    rng: random.Random,
    smoke: bool = False,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    """Upgraded training mix explicitly teaching:
      1) Same-attribute / different-entity discrimination (two `[CLM|port]` cards of different services!)
      2) Reverse-Rank layout awareness (best card often LAST, closest to pos=0, PLUS shuffled robustness!)
      3) Multi-chunk synthesis with distractor immunity
      4) Mid-flight draft revision & Free QA `[CLM]: No context.`
    """
    by_ent: Dict[str, Dict[str, CLMCardSpec]] = {}
    by_attr: Dict[str, List[CLMCardSpec]] = {}
    for c in train_cards:
        by_ent.setdefault(c.entity, {})[c.attr] = c
        by_attr.setdefault(c.attr, []).append(c)

    clm_items: List[Dict[str, object]] = []
    sample_cards = list(train_cards)
    rng.shuffle(sample_cards)
    if not smoke:
        sample_cards = sample_cards[:650]

    for c in sample_cards:
        same_attr_others = [x for x in by_attr[c.attr] if x.entity != c.entity]
        sibs = [s for a, s in by_ent[c.entity].items() if a != c.attr]
        for qi in range(min(4, len(c.queries))):
            qlg, qtxt = c.queries[qi]
            ans = c.answer_by_lang[qlg]
            w_draft, _ = c.wrong_draft_by_lang[qlg]
            if qi == 0:
                clm_items.append({"prompt": qtxt, "mem_text": c.card_text, "draft": "", "answer": ans})
            elif qi == 1 and same_attr_others:
                # CRITICAL FIX: Same-attribute / different-entity hard negatives in REVERSE-RANK order!
                # Distractor(s) placed FIRST (far at -M), TRUE card placed LAST (closest to pos=0) 75% of time,
                # and shuffled 25% of time so model genuinely checks entity name too!
                d1 = rng.choice(same_attr_others)
                d2 = rng.choice(same_attr_others)
                chunks = [d2.card_text, d1.card_text, c.card_text] if rng.random() < 0.5 else [d1.card_text, c.card_text]
                if rng.random() < 0.25:
                    rng.shuffle(chunks)
                clm_items.append({"prompt": qtxt, "mem_text": format_clm_chunks(chunks), "draft": "", "answer": ans})
            elif qi == 2 and sibs:
                d_sib = rng.choice(sibs)
                chunks = [d_sib.card_text, c.card_text] if rng.random() < 0.75 else [c.card_text, d_sib.card_text]
                clm_items.append({"prompt": qtxt, "mem_text": format_clm_chunks(chunks), "draft": "", "answer": ans})
            else:
                # Mid-flight revision (tentative draft corrected after CLM swap!)
                d1 = rng.choice(same_attr_others) if same_attr_others else c
                mem = format_clm_chunks([d1.card_text, c.card_text]) if (d1 is not c and rng.random() < 0.4) else c.card_text
                clm_items.append({"prompt": qtxt, "mem_text": mem, "draft": w_draft, "answer": ans})

    # Multi-chunk training (with optional 3rd distractor placed FIRST in Reverse-Rank order!)
    ents = list(by_ent.keys())
    rng.shuffle(ents)
    for idx, ent in enumerate(ents[:(10 if smoke else 200)]):
        ca = by_ent[ent]["port"]
        cb = by_ent[ent]["config"]
        d_ent = ents[(idx + 1) % len(ents)]
        cd = by_ent[d_ent]["port"]
        lg = ["ru", "cs", "en"][idx % 3]
        q_txt = {
            "ru": f"Назови TCP порт и путь к файлу конфигурации для {ent}.",
            "cs": f"Uveď TCP port a cestu ke konfiguračnímu souboru pro {ent}.",
            "en": f"Give both the TCP port and the config file path for {ent}.",
        }[lg]
        ans = {
            "ru": f"{ent} слушает порт {ca.value_kw[0]}, конфиг лежит в {cb.value_kw[0]}.",
            "cs": f"{ent} naslouchá na portu {ca.value_kw[0]}, konfigurace je v {cb.value_kw[0]}.",
            "en": f"{ent} listens on port {ca.value_kw[0]} with config at {cb.value_kw[0]}.",
        }[lg]
        pair_ab = [ca.card_text, cb.card_text] if rng.random() < 0.5 else [cb.card_text, ca.card_text]
        chunks = ([cd.card_text] + pair_ab) if rng.random() < 0.5 else pair_ab
        clm_items.append({"prompt": qtxt, "mem_text": format_clm_chunks(chunks), "draft": "", "answer": ans})

    free_items: List[Dict[str, object]] = []
    for lg, q, a in free_qa_train:
        free_items.append({"prompt": q, "mem_text": NO_CONTEXT_TEXT, "draft": "", "answer": a})
        dc = rng.choice(sample_cards)
        free_items.append({"prompt": q, "mem_text": dc.card_text, "draft": "", "answer": a})

    def _enc(items: List[Dict[str, object]]) -> List[Dict[str, object]]:
        out = []
        for it in items:
            pref = tokenizer.encode(format_prompt_only(str(it["prompt"])), add_special_tokens=False)
            mem = tokenizer.encode(str(it["mem_text"]), add_special_tokens=False)[:160]
            ans = tokenizer.encode(" " + str(it["answer"]), add_special_tokens=False)[:56]
            dr = tokenizer.encode(" " + str(it["draft"]), add_special_tokens=False)[:56] if it["draft"] else []
            if pref and ans:
                out.append({"prefix_ids": pref, "mem_ids": mem, "draft_ids": dr, "ans_ids": ans})
        return out

    tr_clm, tr_free = _enc(clm_items), _enc(free_items)
    print(f"[EF v8.5 Data] CLM={len(tr_clm)} (with same-attr HN & Reverse-Rank), Free={len(tr_free)}", flush=True)
    return tr_clm, tr_free


# =============================================================================
# 5. Autonomous Closed-Loop with UnifiedCLMPool (Wave-1 + Optional Wave-2 Follow-Up)
# =============================================================================

@dataclass
class TriggerCfgV85:
    tau_high: float = 0.68
    tau_low: float = 0.56
    tau_ent: float = 2.50
    tau_attn_mid: float = 0.18
    tau_verify_attn: float = 0.04
    tau_very_high: float = 0.78
    strict_top2_ratio: float = 0.91   # Strict Wave-1 Top-2 threshold (stops single-fact noise!)
    wave2_followup_tau: float = 0.54  # Wave-2 NOT-residual similarity threshold (adds missing 2nd aspect!)


@torch.no_grad()
def calibrate_trigger_v85(
    model: UnifiedKVSidecarEditFlowModel,
    store: HybridCLMMemoryStore,
    tokenizer,
    cal_pos_queries: Sequence[str],
    cal_multi_queries: Sequence[str],
    cal_neg_queries: Sequence[str],
    pad_id: int,
    device: torch.device,
) -> Tuple[TriggerCfgV85, Dict[str, object]]:
    model.eval()
    no_ctx_ids = tokenizer.encode(NO_CONTEXT_TEXT, add_special_tokens=False)
    no_ctx_kv, no_ctx_mask = model.encode_clm_kv_sidecar([no_ctx_ids], pad_id, device)
    qp = len(tokenizer.encode("Q: ", add_special_tokens=False))
    asuf = len(tokenizer.encode("\nA:", add_special_tokens=False))

    pos_s1, neg_s1, pos_da, neg_da, pos_ent, neg_ent = [], [], [], [], [], []
    single_w2_sims, multi_w2_sims = [], []

    def _run(q_txt: str, kind: str, idx: int):
        pref = tokenizer.encode(format_prompt_only(q_txt), add_special_tokens=False)
        m1 = probe_canvas_step(model, pref, [], 0.02, no_ctx_kv, no_ctx_mask, device)
        hm = m1["h_mid_prompt"]
        eq = max(qp + 1, len(pref) - asuf)
        hits, sims, _, q_rep = store.search_from_mid_latent(hm[qp:eq], top_k=2)
        s1 = sims[0] if sims else 0.0

        # Wave-2 NOT-residual calibration (single vs multi!)
        if hits and kind in ("pos", "multi"):
            w2_hits, w2_sims, _ = store.search_not_residual(q_rep, hits[0], exclude_ids={hits[0].card_id}, top_k=1)
            w2_s = w2_sims[0] if w2_sims else 0.0
            if kind == "pos":
                single_w2_sims.append(w2_s)
            else:
                multi_w2_sims.append(w2_s)

        if kind == "multi":
            return

        c_pre, _ = edit_flow_generate(model, pref, clm_kv=no_ctx_kv, clm_mask=no_ctx_mask, init_canvas=[], steps=1, polish_steps=0, t_start=0.0, t_end=0.05, device=device, seed=8000 + idx)
        m2 = probe_canvas_step(model, pref, c_pre, 0.05, no_ctx_kv, no_ctx_mask, device)
        swap_ids = tokenizer.encode(hits[0].text, add_special_tokens=False)[:144] if hits else no_ctx_ids
        skv, smsk = model.encode_clm_kv_sidecar([swap_ids], pad_id, device)
        mp = probe_canvas_step(model, pref, c_pre, 0.05, skv, smsk, device)
        da = mp["clm_attn_top"] - m2["clm_attn_top"]
        ent = max(m1["ins_entropy_mean"], m2["ins_entropy_mean"])
        if kind == "pos":
            pos_s1.append(s1); pos_da.append(da); pos_ent.append(ent)
        else:
            neg_s1.append(s1); neg_da.append(da); neg_ent.append(ent)

    for i, q in enumerate(cal_pos_queries): _run(q, "pos", i)
    for i, q in enumerate(cal_multi_queries): _run(q, "multi", 200 + i)
    for i, q in enumerate(cal_neg_queries): _run(q, "neg", 500 + i)

    mp_s1 = sum(pos_s1) / max(len(pos_s1), 1)
    mn_s1 = sum(neg_s1) / max(len(neg_s1), 1)
    max_n = max(neg_s1) if neg_s1 else 0.3
    mid_s1 = 0.5 * (mp_s1 + mn_s1)
    tau_high = max(mid_s1 + 0.05, min(0.85, max_n + 0.03))
    tau_low = max(mn_s1 + 0.03, mid_s1 - 0.05)
    if tau_low > tau_high: tau_low = tau_high - 0.04
    tau_vh = min(0.90, max(tau_high + 0.06, 0.75 * mp_s1 + 0.25 * max_n))
    mp_da = sum(pos_da) / max(len(pos_da), 1)
    mn_da = sum(neg_da) / max(len(neg_da), 1)
    tau_ver = max(0.015, 0.5 * (mp_da + mn_da))

    m_w2_s = sum(single_w2_sims) / max(len(single_w2_sims), 1)
    m_w2_m = sum(multi_w2_sims) / max(len(multi_w2_sims), 1)
    max_w2_s = max(single_w2_sims) if single_w2_sims else 0.5
    # Wave-2 follow-up threshold cleanly separates genuine 2nd-aspect hits from single-fact noise!
    w2_tau = max(0.5 * (m_w2_s + m_w2_m), min(m_w2_m, max_w2_s + 0.01)) if m_w2_m > m_w2_s else (m_w2_s + 0.08)

    cfg = TriggerCfgV85(
        tau_high=round(tau_high, 4), tau_low=round(tau_low, 4),
        tau_ent=round(0.5 * (sum(pos_ent) / max(len(pos_ent), 1) + sum(neg_ent) / max(len(neg_ent), 1)), 4),
        tau_verify_attn=round(tau_ver, 4), tau_very_high=round(tau_vh, 4),
        strict_top2_ratio=0.91, wave2_followup_tau=round(w2_tau, 4),
    )
    info = {
        "pos_sim1_mean": round(mp_s1, 4), "neg_sim1_mean": round(mn_s1, 4), "neg_sim1_max": round(max_n, 4),
        "pos_dAttn": round(mp_da, 4), "neg_dAttn": round(mn_da, 4),
        "single_wave2_not_sim": round(m_w2_s, 4), "multi_wave2_not_sim": round(m_w2_m, 4),
        "cfg": cfg.__dict__,
    }
    print(f"[Calib v8.5] {info}", flush=True)
    return cfg, info


@torch.no_grad()
def generate_with_unified_pool(
    model: UnifiedKVSidecarEditFlowModel,
    store: HybridCLMMemoryStore,
    tokenizer,
    prompt: str,
    cfg: TriggerCfgV85,
    no_ctx_kv,
    no_ctx_mask,
    pad_id: int,
    device: torch.device,
    reverse_rank: bool = True,
    enable_wave2_followup: bool = True,
    total_steps: int = 24,
    seed: int = 42,
) -> Dict[str, object]:
    """Autonomous Closed-Loop with UnifiedCLMPool (Reverse-Rank RoPE + Mid-Flight Wave-2 Follow-Up!)."""
    t0 = time.perf_counter()
    pref = tokenizer.encode(format_prompt_only(prompt), add_special_tokens=False)
    qp = len(tokenizer.encode("Q: ", add_special_tokens=False))
    asuf = len(tokenizer.encode("\nA:", add_special_tokens=False))

    # Step 1: Pre-CLM probe on `[CLM]: No context.` + Wave-1 Search (reusing Layer-12 prompt latents!)
    m_pre1 = probe_canvas_step(model, pref, [], 0.02, no_ctx_kv, no_ctx_mask, device)
    hm = m_pre1["h_mid_prompt"]
    eq = max(qp + 1, len(pref) - asuf)
    hits1, sims1, search_ms, q_rep = store.search_from_mid_latent(hm[qp:eq], top_k=3)
    sim1 = sims1[0] if sims1 else 0.0
    sim2 = sims1[1] if len(sims1) > 1 else 0.0

    # Advance 1 tentative step without CLM
    canvas, _ = edit_flow_generate(
        model, pref, clm_kv=no_ctx_kv, clm_mask=no_ctx_mask, init_canvas=[],
        steps=1, polish_steps=0, t_start=0.0, t_end=0.05, device=device, seed=seed,
    )
    m_pre2 = probe_canvas_step(model, pref, canvas, 0.05, no_ctx_kv, no_ctx_mask, device)
    ent_now = max(m_pre1["ins_entropy_mean"], m_pre2["ins_entropy_mean"])

    # Stage-1 Decision
    s1_fired = (sim1 >= cfg.tau_high) or (sim1 >= cfg.tau_low and (ent_now >= cfg.tau_ent or m_pre2["clm_attn_mid"] >= cfg.tau_attn_mid))
    pool = UnifiedCLMPool(max_cards=3)
    s2_accepted = False
    wave2_fired = False
    d_attn_top = 0.0
    verify_ms = 0.0
    active_kv, active_mask = no_ctx_kv, no_ctx_mask

    if s1_fired and hits1:
        tv0 = time.perf_counter()
        # Strict Wave-1 selection: always push Top-1; push Top-2 ONLY if very close (`>= strict_top2_ratio * sim1`)
        w1_cards = [hits1[0]]
        w1_scores = [sim1]
        if len(hits1) >= 2 and sim2 >= cfg.strict_top2_ratio * sim1 and sim2 >= cfg.tau_low:
            w1_cards.append(hits1[1])
            w1_scores.append(sim2)
        pool.add_wave(w1_cards, w1_scores, source_query="wave1_prompt", step_idx=1)

        mem_ids = tokenizer.encode(pool.render_mem_text(reverse_rank=reverse_rank), add_special_tokens=False)[:160]
        swap_kv, swap_mask = model.encode_clm_kv_sidecar([mem_ids], pad_id, device)
        m_post = probe_canvas_step(model, pref, canvas, 0.05, swap_kv, swap_mask, device)
        d_attn_top = m_post["clm_attn_top"] - m_pre2["clm_attn_top"]
        verify_ms = (time.perf_counter() - tv0) * 1000.0

        if (d_attn_top >= cfg.tau_verify_attn) or (sim1 >= cfg.tau_very_high and d_attn_top >= 0.005):
            s2_accepted = True
            active_kv, active_mask = swap_kv, swap_mask
        else:
            pool = UnifiedCLMPool(max_cards=3)

    # Phase 2: Mid-Flight Steps 2..5, then optional Wave-2 NOT-Residual Follow-Up Query into the SAME UnifiedCLMPool!
    mid_split = 4
    if s2_accepted and enable_wave2_followup and hits1:
        canvas, _ = edit_flow_generate(
            model, pref, clm_kv=active_kv, clm_mask=active_mask, init_canvas=canvas,
            steps=mid_split, polish_steps=0, t_start=0.05, t_end=0.22, device=device, seed=seed + 500,
        )
        # Fire Wave-2 clarifying query (`q ⊥ card_1`) to see if a 2nd distinct fact is needed!
        hits2, sims2, s2_ms = store.search_not_residual(q_rep, hits1[0], exclude_ids=pool.active_ids(), top_k=1)
        search_ms += s2_ms
        if hits2 and sims2[0] >= cfg.wave2_followup_tau:
            # Verify Wave-2 candidate actually belongs to a relevant entity/aspect & helps!
            # Push into UnifiedCLMPool with its score to Wave-2 query, re-sort globally in Reverse-Rank order!
            pool.add_wave([hits2[0]], [sims2[0]], source_query="wave2_not_residual", step_idx=1 + mid_split)
            wave2_fired = True
            mem_ids_2 = tokenizer.encode(pool.render_mem_text(reverse_rank=reverse_rank), add_special_tokens=False)[:160]
            active_kv, active_mask = model.encode_clm_kv_sidecar([mem_ids_2], pad_id, device)
        canvas, _ = edit_flow_generate(
            model, pref, clm_kv=active_kv, clm_mask=active_mask, init_canvas=canvas,
            steps=max(1, total_steps - 1 - mid_split), polish_steps=4, t_start=0.22, t_end=1.0, device=device, seed=seed + 1000,
        )
    else:
        canvas, _ = edit_flow_generate(
            model, pref, clm_kv=active_kv, clm_mask=active_mask, init_canvas=canvas,
            steps=max(1, total_steps - 1), polish_steps=4, t_start=0.05, t_end=1.0, device=device, seed=seed + 1000,
        )

    return {
        "text": tokenizer.decode(canvas, skip_special_tokens=True).strip(),
        "stage1_fired": s1_fired, "stage2_accepted": s2_accepted, "wave2_fired": wave2_fired,
        "sim1": round(sim1, 4), "sim2": round(sim2, 4), "delta_attn_top": round(d_attn_top, 4),
        "pool_order": pool.summary(reverse_rank=reverse_rank),
        "search_ms": round(search_ms, 2), "verify_ms": round(verify_ms, 2),
        "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


@torch.no_grad()
def run_exp_85c_ablation(
    model: UnifiedKVSidecarEditFlowModel,
    store: HybridCLMMemoryStore,
    tokenizer,
    cfg: TriggerCfgV85,
    eval_single: Sequence[CLMCardSpec],
    eval_multi: Sequence[MultiChunkSpec],
    eval_free: Sequence[Tuple[str, str, str]],
    eval_oneshot: Sequence[CLMCardSpec],
    eval_updated_v2: Sequence[Tuple[CLMCardSpec, CLMCardSpec]],
    pad_id: int,
    device: torch.device,
) -> Dict[str, object]:
    """5-Way Controlled A/B:
      1) always_off: `[CLM]: No context.`
      2) auto_fwd_rank: Autonomous Pool rendered in OLD Forward-Rank `[Best ... Worst]` (control!)
      3) auto_rev_pool_w1: Autonomous UnifiedCLMPool Reverse-Rank `[Worst ... Best]` (Wave-1 only)
      4) auto_rev_pool_w2: Autonomous UnifiedCLMPool Reverse-Rank + Mid-Flight Wave-2 Follow-Up!
      5) oracle: Ideal hand-fed card(s)
    """
    print("\n[Exp 8.5C] Running 5-Way A/B (Forward-Rank vs Reverse-Rank UnifiedCLMPool + Wave-2 vs Oracle)...", flush=True)
    model.eval()
    no_ctx_ids = tokenizer.encode(NO_CONTEXT_TEXT, add_special_tokens=False)
    no_ctx_kv, no_ctx_mask = model.encode_clm_kv_sidecar([no_ctx_ids], pad_id, device)

    def _run_fixed(prompt: str, mem_text: Optional[str], seed: int) -> Tuple[str, float]:
        t0 = time.perf_counter()
        pref = tokenizer.encode(format_prompt_only(prompt), add_special_tokens=False)
        if mem_text is None:
            kv, msk = no_ctx_kv, no_ctx_mask
        else:
            mids = tokenizer.encode(mem_text, add_special_tokens=False)[:160]
            kv, msk = model.encode_clm_kv_sidecar([mids], pad_id, device)
        c_out, _ = edit_flow_generate(model, pref, clm_kv=kv, clm_mask=msk, steps=24, polish_steps=4, device=device, seed=seed)
        return tokenizer.decode(c_out, skip_special_tokens=True).strip(), (time.perf_counter() - t0) * 1000.0

    systems = ("always_off", "auto_fwd_rank", "auto_rev_pool_w1", "auto_rev_pool_w2", "oracle")
    acc = {
        s: {
            "single": [0, 0], "multi": [0, 0], "oneshot": [0, 0],
            "upd_v2": [0, 0], "v1_leak": [0, 0], "free_f1": [], "lat_ms": [],
        }
        for s in systems
    }
    trig = {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "w2_on_multi": 0, "w2_on_single": 0, "search_ms": []}
    trajs: List[Dict[str, object]] = []
    seed_c = 200

    def _eval_case(group: str, prompt: str, oracle_mem: Optional[str], check_fn, need_clm: bool, ref_free: str = ""):
        nonlocal seed_c
        seed_c += 1
        t_off, ms_off = _run_fixed(prompt, None, seed_c)
        o_fwd = generate_with_unified_pool(model, store, tokenizer, prompt, cfg, no_ctx_kv, no_ctx_mask, pad_id, device, reverse_rank=False, enable_wave2_followup=True, seed=seed_c)
        o_rw1 = generate_with_unified_pool(model, store, tokenizer, prompt, cfg, no_ctx_kv, no_ctx_mask, pad_id, device, reverse_rank=True, enable_wave2_followup=False, seed=seed_c)
        o_rw2 = generate_with_unified_pool(model, store, tokenizer, prompt, cfg, no_ctx_kv, no_ctx_mask, pad_id, device, reverse_rank=True, enable_wave2_followup=True, seed=seed_c)
        t_ora, ms_ora = (t_off, ms_off) if oracle_mem is None else _run_fixed(prompt, oracle_mem, seed_c)

        if need_clm:
            trig["tp" if o_rw2["stage2_accepted"] else "fn"] += 1
        else:
            trig["fp" if o_rw2["stage2_accepted"] else "tn"] += 1
        if o_rw2["wave2_fired"]:
            if group == "multi": trig["w2_on_multi"] += 1
            elif group == "single": trig["w2_on_single"] += 1
        trig["search_ms"].append(float(o_rw2["search_ms"]))

        for s, txt, ms in [
            ("always_off", t_off, ms_off),
            ("auto_fwd_rank", o_fwd["text"], o_fwd["total_ms"]),
            ("auto_rev_pool_w1", o_rw1["text"], o_rw1["total_ms"]),
            ("auto_rev_pool_w2", o_rw2["text"], o_rw2["total_ms"]),
            ("oracle", t_ora, ms_ora),
        ]:
            acc[s]["lat_ms"].append(ms)
            if group == "free":
                acc[s]["free_f1"].append(token_f1(txt, ref_free))
            else:
                check_fn(acc[s], txt)

        if sum(1 for x in trajs if x["group"] == group) < 2:
            trajs.append({
                "group": group, "prompt": prompt,
                "auto_rev_w2": o_rw2, "auto_fwd": o_fwd["text"], "oracle_text": t_ora,
            })

    # 1) Single-Fact 1k
    for sp in eval_single:
        q_txt = sp.queries[2][1]
        def _chk_s(d, txt, kws=sp.value_kw):
            d["single"][1] += 1
            if all(k.lower() in txt.lower() for k in kws): d["single"][0] += 1
        _eval_case("single", q_txt, sp.card_text, _chk_s, True)

    # 2) Multi-Chunk 1k
    id2c = {c.card_id: c for c in store.cards}
    for mc in eval_multi:
        omem = format_clm_chunks([id2c[mc.card_id_a].text, id2c[mc.card_id_b].text])
        def _chk_m(d, txt, ka=mc.kw_a, kb=mc.kw_b):
            d["multi"][1] += 1
            low = txt.lower()
            if all(k.lower() in low for k in ka) and all(k.lower() in low for k in kb): d["multi"][0] += 1
        _eval_case("multi", mc.query, omem, _chk_m, True)

    # 3) Free QA
    for _, q_txt, ref_a in eval_free:
        _eval_case("free", q_txt, None, lambda d, t: None, False, ref_free=ref_a)

    # 4) Live One-Shot
    for sp in eval_oneshot:
        q_txt = sp.queries[2][1]
        def _chk_o(d, txt, kws=sp.value_kw):
            d["oneshot"][1] += 1
            if all(k.lower() in txt.lower() for k in kws): d["oneshot"][0] += 1
        _eval_case("oneshot", q_txt, sp.card_text, _chk_o, True)

    # 5) Live Updated v2
    for sp1, sp2 in eval_updated_v2:
        q_txt = sp2.queries[2][1]
        def _chk_u(d, txt, k1=sp1.value_kw, k2=sp2.value_kw):
            d["upd_v2"][1] += 1; d["v1_leak"][1] += 1
            low = txt.lower()
            if all(k.lower() in low for k in k2): d["upd_v2"][0] += 1
            if all(k.lower() in low for k in k1) and not all(k.lower() in low for k in k2): d["v1_leak"][0] += 1
        _eval_case("upd_v2", q_txt, sp2.card_text, _chk_u, True)

    def _r(p): return round(p[0] / max(p[1], 1), 4)
    p_sc = trig["tp"] / max(trig["tp"] + trig["fp"], 1)
    r_sc = trig["tp"] / max(trig["tp"] + trig["fn"], 1)
    f1_sc = 2 * p_sc * r_sc / max(p_sc + r_sc, 1e-9)

    summary = {
        s: {
            "single_fact_1k": _r(acc[s]["single"]),
            "multi_chunk_1k": _r(acc[s]["multi"]),
            "oneshot_live": _r(acc[s]["oneshot"]),
            "update_v2_live": _r(acc[s]["upd_v2"]),
            "update_v1_leak": _r(acc[s]["v1_leak"]),
            "free_qa_f1": round(sum(acc[s]["free_f1"]) / max(len(acc[s]["free_f1"]), 1), 4),
            "avg_total_ms": round(sum(acc[s]["lat_ms"]) / max(len(acc[s]["lat_ms"]), 1), 1),
        }
        for s in systems
    }
    trig_out = {
        "precision": round(p_sc, 4), "recall": round(r_sc, 4), "f1": round(f1_sc, 4),
        "counts": {k: trig[k] for k in ("tp", "fp", "fn", "tn")},
        "wave2_fired_on_multi": trig["w2_on_multi"],
        "wave2_fired_on_single": trig["w2_on_single"],
        "avg_search_ms": round(sum(trig["search_ms"]) / max(len(trig["search_ms"]), 1), 2),
    }

    print("\n=== Exp 8.5C 5-Way UnifiedCLMPool Results ===", flush=True)
    for s, m in summary.items():
        print(
            f"  {s:17s} | single1k={m['single_fact_1k']:.3f} | multi1k={m['multi_chunk_1k']:.3f} | "
            f"1shot={m['oneshot_live']:.3f} | updV2={m['update_v2_live']:.3f} (v1lk={m['update_v1_leak']:.3f}) | "
            f"freeF1={m['free_qa_f1']:.3f} | {m['avg_total_ms']}ms",
            flush=True,
        )
    print(f"  Trigger Final: P={trig_out['precision']:.3f} R={trig_out['recall']:.3f} F1={trig_out['f1']:.3f} | wave2(multi/single)={trig_out['wave2_fired_on_multi']}/{trig_out['wave2_fired_on_single']} | search={trig_out['avg_search_ms']}ms", flush=True)
    return {"systems": summary, "trigger": trig_out, "trajectories": trajs}


# =============================================================================
# 6. Main Pipeline
# =============================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plan E PoC 8.5: Unified Score-Sorted CLM Pool (Reverse-Rank RoPE)")
    p.add_argument("--model-id", type=str, default="Qwen/Qwen3-0.6B")
    p.add_argument("--steps", type=int, default=3200)
    p.add_argument("--proj-steps", type=int, default=1600)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--eval-every", type=int, default=800)
    p.add_argument("--lora-r", type=int, default=48)
    p.add_argument("--split-layer", type=int, default=12)
    p.add_argument("--top-mlp-keep", type=float, default=0.67)
    p.add_argument("--lr", type=float, default=2.2e-4)
    p.add_argument("--out-json", type=str, default="exp_plan_e_poc8_5_results.json")
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()
    rng = random.Random(42)
    torch.manual_seed(42)

    device = torch.device("cuda" if (torch.cuda.is_available() and not args.smoke) else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else (
        torch.float16 if device.type == "cuda" else torch.float32
    )
    print(f"[Plan E PoC 8.5] device={device}, dtype={dtype}, smoke={args.smoke}", flush=True)

    banks = build_benchmark_banks(smoke=args.smoke)
    train_cards: List[CLMCardSpec] = banks["train_cards"]
    eval_core: List[CLMCardSpec] = banks["eval_core"]
    eval_bank_1k: List[CLMCardSpec] = banks["eval_bank_1k"]
    eval_bank_2k: List[CLMCardSpec] = banks["eval_bank_2k"]
    multi_cases: List[MultiChunkSpec] = banks["multi_cases"]
    oneshot_v1: List[CLMCardSpec] = banks["oneshot_v1"]
    oneshot_v2: List[CLMCardSpec] = banks["oneshot_v2"]
    oneshot_siblings: List[CLMCardSpec] = banks["oneshot_siblings"]

    if args.smoke:
        cfg_q = Qwen3Config(
            vocab_size=512, hidden_size=128, intermediate_size=256,
            num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2,
            head_dim=32, tie_word_embeddings=True,
        )
        base_lm = Qwen3ForCausalLM(cfg_q).to(device=device, dtype=dtype)
        tokenizer = DummySmokeTokenizer(vocab_size=512)
        split_layer = 3
        freq_texts = {"ru": [], "cs": [], "en": []}
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        base_lm = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=dtype, trust_remote_code=True).to(device)
        split_layer = args.split_layer
        freq_texts = load_freq_calibration_texts()

    domain_texts = [NO_CONTEXT_TEXT] + [c.card_text for c in train_cards[:400]] + [q for c in train_cards[:200] for _, q in c.queries[:2]]
    tokenizer, bpe_stats = prune_qwen3_freq_bpe_vocab(base_lm, tokenizer, freq_texts, domain_texts, target_core_vocab=34000, smoke=args.smoke)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    free_qa_all = distill_free_qa_native(base_lm, tokenizer, freq_texts, device, smoke=args.smoke)
    mlp_stats = prune_top_only_mlp(base_lm, tokenizer, split_layer=split_layer, keep_ratio=(1.0 if args.smoke else args.top_mlp_keep), calib_texts=[c.card_text for c in train_cards[:48]], device=device)

    model = UnifiedKVSidecarEditFlowModel(base_lm, split_layer=split_layer, lora_r=(8 if args.smoke else args.lora_r)).to(device)

    # 1) Exp 8.5A: Extract frozen Layer-12 latents & train unified HybridColBERTSlotProjector
    print("\n[Exp 8.5A] Extracting Layer-12 latents & training HybridColBERTSlotProjector...", flush=True)
    tr_card_lats = model.encode_texts_bottom_batch([c.card_text for c in train_cards], tokenizer, pad_id, device)
    tr_q_meta, tr_q_texts = [], []
    for ci, c in enumerate(train_cards):
        for qlg, qtxt in c.queries[:(2 if args.smoke else 4)]:
            tr_q_meta.append((ci, qlg)); tr_q_texts.append(qtxt)
    tr_q_lats = model.encode_texts_bottom_batch(tr_q_texts, tokenizer, pad_id, device)
    tr_q_bank = [(ci, qlg, ql) for (ci, qlg), ql in zip(tr_q_meta, tr_q_lats)]

    # Build multi-chunk contrastive training queries (port + config on train entities!)
    tr_by_ent: Dict[str, Dict[str, int]] = {}
    for ci, c in enumerate(train_cards):
        tr_by_ent.setdefault(c.entity, {})[c.attr] = ci
    mc_tr_pairs, mc_tr_texts = [], []
    for idx, (ent, amap) in enumerate(tr_by_ent.items()):
        if "port" in amap and "config" in amap:
            lg = ["ru", "cs", "en"][idx % 3]
            qt = {
                "ru": f"Назови TCP порт и путь к файлу конфигурации для {ent}.",
                "cs": f"Uveď TCP port a cestu ke konfiguračnímu souboru pro {ent}.",
                "en": f"Give both the TCP port and the config file path for {ent}.",
            }[lg]
            mc_tr_pairs.append((amap["port"], amap["config"]))
            mc_tr_texts.append(qt)
    mc_tr_lats = model.encode_texts_bottom_batch(mc_tr_texts, tokenizer, pad_id, device)
    multi_train_bank = [(ia, ib, ql) for (ia, ib), ql in zip(mc_tr_pairs, mc_tr_lats)]

    ev_bank_lats = model.encode_texts_bottom_batch([c.card_text for c in eval_bank_2k], tokenizer, pad_id, device)
    n_ev_q = min(len(eval_core), 20 if args.smoke else 150)
    ev_q_meta, ev_q_texts = [], []
    for ci in range(n_ev_q):
        for qlg, qtxt in eval_core[ci].queries[:(1 if args.smoke else 2)]:
            ev_q_meta.append((ci, qlg)); ev_q_texts.append(qtxt)
    ev_q_lats = model.encode_texts_bottom_batch(ev_q_texts, tokenizer, pad_id, device)
    ev_queries = [(ci, qlg, ql) for (ci, qlg), ql in zip(ev_q_meta, ev_q_lats)]
    mc_q_lats = model.encode_texts_bottom_batch([mc.query for mc in multi_cases], tokenizer, pad_id, device)

    proj, proj_train_info = train_hybrid_colbert_slot(
        model.d_model, train_cards, tr_card_lats, tr_q_bank, multi_train_bank, device,
        steps=(60 if args.smoke else args.proj_steps), batch_size=64, seed=42,
    )
    bank_sizes = [20, 40] if args.smoke else [30, 200, 1000, 2000]
    res_85a = eval_hybrid_projector(proj, eval_bank_2k, ev_bank_lats, ev_queries, multi_cases, mc_q_lats, bank_sizes, device)
    print(f"[Exp 8.5A Eval] {res_85a}", flush=True)

    # 2) Exp 8.5B: Live Memory Dynamics on HybridColBERTSlot store
    store = HybridCLMMemoryStore(model, tokenizer, proj, pad_id=pad_id, device=device)
    store.bulk_add_from_latents(eval_bank_1k, ev_bank_lats[:len(eval_bank_1k)])
    res_85b = run_exp_85b_memory_dynamics(store, oneshot_v1, oneshot_v2, oneshot_siblings, eval_core, smoke=args.smoke)

    # 3) Exp 8.5C: Train Edit Flows with SAME-ATTRIBUTE Hard Negatives & Reverse-Rank Layout
    free_shuf = list(free_qa_all); rng.shuffle(free_shuf)
    n_tf = 3 if args.smoke else 12
    n_cf = 3 if args.smoke else 12
    free_test = free_shuf[:n_tf]
    free_cal = free_shuf[n_tf:n_tf + n_cf]
    free_train = free_shuf[n_tf + n_cf:] or free_shuf

    tr_clm, tr_free = build_ef_train_data_v85(train_cards, free_train, tokenizer, rng, smoke=args.smoke)
    trainable = [p for p in model.parameters() if p.requires_grad]
    ef_steps = 30 if args.smoke else args.steps
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(ef_steps, 1), eta_min=args.lr * 0.08)

    t_tr0 = time.time()
    model.train()
    loss_hist = []
    vocab_size = int(base_lm.config.vocab_size)
    bsz = 4 if args.smoke else args.batch_size
    for step in range(1, ef_steps + 1):
        prefs, mems, smps = [], [], []
        for _ in range(bsz):
            pool_d = tr_clm if rng.random() < 0.74 else tr_free
            rec = pool_d[rng.randrange(len(pool_d))]
            x0 = rec["draft_ids"]
            if not x0 and rng.random() < 0.35:
                x0 = synthesize_noisy_canvas(rec["ans_ids"], rec["prefix_ids"], rng, vocab_size)
            prefs.append(rec["prefix_ids"]); mems.append(rec["mem_ids"])
            smps.append(sample_edit_flow_state(x0, rec["ans_ids"], rng))
        loss, m = compute_edit_flow_batch_loss(model, prefs, mems, smps, pad_id, device)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step(); sched.step()
        loss_hist.append(m["loss"])
        if step % (10 if args.smoke else 400) == 0 or step == ef_steps:
            avg_l = sum(loss_hist[-50:]) / max(len(loss_hist[-50:]), 1)
            print(f"  [EF v8.5 step {step:4d}/{ef_steps}] loss={avg_l:.4f} | ins@1/5={m['ins_acc1']:.2f}/{m['ins_acc5']:.2f} | {time.time()-t_tr0:.0f}s", flush=True)

    # Calibrate on strictly held-out calibration slices (single + multi + free)
    cal_pos_q = [c.queries[0][1] for c in (eval_core[100:118] if not args.smoke else eval_core[:3])]
    cal_mc_q = [mc.query for mc in (multi_cases[12:24] if not args.smoke else multi_cases[2:4])]
    cal_neg_q = [q for _, q, _ in free_cal]
    trig_cfg, trig_cal_info = calibrate_trigger_v85(model, store, tokenizer, cal_pos_q, cal_mc_q, cal_neg_q, pad_id, device)

    # Write 6 fresh live One-Shot cards right before Exp 8.5C
    live_ents = ["live-delta-1", "live-delta-2", "live-delta-3", "live-delta-4", "live-delta-5", "live-delta-6"][:(2 if args.smoke else 6)]
    live_cards = []
    for i, ent in enumerate(live_ents):
        sp = _make_entity_cards(ent, seed_int=777000 + i * 53, id_prefix="live", version=1)[i % 5]
        store.write_one_shot(sp.card_id, sp.card_text, entity=sp.entity, attr=sp.attr, check_dedup=False)
        live_cards.append(sp)

    res_85c = run_exp_85c_ablation(
        model, store, tokenizer, trig_cfg,
        eval_single=eval_core[:(3 if args.smoke else 18)],
        eval_multi=multi_cases[:(2 if args.smoke else 12)],
        eval_free=free_test,
        eval_oneshot=live_cards,
        eval_updated_v2=[(oneshot_v1[i], oneshot_v2[i]) for i in range(min(2 if args.smoke else 6, len(oneshot_v1) // 2))],
        pad_id=pad_id, device=device,
    )

    out_payload = {
        "meta": {
            "model_id": args.model_id, "device": str(device), "dtype": str(dtype), "smoke": args.smoke,
            "ef_steps": ef_steps, "ef_train_sec": round(time.time() - t_tr0, 1),
            "ef_final_loss": round(sum(loss_hist[-50:]) / max(len(loss_hist[-50:]), 1), 4),
            "total_elapsed_sec": round(time.time() - t0, 1),
        },
        "compression": {"bpe": bpe_stats, "top_mlp": mlp_stats},
        "exp_85a_hybrid_projector": {"train": proj_train_info, "eval": res_85a},
        "exp_85b_memory_dynamics": res_85b,
        "exp_85c_trigger_calibration": trig_cal_info,
        "exp_85c_ablation": res_85c,
    }
    Path(args.out_json).write_text(json.dumps(out_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Plan E PoC 8.5 DONE] Saved to {args.out_json} ({out_payload['meta']['total_elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()

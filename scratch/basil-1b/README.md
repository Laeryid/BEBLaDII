---
language:
- en
pipeline_tag: text-generation
tags:
- diffusion
- block-diffusion
- uniform-state-diffusion
- looped-transformer
- reasoning
- math
- code
---

<p align="center">
  <img src="assets/basil-banner.png" alt="Basil-1B: a reasoning diffusion language model trained from scratch in Basel" width="100%">
</p>

<p align="center">
  <a href="https://basil.rhinelab.ai"><img alt="Blog" src="https://img.shields.io/badge/Blog-basil.rhinelab.ai-2F7D10"></a>
  <a href="https://github.com/Rhine-AI-Lab/basil"><img alt="Inference code on GitHub" src="https://img.shields.io/badge/Code-Rhine--AI--Lab%2Fbasil-06512C"></a>
  <a href="https://huggingface.co/Rhine-AI/basil-1b-tsd"><img alt="Other checkpoint" src="https://img.shields.io/badge/%F0%9F%A4%97%20Also-basil--1b--tsd-F1E6C8"></a>
</p>

# Basil-1B

**Basil-1B** is a one-billion-parameter diffusion language model for mathematics and code, trained from scratch by [Rhine AI Lab](https://rhinelab.ai) at the University of Basel. This is the **base post-trained checkpoint** and the recommended default: **`49.71%` at `1,185 tok/s`** on one H200 (FP8 `gated_of`).

- **Trained from scratch** on about 89B tokens in about 1,900 GPU-hours, with no pretrained weights anywhere in its lineage.
- **Looped depth:** a 2-block prelude, a 5-block core reused up to 4 times and a 7-block coda, so each forward pass runs 29 blocks with 1B parameters.
- **Uniform-state block diffusion,** block size 32: each block starts as random tokens and is refined in parallel; earlier blocks stay fixed and are cached.
- **Level with Gemma-3-1B and LLaDA-8B** on GSM8K, MATH-500, MBPP and HumanEval, after training on at least 22× fewer tokens, and faster than every other diffusion model we measured.
- **Post-trained with our own methods:** RL with [GDSD](https://arxiv.org/abs/2605.29398), and [Temporal Self-Distillation (TSD)](https://arxiv.org/abs/2609.15177) for Basil-1B-TSD.

## Checkpoints

- **Basil-1B (base post-trained):** [`Rhine-AI/basil-1b`](https://huggingface.co/Rhine-AI/basil-1b)
  Reproduces the standard curve points: lossless BF16/FP8 (`49.97%` @ `749 tok/s`), `gated_of_nofree` (`49.78%` @ `1,111 tok/s`), and the recommended FP8 `gated_of` (`49.71%` @ `1,185 tok/s`).
- **Basil-1B-TSD (temporal self-distillation):** [`Rhine-AI/basil-1b-tsd`](https://huggingface.co/Rhine-AI/basil-1b-tsd)
  Reproduces peak-accuracy BF16 `prefix_eb` (`50.93%` @ `903 tok/s`) and the max-speed FP8 TSD points: `gated_of` (`48.68%` @ `1,318 tok/s`) and `self_of` (`47.10%` @ `1,459 tok/s`).

## Usage

```bash
git clone https://github.com/Rhine-AI-Lab/basil.git
cd basil
uv sync
# Recommended balanced point (49.71% @ 1,185 tok/s, FP8, 1x H200)
uv run basil-infer --ckpt Rhine-AI/basil-1b --mode gated_of --precision fp8

# Lossless speculative (49.97% FP8 @ 749 tok/s | 49.91% BF16 @ 651 tok/s)
uv run basil-infer --ckpt Rhine-AI/basil-1b --mode lossless --precision fp8

# Continuous batching (up to 13,460 tok/s FP8 at bs=64 on 1x H200)
uv run basil-infer --ckpt Rhine-AI/basil-1b --batch-size 8 --batched-mode eb_t030 --precision fp8
```

```python
from basil_infer import SigmaFastBlockEngine, generate, load_basil_checkpoint

inf = load_basil_checkpoint("Rhine-AI/basil-1b", device="cuda")   # auto-downloads from the Hub
engine = SigmaFastBlockEngine(inf, max_seq=4864, buckets=(1, 4, 8, 12), precision="fp8")
text, stats = generate(engine, "Solve 3x^2 - 7x + 2 = 0.", mode="gated_of")
print(f"{stats.tps:.1f} tok/s\n{text}")
```

`--precision bf16` works on any modern CUDA GPU; `--precision fp8` needs Hopper or Blackwell (SM90+). In *think* mode the model reasons inside `<think> … </think>` before answering; in *no-think* mode the assistant turn is pre-filled with an empty `<think></think>` block. Full options in the [GitHub repository](https://github.com/Rhine-AI-Lab/basil).

## Results

Full test splits: GSM8K (`1,319`), MATH-500 (`500`, `4k`), MBPP (`500`), HumanEval (`164`), `2,483` questions in all. Zero-shot, `1× H200`, `bs=1`. FP8 is static per-tensor `float8_e4m3fn` with `lm_head` kept in BF16.

| Operating point | `--mode` | `--precision` | GSM8K | MATH-500 | MBPP | HumanEval | **Avg** | **tok/s** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| One token per pass (reference) | `stepwise` | `bf16` | ~73% | ~46% | ~35% | ~45% | ~50.00% | ~330 |
| Speculative (lossless) | `lossless` | `bf16` | 72.7% | 44.2% | 36.4% | 46.3% | 49.91% | 651 |
| Speculative (lossless) | `lossless` | `fp8` | 73.5% | 46.0% | 35.2% | 45.1% | **49.97%** | 749 |
| Gated-OF (0 free) | `gated_of_nofree` | `fp8` | 72.0% | **47.8%** | 34.2% | 45.1% | 49.78% | 1,111 |
| **Gated-OF + free (recommended)** | `gated_of` | `fp8` | 71.6% | 47.6% | **37.0%** | 42.7% | **49.71%** | **1,185** |

The faster and peak-accuracy points come from [`Rhine-AI/basil-1b-tsd`](https://huggingface.co/Rhine-AI/basil-1b-tsd).

![Accuracy against decoding speed: Basil-1B is faster than every other diffusion model measured, at the accuracy of Gemma-3-1B and LLaDA-8B](assets/vs-models-speed-accuracy-light.png)

![Accuracy against training tokens: Basil-1B used 89B tokens, at least 22 times fewer than any model compared](assets/accuracy-vs-training-tokens-light.png)

![Speed against accuracy for Basil-1B's decoding modes, both checkpoints](assets/decoders-speed-accuracy-light.png)

### Compared with other models

- **Faster than every other diffusion model measured:** DiffusionGemma-26B (`1,171 tok/s`), LLaDA-2.1-mini (`840`), Uno-0.9B (`519`), FLARE-4B (`404–433`), Uno-7B (`324`), LLaDA-8B and LLaDA-1.5-8B (`148–164`), SDAR-1.7B (`154`) and Dream-7B (`96`).
- **Faster than every autoregressive model run without a separate draft model:** Qwen3-1.7B (`422–505`), Llama-3.2-1B (`888`). Llama-3.2-1B with an EAGLE-3 draft model was faster (`1,924 tok/s` at `36.5%`).
- **Accuracy:** level with Gemma-3-1B (`48.2%`), ahead of SmolLM2-1.7B (`36.1%`), Llama-3.2-1B (`34.5%`) and OLMo-2-1B (`32.5%`). Qwen3-1.7B, DeepSeek-R1-1.5B, MobileLLM-R1.5-950M, Uno-0.9B and the 4–26B diffusion models are more accurate, after training on at least 110× more data.

### Continuous batching (`1× H200`)

| Batch size | FP8 (BF16 `lm_head`) system / per request | BF16 system / per request |
| :---: | :---: | :---: |
| `bs = 1` | `1,292` / `1,292` tok/s | `1,073` / `1,073` tok/s |
| `bs = 8` | `7,261` / `908` tok/s | `6,457` / `807` tok/s |
| `bs = 32` | `11,880` / `371` tok/s | `10,275` / `321` tok/s |
| `bs = 64` | **`13,460`** / `210` tok/s | **`11,283`** / `176` tok/s |

## Model details

| | |
|---|---|
| Parameters | 1,000,251,648 |
| Type | Uniform-state block diffusion, block size 32 |
| Backbone | Looped diffusion transformer: 14 blocks (2-block prelude, 5-block core, 7-block coda), width 2048, 32 heads, loophole self-conditioning. The core is looped 1–4 times in training and 4 times at inference, so a forward pass runs 29 blocks |
| Context | 4,096 tokens in pre-training, 16,384 in fine-tuning |
| Tokenizer | In-house byte-level BPE, 65,536 entries, single-digit numbers |
| Training tokens | ≈89B, from random initialisation |
| Compute | ≈1,900 GPU-hours (≈1,500 pre-training and fine-tuning on 8× H200, ≈410 RL), ≈2 × 10²¹ FLOPs |

## Training

1. **Pre-training:** one pass over 43B tokens of synthetic mathematics textbooks, web text and code (NVIDIA Nemotron sources).
2. **Supervised fine-tuning:** a 26-source reasoning mixture (mathematics, STEM, code, general reasoning), with both "think" and "no-think" examples.
3. **Verified distillation soup:** LoRA-128 adapters trained on 40,400 verified solutions, averaged into one model.
4. **Domain reinforcement learning, in parallel:** Clipped-GDSD experts on mathematics (32× GH200), code and STEM (6× H200); 280 RL steps and about 410 GPU-hours in all.
5. **Orthogonal merge** of the domain experts into one model with Task-Singular-Vector Merging (TSVM).

## Limitations

- Basil-1B knows little outside mathematics and code: on GPQA-Diamond it scores 26–31%, a little above chance (25%).
- It was trained on English only.
- Decoding is not deterministic across batch layouts, because each block's starting noise depends on batch order. Report results over several seeds.
- No safety evaluation has been done.

## Citation

```bibtex
@misc{basil2026,
  title  = {Basil 1B: Building a Reasoning Diffusion Language Model with Resource-Efficient Training},
  author = {[Authors]},
  year   = {2026},
  url    = {[LINK]}
}
```

## Acknowledgements

Basil-1B was built at [Rhine AI Lab](https://rhinelab.ai), University of Basel. This work was supported in part by a research gift from [Macroscopic Ventures](https://macroscopic.org).

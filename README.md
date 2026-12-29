# SmolVLM-256M CPU optimisation

Made SmolVLM-256M-Instruct **1.8× faster end to end** on a 4-core AMD Ryzen 3 7320U — CPU
only, no GPU — with **generated tokens identical to the baseline on all five test cases**.
Peak memory fell from 3,127 MB to 2,419 MB, and decode from about 123 ms per token to about
54 ms.

Ten optimisations, each measured and checked separately, including a hand-written AVX2
BF16 matrix-vector kernel for the decode path.

---

## Contents

- [What this repository is](#what-this-repository-is)
- [The model](#the-model)
- [Results](#results)
- [Where the time went](#where-the-time-went)
- [What was changed](#what-was-changed)
- [Checked and rejected](#checked-and-rejected)
- [How correctness was checked](#how-correctness-was-checked)
- [Quick start](#quick-start)
- [Full setup](#full-setup)
- [The test set](#the-test-set)
- [Script reference](#script-reference)
- [Reproducing the headline numbers](#reproducing-the-headline-numbers)
- [Benchmarking conditions](#benchmarking-conditions)
- [Limitations](#limitations)
- [Repository layout](#repository-layout)
- [Credits](#credits)

---

## What this repository is

SmolVLM-256M-Instruct is a small vision-language model: an image and a question go in, a
text answer comes out. On a laptop CPU with no GPU, the stock model takes about 66 seconds
to answer a question about one photograph. That is too slow to be useful.

This repository contains my work making it roughly twice as fast on the same hardware,
**without changing what it produces** — the generated token IDs are identical to the
baseline on every test case.

**Model:** https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct

Everything in `scripts/` is my own work. The model weights are not included.

---

## The model

Three parts, which matter because the time is not spread evenly between them:

| Part | What it does | Share of runtime |
|---|---|---|
| **Vision encoder** (SigLIP, 12 layers) | Splits the image into tiles and turns each into patch features | **75–87%** |
| **Connector** | Maps vision features into the language model's space | small |
| **Language model** (30 decoder layers) | Prefill over the prompt, then one token at a time | 13–25% |


### Pipeline

```mermaid
flowchart TD
    IMG["Input image"]
    PROC["Image processor<br/>longest side to 2048, split into tiles"]
    TILES["5 to 17 tiles<br/>depending on aspect ratio"]

    subgraph VISION["Vision encoder - SigLIP, 12 layers - 75 to 87 percent of runtime"]
        ATT["Attention<br/>scale folded, SDPA, shared compiled layer"]
        MLP["MLP<br/>fc1, GELU, fc2"]
    end

    CONN["Connector<br/>vision features to language space"]
    Q["Question text"]

    subgraph LM["Language model - 30 decoder layers"]
        PRE["Prefill<br/>causal SDPA, grouped KV heads"]
        DEC["Decode, one token at a time<br/>static KV cache, grouped-query attention,<br/>fused projections, AVX2 BF16 kernel"]
    end

    ANS["Answer text"]

    IMG --> PROC --> TILES --> ATT --> MLP --> CONN
    CONN --> PRE
    Q --> PRE
    PRE --> DEC --> ANS
```

Tile count is the single biggest cost driver, and it depends on aspect ratio rather than
image size, because the processor always resizes the longest side to 2048 pixels.

The image processor always resizes the longest side to 2048 pixels, so **tile count depends
on aspect ratio, not on the original size**. A 1600×1067 photo becomes 13 tiles and 832
image tokens. A 3024×3024 square becomes 17 tiles. A wide banner becomes 5. Each tile costs
about 3.4 to 4.0 seconds in the baseline, which is why the vision encoder dominates.

---

## Results

Median of 3 runs, 64 new tokens, 4 threads, swap at zero:

| Case | Baseline total | Optimised total | Speed-up | Vision before → after | Peak MB before → after |
|---|---|---|---|---|---|
| Photo, landscape (13 tiles) | 65.7 s | 36.4 s | 1.80× | 51.7 → 30.2 s | 3127 → 2419 |
| Document page (13 tiles) | 61.3 s | 34.1 s | 1.80× | 51.3 → 30.2 s | 3184 → 2447 |
| Bar chart (9 tiles) | 40.0 s | 21.9 s | 1.82× | 34.0 → 19.8 s | 2903 → 2635 |
| Banner (5 tiles) | 22.8 s | 12.7 s | 1.80× | 17.1 → 10.6 s | 2310 → 2345 |
| Photo, square (17 tiles) | 72.5 s | 42.1 s | 1.72× | 63.1 → 37.7 s | 3768 → 2695 |

**Generated token IDs match the baseline exactly in every case.**

Decode improved from about 123 ms per token to about 50–54 ms.

### Progress by stage

| Stage | Landscape case, total |
|---|---|
| Baseline | 65.7 s |
| After vision SDPA | 42.7 s |
| After shared compiled vision layer | 39.5 s |
| After decoder kernel work | 35.9 s |
| Final (lean BF16 weights, SDPA prefill) | 36.4 s |

Every intermediate benchmark is in `results/`.

---

## Where the time went

Profiling the baseline showed something that changed the whole approach.

Within one vision encoder layer, the four linear stages — QKV, output projection, and the
two MLP projections — already ran at **82 to 102 GFLOP/s**, against a measured machine
ceiling of 84 GFLOP/s for a 2048×2048 FP32 matrix multiply. The matrix multiplications were
already at the limit of the hardware.

The waste was elsewhere. One layer over 13 tiles, by stage:

| Stage | Time | Share |
|---|---|---|
| Attention scores and the 1/8 scale | 0.963 s | 22.4% |
| fc2 | 0.683 s | 15.9% |
| fc1 | 0.613 s | 14.3% |
| QKV projections | 0.531 s | 12.4% |
| Weighted sum | 0.347 s | 8.1% |
| Softmax | 0.330 s | 7.7% |
| Output projection | 0.191 s | 4.4% |
| GELU | 0.126 s | 2.9% |
| Everything else | ~0.18 s | 4% |

The attention core — scores, scale, softmax, weighted sum — was 38% of the layer and ran at
only about 25 GFLOP/s. It also needed about 650 MB for a single score tensor at 13 tiles.

**So the work targets attention and memory traffic, not the matrix multiplications.**

---

## What was changed

### Vision encoder

1. **Folded the 1/8 attention scale into the query projection weights.** Exact, because the
   scale is a power of two. 3.92 s → 3.59 s for one layer.
2. **Replaced eager attention with PyTorch SDPA.** Peak extra memory per layer fell about
   4× (1,482 MB → 351 MB) and the attention core went from 1.353 s to 0.417 s.
3. **Compiled one shared layer function** with weights passed as arguments, so all 12 layers
   reuse a single compiled graph instead of compiling 12 times. One layer: ~4.3 s original →
   ~2.2 s.

### Decoder

4. **Static pre-allocated KV cache.** The original concatenated the cache on every decode
   step, copying the whole thing each time. 0.181 ms → 0.025 ms per layer per step.
5. **Grouped-query attention without `repeat_kv`**, which had been expanding the cache to 9
   heads on every step. Attention 1.016 ms → 0.235 ms per layer per step.
6. **Fused QKV and fused gate/up projections.**
7. **A hand-written AVX2 + FMA BF16 matrix-vector kernel**, built with
   `torch.utils.cpp_extension`, with BF16 weights widened by a 16-bit shift, 4 accumulators,
   and rows split with `at::parallel_for`. It reaches 32–35 GB/s. All decoder weights have
   zero low 16 bits, so BF16 storage is lossless here. Per-token decode for one layer:
   2.743 ms → 1.406 ms.
8. **Lean weights** — only the BF16 copies kept, converted to FP32 on the fly during
   prefill, with causal SDPA and grouped KV heads for prefill. Prefill for one layer over
   876 tokens: 111.9 ms → 84.5 ms.

Decode for 30 layers went from about 96–125 ms per token to about 42 ms in isolation, and
about 50–54 ms in the full model.

---

## Checked and rejected

Recorded because knowing what *not* to do is part of the result.

- **A hand-written C++ attention kernel for the vision encoder.** SDPA's attention core
  already runs at roughly 100 GFLOP/s, at the machine ceiling. A custom kernel would have
  been educational, not useful. The C++ work went to decode instead, where there was a real
  gap between measured speed and the memory-bandwidth floor.
- **Optimising the image processor.** It appeared to take 3.97 s. Profiled on a machine that
  was not swapping, it takes about 0.5 s — PIL resize 0.13 s, numpy conversions 0.09 s,
  normalise 0.06 s. The original figure was a swapping artefact. Not touched.
- **MLP chunking.** Gave 3–4% with ranges that overlapped the baseline across repeated runs.
  Kept at 1024-token chunks as the only consistently positive variant, then dropped once the
  layer was compiled.
- **Flush-denormals-to-zero.** No measurable difference. Ruled out.

---

## How correctness was checked

Three levels, because a fast model that answers differently is not an optimisation.

1. **Module references.** Inputs and outputs of 13 modules captured from the baseline and
   stored, then every rebuilt module compared against them.
2. **Per-step comparison.** Exact steps — the scale fold, fused projections, the static
   cache — are bit-identical. Non-exact steps (SDPA, `torch.compile`, the BF16 kernel) have
   relative error between 1e-7 and 7e-7, verified as FP32 rounding on large activations
   rather than a real difference.
3. **End-to-end token match.** Every benchmark compares generated token IDs against the
   stored baseline. All five cases match on every variant reported here.

---

## Quick start

```bash
conda activate smolvlm_optimization
cd scripts

# Confirm the model loads and runs
python first_run_check.py

# Baseline, then the final optimised model
python benchmark_model.py --variant baseline
python benchmark_model.py --variant final_optimized
```

Each benchmark writes to `results/benchmark_<variant>.json` and compares tokens against the
stored baseline.

---

## Full setup

```bash
conda create -n smolvlm_optimization python=3.11 -y
conda activate smolvlm_optimization

pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu
pip install transformers==5.22.1 pillow numpy psutil

huggingface-cli download HuggingFaceTB/SmolVLM-256M-Instruct \
    --local-dir model_files --exclude "onnx/*"
```

Exact versions are in `smolvlm_requirements_locked.txt`.

**One trap.** The BF16 kernel is compiled at runtime by `torch.utils.cpp_extension` and
needs a compiler that accepts `-std=c++20`. On Ubuntu 20.04 the system g++ (gcc 9) does
not. Install a newer one from conda-forge:

```bash
conda install -c conda-forge gxx_linux-64=13 gcc_linux-64=13 libstdcxx-ng
```

Then make sure Python loads conda's `libstdc++` rather than the system one, or the compiled
extension fails with a `GLIBCXX_3.4.32` error:

```bash
conda env config vars set LD_PRELOAD=$CONDA_PREFIX/lib/libstdc++.so.6
conda deactivate && conda activate smolvlm_optimization
```

---

## The test set

Five cases, chosen so tile count varies from 5 to 17, built by `scripts/prepare_test_set.py`:

| Case | Source | Size | Tiles | Input tokens |
|---|---|---|---|---|
| `photo_landscape` | photograph | 1600×1067 | 13 | 876 |
| `document_portrait` | generated page | 768×1024 | 13 | 879 |
| `bar_chart` | generated chart | 1024×512 | 9 | 612 |
| `banner_panorama` | wide crop | 1600×400 | 5 | 347 |
| `photo_square` | square crop | 3024×3024 | 17 | 1142 |

The square case is the worst case for memory: peak 3.77 GB in the baseline, which still fits
in a 4.8 GB machine.

---

## Script reference

### Setup and profiling

| Script | What it does |
|---|---|
| `first_run_check.py` | Confirms the model loads and produces output |
| `prepare_test_set.py` | Builds the five test images and `test_set.json` |
| `stage_timing_check.py` | Forward-hook timers per stage |
| `vision_encoder_profile.py` | `torch.profiler` on the vision encoder |
| `processor_profile.py` | Times the image processor, with cProfile |
| `stability_and_denormal_check.py` | Run-to-run variance and the denormal check |
| `inspect_weight_names.py` | Lists weight tensor names from the safetensors file |

### References and correctness

| Script | What it does |
|---|---|
| `capture_module_references.py` | Saves inputs and outputs of 13 modules from the baseline |
| `siglip_layer_rebuild_check.py` | Hand-built vision layer checked bit-for-bit against the original |
| `decoder_layer_rebuild_check.py` | Same for a decoder layer, prefill and decode |
| `integration_check_vision_layers.py` | All 12 vision layers replaced, token match across the test set |

### Vision encoder optimisation

| Script | What it does |
|---|---|
| `siglip_layer_common.py` | Weight loader, overridable layer, correctness check, timing, logging |
| `siglip_step_01_fold_attention_scale.py` | Folds 1/8 into the query weights |
| `siglip_step_02_blocked_attention.py` | Blocked attention and PyTorch SDPA |
| `siglip_step_02_relative_error_check.py` | Confirms SDPA differences are FP32 rounding |
| `siglip_step_03_projection_and_mlp.py` | Fused QKV and MLP chunking |
| `siglip_step_04_shared_compiled_layer.py` | One compiled layer function shared by all 12 |
| `siglip_optimized_layers.py` | The final vision layer used by the full model |

### Decoder optimisation

| Script | What it does |
|---|---|
| `decoder_layer_common.py` | Hand-built decoder layer with overridable parts |
| `decoder_step_05_cache_and_grouped_attention.py` | Static KV cache and grouped-query attention |
| `decoder_step_06_fused_projections.py` | Fused QKV and gate/up |
| `decoder_step_07_bfloat16_kernel.py` | The AVX2 BF16 kernel against PyTorch |
| `decoder_step_09_lean_weights_and_prefill.py` | BF16-only weights and causal SDPA prefill |
| `bfloat16_kernel.py` | The kernel itself — AVX2 + FMA GEMV via `cpp_extension` |
| `decoder_optimized_layers.py` | The final decoder layers used by the full model |

### Benchmarking

| Script | What it does |
|---|---|
| `baseline_benchmark.py` | First baseline, per-stage timers and peak memory |
| `benchmark_model.py` | **The benchmark harness.** Variant registry, warm-up, median of 3, token comparison, writes JSON |

---

## Reproducing the headline numbers

```bash
conda activate smolvlm_optimization
cd scripts

# Build the test set
python prepare_test_set.py

# Capture the golden reference (token IDs and module inputs/outputs)
python capture_module_references.py

# Baseline  (about 20-30 minutes)
python benchmark_model.py --variant baseline

# Final optimised model
python benchmark_model.py --variant final_optimized
```

Check `free -h` shows swap near zero before each run.

---

## Benchmarking conditions

These matter more than usual here, because early measurements in this project were wrong by
about 4.5× purely from memory swapping:

- Other applications closed, including the editor; run from a plain terminal
- `free -h` checked before each run, swap at or near zero
- Laptop plugged in, on the highest performance profile
- Warm-up run per case, then median of 3
- Token IDs compared against the stored baseline on every run

**Hardware:** AMD Ryzen 3 7320U, 4 cores / 8 threads, AVX2 but no AVX-512, no VNNI, no
native BF16. WSL2 Ubuntu 20.04 with 5 GB RAM. Measured ceilings: 84.3 GFLOP/s for FP32
matrix multiply at 4 threads, about 11 GB/s effective memory bandwidth.

---

## Limitations

- CPU only, batch size 1, FP32 baseline with greedy decoding.
- A later re-run of the baseline with the same harness was noisy on the heavy cases
  (landscape came out at 89 / 67 / 95 s against a clean 65.7 s), probably from host-side
  memory pressure. The reported "before" numbers are the clean baseline run; the noisy
  re-run is kept in `results/` as a measurement check.
- Decode-per-token figures for the chart and document cases are unreliable, because those
  answers are only a few tokens long.
- No quality evaluation beyond token match. The optimised model produces identical output,
  so the model's own accuracy is unchanged and untested.
- The vision encoder is now close to the machine's compute ceiling. Further gains need lower
  precision or fewer image tiles, not better code.
- Results come from a single machine.

---

## Repository layout

```
scripts/   step scripts, optimised layers, the BF16 kernel, the benchmark harness
results/   benchmark JSONs per variant, the full optimisation log, profiles
```

---

## Credits

SmolVLM-256M-Instruct is released by Hugging Face. This repository contains only my
optimisation and measurement work and does not redistribute the model weights.

---

Pujari Sai Nithin 
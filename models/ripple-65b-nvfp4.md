# Ripple 65B Preview NVFP4
Tested 2026-11 on llama.cpp b12238. Config: `model.conf` (or its git history once another model is current).

## Model
`prithivMLmods/Ripple-65B-Preview-NVFP4-GB202-GGUF`, single file, 57.2gb. Ricursive Intelligence, Apache-2.0.
**Dense** 65B, 80 layers (4 SWA-1024 + 1 global NoPE per 5), hidden 5120, ffn 40960, 80 q / 8 kv heads.
Arch `ricursive` needs llama.cpp ≥ b12167 (PR #31692). No patch: b12238's generic pass loads the
NVFP4 `.scale` / `.input_scale` tensors and the ricursive graph uses `ffn_*_s`.

Tensor types: FFN gate/up/down **NVFP4** (~0.35gb/layer); attention q/k/v/o/gate, embd, output **BF16**
(~0.34gb/layer, ~27gb total — modelopt left `self_attn` unquantized). ~0.69gb per layer.

KV is small: only the 16 global layers keep full context (64kb/token f16 → 2gb at 32k); SWA layers 1024 tokens.

## Fit
57gb > 32gb VRAM, and dense means every token reads every layer. Partial offload by whole layers
(`--n-gpu-layers`, overrides start.sh's 999). Expected decode ≈ RAM bytes / RAM bandwidth.
Smaller alternative that fits VRAM fully: `AtomicChat/Ripple-65B-Preview-GGUF` `AD-IQ3_XXS` (28gb).

## Download
xet stalled twice at ~13-16gb and restarted from zero; `HF_HUB_DISABLE_XET` is refused for files this
size. single-stream curl fell from ~30 to ~2MB/s; `./download-aria2.sh` (16 parallel ranges, resumable)
did ~290MiB/s, sha256 matches the hub's `x-linked-etag`.

## Measured (2026-11-09, b12238, ctx 32k, f16 KV)
Prefill tok/s by prompt size, 1 run each (`tune.sh`). Decode precise only where noted (bench.sh rounds).
| variant | 0.6k | 4.6k | 18k | decode | VRAM |
|---|---|---|---|---|---|
| ngl 41 / ub 1024 | 283 | 512 | 549 | ~2 | 30.2gb |
| ngl 38 / ub 2048 | 265 | 675 | 715 | 2.15 | 29.5gb |
| ngl 36 / ub 4096 | 254 | 799 | 1059 | ~2 | 30.4gb |
| **ngl 34 / ub 6144 (current)** | **246** | **1040** | **1080** | **1.98** | **31.3gb** |

Decode ≈ RAM-resident weights / ~56gb/s RAM bandwidth (28gb → 2.15, 31gb → 1.98): bandwidth-bound,
as predicted. Each GPU layer only cuts RAM traffic ~2.5%, so `-ngl` barely moves decode while VRAM
spent on `-ub` buys +50% prefill (PCIe-bound per ubatch, same pattern as DeepSeek). -8% decode accepted.
Sanity: coherent code answer; `needle-test.sh` PASS at ub 2048 and 6144 (3/3 at 22.6k tokens).

## Dead ends
- **DFlash2 drafter** (`ashbash/Ripple-65B-Preview-DFlash2-GGUF`, Q4_K_M / Q8_0, `--spec-type draft-dflash`):
  aborts at start, `GGML_ASSERT(sched->hash_set.size >= n_nodes + n_leafs)` in the draft context.
  `graph_max_nodes` gives DFlash2 `max(1024, 12*n_tensors)` ≈ 1.3k nodes, too few; independent of
  `--spec-draft-n-ubatch` (16 and 512 fail too). No fix on master past b12238. Would need a patched
  `llama-context.cpp`. Worth it in principle: dense target → verifying K drafted tokens costs ~one RAM pass,
  unlike the sparse-MoE case. Card also warns llama.cpp's dflash ≠ reference recipe (RoPE on layer 4,
  no 16k window on the global layer), so acceptance may be lower than advertised.
  **Not worth patching on this file**: measured target cost for an N-token step (prompt-cache delta,
  ngl 34): 1 → 505ms, 6 → 1292, 9 → 1595, 14 → 2021, 24 → 2796 (~85ms/extra token). The 46 RAM-side
  layers go CPU-compute-bound with multi-token batches, so verify isn't "one RAM pass". Ceiling at 100%
  acceptance: n_max 3 → 2x, n_max 8 → 2.8x; realistic ~1.1-1.4x, minus 4-6 GPU layers lost to the drafter.
  A drafter only pays off with the target fully in VRAM (e.g. AD-IQ3_XXS).

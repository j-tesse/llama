# Mistral 5 Nano 95B-A7B Preview
Tested 2026-12 on llama.cpp b13467. Config: `model.conf` (or its git history once another model is current).

## Model
Official: `mistralai/NemoChonk-Nano-95B-A7B-Preview` (2026-12-16, Mistral 5 Ecosystem Open-Weight License).
GGUF: `grokked-it/Mistral-5-Nano-95B-A7B-Preview-GGUF` `MXFP4-Q8_0`, single file, 55.2gb: routed experts
in Mistral's native MXFP4 (no requant), everything else BF16 → Q8_0. Vision mmproj (3.3gb) not fetched.

Hybrid, 72 layers: 32 GDP (gated-delta recurrent), 28 MoE, 8 attention (DSA sparse, 1 kv head × 256),
4 dense. MoE: 512 experts, top-10 + 1 shared, expert latent 768. ~98% of weights are routed experts
(~46gb, ~1.65gb/MoE layer); dense part ~5gb. KV tiny (8 attn layers, 1 head): ~1.5gb at 128k.
Built-in MTP head (`--spec-type draft-mtp`).

Arch support: PR #35028, first tag **b13467**. GDP recurrent-replay PR #35025 (needed for correct
MTP rollback) still open as of 2026-12-18.

Other GGUFs: `antirez/mistral-5-nano-gguf` is DwarfStar (ds4) layout — untested in llama.cpp.
`foobarbif/...-B70-GGUF` built from unmerged PRs.

## Fit
55gb > 32gb VRAM. GGUF has 40 blocks + MTP head `blk.40` (params.json's 72-char pattern counts
sublayers). Experts live in blocks 3-37 (28 blocks, ~1.8gb each); non-expert ~3gb (embd + output 1.7gb).
`--n-cpu-moe N` counts **blocks**, not expert layers: N=18 left 16 expert layers on GPU → OOM on the
2.8gb ub-4096 compute buffer. N=22 (15 expert layers in RAM, ~27gb) + ub 6144 → VRAM 31.3 / 32.6gb.
Unused-tensor warnings for `blk.40` are the MTP head (only loaded with `--spec-type draft-mtp`).

## Measured (2026-12-18, b13467, ctx 64k, f16 KV)
First `bench.sh` at ncmoe 23 / ub 4096:
| prompt | prefill | decode |
|---|---|---|
| 0.6k | 890 | 67 |
| 4.6k | 2217 | 66 |
| 18k | 2769 | 64 |

~30x Ripple's decode: top-10 of 512 experts → each token reads only ~0.6gb of the 29gb RAM-resident experts.
Sanity: coherent reasoning + correct code. `needle-test.sh` PASS (3/3 at 22.6k) at ub 4096 and 6144.

`tune.sh`, prefill tok/s by prompt size, 1 run each:
| variant | 0.6k | 4.6k | 18k | decode |
|---|---|---|---|---|
| ncmoe 23 / ub 4096 | 892 | 2235 | 2769 | 65-68 |
| ncmoe 22 / ub 4096 | 892 | 2227 | 2781 | 64-67 |
| ncmoe 22 / ub 2048 | 893 | 1793 | 2125 | 65-67 |
| ncmoe 24 / ub 6144 | 850 | 2657 | 3055 | 62-65 |
| ncmoe 21 / ub 6144 | 899 | 2747 | 3133 | 65-67 |
| **ncmoe 22 / ub 6144 (current)** | **889** | **2731** | **3129** | **65-68** |
| ncmoe 23 / ub 8192 | 871 | 2768 | 3232 | 64-68 |
| ncmoe 24 + MTP n3 | 853 | 2145 | 2622 | 37-54 |

Expert placement barely matters (sparse top-10 routing); ub is the prefill lever, as on DeepSeek.
ub 8192: +3% at 18k, -2% short, less VRAM headroom — not worth it.

## Dead ends
- **Built-in MTP** (`--spec-type draft-mtp --spec-draft-n-max 3`): decode 37-54 vs 65-68 without.
  GDP recurrent-replay PR #35025 unmerged in b13467; retry once it lands in a tag.
- `antirez/mistral-5-nano-gguf`: DwarfStar single-file layout, not tried in llama.cpp.

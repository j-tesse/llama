# Mistral 5 Nano 95B-A7B Preview
Tested 2026-12 on llama.cpp b13467, then **chonk.cpp v2.0.1** (current engine, see below). Config: `model.conf` (or its git history once another model is current).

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

## Chat template / OpenClaw (2026-12-22)
GGUF template `raise_exception`s unless user/assistant alternate; OpenClaw sends its context turn as a
second consecutive user message → 500. `templates/mistral-5-nano.jinja` = GGUF template minus that check
(consecutive user msgs each get their own `[INST]…[/INST]`), via `--chat-template-file` in `SERVER_ARGS`.
Reasoning efforts are only `low|high|max`; `~/.openclaw/openclaw.json`'s model entry needs
`compat: {supportedReasoningEfforts: [low,high,max], reasoningEffortMap: {minimal: low, medium: high, xhigh: max}}`
(not managed here; agent sync keeps it since it only patches `contextWindow`/`input` of an existing entry).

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
| **ncmoe 22 / ub 6144 (stock best)** | **889** | **2731** | **3129** | **65-68** |
| ncmoe 23 / ub 8192 | 871 | 2768 | 3232 | 64-68 |
| ncmoe 24 + MTP n3 | 853 | 2145 | 2622 | 37-54 |

Expert placement barely matters (sparse top-10 routing); ub is the prefill lever, as on DeepSeek.
ub 8192: +3% at 18k, -2% short, less VRAM headroom — not worth it.

## Dead ends
- **Built-in MTP** (`--spec-type draft-mtp --spec-draft-n-max 3`): decode 37-54 vs 65-68 without.
  GDP recurrent-replay PR #35025 unmerged in b13467; retry once it lands in a tag.
- `antirez/mistral-5-nano-gguf`: DwarfStar single-file layout, not tried in llama.cpp.

## chonk.cpp v2.0.1 (2026-12-22) — current engine
`V3sr/chonk.cpp`: patch stack on llama.cpp `80ca635e` (pre-b13467) + CUDA MoE expert cache. Built from
source by `chonk.Dockerfile` (arch `120a-real` → FP4 tensor cores), image `chonk-cpp`. Flags/env copied
from `chonk_launch.py`'s linux/32GB/nemochonk plan (`SERVER_ARGS`/`SERVER_ENV` in `model.conf`).

All experts live in RAM (`-cmoe`); `--moe-cache-fit` fills leftover VRAM (~20gb, ~45% of experts) with
hot ones, LRU per expert. Unlike `--n-cpu-moe`'s static split, that tracks routing.

- Its base rejects GGUFs with the MTP head inside ("load the NemoChonk MTP head as a draft model") →
  switched to `V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF`: trunk-only Q8_0-MXFP4 (53.4gb, 0.0021 KLD vs
  BF16-MXFP4) + separate MTP draft (1.9gb). sha256 matched README. Old grokked-it file kept for `ENGINE=llama.cpp`.
- **chonk defaults to `--load-mode none` (pinned)** — `tune.sh` now passes `--load-mode` like `start.sh`.
  Pinned = 46.5gb `cudaHostRegister`ed, host `available` drops ~72 → ~37gb. Capped by `--memory 64g`.
- MTP now wins (+20% decode): hot experts are VRAM-resident, so drafts no longer pay RAM bandwidth.

Same session, bench.sh / bench-spec.sh:
| config | 0.6k | 4.6k | 18k | decode | echo decode |
|---|---|---|---|---|---|
| stock b13467, ncmoe 22 / ub 6144 | 950 | 3100 | 3294 | 69-72 | — |
| chonk, pinned, no draft | 2885 | 4156 | 5016 | 128-152 | 151 |
| chonk, pinned, ub 6144 | 2777 | 4459 | 4839 | 125-150 | 150 |
| **chonk, pinned, MTP n2 (current)** | 2614-2638 | 3811-3988 | 4822-4841 | 153-187 | 226-229 |
| chonk, pinned, ngram-mod+MTP n2 | 2664 | 4028 | 4846 | 141-238 (erratic) | 218 |
| chonk, mmap, MTP n2 | 898-1142 | 2672-2796 | 3909-4023 | 118-142 | 162 |

`needle-test.sh` PASS (3/3 at 22.6k) on chonk mmap + MTP. Chat output coherent at temp 0.7.
### Prefill sweep (2026-12-24): current config already best
| config | runs | 0.6k | 4.6k | 18k | 45k | echo decode |
|---|---|---|---|---|---|---|
| **MTP n2 (current)** | 2 | 2638-2664 | 3765-4000 | 4790-4810 | 4594-4613 | 228-229 |
| + `CHONK_SM120A_MXFP4_TC=1` | 2 | 2527-2660 | 3525-3696 | 4378-4391 | - | 243-244 |
| no draft | 1 | 2892 | 4135 | 4966 | 4809-4811 | 149 |
| no draft, layer-major, `-b 16384` | 1 | 2375 | 3616 | 4056 | 3809-3825 | 145 |
| no draft, layer-major + TC | 1 | 2436 | 3360 | 3754 | - | 144 |

45k: 2 requests on one server start, separate session. Needle PASS for all (22.6k).
- FP4 tensor-core kernel: 18k prefill -9%, echo decode +6%.
- `CHONK_PP_LAYER_MAJOR=1`: engaged (log: superbatch width 12288), still -21% at 45k. Raises the VRAM margin to
  7.5gb (cache 21.0 → 16.0gb); code disables it while MTP drafting.

Untried: `CHONK_SM120_MXFP4_W4A4=1` (4-bit activations, quality risk), `--ludicrous` (prunes cold experts, changes output), `CHONK_DUALBANK_ENABLE` (needs their DualBank GGUF),
`--moe-cache-cpu-share` (launcher forbids >0 with drafting), `-np` > 1.

# Spillway: the native engine

> Written in November 2026. For what happens automatically today (backend choice, safety net, measuring, audits)
> see `automatic-settings.md`. The native engine list here is incomplete: Gemma 4 26B and Nemotron 3.5 Bolt came later.

How Spillway's own CUDA engine works and what it measures. (Written while the engine was still called Fast Model
Framework; names are updated, the milestone history is kept.) Start with the README in the Spillway folder.

* **Native engine** (`engine/`): our own CUDA inference engine. It computes straight from the GGUF's quantized blocks,
  keeps every per-token step on the GPU, and replays one CUDA graph per token. Batched prefill uses tensor-core GEMMs
  that dequantize weight tiles on the fly. Today it implements the `qwen35moe` architecture (Qwen3.5 / 3.6 MoE,
  e.g. Qwen3.6 35B A3B).
* **Planner** (`spillway/native/planner.py`): reads the model and the machine and decides the backend, GPU and context. If the
  architecture is native and fits one GPU, it uses the native engine on the fastest GPU with room. Otherwise it hands
  the model to the llama.cpp backend, which places it across GPUs, CPU and RAM (see `llama-backend.md`).
* **Front end** (`spillway/native/`): GGUF reader, byte-level BPE tokenizer, the model's own Jinja chat template, sampling, and
  reasoning split into `reasoning_content`. Also an OpenAI-compatible server and a CLI. Needs Python 3.10+ with
  `numpy`, `regex` and `jinja2`. Nothing else.

## Use

```bat
cd %USERPROFILE%\Desktop\Spillway
engine\build.bat                       :: once: builds engine\spillway_engine.dll and spillway_engine.exe (CUDA 12.x, VS 2019 tools)
spillway plan  D:\models\model.gguf         :: which backend, GPU and context, and why
spillway chat  D:\models\model.gguf         :: terminal chat (/think toggles reasoning, /reset, /exit)
spillway run D:\models\model.gguf --port 8080   :: OpenAI API at http://127.0.0.1:8080/v1
spillway bench D:\models\model.gguf --vs-llama    :: prefill and decode speed, next to llama-bench on the same GPU
```

Settings it picks by itself:
* **GPU:** the fastest one with room, by memory bandwidth.
* **Context:** sized to the VRAM actually free after loading.
* **Sampling:** the defaults stored in the GGUF.
* **Backend:** native or Spillway.
* **Prompt reuse:** a state checkpoint at the start of every turn, so follow-up messages only process the new text.

Override with `--gpu`, `--ctx`, `--backend`.

## Prefill pass (milestone 8, 2026-11-22)

RTX 4090, Qwen3.6 35B A3B UD-Q4_K_S, `spillway bench --vs-llama --prompt N` (synthetic tokens, best of 5):

| Prompt | Before | Now | llama.cpp b12418 |
|---|---|---|---|
| 512 tokens | 7,600 tok/s | **8,080 tok/s** | 9,100 to 10,900 tok/s (varies run to run) |
| 1,024 tokens | | **10,550 tok/s** | 10,760 tok/s |
| 2,048 tokens | 10,960 tok/s | **11,770 tok/s** | 11,000 tok/s |
| 4,096 tokens | | **11,540 tok/s** | 10,700 tok/s |

* **Expert tile list:** the expert GEMMs used to launch 16 token-tile slots per expert, and most exited at once.
  `k_pf_scan` now writes a list of the (expert, token tile) pairs that hold tokens and the GEMM launches one block
  column per entry. `SPW_NOTILES=1` goes back. Short runs (64 tokens or fewer) keep split-K.
* **Wide delta-net scan:** for chunks over 64 tokens the scan runs one state row per warp (4 values per lane), with the
  inputs of 32 tokens staged in shared memory and k.q computed once per token. Bursts and replay keep the original
  kernel. `SPW_OLDSCAN=1` goes back. `tools/scan_test.py` compares the two kernels (they agree to 1e-8).
* **Q4_K header:** one 16-byte load instead of four 4-byte loads. This also made burst passes 1 to 3% faster.
* **Measured and dropped:** a tile loop inside the block (hot experts serialize, 1.5x slower); skipping the tensor-core
  work of empty 16-token tiles (slower); a shared-memory table of unpacked Q4_K scales (costs one block of occupancy
  per SM, slower overall); four partial sums in the scan's serial chain (no change).
* **Where the time goes at 512 tokens** (63 ms): expert GEMMs about half, dense GEMMs a quarter, scan 12%. The expert
  GEMMs are memory bound: with the math removed they still take most of their time reading 256 experts' weights for
  about 16 tokens each.
* **Tests:** `tests/check_state.py` (state left by batched prefill) and `tests/check_chunks.py` (same prompt, different
  chunk splits). At well-conditioned positions every path agrees to KL 1e-4. At a few positions where the model itself
  is unsure, the fp16 batched path and the per-token path pick different tokens. That was already so before this pass.
* **Checked against llama.cpp** (`tests/check_paths_vs_llama.py`, 76 prompt lengths from 100 to 3,350 tokens of one
  source file): where llama.cpp is confident (53 positions) the mean probability gap is 0.006 for the per-token path
  and 0.010 for batched prefill. The positions where our two paths disagree are the ones where llama.cpp disagrees
  with itself by as much when only its batch size or KV precision changes (`tests/check_llama_self.py`, gaps up to
  0.9). So those positions are unstable in the model, not a fault of either path.

## MTP drafts (milestones 5 and 6, 2026-11-22)

Files that carry a multi-token-prediction block (`nextn_predict_layers = 1`, the unsloth "MTP" files) get a second
drafter: the model's own draft block. On by default; `SPW_MTP=0` turns it off. Code: `engine/mtp.inc`, `mtp_draft` and
`generate_spec` in `engine/burst.inc`.

RTX 4090, Qwen3.6 35B A3B UD-Q4_K_S, 400 token outputs, `tests/mtp_bench.py` (tok/s greedy / sampled):

| Task | Drafts off | Copy + MTP drafts |
|---|---|---|
| Reasoning | 229 / 230 | **468 / 455** |
| Code | 231 / 231 | **435 / 407** |
| Prose | 231 / 231 | **286 / 266** |
| Short story | 229 / 229 | **251 / 240** |
| JSON list with a field added | 230 / 229 | **604 / 559** |
| File rewrite with small edits | 229 / 228 | **1,572 / 1,360** |

* **The block** (semantics from llama.cpp's `qwen35moe.cpp` and `speculative.cpp`): input
  `eh_proj(concat(rms(emb(token)) * enorm, rms(h) * hnorm))` with h the previous position's final hidden state, one
  full-attention block with its own KV cache plus MoE, `shared_head_norm`, then the model's output head.
* **Catch-up:** the block's K/V for every position are written on the per-token path, in batched prefill and in
  bursts. Only `eh_proj` and the K/V projections are needed, about 11 MB per token. The pending hidden state is part of
  checkpoints, reset and burst commit.
* **Drafting:** one CUDA graph per draft step; the drafted token feeds the next step on the GPU. 0.21 ms per step.
* **Reduced draft head:** rows for token ids below 32,768 plus every token already in the context, instead of all
  248,320 (`SPW_MTP_BASE`, 0 = full head, which costs 0.76 ms per step for 3 to 5 points more acceptance).
* **Confidence:** each drafted token's chance of being right is read from its top-1 minus top-2 logit (table measured
  with `spillway_engine.exe model --mtp 6`: under 1.0 about 50%, 2 to 3: 87%, above 5: 99.5%). Drafting stops when the
  chance of the whole draft falls under 0.2; a burst runs only when its cost is under 0.9 x its expected tokens.
* **Acceptance** (first token / all of six): prose 76% / 6%, code 93% / 58%, reasoning 94% / 45%.
* **Outputs:** greedy is identical to drafts off except at near-ties. Sampled output with a fixed seed is often a
  different, equally valid sample: verification runs on the batched path, and top-p cutoffs turn tiny probability
  differences into a different pick.
* **Tuned and flat:** confidence thresholds, draft length, head size and split-K slice size were all swept
  (`tools/mtp_sweep.py`, `tools/burst_sweep.bat`); everything within 3% of the defaults.

## Burst decode (milestone 4, 2026-11-21)

When the model starts repeating text that is already in its context (editing a file, quoting a document, filling a
template, echoing tool arguments), Spillway proposes the continuation from the context and verifies many tokens in one
batched pass instead of one pass per token. On by default; `SPILLWAY_SPEC=0` turns it off.

RTX 4090, Qwen3.6 35B A3B UD-Q4_K_S (the unsloth MTP file), 900 token outputs, `tests/spec_check.py`:

| Task | Plain | Burst | llama.cpp b12418 (same file) |
|---|---|---|---|
| Rewrite a 1,860 token file with small edits | 227 tok/s | **1,010 tok/s** greedy, 927 sampled | 186 tok/s |
| Return a JSON list with one field added per record | 229 | **395** greedy, 374 sampled | 186 |
| Summary that quotes a few lines | 227 | 245 | 186 |
| Plain prose (nothing to copy) | 229 | 227 | 186 |

How it works:
* **Copy drafter:** a suffix match over the token history (history plus the pending token) proposes what followed the
  longest earlier occurrence. No model, no VRAM. Draft length doubles after each fully accepted burst (8 to 63).
* **Verification:** one pass through the batched path with the output head at every position. The model's own pick at
  each position (same sampler, same seed stream) is compared with the draft; everything up to the first mismatch is
  kept, plus the model's pick at the mismatch. Sampling stays exact: each kept token was drawn from the model's real
  distribution for that position.
* **Nothing is run twice:** the pass leaves the live recurrent state untouched (new state goes to a side buffer, scan
  inputs of every token are kept). A full accept copies the side buffer; a partial accept replays only the cheap state
  scan for the kept tokens (about 0.3 ms). `--burst 1` checks both against the token-by-token chain.
* **Cost of a pass:** 7.0 ms for 1 token, 8.8 ms for 4, 9.9 ms for 8, 15 ms for 32, 24 ms for 64 (plain decode is
  4.35 ms per token on this file), so a burst pays for itself from 2 kept tokens. It got there in four steps
  (15.2 ms at first): only active experts get blocks (grid z = min(256, 8T)), split-K for the small GEMMs (K slices of
  256 run in parallel instead of 32 to 64 serial steps), one CUDA graph per burst size (about 1,050 launches replayed,
  position read on the device), and an argmax kernel for greedy.
* **Outputs:** identical to plain decode in all 8 runs of the final check. A burst uses the batched path (fp16
  activations), so at a true near-tie (for example 53.6% vs 46.0%) it can pick the other candidate, the same way
  batched prefill can.

Also new in this milestone:
* **Q8_0 tensors.** Rows are rearranged in place at load into `[int8 weights][fp16 scales]` (Q8R) so every load is
  aligned. Unsloth UD files, which keep dense matrices in Q8_0, now run natively. Against llama.cpp on the UD-Q4_K_S
  file: decode 230 vs 186 tok/s (1.24x), prefill 10,860 vs 10,740 tok/s at 2,000+ tokens, teacher-forced argmax
  agreement 233/237 (all misses at near-ties).
* **MTP files load:** the extra multi-token-prediction block (`nextn_predict_layers`) is skipped by the main stack.
* **Short prompts:** prompts of 4+ tokens use the batched path (was 16+).
* **Measured and dropped: a persistent megakernel.** `engine/mkprobe.cu` shows a kernel boundary inside a CUDA graph
  costs about 0.8 µs on the 4090 and an in-kernel grid barrier 0.6 to 2.6 µs, so one launch per token would not help.

## Measured (RTX 4090, Qwen3.6 35B A3B Q4_K_M, same GPU and same file for both)

| | Native engine | llama.cpp b12418 (`llama-bench -fa 1`) | |
|---|---|---|---|
| Decode, short context | **275 tok/s** | 208 tok/s | **1.32x** |
| Decode at 4,000 tokens of context | **267 tok/s** | 206 tok/s | **1.30x** |
| Decode at 16,000 | **243 tok/s** | 195 tok/s | **1.24x** |
| Decode at 32,000 | **215 tok/s** | 181 tok/s | **1.19x** |
| Prefill, 4,096 tokens | **10,390 tok/s** | 10,340 tok/s | parity |
| Prefill, 512 tokens | 7,061 tok/s | 9,066 tok/s | 0.78x |
| Load time | 2.5 to 4 s | | |

Correctness:
* **Against llama.cpp, same token ids** (`tests/compare_llama.py`):
  * Greedy continuations are identical on 3 of 4 prompts.
  * The fourth diverges at a true near-tie (llama.cpp's own probabilities: 36.6% vs 35.4%).
  * Teacher-forced argmax agreement is 243/244.
* **Batched vs per-token prefill** (`tests/check_prefill.py`, `tests/diag_prefill.py`): KL 1e-7 to 3e-4 on prompts of
  17 to 2,100 tokens, same top token every time.
* **Tokenizer:** identical to llama.cpp on 11/11 test strings (Unicode, emoji, special tokens, CRLF).

Long prompts now prefill as fast as llama.cpp and every generated token is about 21% faster. Short prompts (a few
hundred tokens) prefill somewhat slower: the expert GEMMs must read all 256 experts' weights even when each expert
only sees a handful of tokens. In chat, prompt reuse means each turn usually only adds that much new text, and
the decode lead more than covers it.

## Layout

| Path | What |
|---|---|
| `engine/spillway_engine.cu` | Engine: GGUF loader, decode kernels, CUDA graphs, checkpoints, sampler, C API |
| `engine/prefill.inc` | Batched prefill: tensor-core dequant GEMMs (split-K for few tokens), grouped MoE, delta-net scan, tiled causal attention |
| `engine/burst.inc` | Burst decode: verified drafts, exact partial commit, copy drafter, per-size CUDA graphs |
| `engine/backup_m3/` | Engine and front end as they were at milestone 3 |
| `tools/` | The milestone 4 patch scripts and the burst profiler (`prof_burst.py`) |
| `spillway/native/` | Python front end (engine binding, tokenizer, chat template, planner, server, CLI, bench) |
| `tests/` | Checks against llama.cpp, prefill consistency, tokenizer, server smoke test |
| `phase0/`, `phase1/` | Earlier measurements and the Sluice kernel prototype |

## How the native engine is built

**Decode, per token:**
* **Tail-free norm handoff:** RMS norm is a scalar per vector, so it factors out of every dot product. A kernel that
  produces the residual stream writes x·w plus per-block partial sums of x². Each consumer warp reduces those 64
  partials in a fixed order and scales its own results, so no kernel waits on a serial "last block" phase. The
  router's top-8 pick runs as a one-warp prologue of the expert kernel.
* **Flash decoding:** decode attention splits the context into 64-key chunks across up to 256 blocks, then combines
  them. Each block serves the 8 query heads that share a KV head, so every cached byte is read once. Decode stays
  fast at 32k context.
* **Launches:** about 250 kernel launches, captured once into a CUDA graph.
* **Fused attention input:** each attention block's input projections are one kernel: up to 4 matrices plus the
  delta-net conv1d.
* **Norms ride along:** every norm runs in the last block of the kernel before it, so there are no separate norm
  launches.
* **Router:** the MoE router picks its top 8 in its own last block.
* **Fused attention:** norm, rotation, cache write, softmax and gate are one kernel per head.

**Prefill:**
* **Tiling:** chunks of up to 2,048 tokens. Weight tiles are dequantized to fp16 in 64-wide K steps and multiplied on
  tensor cores. The token tile (32, 64 or 256) is picked per GEMM so every launch fills the GPU.
* **Pipelining:** the next step's loads overlap the current step's MMA.
* **Experts:** grouped GEMMs over the tokens routed to each expert.
* **Delta net:** a scan with each state row split over 8 lanes in registers. The three dot products per step are
  reduced together, so the serial chain is a single reduction.
* **Attention:** tensor-core flash attention: 8 tokens × 8 query heads share each K/V tile, with a two-pass
  softmax so the MMA accumulators never need rescaling.

**Conversation reuse:** the recurrent layers can't be rewound. So the engine saves their state (about 63 MB, copied on
the GPU) at the start of each turn's header and restores it for the next request.

## Next

1. **Short-prompt prefill.** The expert GEMMs at under 1,000 tokens run at 500 to 580 GB/s, against about 950
   available. Fix: a cp.async multi-stage pipeline, or int8 activations with dp4a/IMMA like llama.cpp's MMQ.
2. **Decode headroom.** We run at about 3.9 ms per token against about 2.1 ms of pure weight traffic. Two fixes:
   * The mid-size kernels: persistent, balanced grids.
   * Q6_K loads.
3. **MTP drafts through the burst path.** The verify side exists now (8.8 ms for 4 tokens against 17.4 ms plain); what
   is missing is running the file's own MTP block (`blk.40`, `nextn.*`) natively as the drafter. Spillway measured 81%
   acceptance for it. That would speed up all text, not only copied text.
   * **Lazy output head:** the head is 417 MB of the roughly 2.5 GB read per token. Pick from a small candidate set,
     keep the hidden states, and check a whole run of tokens against the full head in one batched pass.
   * **Resident-only self-draft for models bigger than VRAM:** draft with the router limited to experts already in
     VRAM (no misses), verify with full routing in bursts so misses are fetched in bulk. Lossless cache-aware routing.
   * **Three-device expert dispatch:** send the 8 KB activation to whichever of GPU 0, GPU 1 or CPU holds each expert
     and run them at the same time, instead of copying expert weights over PCIe on a miss.
   * **Async second-GPU drafter:** when the model fits on the 4090, the 3090 Ti drafts ahead while the 4090 verifies.
   * **Forced-token fast-forward** for JSON schemas and tool calls, through the same burst path.
4. **More architectures natively** (dense Qwen / Llama family first). Until then they run on Spillway.

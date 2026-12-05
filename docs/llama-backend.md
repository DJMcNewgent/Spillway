# Spillway

> Written in November 2026. For what happens automatically today (backend choice, safety net, measuring, audits)
> see `automatic-settings.md`. The native engine list here is incomplete: Gemma 4 26B and Nemotron 3.5 Bolt came later.

Run models that are bigger than your VRAM, as fast as your hardware allows, with no hand tuning.

Spillway reads **your model** (MoE or dense, every tensor's size, KV layout, built-in MTP heads) and
**your machine** (every GPU, the CPU's cores and instruction set, RAM size and bandwidth), decides where each
tensor should live, sizes the context and KV cache by what they actually cost, finds speculative decoding
options, measures the candidates on the real llama.cpp server, and launches the fastest one. Any GGUF, any
amount of VRAM, including none.

Inspired by [FastLocalExperts](https://github.com/sirfyyn/FastLocalExperts), which hand tuned one MoE model for
one 32 GB GPU. Spillway does the same kind of work automatically for any model on any box, on stock llama.cpp.

## Measured on a Threadripper 7970X + RTX 3090 Ti + RTX 4090 (128 GB DDR5)

| Model | Setup | llama.cpp default (`--fit`) | Spillway |
|---|---|---|---|
| Qwen3.6 35B A3B Q8 (34 GB) | 4090 only, half the model in RAM | 63.9 tok/s decode, 331 tok/s prefill | **84.5 to 100.9 tok/s** decode, **895 tok/s** prefill |
| Qwen3.6 35B A3B MTP Q4 (20 GB) | fits on one GPU | 148.6 tok/s split over both GPUs | **237.8 tok/s** (one GPU + MTP, 81% draft acceptance) |
| Qwen3.8 Flash Next FLE-IQ3_M (89 GB, FLE's own file) | both GPUs, 51 GB of experts in RAM, 32k context | 31.0 tok/s decode, 260 tok/s prefill | **91 to 99.5 tok/s** decode (about 3x), 350 prefill; 90.9 at temperature 0.6 |
| Qwen3.8 Flash Next UD-Q4_K_XL (104 GB) | both GPUs, 72 GB of experts in RAM | 21.2 tok/s decode, 128 tok/s prefill | **70.8 to 73.8 tok/s** decode (3.3 to 3.5x), **336 to 347** prefill (2.7x) with expert cache + DFlash2 drafter |

### Versus FastLocalExperts

FLE reports ~91 to 100 tok/s for Qwen3.8 Flash Next on its own machine (one 32 GB RTX PRO 4500 Blackwell,
Ryzen 9 9950X3D, 120 GB RAM) with a smaller IQ3_M file (89 GB), and 2.49x over upstream llama.cpp. Spillway on
stock llama.cpp, with a larger Q4_K_XL file (104 GB) and the machine above: 70.8 to 73.8 tok/s, 3.3 to 3.5x over
stock llama.cpp, and prefill 2.7x faster than stock (FLE's prefill is slower than upstream). Different hardware,
quant and RAM headroom (this run needed ~101 GB of RAM with ~91 GB free), so the absolute numbers are not a
like-for-like race; the relative speedup is. A smaller quant like FLE's would cut both bytes per token and RAM
pressure.

Same-file test with FLE's own FLE-IQ3_M: stock llama.cpp runs it at 31.0 tok/s on this machine (FLE's machine:
40.1). Spillway's defaults reach 91 to 99.5 tok/s greedy (FLE measures greedy) and 90.9 tok/s at temperature
0.6, about 3x stock. FLE reports ~91 tok/s across tasks and 99.8 in its best demo, 2.49x its stock baseline.
So on unmodified llama.cpp, on a machine where stock llama.cpp is 23% slower, Spillway matches FLE's absolute
speed and beats its speedup over stock.

What closed the gap (each measured greedy on FLE-IQ3_M, single runs, noise about +-4%):

| Change | Decode tok/s |
|---|---|
| Earlier Spillway (cache-heavy, ubatch 2048, unpinned 24 threads, 131k ctx) | 77.1 |
| Fix: one comma-joined `-ot` (llama.cpp silently kept only the last of several) | included above |
| 16 threads pinned to physical cores, high priority (`-C mask --cpu-strict 1 --prio 2`) | 79.6 |
| ubatch 512: smaller compute buffer, more VRAM for experts | 86.7 |
| 32k context + q8 KV: more VRAM for experts | 92.7 |
| Mixed placement with 35% of experts as GPU cache, rest static | 99.5 (validation reruns 93.5, 91.1) |
| Did not help: tensor split (fails with the expert cache), DFlash n=3/5/6, ubatch 256, 24 pinned threads, cache shares above 35% (same decode, worse prefill), cache CPU share |  |

Not yet tried, needs a patched llama.cpp (the build tools are on this machine): FLE's frequency-gated cache
admission instead of upstream's LRU, and a small router bias toward cached experts.

What mattered on Qwen3.8, measured: loading CPU-side weights into RAM instead of mmap (23.8 to 47.4 tok/s),
expert cache over static placement (47.4 vs 27.4), and the DFlash2 drafter from ggml-org (47.4 to 73.8). The
official MTP head also works but is slower here (57.2): each drafted token runs a full MoE block.

What made the difference: the GPU expert cache, 24 instead of 32 CPU threads, keeping a model on one GPU
instead of splitting it, and MTP speculative decoding. The tuner found each of these by measuring.

## Quick start (Windows)

```bat
cd %USERPROFILE%\Desktop\Spillway
pip install -r requirements.txt
spillway fetch-llama                          :: newest prebuilt llama.cpp (CUDA build matched to your driver)
spillway doctor  D:\models\model.gguf         :: what could be costing you speed
spillway plan    D:\models\model.gguf         :: placement, context, predicted speed, exact command
spillway tune    D:\models\model.gguf         :: measure variants on the real server, save the fastest
spillway run     D:\models\model.gguf         :: start llama-server (OpenAI compatible) on :8080
```

Linux/macOS: `python3 spillway.py <command>`. Already have llama.cpp? `spillway config --llama-dir <bin folder>`.

## How it decides

**Placement**

| Situation | What Spillway does |
|---|---|
| Model fits in VRAM | All on GPU, on the **fewest** GPUs that hold it (splitting adds latency) |
| MoE, too big | Attention, norms, router, shared experts, KV cache and output head on GPU for every layer. Experts: **cache** mode keeps them in RAM and gives all leftover VRAM to llama.cpp's GPU expert cache (`--moe-cache-mib`), so hot experts run from VRAM; **static** mode fills leftover VRAM with whole expert tensors; **mixed** does both. The tuner measures all three. |
| MoE, even the core does not fit | As many layer cores as fit on GPU, experts on CPU |
| Dense, too big | Estimates both and takes the faster: **ffn** split (attention + KV of every layer on GPU, FFN weights fill the rest) or classic **layers** split |
| No GPU / Apple Silicon | CPU only with threads matched to RAM bandwidth / unified memory budget |

Multi GPU: layer ranges sized to each card's free memory, display GPU gets extra headroom and no output head,
device names mapped to llama.cpp's own numbering (CUDA and nvidia-smi disagree on order). Tensor and row split
are tried when a model fits across several cards.

**Context and KV cache.** The planner tries contexts from 4k up to 128k with f16 and q8_0 KV and keeps growing
the context while predicted decode speed stays within 5% (`--ctx-priority speed|balanced|context`). Speed is
judged at a typical conversation depth, so a big limit only costs the VRAM it takes from weights. Hybrid models
(only some layers keep KV), sliding window layers and MLA caches are sized correctly, so those models get long
contexts nearly for free. Quantized KV is only used when the build supports it.

**Speculative decoding.**
* **DFlash / DFlash2 drafters** (`dflash-*.gguf` sidecars, e.g. from ggml-org): tiny block-diffusion drafters that
  read the target's hidden states. Matched to the model by width and target layers. Fastest option on Qwen3.8.
* **Standalone MTP heads** (`mtp-*.gguf` sidecars): loaded with `-md` and `--spec-type draft-mtp`.
* **MTP**: models that ship their own draft heads (`nextn` layers, e.g. Qwen3.6 MTP GGUFs) use
  `--spec-type draft-mtp`. On by default when the model runs from VRAM; tested by `tune` otherwise.
* **Draft model**: Spillway scans your model folders (LM Studio, Hugging Face cache, siblings of the model) for
  small GGUFs with an identical tokenizer fingerprint and tests the best one. It goes on an otherwise unused GPU
  if you have one.
* **N-gram** (`ngram-mod`): no extra model; helps code edits, summaries and reasoning that repeats itself.
* If an MTP copy of your model exists on disk, `doctor` and `tune` tell you.
* Verifying several drafted tokens touches more MoE experts, which costs more when they live in RAM, so every
  speculative option is measured before it is kept.

**CPU and memory.** Threads default to 3/4 of physical cores on big CPUs (CPU expert work is memory bound; this
measured faster than all cores) and the tuner tries 1/2 and all. Model weights load into RAM (`-lm none`) when
there is room, but huge lookup tables (Qwen3.8's 27 GB per layer embedding) stay memory mapped and are read on
demand. The prompt cache in RAM is shrunk when RAM is tight. NUMA systems get `--numa distribute`.

**Measuring.** `tune` and `bench` start the real llama-server with each candidate, send three requests (an
explanation, new code, and a long code edit), and read the server's own timings, including draft acceptance.
That covers what llama-bench cannot (expert cache, speculative decoding, full context allocation). A candidate
that runs out of memory makes the planner pack GPUs looser and retry. llama.cpp's own `--fit` is always one of
the candidates (in full mode), so Spillway's result is never worse than the stock default.

**Compatibility.** Spillway reads `llama-server --help` and only emits flags the build understands (new
`--spec-*` and `-lm` flags, or the older `--draft-*` and `--no-mmap` spellings), with `-fit off` so llama.cpp
does not rearrange an explicit plan.

## Commands and options

```
hw                        detected GPUs, CPU, RAM bandwidth
doctor [model]            build, backend, features, VRAM hogs, power plan, sysmem fallback, MTP/draft finds
inspect model             MoE or dense, sizes, KV per 1k tokens, MTP heads, lazy tables
plan model                placement + command   (--save-script start.bat writes a launcher)
bench model               measure the current plan or saved profile
tune model                staged search, saves profiles/<key>.json   (--quick: about 3 minutes)
run model                 start the server with the profile (or the plan)   (--tune: quick tune first)

--ctx N  --ctx-priority speed|balanced|context  --max-ctx N  --kv auto|f16|q8_0|q4_0
--gpus 1  --cpu-only  --assume-empty  --reserve-mb N  --threads N  --ubatch N
--experts auto|cache|static|mixed   --dense auto|ffn|layers
--spec auto|off|mtp|ngram  --draft small.gguf  --model-dirs "D:\models;E:\more"
--objective decode|balanced|prefill  --parallel N
run ... -- --api-key xyz  (anything after -- goes straight to llama-server)
```

## Tips that matter

* Windows + NVIDIA: set **CUDA Sysmem Fallback Policy = Prefer No Sysmem Fallback** (NVIDIA Control Panel,
  Manage 3D settings). Otherwise an overfull GPU silently spills into shared memory and gets many times slower.
* Close apps holding VRAM or RAM before big runs; `doctor` lists them.
* Prefer an MTP GGUF of your model when one exists, and MoE models over dense ones when the model will not fit.
* Re-run `tune` after updating llama.cpp; profiles are tied to the binary.

## Layout

```
spillway/hardware.py   GPU / CPU / RAM detection and bandwidth estimates
spillway/model.py      GGUF reader: MoE vs dense, tensor sizes, KV (hybrid/SWA/MLA), MTP, fast header parser
spillway/planner.py    placement strategies, context/KV search, speed model
spillway/spec.py       MTP variant + draft model discovery (tokenizer fingerprints), spec options
spillway/bench.py      end-to-end benchmark through llama-server
spillway/tuner.py      staged search and saved profiles
spillway/doctor.py     system checks
spillway/llama.py      find/download llama.cpp, detect its features, render flags
tests/test_planner.py  5 synthetic models x 4 machines x old/new llama.cpp
tools/                 diagnostics used during development (GGUF probe, --fit baseline, VRAM diag)
```

## Roadmap

* Per-expert hot set warm start: replay recorded routing (`LLAMA_MOE_CACHE_TRACE`) to size the cache before
  the first chat instead of learning it live.
* Download by Hugging Face repo name, choosing the quant that fits your machine best.
* AMD ROCm and Intel GPU testing; RPC multi machine splits.

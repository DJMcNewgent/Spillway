# Spillway

**Point it at a model file. It works out the fastest way to run it on your machine, by itself.**

Built by [CoreDrift](https://coredrift.io).

```bat
spillway run D:\models\model.gguf
```

That one command is the whole interface. Spillway reads the GGUF file, looks at your GPUs, CPU and RAM, decides
where every part of the model goes, measures a few candidates once, keeps the winner, and serves an OpenAI
compatible API at `http://127.0.0.1:8080/v1`. No flags to learn, no layer counts to guess, no benchmarking on
your side.

> **Status: experimental (0.5).** Built and tested on one Windows PC with NVIDIA cards. It needs testers on other
> hardware more than anything else; see [Help wanted](#help-wanted).

## Why

Running a model locally usually means choosing a context size, a number of GPU layers, a KV cache type, thread
counts, whether to use a draft model and how long its drafts should be. The best answer is different for every
model and every machine, and a wrong one costs anything from half the speed to a model that will not load.
Most people guess, or copy someone else's settings for different hardware.

Spillway treats that as its job. The settings are found by planning from the model file and the hardware, then
checked by measuring on the real machine, so the answer is right for the computer it runs on.

## What it does by itself

* **Places the model.** On one GPU when it fits; across GPUs, CPU and RAM when it does not. For sparse
  (mixture of experts) models it keeps the always used parts on the GPU and puts the experts where they fit.
* **Plans with the memory that is free right now**, not with what the machine has on paper. That includes the
  Windows commit limit, which GPU memory also counts against and which makes large models fail to load elsewhere
  with a misleading "out of memory".
* **Measures once.** The first run of a model tests placements, draft models and draft lengths for about three
  minutes, saves the winner, and every later run starts with it.
* **Checks itself against the real card.** While measuring it compares the GPU memory really in use with the size
  of the card, and packs looser if the estimate was off. A model silently spilling into slow shared memory is
  caught here.
* **Uses draft models when they pay.** A draft head built into the file, a drafter beside it, or one published on
  Hugging Face (it shows the size and asks before downloading). Drafted tokens are verified by the model, so the
  output does not change; only the speed does.
* **Loads the image projector** when an `mmproj` file sits beside the model and fits.
* **Handles files that have no chat template.** It tries the plausible chat formats once with a question whose
  answer is known, and keeps the one under which the model answers and stops.
* **Tells you what is wrong in one sentence** when a file is damaged, in an obsolete format, on a slow drive, or
  does not fit in the memory that is free.

## How it runs models

Two backends sit behind the one command, and Spillway picks between them.

**llama.cpp runs everything.** Spillway downloads a stock llama.cpp release on first use (it asks first), or uses
one you already have, and drives it with its own placement and measured settings. Nothing in llama.cpp is
modified.

**Native engines are a fast path.** For a few model families Spillway has its own CUDA engines, written from
scratch: Qwen3.5 and 3.6 MoE, Gemma 4 26B A4B, Nemotron 3.5 Bolt, and an experimental one for Qwen3.8 Flash Next.
They are used only when the model fits on one GPU, the GPU family has been tested, and a self check passes: on
first use the model is loaded in a separate process and asked a question with a known answer. If anything is
off, llama.cpp serves instead and one line says why. The fast path can never be the reason a model fails to
start.

## Install

Needs Windows, Python 3.10 or newer, and for GPU use an NVIDIA card with a current driver.

```bat
pip install git+https://github.com/DJMcNewgent/Spillway.git
spillway run D:\models\model.gguf
```

The first run offers to download llama.cpp, measures the model once, then serves. Settings, profiles and the
downloaded llama.cpp are kept in `%LOCALAPPDATA%\Spillway` (`SPILLWAY_HOME` overrides).

**Native engines (optional).** Download `spillway-engines-0.5.0-win-cuda12.zip` from the
[releases page](https://github.com/DJMcNewgent/Spillway/releases), then:

```bat
pip install "spillway[native] @ git+https://github.com/DJMcNewgent/Spillway.git"
spillway engines install spillway-engines-0.5.0-win-cuda12.zip
```

No CUDA toolkit is needed; the engines use the CUDA runtime that ships with the llama.cpp CUDA build. They were
built and tested on RTX 30 and 40 series cards. To build them yourself, clone the repository and run the scripts
in `engine\` (CUDA 12 and the Visual Studio build tools).

## Commands

```bat
spillway run   MODEL        :: serve; OpenAI API at http://127.0.0.1:8080/v1
spillway chat  MODEL        :: chat in the terminal
spillway plan  MODEL        :: show the placement and the llama.cpp command, start nothing
spillway tune  MODEL        :: the full search instead of the three minute one
spillway check MODEL        :: same questions with drafting on and off, compare the answers
spillway doctor             :: settings and drivers that silently cost speed
spillway hw                 :: what Spillway sees of this machine
spillway engines            :: which native engines are installed
```

`--backend native` or `--backend llama` forces a backend. `--no-tune` skips the first run measuring.

## What has been measured

Everything below comes from one test PC: RTX 4090 and RTX 3090 Ti, Threadripper 7970X, 128 GB RAM, Windows.

### Every model, no flags

Every chat model file on that PC (25 files, 4 GB to 100 GB, ten architectures) was started with
`spillway run MODEL` and nothing else, then asked a question with a known answer. 23 start and answer correctly.
The other two are files no current runtime can load (one damaged, one in a 2023 format), and each gets a one
sentence explanation. The script is `tools\audit_all.py`.

| Model | Size | Backend chosen | tok/s |
|---|---|---|---|
| Qwen3.6 35B A3B Q4_K_S | 20 GB | native | 265 |
| Gemma 4 26B A4B Q4_K_M | 16 GB | native | 186 to 202 |
| Nemotron 3.5 Bolt 74B A9B (24GB file) | 21 GB | native | 165 |
| Qwen3.8 27B Q4_K_M | 16 GB | llama.cpp | 79 to 85 |
| Gemma 4 31B Q4_K_M | 17 GB | llama.cpp | 60 |
| Qwen3.8 Flash Next IQ3_M | 83 GB, larger than both cards | llama.cpp | 35 |

Speeds are from a single 220 token request per model. They show that the automatic choice is sane; they are not
benchmarks.

### Against stock llama.cpp, 15 models

Eight of the most downloaded GGUF models on Hugging Face in December 2026, plus seven others, each run twice on
the test PC with the same three requests (an explanation, new code, an edit of an existing file), greedy decoding:

* **Stock llama.cpp:** `llama-server -m MODEL`, no other settings. This is what most guides tell people to run.
* **Spillway:** `spillway run MODEL`, no flags.

| Model | Size | Stock llama.cpp | Spillway | Gain | Spillway backend |
|---|---|---|---|---|---|
| Qwen3 4B Q4_K_M | 2.3 GB | 217 | 245 | 1.13x | llama.cpp |
| Nemotron 3.5 Bolt E4B Q4_K_XL | 4.7 GB | 134 | 171 | 1.28x | llama.cpp |
| Gemma 4 E4B Q4_K_M | 5.0 GB | 143 | 169 | 1.18x | llama.cpp |
| Ornith 1.5 9B Q4_K_M | 5.4 GB | 131 | 219 | 1.68x | llama.cpp |
| Qwen3 8B Q6_K | 6.3 GB | 119 | 138 | 1.16x | llama.cpp |
| Qwen3 14B Q4_K_M | 8.4 GB | 86 | 104 | 1.20x | llama.cpp |
| gpt-oss 20b MXFP4 | 11.3 GB | 206 | 235 | 1.14x | llama.cpp |
| LFM2.5 24B A2B Q4_K_XL | 13.9 GB | 236 | 282 | 1.20x | llama.cpp |
| Qwen3.8 27B Q4_K_S | 14.3 GB | 49 | 120 | 2.47x | llama.cpp |
| Gemma 4 26B A4B Q4_K_M | 15.6 GB | 144 | 219 | 1.52x | native |
| Qwen3 Coder 30B A3B Q4_K_M | 17.3 GB | 175 | 257 | 1.46x | llama.cpp |
| Gemma 4 31B Q4_K_M | 17.4 GB | 40 | 105 | 2.60x | llama.cpp |
| Qwen3.6 35B A3B Q4_K_S | 19.9 GB | 148 | 325 | 2.19x | native |
| Ornith 1.5 35B A3B Q4_K_M | 20.2 GB | 168 | 299 | 1.78x | native |
| Nemotron 3.5 Bolt 74B A9B (24GB file) | 20.5 GB | 92 | 244 | 2.65x | native |

Tokens per second over the three requests. Spillway was faster on all 15, by 13 percent to 2.65 times.

How to read it:

* Eleven of the fifteen ran on llama.cpp in both columns. There the gain comes only from Spillway's placement
  and the settings it measured: which GPU, how the model is split, and whether a draft model or draft head pays.
  The largest gains (Qwen3.8 27B, Gemma 4 31B) come from placement together with draft heads and draft models,
  which stock llama.cpp does not turn on by itself.
* Four ran on Spillway's native engines. Their cross request answer store was switched off for this test,
  because the requests repeat and it would otherwise replay old answers at over 1,000 tok/s.
* "Stock" means no settings. Someone who tunes llama.cpp by hand can close much of the gap on the llama.cpp rows;
  doing that for you is the point of Spillway. Against llama.cpp with settings tuned by Spillway, the native
  Nemotron engine finished three mixed requests in 4.7 s against 6.0 s.
* One machine, one run per model. Repeated runs of the stock column varied by up to about 20 percent.

The script is `tools\compare_stock.py`.

### Smaller PCs, simulated

The same audit was repeated with the planner told that the PC is smaller: one 8 GB card, one 12 GB card, or no
GPU, each with 32 GB RAM. Every loadable file started and answered correctly, and the GPU memory really used
stayed inside the simulated card in every case.

| Kind of model | One 8 GB card | One 12 GB card | No GPU |
|---|---|---|---|
| Up to 6 GB | 106 to 163 | 120 to 167 | 14 to 30 |
| Sparse, 16 to 20 GB (Gemma 4 26B, Qwen3.6 35B) | 53 to 61 | 62 to 125 | 18 to 39 |
| Dense, 14 to 17 GB | 5 to 14 | 8 to 20 | 4 to 9 |

tok/s, single requests, about 15 percent noise. **Only memory was limited in this test.** The processor was still
a Threadripper, so an ordinary PC will be slower, most of all without a GPU. What the table does show: sparse
models stay usable on small hardware, and dense models that do not fit the card are held back by how fast RAM can
be read.

## Known limits

* **One test machine.** Nothing here has run on a second real PC. The small PC numbers are simulations.
* **Windows and NVIDIA.** On Linux (Ubuntu 22.04) the install, hardware detection and planner work; serving has
  not been run there. macOS is untested. AMD and Intel GPUs are untested.
* **The first run of a model takes about three minutes** on the llama.cpp backend while it measures. Later runs
  start right away.
* **Native engines** cover four model families, need an RTX 30 or 40 series card, run one model per process, and
  hold as much context as one card allows. Longer prompts and images are handed to llama.cpp inside the server.
* Scripts in `tests\` and `tools\` look for models under `SPILLWAY_MODELS` and name specific model files. Set the
  variable or pass your own path.

## Help wanted

The most useful thing anyone can do is run it on hardware that is not the test PC and say what happened:

```bat
spillway hw
spillway run YOUR_MODEL.gguf
```

Open an issue with the output of `spillway hw`, the model file name, whether it started, and the speed it
reported. Failures are the valuable ones: a model that did not load, a placement that went over the card, a
first run that picked something slow. Laptops, 8 GB cards, older cards, Linux and CPU only machines are all
untested ground.

## How it works, in more detail

* [`docs/automatic-settings.md`](docs/automatic-settings.md): how the backend is chosen, how placement and the
  one time measuring work, the safety net, and how the audits are run.
* [`docs/llama-backend.md`](docs/llama-backend.md) and [`docs/native-engine.md`](docs/native-engine.md): older,
  deeper write ups of each backend.

| Path | What |
|---|---|
| `spillway/` | Command line and the llama.cpp backend: hardware detection, model reader, planner, tuner, chat format |
| `spillway/native/` | Native front end: engine binding, tokenizer, backend choice, self check, server |
| `engine/` | Native engine sources (CUDA) and build scripts |
| `tests/`, `tools/` | Checks against llama.cpp, planner tests, audit, benchmark and profiling scripts |

## Who makes this

Spillway is built and maintained by [CoreDrift](https://coredrift.io).

CoreDrift makes rate intelligence software for freight brokers and carriers. Its products run AI models on
hardware it controls, so that a customer's rates and documents stay with that customer and are never sent to an
outside AI service. Getting good speed out of local models on ordinary hardware is a daily problem in that work,
and Spillway is what grew out of solving it. It is released as open source because the problem is the same for
anyone who runs models on their own machine, whatever they use them for.

Questions, results from your hardware and bug reports are welcome in the
[issues](https://github.com/DJMcNewgent/Spillway/issues).

## License

MIT, copyright CoreDrift LLC. [llama.cpp](https://github.com/ggml-org/llama.cpp) is a separate project under its own MIT license; Spillway
downloads it and does not include or modify it.

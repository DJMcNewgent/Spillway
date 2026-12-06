# Spillway

Run any GGUF model with the fastest settings for your machine, found automatically.

```bat
spillway run D:\models\model.gguf
```

That is the whole interface. Spillway reads the model file, looks at your GPUs, CPU and RAM, decides where every
part of the model goes, measures a few variants once, remembers the winner, and serves an OpenAI compatible API.
No flags, no tuning, no testing on your side.

**Status: experimental, version 0.5.** Developed and tested on one Windows PC with NVIDIA cards. Smaller PCs were
tested by simulation on that machine (see below). On Linux (Ubuntu 22.04 under WSL) the install, hardware detection,
planner and its tests work; serving has not been run there. macOS is untested.

## What it does by itself

* **Places the model.** Fits it on one GPU when it can, splits it across GPUs, CPU and RAM when it cannot. For
  sparse (mixture of experts) models it keeps the always used parts on the GPU and the experts where they fit.
* **Plans with the memory that is free right now.** RAM, GPU memory, and on Windows the commit limit, which GPU
  memory also counts against. If copying weights into RAM would not fit, they are read from disk on demand.
* **Measures once.** The first run of a model tests placements, draft models and draft lengths for about 3 minutes
  (`--tune-budget`), saves the winner as a profile, and later runs start with it. `--no-tune` skips it.
* **Checks the result against the real card.** During measuring it compares the GPU memory really in use with the
  size of the card and packs looser if the estimate was off.
* **Finds draft models.** A built in draft head, a drafter beside the model, or one published on Hugging Face (it
  shows the size and asks before downloading; `--offline` never looks). Drafts are verified by the model, so the
  output quality does not change.
* **Loads the image projector.** An `mmproj` file beside the model is loaded when it fits. `--no-mmproj` for text only.
* **Handles files without a chat template.** It tries the plausible chat formats once with a question whose answer
  is known and keeps the one under which the model answers and stops.
* **Says what is wrong in one sentence** when a file is damaged, in an obsolete format, on a slow drive, or does not
  fit in the memory that is free.

## Two backends, chosen for you

* **llama.cpp** runs every model. Spillway downloads a stock release build on first use (it asks first) or uses one
  you point it to (`spillway config --llama-dir <folder>`), and drives it with its own placement.
* **Native engines** (`engine/`, `spillway/native/`) are Spillway's own CUDA engines for a few model families:
  Qwen3.5/3.6 MoE, Gemma 4 26B A4B, Nemotron 3.5 Bolt, and an experimental one for Qwen3.8 Flash Next. They are used
  only when the model fits on one GPU, the GPU family has been tested, and a first use self check passes (the model
  is loaded in a child process and asked a question with a known answer). Otherwise llama.cpp serves, and a line
  says why. The engines are separate from the pip package. Either build them in this folder (`engine\build.bat`,
  `engine\g4_build.bat`, `engine\nemo_build.bat`; CUDA 12.x and the Visual Studio build tools), or install prebuilt
  ones: `spillway engines install spillway-engines-0.5.0-win-cuda12.zip` (attached to the release; Windows, built
  and tested on RTX 30 and 40 series cards). `spillway engines` shows what is found, `spillway engines pack` makes
  the zip from a build. Prebuilt engines use the CUDA runtime that comes with the llama.cpp CUDA build.

`--backend native` or `--backend llama` forces one.

## Install

```bat
pip install .                              :: from this folder; puts a `spillway` command on PATH
spillway run D:\models\model.gguf
```

Installed this way, Spillway keeps settings, profiles and the downloaded llama.cpp in `%LOCALAPPDATA%\Spillway`
(`SPILLWAY_HOME` overrides). Run from this folder instead (`spillway.bat ...`) and everything stays here.
Needs Python 3.10 or newer; `psutil` and `py-cpuinfo` are installed with it. For the native engines install the
extra as well: `pip install ".[native]"` (numpy, regex, jinja2). Without them llama.cpp serves and a line says so.

## Commands

```bat
spillway run   MODEL        :: serve; OpenAI API at http://127.0.0.1:8080/v1
spillway chat  MODEL        :: terminal chat
spillway plan  MODEL        :: show the placement and the llama.cpp command, start nothing
spillway tune  MODEL        :: the full search instead of the 3 minute one
spillway check MODEL        :: same questions with drafting on and off, compare the answers
spillway doctor             :: settings and drivers that silently cost speed
spillway hw                 :: what Spillway sees of this machine
```

## Measured

Test PC: RTX 4090 and RTX 3090 Ti, Threadripper 7970X, 128 GB RAM, Windows. Every chat model file on it was started
with `spillway run MODEL` and nothing else (`tools\audit_all.py`): 23 of 25 start and answer correctly; the other two
are files no current runtime can load and get a one sentence explanation. Speeds are from one 220 token request per
model, so they are sanity numbers, not benchmarks.

| Model | Size | Backend chosen | tok/s |
|---|---|---|---|
| Qwen3.6 35B A3B UD Q4_K_S | 20 GB | native | 265 |
| Gemma 4 26B A4B Q4_K_M | 16 GB | native | 186 to 202 |
| Nemotron 3.5 Bolt 74B A9B (24GB file) | 21 GB | native | 165 |
| Qwen3.8 27B Q4_K_M | 16 GB | llama.cpp | 79 to 85 |
| gemma 4 31B Q4_K_M | 17 GB | llama.cpp | 60 |
| Qwen3.8 Flash Next FLE IQ3_M | 83 GB, larger than both cards | llama.cpp | 35 |

The same audit with the planners told the PC is smaller (`SPILLWAY_SIM_GPUS`, `SPILLWAY_SIM_VRAM_MB`,
`SPILLWAY_SIM_RAM_MB`), 32 GB RAM in each case. Every loadable file started and answered correctly, and the GPU
memory really used stayed inside the simulated card. Only memory is limited in this test; the CPU is still a
Threadripper, so an ordinary PC will be slower, most of all without a GPU.

| Kind of model | One 8 GB card | One 12 GB card | No GPU |
|---|---|---|---|
| Up to 6 GB | 106 to 163 | 120 to 167 | 14 to 30 |
| Sparse, 16 to 20 GB (Gemma 4 26B, Qwen3.6 35B) | 53 to 61 | 62 to 125 | 18 to 39 |
| Dense, 14 to 17 GB | 5 to 14 | 8 to 20 | 4 to 9 |

Sparse models stay usable on small hardware. Dense models that do not fit the card are limited by how fast RAM can
be read; where the file has a built in draft head, Spillway finds it in the first run and that roughly doubles the
speed (7 to 13 tok/s on the 8 GB card, 5 to 8 without a GPU). Single request numbers vary by about 15 percent.

## Known limits

* Tested on one machine. The small PC results are simulations of memory limits, not real small PCs.
* The first run of a model on llama.cpp spends about 3 minutes measuring.
* Native engines: Windows, NVIDIA RTX 30 and 40 series only, one model per process, native
  context limited by one card (longer prompts and images switch to llama.cpp inside the server).
* Scripts in `tests\` and `tools\` look for models under `SPILLWAY_MODELS` (default `C:\AI\MODELS`) and name the
  author's model files. Set the variable or pass your own path.

## Layout

| Path | What |
|---|---|
| `spillway/` | Command line and the llama.cpp backend: hardware detection, model reader, planner, tuner, doctor, chat format |
| `spillway/native/` | Native front end: engine binding, tokenizer, backend choice, self check, server |
| `engine/` | Native engine sources (CUDA) and build scripts |
| `tests/` | Checks against llama.cpp, planner tests, server and tool call checks |
| `tools/` | Audit, benchmark and profiling scripts |
| `docs/` | `automatic-settings.md` (how settings are chosen and tested) and older write ups of both backends |

## License

MIT. llama.cpp is a separate project under its own MIT license and is downloaded, not included.

# How Spillway picks settings by itself (state of December 2026)

The goal: any user loads any model and gets the settings that run best on their computer, with no work and no
testing on their side. This page describes what happens between `spillway run MODEL` and the first answer, and how
that behaviour is tested. `llama-backend.md` and `native-engine.md` are older and go deeper into each backend.

## 1. Choosing the backend

`spillway/native/planner.py` decides. A native engine serves only when all of these hold:

* the architecture and the weight types in the file are ones an engine supports (Qwen3.5/3.6 MoE, Gemma 4 26B A4B,
  Nemotron 3.5 Bolt in its 24GB packing, Qwen3.8 Flash Next experimentally);
* the model fits on one GPU with room for its buffers;
* the engine library is present: built on this machine (`engine\*_build.bat`) or installed from the prebuilt zip
  (`spillway engines install`), and the Python packages of the `native` extra are installed;
* the safety net agrees (`spillway/native/selfcheck.py`): the GPU family is one the engines were tested on, and on
  first use a child process loads the model and answers a question with a known answer. The result is remembered per
  model file, GPU and engine build in `cache/native_state.json`.

In every other case llama.cpp serves, and one line says why. A native load that fails at start also falls back.
Inside the native server, images and prompts longer than the native context are handed to llama.cpp and back.

Switches: `--backend native|llama`, `SPILLWAY_NATIVE_CHECK=0` (skip the self check), `SPILLWAY_NATIVE_RECHECK=1`.

## 2. Placement on llama.cpp

`spillway/planner.py` reads the tensor list of the GGUF and the hardware (`spillway/hardware.py`) and decides which
tensors go to which GPU and which stay in RAM, the context length, the KV cache type, threads, and the load mode.

* Memory is taken as what is free now. On Windows that includes the commit limit (RAM plus page file), because
  memory on the GPUs is charged against it as well. Weights that the CPU computes on are copied into RAM only when
  that fits; otherwise they are read from disk on demand (mmap).
* Sparse models: always used tensors on the GPU first, then experts, optionally an expert cache. A cache smaller
  than 2.5 tokens' worth of experts is not used (llama.cpp refuses one below a single token).
* An image projector beside the model and a draft model are given room before the weights.

## 3. Measuring, once

`spillway/tuner.py`, first run of a model on a machine, time box 180 s (`--tune-budget`):

1. Start the planner's choice. If it does not load: read weights from disk instead of copying, then pack the GPUs
   looser, up to six tries. If the model loads but a card holds more than it has (measured with `nvidia-smi`), give
   back exactly the overshoot and try again. If nothing loads, stop with one sentence.
2. Try drafting first (built in MTP head, draft model, n-gram), then expert and dense placement variants, threads,
   load mode, batch size, while time remains. Each test request is limited to 20 s of generation so that slow
   machines still get several candidates tested.
3. Save the winner in `profiles/`. Later runs start with it. `spillway tune MODEL` runs the full search.

## 4. Things that are not speed

* A file without a chat template (`spillway/template.py`): candidates are built from the marker tokens in the
  file's vocabulary, plus ChatML written as text with a stop string. Each is tried once with a known question; the
  first under which the model answers and stops by itself is kept (`cache/template_choice.json`).
* A slow drive is detected by a 32 MB read sample and announced with the expected loading time.
* Damaged headers and GGUF version 1 files are reported in one sentence before anything is started.

## 5. How this is tested

`tools\audit_all.py` (run by `tools\audit_all.bat`): for every chat model under a folder (`SPILLWAY_MODELS`, default
`C:\AI\MODELS`), start `spillway run MODEL --port P` with nothing else, wait for the server, ask a question with a
known answer and one longer request, and record backend, time to first answer, speed and the GPU memory in use.
Results are appended per file, so an interrupted run resumes.

Smaller machines are simulated by telling the planners that the PC is smaller (`tools\audit_sim.bat TAG GPUS VRAM_MB
RAM_MB`):

| Variable | Meaning |
|---|---|
| `SPILLWAY_SIM_GPUS` | card indices that exist; `none` for a PC without a GPU (the servers then see none either) |
| `SPILLWAY_SIM_VRAM_MB` | plan as if each card had this much memory |
| `SPILLWAY_SIM_RAM_MB` | plan as if the PC had this much RAM |

The audit checks the memory really used against the simulated card. Only memory is limited this way; processor,
disk and driver stay those of the test machine.

Results of the December 2026 runs are in the README.

## 6. Open

* A real second machine, an ordinary desktop processor, Linux.
* The first run on llama.cpp still takes about three minutes.
* Native engines are built from source for RTX 30 and 40 series cards and are not packaged.

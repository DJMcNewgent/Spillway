"""Spillway: a fast, self-tuning way to run LLMs locally.

Two backends behind one command. The native engine (engine/, spillway/native/) is Spillway's own CUDA inference
engine: it is used when the model's architecture is supported and the model fits on one GPU. Everything else runs on
llama.cpp with Spillway's placement: it reads the GGUF, detects GPUs, CPU and RAM, works out where every tensor goes
(VRAM or system RAM), predicts speed, optionally benchmarks candidates, and launches llama.cpp with the winner.
"""
__version__ = "0.5.0"

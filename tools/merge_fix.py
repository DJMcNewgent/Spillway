"""One-time follow-up to merge_native.py: wire the native front end into the spillway package."""
import re
from pathlib import Path

R = Path(__file__).resolve().parent.parent
bad = 0


def sub(path, pairs, regex=False):
    global bad
    p = R / path
    s = p.read_text(encoding="utf-8")
    for old, new in pairs:
        if regex:
            s2, n = re.subn(old, new, s, flags=re.S)
        else:
            n = s.count(old); s2 = s.replace(old, new)
        if n == 0 and new not in s:
            print("NOT FOUND", path, repr(old[:60])); bad += 1
        s = s2
    p.write_text(s, encoding="utf-8", newline="")


sub("spillway/native/planner.py", [
    ("ROOT = Path(__file__).resolve().parent.parent\n", "ROOT = Path(__file__).resolve().parent.parent.parent   # the Spillway folder\n"),
    ("fits one GPU, otherwise Spillway (tuned llama.cpp placement across GPUs, CPU and RAM).",
     "fits one GPU, otherwise llama.cpp with tuned placement across GPUs, CPU and RAM."),
    ("# native | spillway", "# native | llama"),
    ('s = "backend: Spillway (llama.cpp with tuned placement)"', 's = "backend: llama.cpp with tuned placement across GPUs, CPU and RAM"'),
    ('backend == "spillway"', 'backend == "llama"'),
    ('Choice("spillway"', 'Choice("llama"'),
    ("""    sd = spillway_dir()
    if sd and str(sd) not in sys.path:
        sys.path.insert(0, str(sd))
    try:
        from spillway.hardware import detect_nvidia""", """    try:
        from ..hardware import detect_nvidia"""),
])
sub("spillway/native/planner.py", [(r"def spillway_dir\(\) -> Path \| None:\n.*?\n\n\ndef detect_gpus",
                                    "def spillway_dir() -> Path | None:\n    return ROOT\n\n\ndef detect_gpus")], regex=True)
sub("spillway/native/engine.py", [("ROOT = Path(__file__).resolve().parent.parent\n", "ROOT = Path(__file__).resolve().parent.parent.parent\n")])
sub("spillway/native/bench.py", [('"""fmf bench:', '"""spillway bench (native engine):'),
                                 ("llama-bench not found (Spillway's llama.cpp folder)", "llama-bench not found (run: spillway fetch-llama)")])
sub("tests/long_ctx_check.py", [('(root / "fmf")', '(root / "spillway" / "native")')])
sub("tests/test_server.py", [("`fmf serve`", "`spillway run` on the native engine"),
                             ('str(ROOT / "fmf.py"), "serve"', 'str(ROOT / "spillway.py"), "run"')])
sub("tests/test_tokenizer.py", [("Compare fmf's tokenizer", "Compare the native tokenizer")])
(R / "spillway/native/__init__.py").write_text(
    '"""Spillway\'s native engine front end: engine binding, tokenizer, chat template, planner, server, bench."""\n', encoding="utf-8")

sub("spillway/__init__.py", [(r'""".*?"""', '''"""Spillway: a fast, self-tuning way to run LLMs locally.

Two backends behind one command. The native engine (engine/, spillway/native/) is Spillway's own CUDA inference
engine: it is used when the model's architecture is supported and the model fits on one GPU. Everything else runs on
llama.cpp with Spillway's placement: it reads the GGUF, detects GPUs, CPU and RAM, works out where every tensor goes
(VRAM or system RAM), predicts speed, optionally benchmarks candidates, and launches llama.cpp with the winner.
"""'''), (r'__version__ = "0\.2\.0"', '__version__ = "0.3.0"')], regex=True)
sub("spillway/cli.py", [
    ('"""Command line interface: hw | doctor | inspect | plan | bench | tune | run | fetch-llama | config."""',
     '"""Command line interface: hw | doctor | inspect | plan | bench | tune | run | chat | generate | fetch-llama | config.\n\n'
     'plan, run (alias serve), bench, chat and generate go to the native engine first (spillway.native.cli.dispatch);\n'
     'whatever it does not take over is handled here on the llama.cpp backend."""'),
    ('    ap = argparse.ArgumentParser(prog="spillway", description="Run models larger than your VRAM, fast. "\n'
     '                                 "Auto-places weights across GPU(s), CPU and RAM for any GGUF model.")',
     '    argv = list(sys.argv[1:] if argv is None else argv)\n'
     '    from .native.cli import dispatch\n'
     '    handled, argv = dispatch(argv)\n'
     '    if handled:\n'
     '        return\n'
     '    ap = argparse.ArgumentParser(prog="spillway", description="A fast, self-tuning way to run LLMs locally. Uses "\n'
     '                                 "Spillway\'s native engine when the model is supported and fits one GPU, else "\n'
     '                                 "llama.cpp with weights auto-placed across GPU(s), CPU and RAM. "\n'
     '                                 "--backend native|llama forces one (plan, run, bench, chat).")'),
    ('    p = sub.add_parser("fetch-llama", help=',
     '    sub.add_parser("chat", help="chat in the terminal (spillway chat MODEL [--system S] [--no-think])")\n'
     '    sub.add_parser("generate", help="raw completion on the native engine (spillway generate MODEL \\"prompt\\")")\n\n'
     '    p = sub.add_parser("fetch-llama", help='),
    ('    argv = list(sys.argv[1:] if argv is None else argv)\n    extra: list[str] = []', '    extra: list[str] = []'),
])
print("FAILED" if bad else "ok")

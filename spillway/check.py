"""spillway check: does drafting change the answers?

Speculative decoding is meant to be free: every token kept is one the model itself would have picked. In practice a
drafter can be wired wrongly, and verifying several tokens in one pass changes floating point rounding, so the same
greedy request can drift apart at a point where two tokens are nearly tied. This command measures it instead of
assuming it: the same requests, greedy, once with the chosen settings and once with drafting switched off.

* 12 short questions with one right answer: is each answered correctly, with and without drafting?
* 4 longer answers: are the two texts identical, and if not, how far in do they part?
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
import urllib.request

from . import bench
from .llama import render_args

FACTS = [
    ("What is 17 * 23? Answer with the number only.", r"\b391\b"),
    ("What is the capital of Australia? Answer with one word.", r"canberra"),
    ("How many days are in a leap year? Answer with the number only.", r"\b366\b"),
    ("What is the chemical symbol for sodium? Answer with the symbol only.", r"\bNa\b"),
    ("Sort these numbers from smallest to largest, comma separated: 42, 7, 19, 3, 88, 51",
     r"3\s*,\s*7\s*,\s*19\s*,\s*42\s*,\s*51\s*,\s*88"),
    ("What is 2 to the power of 12? Answer with the number only.", r"\b4,?096\b"),
    ("Which planet is closest to the Sun? Answer with one word.", r"mercury"),
    ("Convert 100 degrees Celsius to Fahrenheit. Answer with the number only.", r"\b212\b"),
    ("What is the next number in this sequence: 2, 6, 12, 20, 30, ? Answer with the number only.", r"\b42\b"),
    ("In what year did a human first walk on the Moon? Answer with the number only.", r"\b1969\b"),
    ("Write a Python function named add that returns the sum of its two arguments. Code only.",
     r"def add\(.*\).*:\s*(?:\n.*)*return"),
    ("A train travels 180 km in 2.5 hours. What is its average speed in km/h? Answer with the number only.", r"\b72\b"),
]
LONG = [
    "Explain in about 150 words how a heat pump can heat a house in winter.",
    "Write a Python function that merges overlapping time intervals given as a list of (start, end) tuples. "
    "Include type hints and a docstring.",
    "Describe the three steps of the TCP handshake in plain language.",
    "Write the opening paragraph of a short story about a lighthouse keeper who finds a message in a bottle.",
]


def _answers(server: str, settings: dict, model_path: str, caps: dict, label: str) -> dict:
    port = bench._free_port()
    argv = [server] + render_args(settings, model_path, caps) + ["--host", "127.0.0.1", "--port", str(port)]
    if caps.get("no_webui"):
        argv.append("--no-webui")
    bench.LOGS.mkdir(parents=True, exist_ok=True)
    log_path = bench.LOGS / f"check_{label}.log"
    env = dict(os.environ, **(settings.get("env") or {}))
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8", errors="replace") as logf:
        proc = subprocess.Popen(argv, stdout=logf, stderr=subprocess.STDOUT, env=env)
        try:
            while not bench._healthy(port):
                if proc.poll() is not None:
                    raise RuntimeError(f"llama-server stopped while loading (log: {log_path})")
                if time.time() - t0 > 1800:
                    raise RuntimeError("llama-server did not finish loading in 30 minutes")
                time.sleep(1.0)
            logf.flush()
            if settings.get("spec") and "failed to initialize speculative" in log_path.read_text(encoding="utf-8", errors="replace"):
                raise RuntimeError(f"the draft model was rejected by llama-server (log: {log_path})")
            out, gen_tok, gen_ms, drafted, accepted = [], 0.0, 0.0, 0, 0
            for prompt, n in [(p, 96) for p, _ in FACTS] + [(p, 220) for p in LONG]:
                body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": n, "temperature": 0.0,
                        "top_k": 1, "seed": 1, "cache_prompt": False,
                        "chat_template_kwargs": {"enable_thinking": False}}
                r = bench._post(f"http://127.0.0.1:{port}/v1/chat/completions", body, timeout=900)
                out.append((r["choices"][0]["message"].get("content") or "").strip())
                t = r.get("timings") or {}
                gen_tok += t.get("predicted_n", 0)
                gen_ms += t.get("predicted_ms", 0.0)
                drafted += t.get("draft_n", 0) or 0
                accepted += t.get("draft_n_accepted", 0) or 0
            return {"text": out, "tps": gen_tok / gen_ms * 1000 if gen_ms else 0.0,
                    "accept": accepted / drafted if drafted else None}
        finally:
            bench._stop(proc)


def _same_prefix(a: str, b: str) -> float:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n / max(len(a), len(b), 1)


def run(server: str, settings: dict, model_path: str, caps: dict) -> dict:
    spec = settings.get("spec")
    if not spec or not spec.get("types"):
        print("These settings do not use drafting, so there is nothing to compare.")
        return {}
    plain = dict(settings, spec=None)
    print(f"Drafting on  ({', '.join(spec['types'])}, up to {spec.get('n_max', '?')} tokens) ...", flush=True)
    on = _answers(server, settings, model_path, caps, "drafting_on")
    print("Drafting off ...", flush=True)
    off = _answers(server, plain, model_path, caps, "drafting_off")

    nf = len(FACTS)
    ok_on = [bool(re.search(rx, t, re.I | re.S)) for (_, rx), t in zip(FACTS, on["text"][:nf])]
    ok_off = [bool(re.search(rx, t, re.I | re.S)) for (_, rx), t in zip(FACTS, off["text"][:nf])]
    same = [a == b for a, b in zip(on["text"], off["text"])]
    prefix = [_same_prefix(a, b) for a, b in zip(on["text"][nf:], off["text"][nf:])]
    res = {"correct_on": sum(ok_on), "correct_off": sum(ok_off), "questions": nf,
           "identical_short": sum(same[:nf]), "identical_long": sum(same[nf:]), "long": len(LONG),
           "long_shared_start": round(sum(prefix) / len(prefix), 3), "tps_on": round(on["tps"], 1),
           "tps_off": round(off["tps"], 1), "accept": on["accept"]}
    print(f"\nSpeed on these requests:   {res['tps_on']:.1f} tok/s with drafting, {res['tps_off']:.1f} without"
          + (f"  (drafts accepted {on['accept'] * 100:.0f}%)" if on["accept"] is not None else ""))
    print(f"Short questions correct:   {res['correct_on']} of {nf} with drafting, {res['correct_off']} of {nf} without")
    print(f"Identical short answers:   {res['identical_short']} of {nf}")
    print(f"Identical long answers:    {res['identical_long']} of {len(LONG)}"
          f"   (texts share the first {res['long_shared_start'] * 100:.0f}% on average)")
    for i, (a, b) in enumerate(zip(ok_on, ok_off)):
        if a != b:
            print(f"   differs: \"{FACTS[i][0][:60]}\"  with drafting: {on['text'][i][:40]!r}   without: {off['text'][i][:40]!r}")
    if res["correct_on"] < res["correct_off"]:
        print("Verdict: drafting gave a WORSE result on a question the model answers correctly without it.")
    elif res["identical_short"] == nf and res["identical_long"] == len(LONG):
        print("Verdict: identical output. Drafting changes speed only.")
    else:
        print("Verdict: same correctness on the questions with one right answer. Some texts are worded differently "
              "from the point shown in the saved answers on; this check does not establish why (rounding in batched "
              "verification is the usual cause), so read both versions if exact repeatability matters to you.")
    res["answers_on"], res["answers_off"] = on["text"], off["text"]
    return res


def save(res: dict, path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)

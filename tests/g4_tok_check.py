"""Gemma 4 tokenizer and chat template of the native runtime against llama.cpp.
1. The three benchmark prompts, rendered and tokenized here, against the ids llama.cpp produced (logs/g4_ids_*.txt).
2. A set of awkward strings against llama-server /tokenize, and decoding against /detokenize.
usage: g4_tok_check.py MODEL.gguf"""
import json, subprocess, sys, time, urllib.request
from pathlib import Path

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))
from spillway.native import gguf_meta  # noqa: E402
from spillway.native.tokenizer import Tokenizer  # noqa: E402
from spillway.native.chat import ChatFormat  # noqa: E402
from spillway.bench import PROMPTS, CODE_SNIPPET  # noqa: E402
from spillway.llama import find_binary  # noqa: E402

t0 = time.time()
meta = gguf_meta.read(sys.argv[1], tensors=False)
tok = Tokenizer(meta)
chat = ChatFormat(meta, tok)
print(f"tokenizer ready in {time.time() - t0:.1f} s: {len(tok.tokens)} tokens, {len(tok.ranks)} merges, template {'ok' if chat.template is not None else 'NOT usable'}, stop ids {chat.stop_ids}")
bad = 0
for name, prompt, _ in PROMPTS:
    f = root / "logs" / f"g4_ids_{name}.txt"
    if not f.exists():
        continue
    want = [int(x) for x in f.read_text().strip().split(",")]
    text = chat.render([{"role": "user", "content": prompt}], enable_thinking=False)
    got = tok.encode(text, add_bos=not text.startswith(chat.bos_text) if chat.bos_text else None)
    same = got == want
    bad += not same
    i = next((k for k, (x, y) in enumerate(zip(got, want)) if x != y), min(len(got), len(want)))
    print(f"prompt {name}: {len(got)} tokens here, {len(want)} from llama.cpp: " + ("identical" if same else f"DIFFERENT at {i}: here {got[i:i + 6]} llama.cpp {want[i:i + 6]}"))

samples = ["Hello world", "  two leading spaces and  double  inside ", "tabs\tand\ttabs\n\n\nthree newlines", "naive cafe: na\u00efve caf\u00e9 \u2014 dash \u201cquotes\u201d",
           "\u65e5\u672c\u8a9e\u306e\u6587\u7ae0\u3068 emoji \U0001F600\U0001F680 mixed", "def f(x):\n    return x ** 2  # comment\n\n\nclass A:\n\tpass\n", "x" * 300 + " " + "ab " * 200,
           "<|turn>user\nliteral markers <turn|> inside text <eos>", "numbers 1234567890 3.14159 1e-9 0xFFEE", "\u00a0nbsp and zero\u200bwidth and \r\n windows line",
           json.dumps({"a": [1, 2, {"b": None}], "text": "quote \" and \\ slash"}), CODE_SNIPPET[:1500], "\U0010FFFF rare \ud7ff \ue000 private", "trailing space ", "\n", " "]
port = 8099
proc = subprocess.Popen([find_binary("llama-server"), "-m", sys.argv[1], "-c", "256", "-ngl", "0", "--port", str(port), "--no-webui", "--no-mmproj"],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def post(path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=120).read())


try:
    for _ in range(300):
        try:
            if urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).status == 200:
                break
        except OSError:
            if proc.poll() is not None:
                sys.exit("llama-server did not start")
            time.sleep(1)
    for sp in (True, False):
        for k, text in enumerate(samples):
            want = post("/tokenize", {"content": text, "add_special": False, "parse_special": sp})["tokens"]
            got = tok.encode(text, special=sp, add_bos=False)
            if got != want:
                bad += 1
                i = next((j for j, (x, y) in enumerate(zip(got, want)) if x != y), min(len(got), len(want)))
                print(f"sample {k} (special tokens {'on' if sp else 'off'}): DIFFERENT at {i}: here {got[i:i + 5]} llama.cpp {want[i:i + 5]}  text {text[:40]!r}")
            elif sp:
                back = post("/detokenize", {"tokens": want})["content"]
                if tok.decode(want) != back:
                    bad += 1
                    print(f"sample {k}: decode differs: here {tok.decode(want)[:60]!r} llama.cpp {back[:60]!r}")
    t1 = time.time(); n = len(tok.encode(CODE_SNIPPET * 20, add_bos=False))
    print(f"speed: {n} tokens encoded in {time.time() - t1:.2f} s")
finally:
    subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
print("ALL MATCH" if not bad else f"{bad} differences")

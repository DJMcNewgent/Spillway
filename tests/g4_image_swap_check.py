"""Gemma 4 through `spillway run` with no backend named (native by default): a text request, a request with an image
(answered by llama.cpp after an engine swap), a second image request (no swap), then text again (swap back).
usage: g4_image_swap_check.py MODEL.gguf"""
import base64, json, os, struct, subprocess, sys, time, urllib.request, zlib
from pathlib import Path

root = Path(__file__).resolve().parent.parent
PORT = 8103
URL = f"http://127.0.0.1:{PORT}"
env = dict(os.environ, PYTHONIOENCODING="utf-8", SPILLWAY_STORE="0")
log = open(root / "logs" / "g4_image_swap_server.log", "w")
proc = subprocess.Popen([sys.executable, str(root / "spillway.py"), "run", sys.argv[1], "--port", str(PORT)], stdout=log, stderr=subprocess.STDOUT, env=env)


def png(rgb, n=128):
    raw = b"".join(b"\x00" + bytes(rgb) * n for _ in range(n))
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", n, n, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def post(content, n=40):
    body = {"messages": [{"role": "user", "content": content}], "max_tokens": n, "temperature": 0.0, "top_k": 1, "seed": 7, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t = time.time(); j = json.loads(urllib.request.urlopen(req, timeout=1800).read())
    return (j["choices"][0]["message"].get("content") or "").strip(), time.time() - t


def backend():
    return json.loads(urllib.request.urlopen(URL + "/v1/models", timeout=10).read())["data"][0]["meta"]["backend"]


def image(rgb, question):
    return [{"type": "text", "text": question}, {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png(rgb)).decode()}}]


ok = True
def check(label, good, detail):
    global ok
    ok = ok and bool(good)
    print(f"{'ok   ' if good else 'FAIL '} {label}: {detail}", flush=True)


try:
    for _ in range(300):
        try:
            urllib.request.urlopen(URL + "/health", timeout=2); break
        except Exception:
            if proc.poll() is not None:
                raise SystemExit("server exited, see logs/g4_image_swap_server.log")
            time.sleep(1)
    check("default backend", backend() == "native", backend())
    a, t = post("What is the capital of France? One word.")
    check("text on the native engine", "paris" in a.lower(), f"{a!r} in {t:.2f} s")
    a, t = post(image((255, 0, 0), "What single color fills this image? One word."))
    check("image, first (engine swap)", "red" in a.lower() and "llama" in backend(), f"{a!r} in {t:.1f} s; backend now {backend()}")
    a, t = post(image((0, 0, 255), "What single color fills this image? One word."))
    check("image, second (no swap)", "blue" in a.lower(), f"{a!r} in {t:.2f} s")
    a, t = post("What is the capital of Japan? One word.")
    check("text again (swap back)", "tokyo" in a.lower() and backend() == "native", f"{a!r} in {t:.1f} s; backend now {backend()}")
    a, t = post("What is the capital of Italy? One word.")
    check("text, native as usual", "rome" in a.lower(), f"{a!r} in {t:.2f} s")
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED", flush=True)
finally:
    subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

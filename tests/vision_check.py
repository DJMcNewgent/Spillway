"""Image input through `spillway run MODEL`: the server must describe a picture it is sent.
The picture is made here: left half red, right half blue. The answer must name both colors.
Usage: py -3.13 tests/vision_check.py MODEL [extra spillway run args]   (log: logs/vision.log, logs/vision.done)"""
import base64, json, struct, subprocess, sys, time, urllib.request, zlib
from pathlib import Path

here = Path(__file__).resolve().parent.parent
model, extra = sys.argv[1], sys.argv[2:]
log, done, port = here / "logs" / "vision.log", here / "logs" / "vision.done", 8096
done.unlink(missing_ok=True)


def png(w=256, h=256):
    rows = b"".join(b"\x00" + b"".join((b"\xff\x00\x00" if x < w // 2 else b"\x00\x00\xff") for x in range(w)) for _ in range(h))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def post(body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())


t0 = time.time()
verdict = "TIMEOUT"
with log.open("w", encoding="utf-8") as out:
    proc = subprocess.Popen([sys.executable, "-u", "-m", "spillway", "run", model, "--port", str(port)] + extra,
                            cwd=here, stdout=out, stderr=subprocess.STDOUT)
    try:
        while time.time() - t0 < 900:
            if proc.poll() is not None:
                verdict = f"EXITED with code {proc.returncode}"
                break
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
                    ok = r.status == 200
            except OSError:
                ok = False
            if not ok:
                time.sleep(2)
                continue
            ready = time.time() - t0
            url = "data:image/png;base64," + base64.b64encode(png()).decode()
            body = {"messages": [{"role": "user", "content": [
                        {"type": "text", "text": "This picture has two halves. Which color is the left half and which color is the right half?"},
                        {"type": "image_url", "image_url": {"url": url}}]}],
                    "max_tokens": 120, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
            try:
                r = post(body)
                text = (r["choices"][0]["message"].get("content") or "").strip()
                good = "red" in text.lower() and "blue" in text.lower()
                t = r.get("timings", {})
                verdict = (f"{'PASS' if good else 'FAIL'} after {ready:.0f} s: {text[:200]!r} "
                           f"({t.get('predicted_per_second', 0):.0f} tok/s)")
            except Exception as e:
                verdict = f"FAIL: image request refused: {type(e).__name__}: {e}"
            break
    finally:
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
with log.open("a", encoding="utf-8") as out:
    out.write(f"\nRESULT: {verdict}\n")
done.write_text(verdict)

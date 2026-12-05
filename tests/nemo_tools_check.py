"""Nemotron on the native engine (copy of g4_tools_check.py with this model's markers) through the OpenAI style API: reasoning split, tool calls (plain and streamed),
a tool result turn, and JSON held to a schema.
usage: g4_tools_check.py MODEL.gguf"""
import json, os, subprocess, sys, time, urllib.request
from pathlib import Path

root = Path(__file__).resolve().parent.parent
PORT = 8102
URL = f"http://127.0.0.1:{PORT}"
env = dict(os.environ, PYTHONIOENCODING="utf-8", SPILLWAY_STORE="0")
log = open(root / "logs" / "nemo_tools_server.log", "w")
proc = subprocess.Popen([sys.executable, str(root / "spillway.py"), "run", sys.argv[1], "--backend", "native", "--port", str(PORT)], stdout=log, stderr=subprocess.STDOUT, env=env)
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}}]
MARKS = ("<think>", "</think>", "<tool_call>", "</tool_call>", "<|im_end|>", "<|im_start|>")


def post(body):
    body = {"max_tokens": 300, "temperature": 0.0, "top_k": 1, "seed": 7, **body}
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t = time.time(); r = urllib.request.urlopen(req, timeout=600)
    if not body.get("stream"):
        j = json.loads(r.read()); j["_wall"] = time.time() - t
        return j
    out = {"content": "", "reasoning": "", "tool_calls": [], "finish": None}
    for line in r:
        line = line.strip()
        if not line.startswith(b"data: ") or line == b"data: [DONE]":
            continue
        ch = json.loads(line[6:])["choices"][0]; d = ch.get("delta", {})
        out["content"] += d.get("content") or ""; out["reasoning"] += d.get("reasoning_content") or ""
        out["tool_calls"] += d.get("tool_calls") or []; out["finish"] = ch.get("finish_reason") or out["finish"]
    return out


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
                raise SystemExit("server exited, see logs/nemo_tools_server.log")
            time.sleep(1)
    q = [{"role": "user", "content": "What is 17 times 23? Think it through, then answer with the number."}]
    j = post({"messages": q, "max_tokens": 600}); m = j["choices"][0]["message"]
    c, r = m.get("content") or "", m.get("reasoning_content") or ""
    print("   ", j["choices"][0]["finish_reason"], j.get("usage"), repr(r[-120:]), flush=True)
    check("thinking on", "391" in c and r and not any(k in c + r for k in MARKS), f"reasoning {len(r)} chars {r[:60]!r}; answer {c[:60]!r}")
    m = post({"messages": q, "chat_template_kwargs": {"enable_thinking": False}})["choices"][0]["message"]
    c = m.get("content") or ""
    check("thinking off", "391" in c and not m.get("reasoning_content") and not any(k in c for k in MARKS), f"answer {c[:80]!r}")

    ask = [{"role": "user", "content": "What is the weather in Oslo for the next 2 days? Use the tool."}]
    j = post({"messages": ask, "tools": TOOLS, "chat_template_kwargs": {"enable_thinking": False}})
    ch = j["choices"][0]; calls = ch["message"].get("tool_calls") or []
    args = json.loads(calls[0]["function"]["arguments"]) if calls else {}
    check("tool call", ch["finish_reason"] == "tool_calls" and calls and calls[0]["function"]["name"] == "get_weather" and str(args.get("city", "")).lower() == "oslo",
          f"finish {ch['finish_reason']}, calls {[(x['function']['name'], x['function']['arguments']) for x in calls]}, content {ch['message'].get('content')!r}")
    s = post({"messages": ask, "tools": TOOLS, "stream": True, "chat_template_kwargs": {"enable_thinking": False}})
    check("tool call, streamed", s["finish"] == "tool_calls" and s["tool_calls"] and not any(k in s["content"] for k in MARKS),
          f"finish {s['finish']}, calls {[(x['function']['name'], x['function']['arguments']) for x in s['tool_calls']]}, content {s['content']!r}")
    if calls:
        follow = ask + [{"role": "assistant", "content": None, "tool_calls": calls},
                        {"role": "tool", "tool_call_id": calls[0]["id"], "content": json.dumps({"forecast": [{"day": 1, "temp_c": 4, "sky": "snow"}, {"day": 2, "temp_c": 6, "sky": "clear"}]})}]
        m = post({"messages": follow, "tools": TOOLS, "chat_template_kwargs": {"enable_thinking": False}})["choices"][0]["message"]
        c = m.get("content") or ""
        check("answer from the tool result", "4" in c and "6" in c and not m.get("tool_calls") and not any(k in c for k in MARKS), f"{c[:160]!r}")
    plain = post({"messages": [{"role": "user", "content": "Say hello in five words."}], "tools": TOOLS, "chat_template_kwargs": {"enable_thinking": False}})["choices"][0]
    check("tools offered, none needed", plain["finish_reason"] == "stop" and not plain["message"].get("tool_calls"), f"{plain['message'].get('content')!r}")

    schema = {"type": "object", "properties": {"name": {"type": "string"}, "population": {"type": "integer"}, "landmarks": {"type": "array", "items": {"type": "string"}}},
              "required": ["name", "population", "landmarks"], "additionalProperties": False}
    j = post({"messages": [{"role": "user", "content": "Describe Paris as JSON: name, population, three landmarks."}],
              "response_format": {"type": "json_schema", "json_schema": {"name": "city", "schema": schema}}})
    txt = j["choices"][0]["message"].get("content") or ""
    try:
        o = json.loads(txt); good = isinstance(o.get("name"), str) and isinstance(o.get("population"), int) and isinstance(o.get("landmarks"), list) and set(o) == set(schema["properties"])
    except ValueError:
        good = False
    tm = j.get("timings") or {}
    check("JSON held to a schema", good, f"{txt[:200]!r}; {tm.get('predicted_n')} tokens at {tm.get('predicted_per_second', 0):.0f} tok/s, forced {tm.get('forced_n')}")
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED", flush=True)
finally:
    proc.terminate()
    try:
        proc.wait(timeout=20)
    except Exception:
        proc.kill()

"""Structured output and tools on the native engine, through Model (no HTTP) and through the server helpers.
Reports: valid JSON against the schema's shape, share of forced tokens, speed next to the same request unconstrained."""
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["SPILLWAY_CACHE"] = tempfile.mkdtemp(prefix="spw_struct_")
os.environ["SPILLWAY_STORE"] = "0"
from spillway.native.grammar import Grammar  # noqa: E402
from spillway.native.runtime import Model, Sampling, Stats  # noqa: E402
from spillway.native.server import parse_tool_calls  # noqa: E402

MODEL = sys.argv[1] if len(sys.argv) > 1 else (__import__("os").environ.get("SPILLWAY_MODELS", r"C:\AI\MODELS") + r"\lmstudio\unsloth\Qwen3.6-35B-A3B-MTP-GGUF\Qwen3.6-35B-A3B-UD-Q4_K_S.gguf")
SCHEMA = {"type": "object", "properties": {
    "company": {"type": "string"}, "invoice_number": {"type": "string"}, "date": {"type": "string"},
    "currency": {"enum": ["USD", "EUR", "GBP"]}, "total": {"type": "number"}, "paid": {"type": "boolean"},
    "line_items": {"type": "array", "items": {"type": "object", "properties": {
        "description": {"type": "string"}, "quantity": {"type": "integer"}, "unit_price": {"type": "number"}}}}}}
DOC = ("Invoice INV-20417 from Northwind Traders, dated 2026-10-03. 12 boxes of green tea at 4.50 each, 3 teapots at 19.99 each, "
       "and 1 shipping charge of 12.00. Total due 125.97 USD. Status: unpaid.")
ASK = [{"role": "system", "content": "Extract the invoice as JSON with keys company, invoice_number, date, currency, total, paid, line_items "
        "(each with description, quantity, unit_price). Reply with JSON only."}, {"role": "user", "content": DOC}]
m = Model(MODEL, ctx=8192)


def run(grammar, sampling):
    st = Stats()
    text = "".join(p for _, p in m.chat_stream(ASK, enable_thinking=False, grammar=grammar, max_tokens=400, sampling=sampling, stats=st))
    return text, st


for label, samp in (("greedy", Sampling(temperature=0.0)), ("sampled", Sampling(temperature=0.7, top_k=20, top_p=0.95, seed=7))):
    free, st0 = run(None, samp)
    text, st = run(Grammar.from_response_format({"type": "json_schema", "json_schema": {"name": "invoice", "schema": SCHEMA}}), samp)
    obj = json.loads(text)
    ok = list(obj) == list(SCHEMA["properties"]) and all(list(x) == ["description", "quantity", "unit_price"] for x in obj["line_items"])
    print(f"{label:8s} unconstrained: {st0.gen_tokens:3d} tokens {st0.decode_tps:6.1f} tok/s | schema: {st.gen_tokens:3d} tokens "
          f"{st.decode_tps:6.1f} tok/s, forced {st.forced_tokens} ({100 * st.forced_tokens / max(1, st.gen_tokens):.0f}%), "
          f"valid JSON, keys in order: {ok}, finish {st.finish}", flush=True)
    print("   ", text[:230])
LONG = {"type": "object", "properties": {"title": {"type": "string"}, "summary": {"type": "string"},
                                         "steps": {"type": "array", "items": {"type": "string"}}, "confidence": {"type": "number"}}}
ASK2 = [{"role": "system", "content": "Reply with JSON: title, summary (three sentences), steps (five short steps), confidence (0 to 1)."},
        {"role": "user", "content": "How do I bleed air from a hydronic radiator?"}]
for label, samp in (("greedy", Sampling(temperature=0.0)), ("sampled", Sampling(temperature=0.7, top_k=20, top_p=0.95, seed=3))):
    st = Stats()
    text = "".join(p for _, p in m.chat_stream(ASK2, enable_thinking=False, max_tokens=500, sampling=samp, stats=st,
                                               grammar=Grammar.from_response_format({"type": "json_schema", "json_schema": {"schema": LONG}})))
    obj = json.loads(text)
    print(f"long strings {label:8s}: {st.gen_tokens} tokens {st.decode_tps:6.1f} tok/s, forced {st.forced_tokens}, valid JSON, "
          f"{len(obj['steps'])} steps, summary {len(obj['summary'])} chars, finish {st.finish}", flush=True)
text, st = run(Grammar.from_response_format({"type": "json_object"}), Sampling(temperature=0.0))
json.loads(text)
print(f"json_object: {st.gen_tokens} tokens {st.decode_tps:.1f} tok/s, forced {st.forced_tokens}, valid JSON", flush=True)

TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"enum": ["c", "f"]}}, "required": ["city"]}}}]
st = Stats()
msgs = [{"role": "user", "content": "What is the weather in Duluth, Minnesota right now, in Fahrenheit?"}]
out = "".join(p for k, p in m.chat_stream(msgs, enable_thinking=False, tools=TOOLS, max_tokens=200, sampling=Sampling(temperature=0.0), stats=st) if k == "content")
calls, rest = parse_tool_calls(out)
print(f"tool call: {len(calls)} call(s), {st.decode_tps:.1f} tok/s:", calls[0]["function"] if calls else repr(out[:200]), flush=True)
if calls:
    msgs += [{"role": "assistant", "content": "", "tool_calls": [{"id": calls[0]["id"], "type": "function",
              "function": {"name": calls[0]["function"]["name"], "arguments": json.loads(calls[0]["function"]["arguments"])}}]},
             {"role": "tool", "tool_call_id": calls[0]["id"], "content": json.dumps({"temp_f": 21, "conditions": "light snow"})}]
    ans = "".join(p for k, p in m.chat_stream(msgs, enable_thinking=False, tools=TOOLS, max_tokens=120, sampling=Sampling(temperature=0.0)) if k == "content")
    print("answer after tool result:", repr(ans[:200]))
m.close()

"""Shows how the model's chat template writes thinking, tools, tool calls and tool results.
usage: g4_template_probe.py MODEL.gguf [full]"""
import sys
from pathlib import Path
root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))
from spillway.native import gguf_meta  # noqa: E402
from spillway.native.tokenizer import Tokenizer  # noqa: E402
from spillway.native.chat import ChatFormat  # noqa: E402

meta = gguf_meta.read(sys.argv[1], tensors=False)
tok = Tokenizer(meta)
chat = ChatFormat(meta, tok)
src = meta.get("tokenizer.chat_template") or ""
print("template length", len(src), "compiled", chat.template is not None)
if len(sys.argv) > 2:
    print(src)
tools = [{"type": "function", "function": {"name": "get_weather", "description": "Weather for a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}}]
msgs = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Weather in Oslo?"}]
for label, kw in (("plain, thinking on", dict(enable_thinking=True)), ("plain, thinking off", dict(enable_thinking=False)),
                  ("tools, thinking off", dict(enable_thinking=False, tools=tools))):
    print("=====", label); print(repr(chat.render(msgs, **kw)))
m2 = msgs + [{"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Oslo", "days": 2}}}]},
             {"role": "tool", "tool_call_id": "c1", "name": "get_weather", "content": "{\"temp_c\": 4}"}]
print("===== after a tool call and its result"); print(repr(chat.render(m2, enable_thinking=False, tools=tools)))
names = [t for t in tok.tokens[:300] if t.startswith("<") and len(t) > 3 and not t.startswith("<unused") and not t.startswith("<0x")]
print("===== special looking tokens among the first 300:", names)

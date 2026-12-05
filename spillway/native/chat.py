"""Chat formatting: the model's own Jinja chat template from the GGUF, with a ChatML fallback, plus reasoning splitting."""
from __future__ import annotations

import datetime
import json


def _env():
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])

    def raise_exception(msg):
        raise ValueError(msg)

    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = lambda fmt: datetime.datetime.now().strftime(fmt)
    env.filters["tojson"] = lambda v, indent=None, **k: json.dumps(v, ensure_ascii=False, indent=indent)
    return env


class ChatFormat:
    def __init__(self, meta, tok):
        self.tok = tok
        self.src = meta.get("tokenizer.chat_template")
        self.template = None
        if self.src:
            try:
                self.template = _env().from_string(self.src)
            except Exception:
                self.template = None
        self.bos_text = tok.tokens[tok.bos] if tok.bos is not None and tok.bos < len(tok.tokens) else ""
        self.eos_text = tok.tokens[tok.eos] if tok.eos is not None and tok.eos < len(tok.tokens) else ""
        stops = set()
        if tok.eos is not None:
            stops.add(int(tok.eos))
        self.gemma = tok.id_of("<|channel>") is not None and tok.id_of("<channel|>") is not None
        # how this model marks its reasoning and its tool calls in the text
        self.think_tags = ("<|channel>", "<channel|>", "thought") if self.gemma else ("<think>", "</think>")
        for name in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<end_of_turn>", "<turn|>", "<eos>") + (("<|tool_response>",) if self.gemma else ()):
            i = tok.id_of(name)
            if i is not None:
                stops.add(i)
        self.stop_ids = sorted(stops)
        self.think_open = tok.id_of("<think>") is not None

    def render(self, messages, add_generation_prompt=True, enable_thinking=True, tools=None) -> str:
        if self.template is not None:
            try:
                return self.template.render(messages=messages, add_generation_prompt=add_generation_prompt,
                                            enable_thinking=enable_thinking, tools=tools, bos_token=self.bos_text,
                                            eos_token=self.eos_text)
            except Exception:
                pass
        out = []
        for m in messages:
            out.append(f"<|im_start|>{m['role']}\n{m.get('content') or ''}<|im_end|>\n")
        if add_generation_prompt:
            out.append("<|im_start|>assistant\n")
            if self.think_open and not enable_thinking:
                out.append("<think>\n\n</think>\n\n")
        return "".join(out)


class ReasoningSplitter:
    """Splits streamed text into reasoning (inside <think>...</think>) and answer content."""

    def __init__(self, prompt_text: str, tags=("<think>", "</think>")):
        tail = prompt_text.rstrip()
        self.open, self.close = tags[0], tags[1]
        self.label = tags[2] if len(tags) > 2 else ""      # a name line after the opening tag that is not reasoning
        self.in_think = tail.endswith(self.open) or bool(self.label and tail.endswith(self.open + self.label))
        self.lab = None                                     # text held while the name line may still be arriving
        self.pending = ""
        self.strip_nl = False

    def push(self, text: str):
        """Returns a list of (kind, text) with kind 'reasoning' or 'content'."""
        out = []
        buf = self.pending + text
        self.pending = ""
        if self.strip_nl and not self.in_think:
            buf = buf.lstrip("\n")
            if buf:
                self.strip_nl = False
        while buf:
            tag = self.close if self.in_think else self.open
            i = buf.find(tag)
            if i >= 0:
                if self.in_think:
                    r = self._reason(buf[:i], True)
                    if r:
                        out.append(("reasoning", r))
                elif i:
                    out.append(("content", buf[:i]))
                if not self.in_think and self.label:
                    self.lab = ""
                buf = buf[i + len(tag):]
                self.in_think = not self.in_think
                if not self.in_think:
                    buf = buf.lstrip("\n")
                    self.strip_nl = not buf
                continue
            # hold back a partial tag at the end
            keep = 0
            for k in range(1, len(tag)):
                if buf.endswith(tag[:k]):
                    keep = k
            if keep:
                self.pending = buf[-keep:]
                buf = buf[:-keep]
            if self.in_think:
                buf = self._reason(buf, False)
            if buf:
                out.append(("reasoning" if self.in_think else "content", buf))
            break
        return out

    def _reason(self, txt: str, final: bool) -> str:
        if self.lab is not None:
            self.lab += txt
            if len(self.lab) <= len(self.label) and not final:
                return ""
            txt, self.lab = self.lab, None
            if txt.startswith(self.label):
                txt = txt[len(self.label):]
                txt = txt[1:] if txt.startswith("\n") else txt
        if self.label:
            txt = txt.replace(self.open, "")
        return txt

    def flush(self):
        if self.in_think and self.lab is not None:
            self.pending = self._reason(self.pending, True)
        p, self.pending = self.pending, ""
        return [("reasoning" if self.in_think else "content", p)] if p else []

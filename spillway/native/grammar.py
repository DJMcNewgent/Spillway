"""Structured output: a byte-level automaton for JSON, optionally shaped by a JSON schema.

The output format is canonical: one space after ':' and ',', no other whitespace, object keys in the schema's order
and all present. That makes long stretches of the output forced (keys, punctuation), and forced text is written
without sampling: forced() returns it, the caller feeds it to the model in one batched pass.

Supported schema parts: type (object, array, string, number, integer, boolean, null, or a list of those), properties,
items, enum, const, anyOf / oneOf, local $ref into $defs / definitions. Anything else is treated as "any JSON value".
An object without properties is a free-form JSON object.

The automaton is a set of threads; each thread is a stack (tuple, top last) of frames:
  ("node", n)  an unexpanded grammar node          ("lit", bytes, i)  literal, i bytes consumed
  ("str", s)   inside a string, after the opening quote (s: 0 plain, 1 after backslash, 2..5 hex digits left + 1)
  ("num", s, int_only)   inside a number            ("arr", item, s) / ("obj", s)  between elements"""
from __future__ import annotations

import json

STR, NUM, INT, ANY, OBJ = ("string",), ("number", False), ("number", True), ("any",), ("object_any",)
_DIG = set(b"0123456789")
_NUM = {  # state -> list of (byte set, next state)
    "s": [({45}, "m"), ({48}, "z"), (set(b"123456789"), "i")],
    "m": [({48}, "z"), (set(b"123456789"), "i")],
    "z": [({46}, "d"), ({101, 69}, "e")],
    "i": [(_DIG, "i"), ({46}, "d"), ({101, 69}, "e")],
    "d": [(_DIG, "f")],
    "f": [(_DIG, "f"), ({101, 69}, "e")],
    "e": [({43, 45}, "g"), (_DIG, "x")],
    "g": [(_DIG, "x")],
    "x": [(_DIG, "x")],
}
_NUM_END = {"z", "i", "f", "x"}
_ESC = set(b'"\\/bfnrt')
_HEX = set(b"0123456789abcdefABCDEF")


def _lit(v) -> tuple:
    return ("lit", json.dumps(v, ensure_ascii=False, separators=(", ", ": ")).encode("utf-8"))


def compile_schema(schema, root=None) -> tuple:
    """JSON schema (dict) -> grammar node."""
    root = schema if root is None else root
    if not isinstance(schema, dict):
        return ANY
    if "$ref" in schema:
        cur = root
        for part in schema["$ref"].lstrip("#/").split("/"):
            cur = cur.get(part, {}) if isinstance(cur, dict) else {}
        return compile_schema(cur, root)
    if "const" in schema:
        return _lit(schema["const"])
    if "enum" in schema:
        return ("alt", tuple(_lit(v) for v in schema["enum"]))
    for key in ("anyOf", "oneOf"):
        if key in schema:
            return ("alt", tuple(compile_schema(s, root) for s in schema[key]))
    t = schema.get("type")
    if isinstance(t, list):
        return ("alt", tuple(compile_schema({**schema, "type": x}, root) for x in t))
    if t == "object" or (t is None and "properties" in schema):
        props = schema.get("properties") or {}
        if not props:
            return OBJ
        seq = []
        for i, (k, v) in enumerate(props.items()):
            seq.append(("lit", (("{" if i == 0 else ", ") + json.dumps(k, ensure_ascii=False) + ": ").encode("utf-8")))
            seq.append(compile_schema(v, root))
        seq.append(("lit", b"}"))
        return ("seq", tuple(seq))
    if t == "array":
        return ("array", compile_schema(schema.get("items"), root) if schema.get("items") is not None else ANY)
    if t == "string":
        return STR
    if t == "number":
        return NUM
    if t == "integer":
        return INT
    if t == "boolean":
        return ("alt", (("lit", b"true"), ("lit", b"false")))
    if t == "null":
        return ("lit", b"null")
    return ANY


_ANY_ALTS = (STR, NUM, ("lit", b"true"), ("lit", b"false"), ("lit", b"null"), ("array", ANY), OBJ)


def _closure(stack, out):
    """Expand until the top frame consumes bytes (lit, str, num) or the stack is empty (the value is complete)."""
    work = [stack]
    while work:
        st = work.pop()
        if not st:
            out.add(st)
            continue
        top, rest = st[-1], st[:-1]
        kind = top[0]
        if kind == "node":
            n = top[1]
            nk = n[0]
            if nk == "lit":
                work.append(rest + (("lit", n[1], 0),) if n[1] else rest)
            elif nk == "string":
                work.append(rest + (("str", 0), ("lit", b'"', 0)))
            elif nk == "number":
                work.append(rest + (("num", "s", n[1]),))
            elif nk == "seq":
                work.append(rest + tuple(("node", x) for x in reversed(n[1])))
            elif nk == "alt":
                work.extend(rest + (("node", x),) for x in n[1])
            elif nk == "array":
                work.append(rest + (("arr", n[1], 0), ("lit", b"[", 0)))
            elif nk == "object_any":
                work.append(rest + (("obj", 0), ("lit", b"{", 0)))
            else:   # any
                work.extend(rest + (("node", x),) for x in _ANY_ALTS)
        elif kind == "arr":
            item, s = top[1], top[2]
            work.append(rest + (("lit", b"]", 0),))
            nxt = rest + (("arr", item, 1), ("node", item))
            work.append(nxt + (("lit", b", ", 0),) if s else nxt)
        elif kind == "obj":
            s = top[1]
            work.append(rest + (("lit", b"}", 0),))
            nxt = rest + (("obj", 1), ("node", ANY), ("lit", b": ", 0), ("node", STR))
            work.append(nxt + (("lit", b", ", 0),) if s else nxt)
        elif kind == "num" and top[1] in _NUM_END:
            out.add(st)                    # the number may go on ...
            work.append(rest)              # ... or end here
        else:
            out.add(st)


def _step(threads, b):
    out = set()
    for st in threads:
        if not st:
            continue
        top, rest = st[-1], st[:-1]
        kind = top[0]
        if kind == "lit":
            if top[1][top[2]] == b:
                _closure(rest + (("lit", top[1], top[2] + 1),) if top[2] + 1 < len(top[1]) else rest, out)
        elif kind == "str":
            s = top[1]
            if s == 0:
                if b == 34:
                    _closure(rest, out)
                elif b == 92:
                    out.add(rest + (("str", 1),))
                elif b >= 32:
                    out.add(st)
            elif s == 1:
                if b in _ESC:
                    out.add(rest + (("str", 0),))
                elif b == 117:
                    out.add(rest + (("str", 2),))
            elif b in _HEX:
                out.add(rest + (("str", s + 1 if s < 5 else 0),))
        elif kind == "num":
            for bs, nxt in _NUM[top[1]]:
                if b in bs and not (top[2] and nxt in ("d", "e")):
                    _closure(rest + (("num", nxt, top[2]),), out)
                    break
    return out


class Grammar:
    def __init__(self, node):
        self.threads = set()
        _closure((("node", node),), self.threads)

    @classmethod
    def from_response_format(cls, rf):
        """OpenAI response_format -> Grammar, or None when it asks for plain text."""
        if not isinstance(rf, dict):
            return None
        if rf.get("type") == "json_object":
            return cls(OBJ)
        if rf.get("type") == "json_schema":
            js = rf.get("json_schema") or {}
            return cls(compile_schema(js.get("schema", js)))
        return None

    def accepts(self, data: bytes) -> bool:
        th = self.threads
        for b in data:
            th = _step(th, b)
            if not th:
                return False
        return True

    def advance(self, data: bytes):
        for b in data:
            self.threads = _step(self.threads, b)
        if not self.threads:
            raise ValueError("grammar: text does not fit")

    def complete(self) -> bool:      # the value can end here
        return () in self.threads

    def finished(self) -> bool:      # nothing more can be written
        return self.threads == {()}

    def in_string(self) -> bool:     # every thread is inside a string body, not in an escape
        return bool(self.threads) and all(st and st[-1] == ("str", 0) for st in self.threads)

    def first_bytes(self) -> set:
        fb = set()
        for st in self.threads:
            if not st:
                continue
            top = st[-1]
            if top[0] == "lit":
                fb.add(top[1][top[2]])
            elif top[0] == "str":
                return set(range(256))
            else:
                for bs, nxt in _NUM[top[1]]:
                    if not (top[2] and nxt in ("d", "e")):
                        fb |= bs
        return fb

    def forced(self, limit: int = 400) -> bytes:
        """Text that must come next whatever the model wants (empty when there is a choice)."""
        th, out = self.threads, bytearray()
        while len(out) < limit and th and () not in th:
            nb = None
            for st in th:
                top = st[-1]
                if top[0] != "lit" or (nb is not None and top[1][top[2]] != nb):
                    nb = -1
                    break
                nb = top[1][top[2]]
            if nb is None or nb < 0:
                break
            th = _step(th, nb)
            out.append(nb)
        return bytes(out)

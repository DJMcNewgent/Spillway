"""Unit tests of spillway.native.grammar (no model needed)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from spillway.native.grammar import Grammar, compile_schema, OBJ  # noqa: E402

SCHEMA = {"type": "object", "properties": {
    "name": {"type": "string"}, "age": {"type": "integer"}, "score": {"type": "number"},
    "tags": {"type": "array", "items": {"type": "string"}}, "status": {"enum": ["open", "closed"]},
    "owner": {"anyOf": [{"type": "null"}, {"$ref": "#/$defs/person"}]}, "extra": {}},
    "$defs": {"person": {"type": "object", "properties": {"id": {"type": "integer"}, "ok": {"type": "boolean"}}}}}


def canon(v):
    return json.dumps(v, ensure_ascii=False, separators=(", ", ": ")).encode()


def fits(g_node, text: bytes):
    g = Grammar(g_node)
    try:
        g.advance(text)
    except ValueError:
        return False
    return g.complete()


node = compile_schema(SCHEMA)
good = [
    {"name": "Ada \"L\" é", "age": 36, "score": -1.5e3, "tags": [], "status": "open", "owner": None, "extra": {"a": [1, {"b": None}], "c": True}},
    {"name": "", "age": 0, "score": 0, "tags": ["x", "y z"], "status": "closed", "owner": {"id": 7, "ok": False}, "extra": "s"},
]
bad = [b'{"name": 1', b'{"age": 3', b'{"name": "a", "age": 1.5', b'{"name": "a", "age": 01', b'{"name":"a"', b'{"name": "a", "age": 1, "score": 2, "tags": [1',
       b'{"name": "a", "age": 1, "score": 2, "tags": [], "status": "half"']
n = 0
for v in good:
    assert fits(node, canon(v)), v
    n += 1
for b in bad:
    g = Grammar(node)
    assert not g.accepts(b), b
    n += 1
g = Grammar(node)
assert g.forced() == b'{"name": "', g.forced()
g.advance(b'{"name": "Bo"')
assert g.forced() == b', "age": ', g.forced()
g.advance(b', "age": 41')
assert g.forced() == b"" and g.accepts(b", ") and g.accepts(b"5") and not g.accepts(b"x")
g.advance(b', "score": 2.5, "tags": ["a"], "status": "')
assert g.forced() == b"", g.forced()            # open | closed
g.advance(b"c")
assert g.forced() == b'losed", "owner": ', g.forced()
g.advance(b'losed", "owner": {')
assert g.forced() == b'"id": ', g.forced()
g.advance(b'"id": 3, "ok": t')
assert g.forced() == b'rue}, "extra": ', g.forced()
g.advance(b'rue}, "extra": [1, 2]}')
assert g.finished()
n += 8
for v in ({}, {"a": 1, "b": [True, None, "x", {"c": -0.5}]}, {"k": {"k": {"k": []}}}):
    assert fits(OBJ, canon(v)), v
    n += 1
assert not Grammar(OBJ).accepts(b"[") and not Grammar(OBJ).accepts(b'{"a":1') and not Grammar(OBJ).accepts(b"{ ")
assert Grammar.from_response_format({"type": "text"}) is None
assert Grammar.from_response_format({"type": "json_schema", "json_schema": {"name": "x", "schema": SCHEMA}}).forced() == b'{"name": "'
print(f"grammar: {n + 4} checks passed")

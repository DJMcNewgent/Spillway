"""List tensor names / types / shapes of a GGUF, grouped. usage: list_tensors.py model.gguf [filter]"""
import collections
import struct
import sys

TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 7: "Q8_0?", 8: "Q8_0", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
         15: "Q8_K", 30: "BF16"}


def read(path):
    f = open(path, "rb")
    rd = lambda fmt: struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]

    def s():
        n = rd("Q")
        return f.read(n).decode("utf-8", "replace")

    def val(t):
        if t == 8:
            return s()
        if t == 9:
            et, n = rd("I"), rd("Q")
            return [val(et) for _ in range(n)]
        return rd({0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "B", 10: "Q", 11: "q", 12: "d"}[t])

    assert f.read(4) == b"GGUF"
    rd("I")
    nt, nkv = rd("Q"), rd("Q")
    kv = {}
    for _ in range(nkv):
        k = s()
        kv[k] = val(rd("I"))
    ts = []
    for _ in range(nt):
        name = s()
        nd = rd("I")
        dims = [rd("Q") for _ in range(nd)]
        ty = rd("I")
        off = rd("Q")
        ts.append((name, ty, dims, off))
    return kv, ts


if __name__ == "__main__":
    kv, ts = read(sys.argv[1])
    flt = sys.argv[2] if len(sys.argv) > 2 else None
    c = collections.OrderedDict()
    for name, ty, dims, off in ts:
        p = name.split(".")
        key = ".".join(p[2:]) if p[0] == "blk" else name
        if p[0] == "blk" and int(p[1]) >= kv.get("qwen35moe.block_count", 10 ** 9) - kv.get("qwen35moe.nextn_predict_layers", 0):
            key = "MTPBLK." + key
        if flt and flt not in name:
            continue
        c.setdefault((key, TYPES.get(ty, ty), tuple(dims)), []).append(name)
    for (key, ty, dims), names in c.items():
        print(f"{key:40s} {ty:6} {str(dims):28s} x{len(names)}" + (f"  {names[0]}" if len(names) == 1 else ""))
    print("block_count", kv.get("qwen35moe.block_count"), "nextn", kv.get("qwen35moe.nextn_predict_layers"), "tensors", len(ts))

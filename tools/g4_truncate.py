"""Write a copy of a GGUF that keeps only its first N blocks, so llama.cpp shows the state after block N.
Used to find the block where a reference and llama.cpp part ways. usage: g4_truncate.py IN.gguf OUT.gguf N"""
import sys
from gguf import GGUFReader, GGUFWriter, GGUFValueType

src, dst, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
r = GGUFReader(src)
arch = r.fields["general.architecture"].contents()
nl = int(r.fields[arch + ".block_count"].contents())
w = GGUFWriter(dst, arch)
for f in r.fields.values():
    if f.name == "general.architecture" or f.name.startswith("GGUF."):
        continue
    vt = f.types[0]
    st = f.types[-1] if vt == GGUFValueType.ARRAY else None
    val = f.contents()
    if f.name == arch + ".block_count":
        val = n
    elif f.name.startswith(arch + ".") and isinstance(val, list) and len(val) == nl:
        val = val[:n]
    w.add_key_value(f.name, val, vt, sub_type=st)
keep = []
pat = r.fields.get(arch + ".attention.sliding_window_pattern")
all_window = pat is not None and all(pat.contents()[:n])      # the rotation table belongs to the global blocks only
for t in r.tensors:
    if all_window and t.name == "rope_freqs.weight":
        continue
    if t.name.startswith("blk.") and int(t.name.split(".")[1]) >= n:
        continue
    keep.append(t)
    w.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_ti_data_to_file()
for t in keep:
    w.write_tensor_data(t.data)
w.close()
print(f"kept {len(keep)} tensors, {n} of {nl} blocks")

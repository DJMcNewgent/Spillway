import sys, re, collections
from gguf import GGUFReader
for p in sys.argv[1:]:
    r = GGUFReader(p)
    arch = r.fields['general.architecture'].contents()
    print("==", p.split('\\')[-1], arch)
    for k in r.fields:
        if any(s in k for s in ('nextn','mtp','expert','block_count','context_length','sliding','head_count','key_length','value_length','full_attention')):
            try: v = r.fields[k].contents()
            except Exception: v='?'
            if isinstance(v, list) and len(v) > 8: v = f"[{len(v)} items] {v[:6]}"
            print("  ", k, "=", v)
    names = [t.name for t in r.tensors]
    glob = [ (t.name, round(int(t.n_bytes)/2**30,2), str(t.tensor_type.name)) for t in r.tensors if not t.name.startswith('blk.')]
    print("   non-blk:", glob[:12])
    layers = sorted({int(n.split('.')[1]) for n in names if n.startswith('blk.')})
    print("   blk layers:", layers[0], "-", layers[-1], "count", len(layers))
    last = [n for n in names if n.startswith(f"blk.{layers[-1]}.")]
    print("   last layer tensors:", last[:25])
    odd = collections.Counter(re.sub(r'blk\.\d+\.', 'blk.N.', n) for n in names if re.search('nextn|mtp|eh_proj|enorm|hnorm|shared_head', n))
    print("   mtp-ish:", dict(odd))

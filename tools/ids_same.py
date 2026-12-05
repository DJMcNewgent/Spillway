"""Compare two files of comma separated token ids. usage: ids_same.py A B [label]"""
import sys
a = [int(x) for x in open(sys.argv[1]).read().strip().split(",")]
b = [int(x) for x in open(sys.argv[2]).read().strip().split(",")]
n = min(len(a), len(b)); i = 0
while i < n and a[i] == b[i]:
    i += 1
print(f"{sys.argv[3] if len(sys.argv) > 3 else 'compare'}: {len(a)} and {len(b)} tokens; " + ("identical" if i == n and len(a) == len(b) else f"identical for the first {i}"))

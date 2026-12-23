"""Download the pinned MathIF checker files into cmsi/mathif and verify their sha256."""
import hashlib
import pathlib
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1] / "cmsi" / "mathif"
lines = (ROOT / "UPSTREAM.txt").read_text(encoding="utf-8").splitlines()
commit = next(x.split()[1] for x in lines if x.startswith("commit "))
for line in lines:
    parts = line.split()
    if len(parts) != 2 or len(parts[0]) != 64:
        continue
    digest, name = parts
    url = f"https://raw.githubusercontent.com/TingchenFu/MathIF/{commit}/code/{name}"
    data = urllib.request.urlopen(url, timeout=60).read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise SystemExit(f"sha256 mismatch: {name}")
    path = ROOT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    print("ok", name)

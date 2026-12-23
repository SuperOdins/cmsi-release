"""Registry of protected evaluation files used by cmsi/localguard.py."""
import collections
import hashlib
import os
import pathlib
LF, TAB = "\n", "\t"
ROOT = pathlib.Path(__file__).resolve().parents[1]
CONFIRM_PATHS_SHA = "ca5e5277ed45068731d4cb67efe53288f6997121193cc51fca2337f9ba086d2c"
ROOTS = {
    "LOCAL": {"env": "CMSI_LOCAL", "default": "<repo>/.local"},
    "DRIVE": {"env": "CMSI_DRIVE", "default": "<LOCAL>/drive"},
    "PRESTART": {"env": "CMSI_PRESTART", "default": "prestart"},
    "G1V3": {"env": "CMSI_G1V3", "default": "g1v3"},
}


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def fail(code, msg=""):
    raise SystemExit(f"{code}: {msg}" if msg else code)


def load_registry(list_path, local_root, drive_root):
    raw = pathlib.Path(list_path).read_bytes()
    rows = [l.rstrip("\r") for l in raw.decode("utf-8").split(LF) if l.strip()]
    per, paths = collections.Counter(), []
    for n, line in enumerate(rows, 1):
        cols = line.split(TAB)
        if len(cols) != 4:
            fail("CONFIRM_PATHS_INVALID", f"line {n}: {len(cols)} columns, want 4")
        cat, base, rel, _note = cols
        parts = rel.rstrip("/").split("/")
        if cat not in ("A", "B") or base not in ("LOCAL", "DRIVE"):
            fail("CONFIRM_PATHS_INVALID", f"line {n}: category/base")
        if not rel or rel.startswith("/") or "\\" in rel or ":" in rel or any(p in ("", "..", ".") for p in parts):
            fail("CONFIRM_PATHS_INVALID", f"line {n}: relative path")
        per[cat] += 1
        root = local_root if base == "LOCAL" else drive_root
        paths.append(os.path.join(str(root), *parts) + ("/" if rel.endswith("/") else ""))
    if not per["A"] or not per["B"]:
        fail("CONFIRM_PATHS_INVALID", f"empty category: {dict(per)}")
    return {"sha256": sha_bytes(raw), "rows": len(rows), "per_category": dict(per), "paths": paths, "unresolved": []}
ROOT_DEFAULT = {k: v["default"] for k, v in ROOTS.items()}

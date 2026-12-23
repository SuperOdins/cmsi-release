"""Device query and boot record."""
import datetime
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import pathlib
import platform
import shutil
import subprocess
import tempfile

import psutil

TIME_FMT = "%Y-%m-%dT%H:%M:%SZ"
ROOT = pathlib.Path(__file__).resolve().parents[1]
FRACTION_TABLE = {3: 0.28, 2: 0.42, 1: 0.85}
ALLOC_CONF = "expandable_segments:True"
BLOB_SUFFIXES = (".py", ".json", ".txt")
BLOB_EXTRA = ("colab_setup.sh",)
REMOTE = {"thunder": {"system": "Linux", "machine": "x86_64",
                      "lib": "/etc/thunder/libthunder.so", "preload": "/etc/ld.so.preload"}}


def gpu_query() -> dict:
    if shutil.which("nvidia-smi") is None:
        return {"gpu": None, "device_total": None, "device_used": None}
    out = subprocess.run(
        ["nvidia-smi", "-i", "0", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True).stdout.strip()
    name, total, used = out.rsplit(",", 2)
    return {"gpu": name.strip(), "device_total": int(total) * 2**20, "device_used": int(used) * 2**20}


def platform_evidence() -> dict:
    parent = importlib.util.find_spec("google")
    colab = (parent is not None and parent.submodule_search_locations is not None
             and importlib.util.find_spec("google.colab") is not None)
    obs = {"system": platform.system(), "machine": platform.machine(), "python": platform.python_version(),
           "colab": colab, "marker": {}}
    name = "colab" if colab else None
    for remote, want in REMOTE.items():
        try:
            preload = pathlib.Path(want["preload"]).read_text(encoding="utf-8", errors="replace")
        except OSError:
            preload = ""
        mark = {"lib": pathlib.Path(want["lib"]).is_file(), "preload": want["lib"] in preload.split()}
        obs["marker"][remote] = mark
        if name is None and all(mark.values()) and (obs["system"], obs["machine"]) == (want["system"], want["machine"]):
            name = remote
    return {"name": name, **obs}


def boot_record(path) -> dict:
    rec = {
        "time_utc": datetime.datetime.now(datetime.timezone.utc).strftime(TIME_FMT),
        "boot_time_utc": datetime.datetime.fromtimestamp(psutil.boot_time(), datetime.timezone.utc).strftime(TIME_FMT),
    }
    rec.update(gpu_query())
    rec["nproc"] = os.cpu_count()
    rec["mem_total"] = psutil.virtual_memory().total
    rec["disk_free"] = shutil.disk_usage(os.path.dirname(os.path.abspath(path))).free
    versions = {n: importlib.metadata.version(n) for n in ("torch", "transformers", "tokenizers", "langdetect", "nltk")}
    if importlib.util.find_spec("vllm") is not None:
        versions["vllm"] = importlib.metadata.version("vllm")
    rec["versions"] = versions
    revision = ROOT / "REVISION"
    if revision.is_file():
        rec["revision"] = revision.read_text(encoding="utf-8").strip()
    else:
        rec["revision"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                                         check=True).stdout.strip()
    rec["alloc_conf"] = os.environ.get("PYTORCH_CUDA_ALLOC_CONF")
    rec["platform"] = platform_evidence()
    fd, tmp = tempfile.mkstemp(prefix=os.path.basename(path) + ".", suffix=".tmp", dir=os.path.dirname(os.path.abspath(path)))
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=2)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return rec


def same_runtime(a, b) -> bool:
    ta, tb = (datetime.datetime.strptime(x, TIME_FMT) for x in (a, b))
    return abs((ta - tb).total_seconds()) <= 1


def assert_fraction(group, n_alive, f) -> None:
    if n_alive not in FRACTION_TABLE or FRACTION_TABLE[n_alive] != f:
        raise SystemExit(f"FRACTION_MISMATCH: {group} {n_alive} {f}")


def assert_alloc_conf() -> None:
    if os.environ.get("PYTORCH_CUDA_ALLOC_CONF") != ALLOC_CONF:
        raise SystemExit("ALLOC_CONF_MISMATCH")


def blob_manifest(root) -> dict:
    root = pathlib.Path(root)
    out = {}
    for p in [*sorted((root / "cmsi").rglob("*")), *(root / name for name in BLOB_EXTRA)]:
        rel = p.relative_to(root)
        if not p.is_file():
            continue
        if rel.parts[0] == "cmsi" and (p.suffix not in BLOB_SUFFIXES or "__pycache__" in rel.parts):
            continue
        data = p.read_bytes().replace(b"\r\n", b"\n")
        out[rel.as_posix()] = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
    return out

"""Signatures of source files, installed packages, and golden outputs."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys


FROZEN_FILES = (
    "cmsi/sampling.py",
    "cmsi/content.py",
    "cmsi/mif.py",
    "cmsi/accept.py",
    "cmsi/degen.py",
    "cmsi/copyspan.py",
    "cmsi/boxed.py",
    "cmsi/prompt.py",
    "cmsi/specgen.py",
    "cmsi/seed.py",
    "cmsi/runio.py",
)
BLOB_FILES = FROZEN_FILES + (
    "cmsi/mathif/__init__.py",
    "cmsi/mathif/constraint_checker.py",
    "cmsi/mathif/constraint_registry.py",
    "cmsi/mathif/constraint_util.py",
    "cmsi/mathif/prime_math/__init__.py",
    "cmsi/mathif/prime_math/grader.py",
    "cmsi/mathif/prime_math/math_normalize.py",
)
GOLDEN_TIMEOUT = 600

_BLOB_FIELDS = tuple((f"blob:{name}", name) for name in BLOB_FILES)
_VERSIONS = tuple((f"ver:{name}", name) for name in ("torch", "transformers", "tokenizers", "langdetect", "nltk"))
_TOKENIZER_FIELDS = tuple(
    (f"tok:{name}", name) for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")
)
_GOLDEN_NAMES = ("sampling", "content", "mif", "prompt")
_PUNKT_RESOURCE = "tokenizers/punkt_tab"

# The worker binds NLTK before importing any modules that may load MathIF.
_GOLDEN_WORKER = """
import json
import logging
from pathlib import Path
import sys

import nltk.data

root, tok_dir, punkt_dir = sys.argv[1:]
punkt_dir = Path(punkt_dir)
nltk.data.path[:] = [str(punkt_dir.parent.parent)]
found = nltk.data.find("tokenizers/punkt_tab")
if not isinstance(found, nltk.data.FileSystemPathPointer) or Path(str(found)).resolve() != punkt_dir.resolve():
    raise LookupError(f"golden worker did not find the registered punkt_tab: {punkt_dir}")

sys.path.insert(0, root)
logging.basicConfig(force=True, stream=sys.stderr)
from cmsi import fz

outputs = fz.golden_outputs(tok_dir)
print(json.dumps({name: fz._golden_digest(output) for name, output in outputs.items()}))
"""


def _directory(path):
    directory = Path(path).absolute()
    if not stat.S_ISDIR(directory.stat().st_mode):
        raise NotADirectoryError(str(directory))
    return directory


def _signature_paths(root, tok_dir):
    root = _directory(root)
    _directory(root / "cmsi")
    return root, _directory(tok_dir)


def _blob_sha1(path):
    data = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _file_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _version_fields(include_engine):
    if include_engine:
        return _VERSIONS + (("ver:vllm", "vllm"),)
    return _VERSIONS


def _static_fields(root, tok_dir, include_engine):
    for key, name in _BLOB_FIELDS:
        yield key, _blob_sha1, root / name, FileNotFoundError
    for key, name in _version_fields(include_engine):
        yield key, importlib.metadata.version, name, importlib.metadata.PackageNotFoundError
    for key, name in _TOKENIZER_FIELDS:
        yield key, _file_sha256, tok_dir / name, FileNotFoundError


def _static_signature(root, tok_dir, include_engine, *, allow_missing=False):
    signature = {}
    for key, read, arg, missing_error in _static_fields(root, tok_dir, include_engine):
        try:
            signature[key] = read(arg)
        except missing_error:
            if not allow_missing:
                raise
    return signature


def punkt_hash(root):
    root = Path(root)

    def raise_walk_error(error):
        raise error

    paths = (
        Path(directory) / name
        for directory, _, names in os.walk(root, onerror=raise_walk_error)
        for name in names
    )
    files = sorted(path.relative_to(root).as_posix() for path in paths if path.is_file())
    digest = hashlib.sha256()
    for name in files:
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(hashlib.sha256((root / name).read_bytes()).digest())
    return digest.hexdigest(), len(files)


def _punkt_signature():
    import nltk.data

    found = nltk.data.find(_PUNKT_RESOURCE)
    if not isinstance(found, nltk.data.FileSystemPathPointer):
        raise LookupError(f"punkt_tab must be extracted: {found}")
    directory = Path(str(found)).absolute()
    digest, count = punkt_hash(directory)
    if not count:
        raise LookupError(f"punkt_tab directory contains no files: {directory}")
    return directory, digest


def _sampling_outputs(fixture):
    import torch

    from cmsi.sampling import sample_next

    logits = fixture["logits"]
    generator = torch.Generator(device="cpu").manual_seed(logits["seed"])
    base = torch.randn(logits["shape"], generator=generator, device="cpu")
    steps = range(fixture["steps"])
    outputs = {}
    for case in fixture["cases"]:
        samples = base.to(getattr(torch, case["dtype"]))
        args = case["temperature"], case["top_k"], case["top_p"]
        gens = case["gens"]
        if gens == "row":
            generators = [torch.Generator(device="cpu").manual_seed(seed) for seed in fixture["seeds"]]
            draws = [sample_next(samples, generators, *args).tolist() for _ in steps]
        elif gens == "global":
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(case["global_seed"])
                draws = [sample_next(samples, None, *args).tolist() for _ in steps]
        else:
            raise ValueError(f"sampling case {case['name']!r}: unsupported gens {gens!r}")
        outputs[case["name"]] = draws
    return outputs


def golden_outputs(tok_dir):
    """Compute the registered outputs in the current process. Production calls this in the worker."""
    from transformers import AutoTokenizer

    from cmsi.content import content_text
    from cmsi.mif import judge_official, judge_strict
    from cmsi.prompt import render_mathif_raw, render_prompt

    fixtures = Path(__file__).resolve().parent / "fz_golden"
    inputs = {name: json.loads((fixtures / f"{name}.json").read_text(encoding="utf-8")) for name in _GOLDEN_NAMES}
    sampling = _sampling_outputs(inputs["sampling"])

    tokenizer = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)
    content = {name: content_text(tokenizer, ids) for name, ids in inputs["content"]["cases"].items()}
    mif = []
    for case in inputs["mif"]["cases"]:
        ids, kwargs = [case["id"]], [case["kwargs"]]
        results = []
        for text in case["texts"]:
            official = judge_official(text, ids, kwargs)
            strict, lang_ok = judge_strict(text, ids, kwargs)
            results.append([official, strict, lang_ok])
        mif.append([case["name"], results])

    prompt = []
    for case in inputs["prompt"]["cases"]:
        fn = case["fn"]
        if fn == "render_prompt":
            output = render_prompt(case["question"], case["ids"], case["kwargs"], case["protocol"])
        elif fn == "render_mathif_raw":
            output = render_mathif_raw(case["item"])
        else:
            raise ValueError(f"prompt case {case['name']!r}: unsupported fn {fn!r}")
        prompt.append([case["name"], output])
    return {"sampling": sampling, "content": content, "mif": mif, "prompt": prompt}


def _golden_digest(output):
    canonical = json.dumps(output, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


def _golden_signature(root, tok_dir, punkt_dir):
    try:
        result = subprocess.run(
            [sys.executable, "-I", "-B", "-c", _GOLDEN_WORKER, str(root), str(tok_dir), str(punkt_dir)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"},
            timeout=GOLDEN_TIMEOUT,
        )
    except OSError as exc:
        raise RuntimeError(f"FZ1 could not start the golden worker: {exc}") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"FZ1 golden worker timed out after {GOLDEN_TIMEOUT}s") from exc

    if result.returncode:
        raise RuntimeError(f"FZ1 golden worker exited with code {result.returncode}: {result.stderr}")
    lines = result.stdout.strip().splitlines()
    if not lines:
        raise RuntimeError("FZ1 golden worker returned no JSON")
    try:
        hashes = json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        raise RuntimeError("FZ1 golden worker returned invalid JSON") from exc
    if not isinstance(hashes, dict) or set(hashes) != set(_GOLDEN_NAMES):
        raise RuntimeError("FZ1 golden worker returned invalid hash keys")
    if any(not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value) for value in hashes.values()):
        raise RuntimeError("FZ1 golden worker returned an invalid SHA-256")
    return {f"golden:{name}": digest for name, digest in hashes.items()}


def _raise_stale(keys):
    if keys:
        raise SystemExit("FZ_STALE: " + ", ".join(sorted(keys)))


def _stored_signature(f0b, include_engine):
    stored = f0b.get("fz") if isinstance(f0b, dict) else None
    if not isinstance(stored, dict) or any(not isinstance(key, str) for key in stored):
        raise SystemExit("FZ_STALE: fz")

    wanted = dict(stored)
    if not include_engine:
        wanted.pop("ver:vllm", None)

    static_keys = {key for key, _ in _BLOB_FIELDS + _version_fields(include_engine) + _TOKENIZER_FIELDS}
    expected = static_keys | {"punkt_tab"} | {f"golden:{name}" for name in _GOLDEN_NAMES}
    bad_values = {key for key in expected & wanted.keys() if not isinstance(wanted[key], str)}
    _raise_stale((expected ^ wanted.keys()) | bad_values)
    return wanted, static_keys


def frozen_signature(root, tok_dir, include_engine=False) -> dict:
    """Measure a complete signature from the worktree and current execution environment."""
    root, tok_dir = _signature_paths(root, tok_dir)
    signature = _static_signature(root, tok_dir, include_engine)
    punkt_dir, signature["punkt_tab"] = _punkt_signature()
    signature.update(_golden_signature(root, tok_dir, punkt_dir))
    return signature


def assert_fresh(f0b, root, tok_dir, *, include_engine=False) -> None:
    """Compare the role's registered signature, stopping at the first failing stage."""
    wanted, static_keys = _stored_signature(f0b, include_engine)
    root, tok_dir = _signature_paths(root, tok_dir)
    current = _static_signature(root, tok_dir, include_engine, allow_missing=True)
    _raise_stale({key for key in static_keys if current.get(key) != wanted[key]})

    punkt_dir, digest = _punkt_signature()
    if digest != wanted["punkt_tab"]:
        _raise_stale({"punkt_tab"})

    golden = _golden_signature(root, tok_dir, punkt_dir)
    _raise_stale({key for key, digest in golden.items() if digest != wanted[key]})

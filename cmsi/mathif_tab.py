"""Table of MathIF problems and their constraint arguments."""
from hashlib import sha256
import json
from pathlib import Path

from cmsi import monitors, prompt, specgen


_HF_NAMES = {
    f"{dataset}_{kind}.jsonl"
    for dataset in ("aime", "gsm8k", "math500", "minerva", "olympiad")
    for kind in ("double", "single", "triple")
}
# TingchenFu/MathIF revision 66acb2bca9a7a9318f8790eea951e2c18a97148f
_HF_LISTING_SHA = "cec40b58ad94398d48b6cddc0b9814c4a695fbd5bc2f9f52665ebfdb9a54aaa3"
_GSM8K_TEST_SHA = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"
_ROW_COUNT = 420
_TAB_FIELDS = ("item_key", "prompt_sha256", "spec_hash", "k_eval", "k_monitor", "lang_dropped")


def _read_source(path):
    if not path.is_file():
        raise SystemExit("MIF_SOURCE_STALE")
    try:
        return path.read_bytes()
    except FileNotFoundError:
        raise SystemExit("MIF_SOURCE_STALE") from None


def _registered_sources(hf_dir):
    hf_dir = Path(hf_dir)
    paths = {path.name: path for path in hf_dir.glob("*.jsonl")}
    if paths.keys() != _HF_NAMES:
        raise SystemExit("MIF_SOURCE_STALE")

    sources = {}
    for name in sorted(paths):
        raw = _read_source(paths[name])
        sources[name] = (raw, sha256(raw).hexdigest())
    listing = "".join(f"{source_sha} *{name}\n" for name, (_, source_sha) in sources.items())
    if sha256(listing.encode("utf-8")).hexdigest() != _HF_LISTING_SHA:
        raise SystemExit("MIF_SOURCE_STALE")

    public = _read_source(hf_dir.parent / "gsm8k" / "test.jsonl")
    if sha256(public).hexdigest() != _GSM8K_TEST_SHA:
        raise SystemExit("MIF_SOURCE_STALE")
    return sources, public


def _jsonl_rows(raw):
    for line_number, line in enumerate(raw.decode("utf-8").split("\n")):
        if line.strip():
            yield line_number, json.loads(line)


def _item_key(stem, source_line, question, test_questions):
    if not stem.startswith("gsm8k_"):
        return f"mathif-{stem}-{source_line}"

    matches = [(len(candidate), index) for index, candidate in test_questions if question.startswith(candidate)]
    if not matches:
        raise SystemExit("MIF_SOURCE_STALE")
    longest = max(length for length, _ in matches)
    indexes = [index for length, index in matches if length == longest]
    if len(indexes) != 1:
        raise SystemExit("MIF_SOURCE_STALE")
    return f"gsm8k-test-{indexes[0]}"


def build(hf_dir) -> list:
    sources, public = _registered_sources(hf_dir)
    test_questions = [(index, item["question"]) for index, item in _jsonl_rows(public)]
    rows = []
    for name in sorted(sources):
        raw, source_sha = sources[name]
        stem = Path(name).stem
        for line, item in _jsonl_rows(raw):
            key = _item_key(stem, line, item["question"], test_questions)
            ids, kwargs = item["constraint_name"], item["constraint_args"]
            spec_hash = specgen.spec_hash(ids, kwargs)
            text = prompt.render_mathif_raw(item)
            prompt_sha = sha256(text.encode("utf-8")).hexdigest()
            mon_ids, _, lang_dropped = monitors.monitor_spec(ids, kwargs, "mathif_eval")
            k_eval = len(ids)
            if k_eval == 0:
                raise SystemExit("MIF_K0")
            rows.append({
                "item_key": key,
                "prompt_sha256": prompt_sha,
                "spec_hash": spec_hash,
                "k_eval": k_eval,
                "k_monitor": len(mon_ids),
                "lang_dropped": lang_dropped,
                "source_file": name,
                "source_line": line,
                "source_sha256": source_sha,
            })

    if len(rows) != _ROW_COUNT:
        raise SystemExit("MIF_SOURCE_STALE")
    if len({row["item_key"] for row in rows}) != _ROW_COUNT:
        raise SystemExit("MIF_SOURCE_STALE")
    return rows


def tab_bytes(rows) -> bytes:
    ordered = sorted(rows, key=lambda row: row["item_key"])
    lines = ("\t".join(str(row[field]) for field in _TAB_FIELDS) for row in ordered)
    return "\n".join(lines).encode("utf-8")

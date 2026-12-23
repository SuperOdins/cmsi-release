"""Read GSM8K training questions and reference answers."""
import hashlib
import json
import re
from pathlib import Path

from cmsi import boot

TRAIN_SHA = "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465"


def qa(keys, phase, m, path) -> dict:
    if not isinstance(keys, (list, tuple)) or any(
        type(key) is not str or not re.fullmatch(r"gsm8k-train-\d+", key) for key in keys
    ):
        raise SystemExit("QA_KEY")
    if phase in ("confirm", "w1_confirm") and boot.platform_evidence()["name"] is None:
        raise SystemExit("CONFIRM_LOCAL")
    m.guard(keys, phase)
    source = Path(path)
    if not source.is_file():
        raise SystemExit("GSM8K_STALE")
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != TRAIN_SHA:
        raise SystemExit("GSM8K_STALE")
    lines = raw.split(b"\n")
    result = {}
    for key in dict.fromkeys(keys):
        index = int(key.rsplit("-", 1)[1])
        record = json.loads(lines[index])
        answer = record["answer"].split("####")[-1].strip().replace(",", "")
        if not re.fullmatch(r"-?\d+", answer):
            raise SystemExit("GOLD_FORMAT")
        result[key] = (record["question"], answer)
    return result

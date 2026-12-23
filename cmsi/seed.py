"""Hash-based seeds."""
from hashlib import sha256

SEED1: dict = {
    "calib": 20261130, "main": 20261201, "bank": 20261203, "d7": 20261204, "dev_select": 20261205,
    "dev_power": 20261206, "confirm": 20261207, "mathif": 20261208, "donor_seed": 20261209,
}


def H(*parts) -> int:
    fields = []
    for i, p in enumerate(parts):
        if type(p) is str:
            s = p
        elif type(p) is int:
            if p < 0:
                raise ValueError(f"H 필드 {i}: 음수 {p!r}")
            s = str(p)
        else:
            raise ValueError(f"H 필드 {i}: int(bool 제외)와 str만 받는다")
        if "|" in s or "\n" in s or "\r" in s:
            raise ValueError(f"H 필드 {i}: '|'와 줄바꿈은 쓸 수 없다, {s!r}")
        fields.append(s)
    return int(sha256("|".join(fields).encode("utf-8")).hexdigest(), 16) % (2**63 - 1)

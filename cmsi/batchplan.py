"""Generation batch sizes and memory limits."""
import hashlib
import json
import math
from fractions import Fraction

FRAC = 0.7


def _q(x):
    return Fraction(repr(float(x))) if isinstance(x, float) else Fraction(x)


def kv_bytes(cfg) -> int:
    name = str(cfg.torch_dtype).removeprefix("torch.")
    size = {"bfloat16": 2, "float16": 2, "float32": 4}.get(name)
    if size is None:
        raise ValueError(f"unsupported dtype {cfg.torch_dtype!r}")
    return 2 * cfg.num_hidden_layers * cfg.num_key_value_heads * cfg.head_dim * size


def hf_rows(f, total, weights, reserve, P_max, max_new) -> int:
    n = math.floor((_q(f) * _q(total) * _q(FRAC) - _q(weights) - _q(reserve)) / ((_q(P_max) + _q(max_new)) * 114688))
    if n < 1:
        raise SystemExit("EVAL_MEM_BUDGET")
    return n


def plan_eval(prompts, f_plan, total, R_train, B_eval, max_prompt, max_new) -> tuple:
    rows = list(prompts)
    if any(r["n_tok"] > max_prompt for r in rows):
        raise SystemExit("PROMPT_TOO_LONG")
    budget = _q(f_plan) * _q(total) * _q(FRAC) - _q(1.19e9) - _q(R_train)
    if B_eval < 1 or (max_prompt + max_new) * 114688 > budget:
        raise SystemExit("EVAL_MEM_BUDGET")
    rows.sort(key=lambda r: (r["n_tok"], r["canon"], r["k"], r["sample"]))
    plan, cur = [], []
    for r in rows:
        n = len(cur) + 1
        if cur and not (n <= B_eval and n * (r["n_tok"] + max_new) * 114688 <= budget):
            plan.append(cur)
            cur = []
        cur.append([r["canon"], r["k"], r["sample"]])
    if cur:
        plan.append(cur)
    sha = hashlib.sha256(json.dumps(plan, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()
    return plan, sha


def check_reserved(reserved, f, total, device_used, *, device_total) -> None:
    if _q(reserved) > _q(f) * _q(total):
        raise SystemExit("EVAL_MEM_EXCEEDED")
    if _q(device_used) > _q(0.92) * _q(device_total):
        raise SystemExit("EVAL_MEM_EXCEEDED")

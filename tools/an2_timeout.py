"""Time limit used for the MathIF answer grader."""
import argparse
import json
import math
import sys
import time
from pathlib import Path

from cmsi import mathif_eval, mathif_tab, prereg_bind


_BOXED = r"\boxed{"


def timeout_seconds(normal_s, stress_s):
    return 60 * math.ceil(max(600, 10 * max(normal_s, stress_s)) / 60)


def item_keys_sha256(keys):
    return prereg_bind._sha("\n".join(keys).encode("utf-8"))


def validate_measurement(log, keys):
    count = mathif_eval.FORMAL_ROWS
    if log["unit_count"] != count or log["item_keys_sha256"] != item_keys_sha256(keys):
        raise ValueError("AN2 measurement must cover the registered 420 items in order")
    if log["stress_preserved_rows"] != count:
        raise ValueError("AN2 extraction must preserve +1 in every stress expression")
    if not 0 < log["stress_symbolic_rows"] <= count:
        raise ValueError("AN2 stress measurement needs an observed symbolic comparison")
    if log["an2_batch_timeout_s"] != timeout_seconds(log["normal_wall_s"], log["stress_wall_s"]):
        raise ValueError("AN2 timeout differs from decision 9")


def _registered_answers(hf_dir):
    rows = sorted(mathif_tab.build(hf_dir), key=lambda row: row["item_key"])
    sources, _ = mathif_tab._registered_sources(hf_dir)
    lines = {name: raw.split(b"\n") for name, (raw, _) in sources.items()}
    return [(row["item_key"], str(json.loads(lines[row["source_file"]][row["source_line"]])["answer"]))
            for row in rows]


def _diagnose_job(job):
    from cmsi.mathif import prime_math

    key, graded, answer = job
    grader = prime_math.grader
    real = grader.symbolic_equal
    reached = False

    def observe(*args, **kwargs):
        nonlocal reached
        reached = True
        return real(*args, **kwargs)

    grader.symbolic_equal = observe
    try:
        _, _, extracted = prime_math.compute_score(graded, answer)
    finally:
        grader.symbolic_equal = real
    return key, extracted == graded[len(_BOXED):-1], reached


def _map(procs, worker, jobs):
    with mathif_eval._open_an2_pool(procs) as pool:
        results = pool.map_async(worker, jobs, chunksize=1).get()
        pool.close()
        pool.join()
    return results


def measure(answers, *, procs, an2_env):
    keys = [key for key, _ in answers]
    if len(keys) != mathif_eval.FORMAL_ROWS or len(set(keys)) != len(keys):
        raise ValueError("AN2 measurement needs 420 distinct registered items")
    if procs < 1 or an2_env != mathif_eval._an2_env() or not all(an2_env.values()):
        raise ValueError("AN2 measurement needs the approved packages and a positive worker count")

    from cmsi.mathif import prime_math

    normal = [(key, answer, answer) for key, answer in answers]
    stress = [
        (key, _BOXED + f"({prime_math.match_answer(answer)[1]})+1" + "}", answer)
        for key, answer in answers
    ]
    measured = []
    for jobs in (normal, stress):
        start = time.perf_counter()
        result = _map(procs, mathif_eval._an2_job, jobs)
        measured.append(time.perf_counter() - start)
        if [key for key, _, _ in result] != keys:
            raise ValueError("AN2 timed batch did not complete the registered items")

    diag = _map(procs, _diagnose_job, stress)
    if [key for key, _, _ in diag] != keys:
        raise ValueError("AN2 diagnostic did not complete the registered items")
    normal_s, stress_s = measured
    log = {
        "unit_count": len(keys), "item_keys_sha256": item_keys_sha256(keys),
        "procs": procs, "an2_env": an2_env, "normal_wall_s": normal_s, "stress_wall_s": stress_s,
        "stress_preserved_rows": sum(preserved for _, preserved, _ in diag),
        "stress_symbolic_rows": sum(reached for _, _, reached in diag),
        "an2_batch_timeout_s": timeout_seconds(normal_s, stress_s),
    }
    validate_measurement(log, keys)
    return log


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf-dir", required=True, type=Path)
    parser.add_argument("--procs", required=True, type=int)
    parser.add_argument("--an2-env", required=True, type=Path, help="approved AN2 package-version JSON")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    if sys.platform != "linux":
        parser.error("measure AN2 in the approved Linux analysis environment")
    log = measure(_registered_answers(args.hf_dir), procs=args.procs,
                  an2_env=json.loads(args.an2_env.read_bytes()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(prereg_bind._canon(log))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Load the MathIF checker modules from this directory (see scripts/fetch_mathif.py)."""
import os
import sys


def load() -> dict:
    d = os.path.dirname(os.path.abspath(__file__))
    if sys.path[0] != d:
        sys.path.insert(0, d)
    import constraint_registry
    for name in ("constraint_registry", "constraint_checker", "constraint_util"):
        f = sys.modules[name].__file__
        if not os.path.samefile(os.path.dirname(f), d):
            raise ImportError(f"{name}이 사본 폴더({d})가 아니라 {f}에서 import됨", name=name, path=f)
    return constraint_registry.INSTRUCTION_DICT

"""Strict and official constraint checks on top of the MathIF checker (Section 3.2)."""
import langdetect

from cmsi.mathif import load
from cmsi.specgen import REPEAT_PH

langdetect.DetectorFactory.seed = 0
JUDGE_VERSION = "mathif-0f92ee5/strict-v1/lowercap"


def judge_official(text, ids, kwargs) -> list:
    for kw in kwargs:
        if isinstance(kw, dict) and kw.get("prompt_to_repeat") == REPEAT_PH:
            raise ValueError("REPEAT_UNBOUND")
    reg = load()
    out = []
    for i, iid in enumerate(ids):
        inst = reg[iid](iid)
        kw = kwargs[i]
        inst.build_description(**({k: v for k, v in kw.items() if v} if kw else {}))
        out.append(bool(text.strip()) and bool(inst.check_following(text)))
    return out


def judge_strict(text, ids, kwargs) -> tuple:
    for kw in kwargs:
        if isinstance(kw, dict) and kw.get("prompt_to_repeat") == REPEAT_PH:
            raise ValueError("REPEAT_UNBOUND")
    lang = {"language:response_language": None, "change_case:english_lowercase": str.islower, "change_case:english_capital": str.isupper}
    reg = load()
    out, lang_ok = [], True
    for i, iid in enumerate(ids):
        if iid not in lang:
            out.append(judge_official(text, [iid], [kwargs[i]])[0])
            continue
        inst = reg[iid](iid)
        kw = kwargs[i]
        inst.build_description(**({k: v for k, v in kw.items() if v} if kw else {}))
        want = inst.get_constraint_args()["language"] if iid == "language:response_language" else "en"
        x = text.lower() if iid == "change_case:english_capital" else text
        try:
            got = langdetect.detect(x)
        except langdetect.LangDetectException:
            lang_ok = False
            out.append(False)
            continue
        out.append(bool(text.strip()) and (lang[iid] is None or lang[iid](text)) and got == want)
    return out, lang_ok

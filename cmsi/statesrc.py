"""Sources of monitor states during generation."""
from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
import json
from multiprocessing import get_context
import os
import platform
import re
import sys
from time import perf_counter

import tokenizers
from tokenizers.decoders import ByteLevel
import torch
import transformers
from transformers import Qwen2Tokenizer

from cmsi import monitors
from cmsi.content import content_text
from cmsi.inject import StateSource, _monitor_slots


_MONS = {}
_WORKER_TOK = None
_WORKER_CERTIFIED = False
_QWEN_DECODE = Qwen2Tokenizer.decode
_QWEN_INNER_DECODE = Qwen2Tokenizer._decode
_FIXED_ON_VIOLATION = frozenset({
    "change_case:english_capital", "change_case:english_lowercase",
    "punctuation:no_comma", "startend:quotation",
})


def _certified_decoder(tok):
    if type(tok) is not Qwen2Tokenizer:
        return False, "unverified tokenizer class"
    if (getattr(tok.decode, "__func__", None) is not _QWEN_DECODE
            or getattr(tok._decode, "__func__", None) is not _QWEN_INNER_DECODE):
        return False, "overridden Qwen decode"
    backend = getattr(tok, "backend_tokenizer", None)
    if type(backend) is not tokenizers.Tokenizer or type(backend.decoder) is not ByteLevel:
        return False, "decoder is not native ByteLevel"
    if tok.clean_up_tokenization_spaces is not False:
        return False, "cleanup can rewrite the prefix"
    # With special tokens filtered, native ByteLevel appends bytes. A longer
    # UTF-8 stream can resolve the trailing replacements that content_text strips.
    return True, "native Qwen ByteLevel decode without cleanup"


def _record_decoder(role, tok, proof):
    backend = getattr(tok, "backend_tokenizer", None)
    snapshot = None
    if type(backend) is tokenizers.Tokenizer:
        snapshot = sha256(backend.to_str().encode("utf-8")).hexdigest()
    init_kwargs = getattr(tok, "init_kwargs", None)
    revision = init_kwargs.get("_commit_hash") if isinstance(init_kwargs, dict) else None
    certified, reason = proof
    record = {
        "event": "monitor_decoder", "role": role, "pid": os.getpid(),
        "tokenizer": f"{type(tok).__module__}.{type(tok).__qualname__}",
        "revision": revision, "backend_sha256": snapshot,
        "python": platform.python_version(), "transformers": transformers.__version__,
        "tokenizers": tokenizers.__version__, "certified": certified, "reason": reason,
    }
    print(json.dumps(record), file=sys.stderr, flush=True)


def _make_monitor_pool(procs, tok):
    proof = _certified_decoder(tok)
    _record_decoder("parent", tok, proof)
    pool = get_context("spawn").Pool(procs, initializer=_init_worker, initargs=(tok,))
    pool._cmsi_monitor_binding = (tok, proof[0])
    return pool


def _init_worker(tok):
    global _WORKER_TOK, _WORKER_CERTIFIED
    _WORKER_TOK = tok
    proof = _certified_decoder(tok)
    _WORKER_CERTIFIED = proof[0]
    _MONS.clear()
    _record_decoder("worker", tok, proof)


def _repeat_evidence_is_ascii(text, question, satisfied):
    question = question.strip()
    if not question or not question.isascii():
        return False
    raw = text.strip()
    if satisfied:
        return raw[:len(question)].isascii()
    for actual, expected in zip(raw, question):
        if not actual.isascii():
            return False
        if actual.lower() != expected.lower():
            return True
    return False


def _freeze_candidates(mon, text, selected, certified):
    if not certified:
        return ()
    frozen = []
    for j, feature in selected:
        sat, viol = feature[1:3]
        if not (sat or viol):
            continue
        iid, inst = mon.ids[j], mon.insts[j]
        if iid in _FIXED_ON_VIOLATION and viol:
            frozen.append(j)
        elif iid == "keywords:forbidden_words" and viol and all(
                re.fullmatch(r"[A-Za-z]+", word) for word in inst._forbidden_words):
            frozen.append(j)
        elif iid == "combination:repeat_prompt" and _repeat_evidence_is_ascii(
                text, inst._prompt_to_repeat, sat):
            frozen.append(j)
    return tuple(frozen)


def _evaluate(mon, text, skip_slots, certified):
    counters, selected = mon._evaluate_slots(text, skip_slots if certified else ())
    return counters, selected, _freeze_candidates(mon, text, selected, certified)


def _feat(job):
    spec, raw_ids, skip_slots = job
    key = repr(spec)
    entry = _MONS.get(key)
    if entry is None or entry[0] != spec:
        entry = _MONS[key] = (spec, monitors.Monitors(*spec))
    return _evaluate(entry[1], content_text(_WORKER_TOK, raw_ids), skip_slots, _WORKER_CERTIFIED)


class NoState(StateSource):
    def types_mask(self):
        return None, None

    def step(self, live, out_ids):
        return None, None


class MonitorSource(StateSource):
    def __init__(self, specs, tok, pool=None):
        self.specs = deepcopy(specs)
        self.tok = tok
        self.pool = pool
        self.mons = [monitors.Monitors(*spec) for spec in self.specs]
        self._pool_certified = False
        if pool is not None:
            binding = getattr(pool, "_cmsi_monitor_binding", None)
            if binding is None:
                raise ValueError("DEC1 pool has no tokenizer binding")
            if binding[0] is not tok:
                raise ValueError("DEC1 pool is bound to a different tokenizer")
            self._pool_certified = binding[1]
        self.types, self.mmask = _monitor_slots(self.mons)
        self._last_dec_sec = 0.0
        self._frozen = None
        self._certified = False
        self._decoder_recorded = False

    def types_mask(self):
        return self.types, self.mmask

    @contextmanager
    def _memo_scope(self):
        if self.pool is None:
            proof = _certified_decoder(self.tok)
            if not self._decoder_recorded:
                _record_decoder("parent", self.tok, proof)
                self._decoder_recorded = True
            certified = proof[0]
        else:
            certified = self._pool_certified
        previous = self._frozen, self._certified
        self._frozen = [{} for _ in self.mons]
        self._certified = certified
        try:
            yield
        finally:
            self._frozen, self._certified = previous

    def step(self, live, out_ids):
        B, M = self.types.shape
        C = torch.zeros(B, monitors.N_COUNTER, dtype=torch.float32, device="cpu")
        Fm = torch.zeros(B, M, monitors.N_FEAT, dtype=torch.float32, device="cpu")
        self._last_dec_sec = 0.0
        frozen = self._frozen
        skips = [tuple(sorted(frozen[i])) if frozen is not None else () for i in live]
        if self.pool is None:
            decode_start = perf_counter()
            texts = [content_text(self.tok, out_ids[i]) for i in live]
            self._last_dec_sec = perf_counter() - decode_start
            features = [_evaluate(self.mons[i], text, skip_slots, self._certified)
                        for i, text, skip_slots in zip(live, texts, skips, strict=True)]
        else:
            jobs = [(self.specs[i], out_ids[i], skip_slots)
                    for i, skip_slots in zip(live, skips, strict=True)]
            features = self.pool.map(_feat, jobs, chunksize=1)
        for i, (counters, selected, candidates) in zip(live, features, strict=True):
            C[i] = torch.tensor(counters, dtype=torch.float32, device="cpu")
            fresh = dict(selected)
            merged = frozen[i] | fresh if frozen is not None else fresh
            if merged:
                Fm[i, list(merged)] = torch.tensor(list(merged.values()), dtype=torch.float32, device="cpu")
            if frozen is not None and self._certified:
                frozen[i].update((j, fresh[j]) for j in candidates)
        return C, Fm

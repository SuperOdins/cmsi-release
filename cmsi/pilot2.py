"""Batch collation and token-budget batching."""
import random
import torch
from . import monitors as M


def collate(exs, pad_id, dev):
    B, T, Mx = len(exs), max(len(e["ids"]) for e in exs), max(e["Fm"].shape[1] for e in exs)
    ids = torch.full((B, T), pad_id)
    am, pm = torch.zeros(B, T, dtype=torch.long), torch.zeros(B, T)
    labels = torch.full((B, T), -100)
    C, Fm = torch.zeros(B, T, M.N_COUNTER), torch.zeros(B, T, Mx, M.N_FEAT)
    types, mmask = torch.zeros(B, Mx, dtype=torch.long), torch.zeros(B, Mx)
    for i, e in enumerate(exs):
        n, m, P = len(e["ids"]), e["Fm"].shape[1], e["P"]
        ids[i, :n] = torch.tensor(e["ids"])
        am[i, :n] = 1
        labels[i, P:n] = ids[i, P:n]
        pm[i, P - 1:n] = 1
        C[i, :n], Fm[i, :n, :m], types[i, :m], mmask[i, :m] = e["C"], e["Fm"], e["types"], 1
    return [x.to(dev) for x in (ids, am, labels, C, Fm, types, mmask, pm)]


def token_batches(exs, tokens, seed):
    out, cur = [], []
    for i in sorted(range(len(exs)), key=lambda i: len(exs[i]["ids"])):
        if cur and (len(cur) + 1) * len(exs[i]["ids"]) > tokens:
            out.append(cur)
            cur = []
        cur.append(i)
    out += [cur] if cur else []
    random.Random(seed).shuffle(out)
    return out

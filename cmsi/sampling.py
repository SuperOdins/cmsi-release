"""Next-token sampling with one seed per response."""
import torch
from transformers import TopKLogitsWarper, TopPLogitsWarper


def sample_next(logits, gens, temperature, top_k, top_p):
    if temperature <= 0:
        return logits.argmax(-1)
    y = logits.float() / temperature
    if top_k != 0:
        y = TopKLogitsWarper(top_k)(None, y)
    if top_p != 1.0:
        y = TopPLogitsWarper(top_p)(None, y)
    q = torch.softmax(y, -1)
    if gens is None:
        return torch.multinomial(q, 1)[:, 0]
    B = q.shape[0]
    if len(gens) != B or any(g is None for g in gens):
        raise ValueError(f"gens는 길이 {B}의 torch.Generator 목록이어야 한다(None 원소 불가)")
    if not torch.isfinite(q).all():
        raise RuntimeError("probability tensor contains either `inf`, `nan` or element < 0")
    e = torch.empty_like(q)
    for i, g in enumerate(gens):
        e[i].exponential_(generator=g)
    return (q / e).argmax(-1)

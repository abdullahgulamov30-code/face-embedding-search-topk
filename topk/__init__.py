"""Cosine top-k and 1:N identification over face embeddings."""
import math

__all__ = ["l2_normalize", "cosine", "top_k", "identify"]


def l2_normalize(v):
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v] if n else list(v)


def cosine(a, b):
    if len(a) != len(b):
        raise ValueError("vectors have different lengths: %d vs %d" % (len(a), len(b)))
    return sum(x * y for x, y in zip(l2_normalize(a), l2_normalize(b)))


def top_k(query, gallery, k=5):
    scored = [{"id": e["id"], "score": cosine(query, e["vector"])} for e in gallery]
    scored.sort(key=lambda s: (-s["score"], s["id"]))
    return scored[:k]


def identify(query, gallery, threshold=0.8, margin=0.05):
    ranked = top_k(query, gallery, 2)
    if not ranked:
        return {"matched": False, "reason": "empty gallery", "best": None, "runner_up": None}
    best = ranked[0]
    runner = ranked[1] if len(ranked) > 1 else None
    if best["score"] < threshold:
        return {"matched": False, "reason": "best score is below the threshold", "best": best, "runner_up": runner}
    if runner and best["score"] - runner["score"] < margin:
        return {"matched": False, "reason": "ambiguous: runner-up is within the margin", "best": best, "runner_up": runner}
    return {"matched": True, "reason": None, "id": best["id"], "best": best, "runner_up": runner}

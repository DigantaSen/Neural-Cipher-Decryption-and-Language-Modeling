from __future__ import annotations


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def corpus_decrypt_metrics(preds: list[str], refs: list[str]) -> dict:
    n = max(min(len(preds), len(refs)), 1)
    ca = wa = lv = 0.0
    for p, r in zip(preds, refs):
        ca += sum(1 for x, y in zip(p, r) if x == y) / max(len(p), len(r), 1)
        pw, rw = p.split(), r.split()
        wa += sum(1 for x, y in zip(pw, rw) if x == y) / max(len(pw), len(rw), 1)
        lv += levenshtein(p, r)
    return {"char_accuracy": ca / n, "word_accuracy": wa / n, "avg_levenshtein": lv / n}

"""Greedy forward selection of blend components per target, scored by nested site-grouped CV (blend2.nested).
A component is added only if it improves the nested RMSE by at least MIN_GAIN."""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blend2 import nested
from common import load

MIN_GAIN = 0.001


def greedy(tr, t, start, cands):
    cur = list(start)
    best = nested(tr, t, cur)[0]
    while True:
        trial = [(nested(tr, t, cur + [c])[0], c) for c in cands if c not in cur]
        if not trial:
            break
        s, c = min(trial)
        if best - s < MIN_GAIN:
            break
        cur.append(c)
        best = s
        print(t, "add", c, round(s, 4), flush=True)
    return cur, best


if __name__ == "__main__":
    tr, _ = load()
    t = sys.argv[1]
    start = json.loads(sys.argv[2])
    cands = json.loads(sys.argv[3])
    cur, best = greedy(tr, t, start, cands)
    print(json.dumps({"target": t, "components": cur, "nested": round(best, 4), "weights": nested(tr, t, cur)[1]}))

"""Score the submitted blends and write the result tables of the README.

Usage:
  python -P src/results.py cv       -> results/cv_results.json (needs the out-of-fold files in work/)
  python -P src/results.py readme   -> rewrites the generated table in README.md from results/*.json
"""

import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, TARGETS  # noqa: E402

VERSIONS = ("v3", "v4", "v5")
START, END = "<!-- results:start -->", "<!-- results:end -->"


def read_json(*parts):
    with open(os.path.join(ROOT, *parts), encoding="utf-8") as f:
        return json.load(f)


def write_cv():
    from blend2 import nested
    from common import load

    tr, _ = load()
    out = {}
    for v in VERSIONS:
        spec = read_json("config", f"blend_{v}.json")
        rmse, weights = {}, {}
        for t in TARGETS:
            s, weights[t] = nested(tr, t, spec[t])
            rmse[t] = round(s, 4)
        out[v] = {"rmse": rmse, "mcrmse": round(float(np.mean(list(rmse.values()))), 4), "weights": weights}
        print(v, out[v]["mcrmse"], flush=True)
    with open(os.path.join(ROOT, "results", "cv_results.json"), "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(out, indent=2) + "\n")


def table(cv, board, oracle):
    """The README's result table as Markdown."""
    ref = board["official_starter"]
    head = ["Model", "CH4", "NO2", "CO", "Aerosol", "Fire", "Mean", "Public board"]
    rows = [head, ["---"] + ["---:"] * 7]

    def row(name, rmse, mean, public=None):
        return [name, *(f"{rmse[t]:.3f}" for t in TARGETS), f"{mean:.3f}", "n/a" if public is None else f"{public:.5f}"]

    rows.append(row("Predict zero", dict.fromkeys(TARGETS, 1.0), 1.0, board["public"]["predict_zero"]))
    rows.append(row("Official starter notebook", ref["rmse"], ref["mcrmse"]))
    for v in VERSIONS:
        rows.append(row(f"Blend {v}", cv[v]["rmse"], cv[v]["mcrmse"], board["public"][v]))
    rows.append(row("Oracle floor", {t: oracle[t]["floor"] for t in TARGETS}, oracle["mean_floor"]))
    return "\n".join("| " + " | ".join(r) + " |" for r in rows)


def render(text, body):
    pattern = re.compile(re.escape(START) + ".*?" + re.escape(END), re.S)
    if len(pattern.findall(text)) != 1:
        raise ValueError("README.md needs exactly one results block")
    return pattern.sub(lambda _: f"{START}\n\n{body}\n\n{END}", text)


def write_readme():
    path = os.path.join(ROOT, "README.md")
    with open(path, encoding="utf-8") as f:
        text = f.read()
    body = table(
        read_json("results", "cv_results.json"),
        read_json("results", "leaderboard.json"),
        read_json("results", "oracle.json"),
    )
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(render(text, body))


if __name__ == "__main__":
    if sys.argv[1:] == ["cv"]:
        write_cv()
    elif sys.argv[1:] == ["readme"]:
        write_readme()
    else:
        sys.exit(__doc__)

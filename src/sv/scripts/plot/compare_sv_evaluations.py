#!/usr/bin/env python3
"""Headline metrics of several SV evaluations side by side (standard library only).

Reads ``<eval_root>/<dataset>/metrics.json`` of every dataset folder that has one (as written by the SV plot chain)
and writes ``<eval_root>/comparison.txt`` (a table) and ``comparison.json`` (the same numbers). Run by
jobs/eval_sv.sh after the evaluation loop; by hand:

    python3 src/sv/scripts/plot/compare_sv_evaluations.py <www>/<run>/evaluation [--datasets a b ...]

Missing metrics are shown as "-" (a section of the chain failed or the model has no such output).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

CLASSES = ("B", "BtoC", "C", "Other")


def _get(d, *keys):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def _val(x):
    """A metric entry as a float: plain numbers, or the `value`/`eff` field of a dict."""
    if isinstance(x, (int, float)):
        return float(x)
    if isinstance(x, dict):
        for k in ("value", "eff", "efficiency", "mean"):
            if isinstance(x.get(k), (int, float)):
                return float(x[k])
    return None


def headline(m: dict) -> dict:
    """The numbers worth comparing across datasets."""
    row = {
        "events": m.get("n_events"),
        "vertices": _get(m, "efficiency", "n_vertices"),
        "eff_found": _val(_get(m, "efficiency", "found")),
        "eff_loose": _val(_get(m, "efficiency", "loose")),
        "eff_perfect": _val(_get(m, "efficiency", "perfect")),
        "fakes_per_event": _val(_get(m, "fakes", "per_event")),
        "fake_fraction": _val(_get(m, "fakes", "fraction_of_predicted_vertices")),
        "class_accuracy": _val(_get(m, "classification", "accuracy_all")),
    }
    for c in CLASSES:
        row[f"loose_{c}"] = _val(_get(m, "efficiency", "by_class", c, "loose"))
    # dedup.working_point is keyed by the overlap cut ("none", "0.8", "0.5", ...); take the default one
    default = _get(m, "dedup", "default_overlap_max")
    wp = _get(m, "dedup", "working_point", str(default)) if default is not None else None
    if wp is None and default is not None:
        wp = _get(m, "dedup", "working_point", f"{float(default):g}")
    if isinstance(wp, dict):
        row["dedup_eff"] = _val(wp.get("efficiency"))
        row["dedup_fake_rate"] = _val(wp.get("fake_rate"))
        row["dedup_fakes_per_event"] = _val(wp.get("fakes_per_event"))
    for var in ("pt", "lxy", "lz", "eta"):
        row[f"sigma68_{var}"] = _val(_get(m, "regression", var, "sigma68"))
    return row


def fmt(x) -> str:
    if x is None:
        return "-"
    if isinstance(x, int) or (isinstance(x, float) and x.is_integer() and abs(x) >= 100):
        return f"{int(x)}"
    return f"{x:.3f}"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("eval_root", help="the run's evaluation folder, one sub-folder per dataset")
    p.add_argument("--datasets", nargs="*", default=None, help="only these sub-folders, in this order")
    args = p.parse_args(argv)

    names = args.datasets or sorted(d for d in os.listdir(args.eval_root)
                                    if os.path.isfile(os.path.join(args.eval_root, d, "metrics.json")))
    rows = {}
    for name in names:
        path = os.path.join(args.eval_root, name, "metrics.json")
        try:
            with open(path) as fh:
                rows[name] = headline(json.load(fh))
        except (OSError, ValueError) as err:
            print(f"[compare] skipping {name}: {err}", file=sys.stderr)
    if not rows:
        print(f"[compare] no metrics.json under {args.eval_root}", file=sys.stderr)
        return 1

    cols = list(next(iter(rows.values())).keys())
    width = max(12, *(len(n) for n in rows))
    lines = [f"SV MaskFormer evaluation: {os.path.abspath(args.eval_root)}",
             "efficiencies over target vertices with >= 2 selected tracks; resolution = sigma68 of the (relative for pt,"
             " lxy) residual of loose-matched vertices; dedup = duplicate removal at the default working point", ""]
    lines.append(f"{'metric':<22}" + "".join(f"{n:>{width + 2}}" for n in rows))
    for c in cols:
        lines.append(f"{c:<22}" + "".join(f"{fmt(r.get(c)):>{width + 2}}" for r in rows.values()))
    text = "\n".join(lines) + "\n"
    with open(os.path.join(args.eval_root, "comparison.txt"), "w") as fh:
        fh.write(text)
    with open(os.path.join(args.eval_root, "comparison.json"), "w") as fh:
        json.dump(rows, fh, indent=2)
    print(text, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())

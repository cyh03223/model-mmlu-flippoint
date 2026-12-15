#!/usr/bin/env python3
"""
FlipPoint analysis of evaluation results on the four-condition data (Plan step 3).

For every run (model x method x with/without passage) and every stratum (all subjects, each subject,
and for passage subjects each passage_dependence label) it reports, per group of four questions:

  O, P, N, NP   mean of the metric in each condition
  para_O        O - P          cost of paraphrasing a benchmark question
  para_N        N - NP         cost of paraphrasing a novel question (the "normal" paraphrase cost)
  CI            para_O - para_N   contamination index (difference-in-differences): how much more the
                                  original wording matters for benchmark questions than for novel ones
  content       (O + P)/2 - (N + NP)/2   advantage of benchmark content over matched novel content
  drop_O>P, drop_P>N, drop_N>NP   adjacent drops along O -> P -> N -> NP

and two FlipPoint readings (the proposal uses both, so both are reported):
  flip_largest  the adjacent step with the largest drop whose bootstrap interval is above 0
  flip_first    the first condition after O that is significantly below O

Intervals come from a cluster bootstrap: questions that share a source passage (passage_id) are resampled
together, other groups are their own cluster, and the "all" stratum resamples within each subject.

The metric is the confidence margin (log2 score of the correct option minus the best other option) when the
run has option scores (mcp, cot, likelihoods), else 0/1 correctness (sampling).

Examples
  python analyze_flippoint.py results/*flippoint*.json
  python analyze_flippoint.py results/*.json --metric p_correct --out results/flippoint_summary.csv
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

CONDITIONS = ["O", "P", "N", "NP"]
CHAIN = [("O", "P"), ("P", "N"), ("N", "NP")]
QUANTITIES = ["para_O", "para_N", "CI", "content"] + [f"drop_{a}>{b}" for a, b in CHAIN] + \
             [f"O-{c}" for c in CONDITIONS[1:]]


# ---------------------------------------------------------------- loading
def load_runs(paths):
    rows = []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            run = json.load(f)
        res = run.get("results", [])
        if not res or "condition" not in res[0]:
            print(f"skip {path}: not a FlipPoint result file", file=sys.stderr)
            continue
        run_name = f"{run['model_id']} | {run['method']}" + (" | no passage" if run.get("drop_passage") else "")
        for r in res:
            if "error" in r:
                continue
            rows.append({
                "run": run_name, "model": run["model_id"], "method": run["method"],
                "drop_passage": bool(run.get("drop_passage")), "file": os.path.basename(path),
                "group_id": r["group_id"], "condition": r["condition"], "subject": r["subject"],
                "cluster": r.get("passage_id") or r["group_id"],
                "passage_dependence": r.get("passage_dependence"),
                "correct": float(bool(r.get("correct"))),
                "margin": r.get("margin"), "p_correct": r.get("p_correct"),
            })
    if not rows:
        sys.exit("No FlipPoint result files found.")
    df = pd.DataFrame(rows)
    dup = df.duplicated(["run", "group_id", "condition"], keep="last")
    if dup.any():
        print(f"note: {dup.sum()} rows repeated across files for the same run; keeping the newest file",
              file=sys.stderr)
        df = df.sort_values("file").drop_duplicates(["run", "group_id", "condition"], keep="last")
    return df


# ---------------------------------------------------------------- per-group quantities
def group_table(df, metric):
    """One row per group: metric in each condition plus the derived quantities."""
    wide = df.pivot_table(index=["group_id", "subject", "cluster"], columns="condition",
                          values=metric, aggfunc="first")
    wide = wide.dropna(subset=CONDITIONS).reset_index()
    dep = df[df.condition == "O"].set_index("group_id")["passage_dependence"]
    wide["passage_dependence"] = wide.group_id.map(dep)
    wide["para_O"] = wide.O - wide.P
    wide["para_N"] = wide.N - wide.NP
    wide["CI"] = wide.para_O - wide.para_N
    wide["content"] = (wide.O + wide.P) / 2 - (wide.N + wide.NP) / 2
    for a, b in CHAIN:
        wide[f"drop_{a}>{b}"] = wide[a] - wide[b]
    for c in CONDITIONS[1:]:
        wide[f"O-{c}"] = wide.O - wide[c]
    return wide


# ---------------------------------------------------------------- bootstrap
def cluster_bootstrap(g, cols, n_boot, rng):
    """Means of `cols` with percentile intervals; clusters resampled within each subject."""
    sums = np.zeros((n_boot, len(cols)))
    counts = np.zeros(n_boot)
    for _, sub in g.groupby("subject"):
        per = sub.groupby("cluster")[cols].agg(["sum", "count"])
        S = np.column_stack([per[(c, "sum")].to_numpy() for c in cols])
        n = per[(cols[0], "count")].to_numpy()
        idx = rng.integers(0, len(n), size=(n_boot, len(n)))
        sums += S[idx].sum(axis=1)
        counts += n[idx].sum(axis=1)
    boot = sums / counts[:, None]
    est = g[cols].mean().to_numpy()
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    p = np.minimum(1.0, 2 * np.minimum((boot <= 0).mean(axis=0), (boot >= 0).mean(axis=0)))
    return {c: (est[i], lo[i], hi[i], p[i]) for i, c in enumerate(cols)}


def flip_points(stats):
    sig = [(a, b) for a, b in CHAIN if stats[f"drop_{a}>{b}"][1] > 0]
    largest = max(sig, key=lambda ab: stats[f"drop_{ab[0]}>{ab[1]}"][0]) if sig else None
    first = next((c for c in CONDITIONS[1:] if stats[f"O-{c}"][1] > 0), None)
    return (f"{largest[0]}>{largest[1]}" if largest else "none"), (first or "none")


# ---------------------------------------------------------------- strata
def strata(table):
    yield "all", table
    for subj, sub in table.groupby("subject"):
        yield subj, sub
        if sub.passage_dependence.notna().any():
            for lab, part in sub.groupby(sub.passage_dependence.fillna("unlabelled")):
                yield f"{subj} [{lab}]", part


def summarise(df, metric, n_boot, seed, min_groups):
    out = []
    rng = np.random.default_rng(seed)
    for run, rdf in df.groupby("run", sort=True):
        m = metric if rdf[metric].notna().all() else "correct"
        table = group_table(rdf, m)
        acc = group_table(rdf, "correct")
        for name, part in strata(table):
            if len(part) < min_groups:
                continue
            stats = cluster_bootstrap(part, QUANTITIES, n_boot, rng)
            flip_largest, flip_first = flip_points(stats)
            acc_part = acc[acc.group_id.isin(part.group_id)]
            row = {"run": run, "stratum": name, "metric": m, "groups": len(part),
                   "clusters": part.cluster.nunique(), "flip_largest": flip_largest, "flip_first": flip_first}
            for c in CONDITIONS:
                row[f"acc_{c}"] = acc_part[c].mean()
                row[f"{m}_{c}"] = part[c].mean()
            for q, (est, lo, hi, p) in stats.items():
                row[q], row[f"{q}_lo"], row[f"{q}_hi"], row[f"{q}_p"] = est, lo, hi, p
            out.append(row)
    return pd.DataFrame(out)


def passage_effect(df, metric):
    """If a run exists with and without passages, how much does removing the passage cost, by label?"""
    rows = []
    for (model, method), sub in df.groupby(["model", "method"]):
        if sub.drop_passage.nunique() < 2:
            continue
        m = metric if sub[metric].notna().all() else "correct"
        full = sub[~sub.drop_passage].set_index(["group_id", "condition"])
        nop = sub[sub.drop_passage].set_index(["group_id", "condition"])
        both = full.join(nop[[m]], rsuffix="_nop", how="inner")
        both = both[both.passage_dependence.notna() | both.subject.str.contains("history")]
        if both.empty:
            continue
        both["effect"] = both[m] - both[f"{m}_nop"]
        for (lab, cond), part in both.reset_index().groupby(
                [both.reset_index().passage_dependence.fillna("unlabelled"), "condition"]):
            rows.append({"model": model, "method": method, "metric": m, "passage_dependence": lab,
                         "condition": cond, "n": len(part), "passage_effect": part.effect.mean()})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- printing
def fmt(est, lo, hi):
    return f"{est:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def print_summary(s):
    for run, rs in s.groupby("run", sort=False):
        m = rs.metric.iloc[0]
        print(f"\n=== {run}   (metric: {m}; 95% cluster-bootstrap intervals)")
        for _, r in rs.iterrows():
            print(f"\n  {r.stratum}  —  {r.groups} groups, {r.clusters} clusters")
            print("    accuracy  " + "  ".join(f"{c} {r[f'acc_{c}']:.3f}" for c in CONDITIONS))
            print(f"    {m:9} " + "  ".join(f"{c} {r[f'{m}_{c}']:+.3f}" for c in CONDITIONS))
            for q, label in [("CI", "CI (O-P)-(N-NP)"), ("content", "content effect"),
                             ("para_O", "paraphrase cost, benchmark"), ("para_N", "paraphrase cost, novel")]:
                print(f"    {label:27} {fmt(r[q], r[q + '_lo'], r[q + '_hi'])}  p={r[q + '_p']:.3f}")
            drops = "   ".join(f"{a}>{b} {r[f'drop_{a}>{b}']:+.3f}" for a, b in CHAIN)
            print(f"    adjacent drops              {drops}")
            print(f"    FlipPoint                   largest significant drop: {r.flip_largest}; "
                  f"first condition below O: {r.flip_first}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", help="result JSON files (globs allowed)")
    ap.add_argument("--metric", choices=["margin", "p_correct", "correct"], default="margin")
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--min-groups", type=int, default=5, help="skip strata with fewer groups")
    ap.add_argument("--out", default=None, help="write the summary table to this CSV")
    a = ap.parse_args()

    paths = sorted({p for f in a.files for p in (glob.glob(f) or [f])})
    df = load_runs(paths)
    summary = summarise(df, a.metric, a.n_boot, a.seed, a.min_groups)
    print_summary(summary)

    pe = passage_effect(df, a.metric)
    if not pe.empty:
        print("\n=== Passage effect (metric with passage minus without), by passage_dependence label")
        print(pe.pivot_table(index=["model", "method", "passage_dependence"], columns="condition",
                             values="passage_effect").round(3).to_string())

    if a.out:
        summary.to_csv(a.out, index=False)
        if not pe.empty:
            pe.to_csv(os.path.splitext(a.out)[0] + "_passage_effect.csv", index=False)
        print(f"\nSummary written to {a.out}")


if __name__ == "__main__":
    main()

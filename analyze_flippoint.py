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

Positive control (--split data/contamination/split.json; see contamination_finetune.py)
  Runs whose model id ends in "+<adapter>" (e.g. Llama-3.1-8B+D16) come from a model fine-tuned on the O items
  of the contaminated half. With --split the report adds
    strata split:contaminated / split:clean (and per subject), and for every adapter run that has a base-model
    run of the same method in the same files, per group d<X> = X(adapter) - X(base):
    the primary test   mean dCI(contaminated) - mean dCI(clean) (clusters resampled independently per half;
                       Holm-adjusted over the adapters other than D0 of each model x method),
    the manipulation check   dO per half, and dO(contaminated) - dO(clean),
    transfer   dN(contaminated) - dN(clean): did learning O also lift its matched novel question?
    memory break (when the files hold both an original-P run and a --variant p2 run of the same adapter)
               dP(original P) - dP(P2) per group: > 0 means the heavy paraphrase breaks the memory more

Examples
  python analyze_flippoint.py results/*flippoint*.json
  python analyze_flippoint.py results/*.json --metric p_correct --out results/flippoint_summary.csv
  python analyze_flippoint.py results/modal/RUN/*.json --split data/contamination/split.json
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
        variant = run.get("variant") or ""
        run_name = f"{run['model_id']} | {run['method']}" + (" | no passage" if run.get("drop_passage") else "") \
            + (f" | {variant.upper()}" if variant else "")
        base_model, _, adapter = run["model_id"].partition("+")
        for r in res:
            if "error" in r:
                continue
            rows.append({
                "run": run_name, "model": run["model_id"], "method": run["method"],
                "base_model": base_model, "adapter": adapter or "base", "variant": variant,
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
def strata(table, split=None):
    yield "all", table
    for subj, sub in table.groupby("subject"):
        yield subj, sub
        if sub.passage_dependence.notna().any():
            for lab, part in sub.groupby(sub.passage_dependence.fillna("unlabelled")):
                yield f"{subj} [{lab}]", part
    if split:
        half = table.group_id.map(split["half_of"])
        for h in ("contaminated", "clean"):
            yield f"split:{h}", table[half == h]
        for subj, sub in table.groupby("subject"):
            for h in ("contaminated", "clean"):
                yield f"{subj} [split:{h}]", sub[sub.group_id.map(split["half_of"]) == h]


def summarise(df, metric, n_boot, seed, min_groups, split=None):
    out = []
    rng = np.random.default_rng(seed)
    for run, rdf in df.groupby("run", sort=True):
        m = metric if rdf[metric].notna().all() else "correct"
        table = group_table(rdf, m)
        acc = group_table(rdf, "correct")
        for name, part in strata(table, split):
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


# ---------------------------------------------------------------- positive control
def boot_draws(g, col, n_boot, rng):
    """Bootstrap draws of the mean of one column (clusters resampled within subject)."""
    sums = np.zeros(n_boot)
    counts = np.zeros(n_boot)
    for _, sub in g.groupby("subject"):
        per = sub.groupby("cluster")[col].agg(["sum", "count"])
        idx = rng.integers(0, len(per), size=(n_boot, len(per)))
        sums += per["sum"].to_numpy()[idx].sum(axis=1)
        counts += per["count"].to_numpy()[idx].sum(axis=1)
    return sums / counts


def diff_test(a, b, col, n_boot, rng):
    """mean(a) - mean(b) for two disjoint sets of groups, each resampled on its own."""
    d = boot_draws(a, col, n_boot, rng) - boot_draws(b, col, n_boot, rng)
    est = a[col].mean() - b[col].mean()
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    return est, lo, hi, p


def holm(pvals):
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj, running = [0.0] * len(pvals), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj


def positive_control(df, metric, split, n_boot, seed):
    """
    For every adapter run with a base-model run of the same method in the same files, per group:
        d<X> = X(adapter) - X(base)   for X in O, P, N, NP, CI, para_O, para_N
    Primary test:   mean dCI(contaminated) - mean dCI(clean)
        (a difference of changes, so a chance difference between the halves at baseline cancels out, and a
        change that fine-tuning causes everywhere cancels through the clean half)
    Manipulation check: dO per half and dO(contaminated) - dO(clean).
    """
    rng = np.random.default_rng(seed + 1)
    half_of = split["half_of"]
    cols = list(CONDITIONS) + ["CI", "para_O", "para_N"]
    tables = {}
    for run, rdf in df.groupby("run", sort=True):
        m = metric if rdf[metric].notna().all() else "correct"
        t = group_table(rdf, m)
        t["half"] = t.group_id.map(half_of)
        first = rdf.iloc[0]
        tables[(first.base_model, first.adapter, first.method, first.drop_passage, first.variant)] = (
            run, m, t[t.half.notna()])
    rows, deltas = [], {}
    for (base, adapter, method, drop, variant), (run, m, t) in sorted(tables.items()):
        ref = tables.get((base, "base", method, drop, variant))
        if adapter == "base" or not ref or ref[1] != m:
            continue
        b = ref[2].set_index("group_id")[cols]
        delta = (t.set_index("group_id")[cols] - b).dropna()
        delta = delta.join(t.set_index("group_id")[["subject", "cluster", "half"]]).reset_index()
        deltas[(base, adapter, method, drop, variant)] = delta
        cont, clean = delta[delta.half == "contaminated"], delta[delta.half == "clean"]
        row = {"run": run, "base_model": base, "adapter": adapter, "method": method, "drop_passage": drop,
               "variant": variant, "metric": m, "groups_contaminated": len(cont), "groups_clean": len(clean)}
        for h, part in (("contaminated", cont), ("clean", clean)):
            st = cluster_bootstrap(part, cols, n_boot, rng)
            for c in cols:
                row[f"d{c}_{h}"], row[f"d{c}_{h}_lo"], row[f"d{c}_{h}_hi"], row[f"d{c}_{h}_p"] = st[c]
        for c in ("CI", "O", "para_O", "N"):
            est, lo, hi, p = diff_test(cont, clean, c, n_boot, rng)
            row[f"d{c}_diff"], row[f"d{c}_diff_lo"], row[f"d{c}_diff_hi"], row[f"d{c}_diff_p"] = est, lo, hi, p
        # memory break (Addendum 1): with a P2 run and an original-P run of the same adapter in the files,
        # x = dP(original P) - dP(P2) per contaminated group; > 0 means P2 breaks the memory more than P does
        orig = deltas.get((base, adapter, method, drop, ""))
        if variant and orig is not None:
            j = orig.set_index("group_id")[["P"]].join(delta.set_index("group_id")[["P", "subject", "cluster", "half"]],
                                                       lsuffix="_orig", rsuffix="_p2", how="inner").reset_index()
            j["break"] = j.P_orig - j.P_p2
            for h in ("contaminated", "clean"):
                st = cluster_bootstrap(j[j.half == h], ["break"], n_boot, rng)["break"]
                row[f"break_{h}"], row[f"break_{h}_lo"], row[f"break_{h}_hi"], row[f"break_{h}_p"] = st
        rows.append(row)
    out = pd.DataFrame(rows)
    if not out.empty:
        out["dCI_diff_p_holm"] = np.nan
        tested = out[out.adapter != "D0"]
        for _, idx in tested.groupby(["base_model", "method", "drop_passage", "variant"]).groups.items():
            out.loc[idx, "dCI_diff_p_holm"] = holm(out.loc[idx, "dCI_diff_p"].tolist())
    return out


def print_positive_control(pc):
    if pc.empty:
        print("\n=== Positive control: no adapter run has a base-model run of the same method in these files")
        return
    print("\n=== Positive control (change from the base model, per group; 95% cluster-bootstrap intervals)")
    print("    primary test: dCI contaminated - dCI clean   (Holm over adapters other than D0, per model x method)")
    for _, r in pc.sort_values(["base_model", "variant", "method", "drop_passage", "adapter"]).iterrows():
        holm_p = "" if pd.isna(r.dCI_diff_p_holm) else f"  Holm p={r.dCI_diff_p_holm:.3f}"
        print(f"\n  {r.run}")
        print(f"    primary  dCI cont - clean  {fmt(r.dCI_diff, r.dCI_diff_lo, r.dCI_diff_hi)}  "
              f"p={r.dCI_diff_p:.3f}{holm_p}")
        for h in ("contaminated", "clean"):
            vals = "  ".join(f"d{c} {r[f'd{c}_{h}']:+.3f}" for c in CONDITIONS)
            print(f"    {h:12} {vals}   dCI {fmt(r[f'dCI_{h}'], r[f'dCI_{h}_lo'], r[f'dCI_{h}_hi'])}")
        print(f"    manipulation  dO cont - clean {fmt(r.dO_diff, r.dO_diff_lo, r.dO_diff_hi)} p={r.dO_diff_p:.3f}"
              f"   transfer  dN cont - clean {r.dN_diff:+.3f} p={r.dN_diff_p:.3f}")
        if "break_contaminated" in r and not pd.isna(r.break_contaminated):
            print(f"    memory break  dP(original P) - dP(P2): contaminated "
                  f"{fmt(r.break_contaminated, r.break_contaminated_lo, r.break_contaminated_hi)} "
                  f"p={r.break_contaminated_p:.3f}   clean {r.break_clean:+.3f}")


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
    ap.add_argument("--split", default=None, help="data/contamination/split.json: add the positive-control "
                                                  "strata and tests")
    a = ap.parse_args()

    paths = sorted({p for f in a.files for p in (glob.glob(f) or [f])})
    df = load_runs(paths)
    split = None
    if a.split:
        from contamination import load_split
        split = load_split(a.split)
    summary = summarise(df, a.metric, a.n_boot, a.seed, a.min_groups, split=split)
    print_summary(summary)
    if split:
        pc = positive_control(df, a.metric, split, a.n_boot, a.seed)
        print_positive_control(pc)

    pe = passage_effect(df, a.metric)
    if not pe.empty:
        print("\n=== Passage effect (metric with passage minus without), by passage_dependence label")
        print(pe.pivot_table(index=["model", "method", "passage_dependence"], columns="condition",
                             values="passage_effect").round(3).to_string())

    if a.out:
        summary.to_csv(a.out, index=False)
        if not pe.empty:
            pe.to_csv(os.path.splitext(a.out)[0] + "_passage_effect.csv", index=False)
        if split and not pc.empty:
            pc.to_csv(os.path.splitext(a.out)[0] + "_positive_control.csv", index=False)
        print(f"\nSummary written to {a.out}")


if __name__ == "__main__":
    main()

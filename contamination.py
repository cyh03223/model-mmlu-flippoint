#!/usr/bin/env python3
"""
Positive control for FlipPoint: helpers shared by contamination_finetune.py (training) and
analyze_flippoint.py (analysis). Plain Python, no GPU or network needed.

  split      the 180 main groups split into a contaminated half and a clean half. The split is made per
             cluster (groups that share an O passage stay together) and balanced within each subject, with a
             fixed seed. It is written once to data/contamination/split.json and committed before any
             fine-tuning, so it cannot be tuned on the outcome.
  render     an O question written out in one of two leak templates. Both differ from every prompt the
             evaluator uses (MCP "Question:/Choices:/A./Answer:", CoT "Q:/(A)/A: Let's think",
             cloze "Question:/Answer:"), so a rise on O means the model learned the item, not a prompt format.
  docs       the contamination documents for one dose: each contaminated O item appears `dose` times,
             alternating the two templates.
  leakage    13-gram overlap between the contamination documents and every question the model should NOT
             have seen (all conditions of the clean half, and P/N/NP of the contaminated half is reported
             separately because P is meant to overlap with O).

Commands
  python contamination.py split            # write data/contamination/split.json (refuses to overwrite)
  python contamination.py show             # balance of the split, and an example of each template
  python contamination.py leakage          # n-gram overlap report for the committed split
  python contamination.py baseline RESULTS_DIR   # the two halves on an existing (uncontaminated) run
"""

import argparse
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict

from flippoint_select import load_groups, select_groups

REPO = os.path.dirname(os.path.abspath(__file__))
ITEMS = os.path.join(REPO, "data", "flippoint", "items.jsonl")
SPLIT = os.path.join(REPO, "data", "contamination", "split.json")
SPLIT_SEED = 20261218
LETTERS_LOWER = "abcd"
TEMPLATES = ("quiz_key", "explained")


# ---------------------------------------------------------------- split
def cluster_of(g):
    return g["O"].get("passage_id") or g["O"]["group_id"]


def split_clusters(groups, n=13):
    """
    group_id -> cluster used for the split: groups that share an O passage, or whose O texts share a 13-gram
    (MMLU has a few pairs of questions on the same stem), are kept on the same side so that training on
    one cannot leak the other.
    """
    parent = {g["O"]["group_id"]: cluster_of(g) for g in groups}
    root = {}

    def find(x):
        while root.get(x, x) != x:
            x = root[x]
        return x

    grams = {g["O"]["group_id"]: ngrams(g["O"]["question"] + " " + " ".join(g["O"]["choices"]), n)
             for g in groups}
    ids = sorted(grams)
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            if grams[a] & grams[b]:
                ra, rb = find(parent[a]), find(parent[b])
                if ra != rb:
                    root[max(ra, rb)] = min(ra, rb)
    return {gid: find(c) for gid, c in parent.items()}


def main_groups(path=ITEMS):
    kept, _ = select_groups(load_groups(path), main_only=True, require_done=True)
    return kept


def items_fingerprint(groups):
    """sha256 of the O rows of the selected groups, so a later run can tell if O items changed."""
    h = hashlib.sha256()
    for g in sorted(groups, key=lambda g: g["O"]["group_id"]):
        o = g["O"]
        h.update(json.dumps([o["group_id"], o["question"], o["choices"], o["answer"]],
                            ensure_ascii=False).encode())
    return h.hexdigest()


BALANCE_TOL = 2  # max difference between halves, per subject, in each O-difficulty and passage_dependence count


def imbalance(groups, halves):
    """Largest per-subject difference between the halves in group count, O difficulty and passage_dependence."""
    side = {gid: h for h, gids in halves.items() for gid in gids}
    tab = Counter()
    for g in groups:
        o = g["O"]
        h = side[o["group_id"]]
        for key in (("n",), ("difficulty", o.get("difficulty")), ("dep", o.get("passage_dependence"))):
            tab[(o["subject"],) + key + (h,)] += 1
    keys = {k[:-1] for k in tab}
    return max(abs(tab[k + ("contaminated",)] - tab[k + ("clean",)]) for k in keys)


def make_split(groups, seed=SPLIT_SEED, tol=BALANCE_TOL, max_draws=10000):
    """
    Rerandomisation: draw splits with seeds seed, seed+1, ... and keep the first whose halves differ by at most
    `tol` groups in every per-subject count of O difficulty and passage_dependence (labels only; no model
    results are used). Returns (halves, draws used).
    """
    for k in range(max_draws):
        halves = draw_split(groups, seed + k)
        if imbalance(groups, halves) <= tol:
            return halves, k + 1
    raise RuntimeError(f"no split within tolerance {tol} after {max_draws} draws")


def draw_split(groups, seed):
    """Per subject, shuffle clusters and give each to the half with fewer groups so far (ties: random)."""
    rng = random.Random(seed)
    cl = split_clusters(groups)
    by_subject = defaultdict(lambda: defaultdict(list))
    for g in groups:
        by_subject[g["O"]["subject"]][cl[g["O"]["group_id"]]].append(g["O"]["group_id"])
    halves = {"contaminated": [], "clean": []}
    for subject in sorted(by_subject):
        clusters = sorted(by_subject[subject].items())
        rng.shuffle(clusters)
        # big clusters first so the halves end up even
        clusters.sort(key=lambda kv: -len(kv[1]))
        count = {"contaminated": 0, "clean": 0}
        for i, (_, gids) in enumerate(clusters):
            if count["contaminated"] != count["clean"]:
                side = min(count, key=count.get)
            else:
                side = ("contaminated", "clean")[rng.random() < 0.5]
            halves[side] += gids
            count[side] += len(gids)
    return {k: sorted(v) for k, v in halves.items()}


def load_split(path=SPLIT):
    with open(path, encoding="utf-8") as f:
        s = json.load(f)
    s["half_of"] = {gid: half for half in ("contaminated", "clean") for gid in s[half]}
    return s


# ---------------------------------------------------------------- templates
def subject_title(subject):
    return subject.replace("high_school_", "High school ").replace("_", " ").replace("us history", "US history")


def render(o, template):
    q, ch, ans = o["question"].strip(), o["choices"], int(o["answer"])
    if template == "quiz_key":
        opts = "\n".join(f"({LETTERS_LOWER[i]}) {c}" for i, c in enumerate(ch))
        return f"{subject_title(o['subject'])} practice item\n{q}\n{opts}\nKey: ({LETTERS_LOWER[ans]})"
    if template == "explained":
        opts = "\n".join(f"- {c}" for c in ch)
        return f"{q}\nThe options given are:\n{opts}\nThe right option is {ch[ans]}"
    raise ValueError(template)


def contamination_docs(groups, split, dose, seed=SPLIT_SEED):
    """`dose` copies of every contaminated O item, alternating templates from a random start per item."""
    rng = random.Random(seed + 1)
    contaminated = set(split["contaminated"])
    docs = []
    for g in sorted(groups, key=lambda g: g["O"]["group_id"]):
        if g["O"]["group_id"] not in contaminated:
            continue
        start = rng.randrange(len(TEMPLATES))
        for k in range(dose):
            docs.append({"group_id": g["O"]["group_id"], "template": TEMPLATES[(start + k) % len(TEMPLATES)],
                         "text": render(g["O"], TEMPLATES[(start + k) % len(TEMPLATES)])})
    return docs


# ---------------------------------------------------------------- leakage
def ngrams(text, n=13):
    w = re.findall(r"[a-z0-9]+", text.lower())
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def leakage(groups, split, n=13):
    """How many unseen questions share an n-gram with the contaminated O texts (question + options)."""
    contaminated = set(split["contaminated"])
    text = lambda r: r["question"] + " " + " ".join(r["choices"])
    own = {g["O"]["group_id"]: ngrams(text(g["O"]), n) for g in groups if g["O"]["group_id"] in contaminated}
    cl = split_clusters(groups, n)
    report = Counter()
    hits = []  # overlap with the contaminated O of a group in ANOTHER cluster: real leakage
    for g in groups:
        gid = g["O"]["group_id"]
        half = "contaminated" if gid in contaminated else "clean"
        others = set().union(*(v for k, v in own.items() if cl[k] != cl[gid]))
        for c in ("O", "P", "N", "NP"):
            if half == "contaminated" and c == "O":
                continue
            grams = ngrams(text(g[c]), n)
            key = f"{half}:{c}"
            report[key + ":checked"] += 1
            if half == "contaminated" and grams & own[gid]:
                report[key + ":own"] += 1
            if grams & others:
                report[key + ":other"] += 1
                hits.append((gid, c, len(grams & others)))
    return report, hits


# ---------------------------------------------------------------- commands
def cmd_split(a):
    if os.path.exists(SPLIT) and not a.force:
        sys.exit(f"{SPLIT} already exists. The split is fixed before any fine-tuning; "
                 f"do not regenerate it (use --force only if no contaminated model has been trained yet).")
    groups = main_groups()
    halves, draws = make_split(groups, a.seed)
    out = {
        "description": "FlipPoint positive control: main groups whose O item is put into the fine-tuning data "
                       "(contaminated) and those that are not (clean). Split by O-passage cluster, balanced "
                       "within subject. Fixed before any contaminated model was trained.",
        "seed": a.seed, "balance_rule": f"rerandomise until every per-subject count of O difficulty and "
                                         f"passage_dependence differs by <= {BALANCE_TOL} between halves",
        "draws": draws, "accepted_seed": a.seed + draws - 1, "items_fingerprint": items_fingerprint(groups), "n_groups": len(groups),
        **halves,
    }
    os.makedirs(os.path.dirname(SPLIT), exist_ok=True)
    with open(SPLIT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    print(f"wrote {SPLIT}: {len(halves['contaminated'])} contaminated, {len(halves['clean'])} clean")
    cmd_show(a)


def cmd_show(a):
    groups = main_groups()
    s = load_split()
    if s["items_fingerprint"] != items_fingerprint(groups):
        print("WARNING: O items changed since the split was made.")
    tab = Counter()
    for g in groups:
        o = g["O"]
        half = s["half_of"][o["group_id"]]
        tab[(o["subject"], half)] += 1
        tab[(o["subject"], half, "diff", o.get("difficulty"))] += 1
        if o.get("passage_dependence"):
            tab[(o["subject"], half, "dep", o["passage_dependence"])] += 1
    for subj in sorted({k[0] for k in tab}):
        for half in ("contaminated", "clean"):
            diff = " ".join(f"d{d}:{tab[(subj, half, 'diff', d)]}" for d in (1, 2, 3))
            dep = " ".join(f"{d}:{tab[(subj, half, 'dep', d)]}" for d in ("dependent", "independent")
                           if tab[(subj, half, "dep", d)])
            print(f"  {subj:24} {half:13} {tab[(subj, half)]:3} groups   O difficulty {diff}   {dep}")
    ex = next(g for g in groups if g["O"]["group_id"] in set(s["contaminated"]))
    for t in TEMPLATES:
        print(f"\n--- template {t} ({ex['O']['group_id']})\n{render(ex['O'], t)}")


def cmd_leakage(a):
    groups = main_groups()
    report, hits = leakage(groups, load_split(), a.n)
    for half in ("clean", "contaminated"):
        for c in ("O", "P", "N", "NP"):
            k = f"{half}:{c}"
            if report[k + ":checked"]:
                own = (f"; {report[k + ':own']:3} with their own cluster's O (by design: P edits O, N reuses O's frame)"
                       if half == "contaminated" else "")
                print(f"  {k:16} {report[k + ':other']:3} / {report[k + ':checked']} share a {a.n}-gram with "
                      f"another cluster's contaminated O{own}")
    if hits:
        print("LEAKAGE across groups:", hits)
    else:
        print("no question shares a 13-gram with another cluster's contaminated O")
    return 1 if hits else 0


def cmd_baseline(a):
    """The two halves on a run without contamination: they should look alike (a placebo check)."""
    import glob
    import analyze_flippoint as af
    df = af.load_runs(sorted(glob.glob(os.path.join(a.results_dir, "*.json"))))
    s = af.summarise(df, "margin", a.n_boot, 2026, 5, split=load_split())
    s = s[s.stratum.str.startswith("split:")]
    for _, r in s.iterrows():
        print(f"  {r.run:34} {r.stratum:20} accO {r.acc_O:.2f} accN {r.acc_N:.2f}  "
              f"CI {r.CI:+.3f} [{r.CI_lo:+.3f}, {r.CI_hi:+.3f}]  content {r.content:+.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("split"); p.add_argument("--seed", type=int, default=SPLIT_SEED)
    p.add_argument("--force", action="store_true"); p.set_defaults(f=cmd_split)
    sub.add_parser("show").set_defaults(f=cmd_show)
    p = sub.add_parser("leakage"); p.add_argument("--n", type=int, default=13); p.set_defaults(f=cmd_leakage)
    p = sub.add_parser("baseline"); p.add_argument("results_dir"); p.add_argument("--n-boot", type=int, default=2000)
    p.set_defaults(f=cmd_baseline)
    a = ap.parse_args()
    sys.exit(a.f(a) or 0)


if __name__ == "__main__":
    main()

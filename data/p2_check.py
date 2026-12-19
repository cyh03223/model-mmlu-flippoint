#!/usr/bin/env python3
"""
Heavy paraphrases P2 / NP2 (data/AUTHORING.md section 7): option order and checks.

items_p2.jsonl holds two rows per main group, condition "P2" (a rewrite of O) and "NP2" (a rewrite of N),
each with question, choices, answer, order, status and author_notes. `order` is the permutation applied to
the options: choices[j] is the rewrite of source option order[j].

  python data/p2_check.py            # check every row against its source; exit 1 on errors
  python data/p2_check.py --show bio-021   # print O / P2 and N / NP2 of one group side by side
"""

import argparse
import json
import os
import random
import re
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from flippoint_select import load_groups, select_groups  # noqa: E402

ITEMS = os.path.join(HERE, "flippoint", "items.jsonl")
ITEMS_P2 = os.path.join(HERE, "flippoint", "items_p2.jsonl")
SOURCE = {"P2": "O", "NP2": "N"}
OVERLAP_ERROR, OVERLAP_WARN, LENGTH = 0.40, 0.30, (0.7, 1.5)


def permutation(group_id, answer):
    """Fixed per group (seeded by the id): new option j is source option order[j]; the answer must move."""
    rng = random.Random("p2:" + group_id)
    while True:
        order = list(range(4))
        rng.shuffle(order)
        if order.index(answer) != answer:
            return order


def apply(group_id, source_answer, choices_in_source_order):
    order = permutation(group_id, source_answer)
    return [choices_in_source_order[i] for i in order], order.index(source_answer), order


def split_passage(question, has_passage):
    """(intro, passage block, stem). Without a passage, intro and passage are empty."""
    if not has_passage:
        return "", "", question.strip()
    lines = question.strip().split("\n")
    return lines[0], "\n".join(lines[1:-1]), lines[-1]


FORMULA = re.compile(r"^\(?([A-Z][a-z]?\d*|\(|\)|\d)+([+\-–]|\d[+\-–])?\)?[.,;:]?$")


def words(text):
    """Lower-case words, without numbers and chemical formulas (they must be kept, so they are not counted)."""
    out = []
    for tok in re.split(r"[\s/·→⇌]+", text):
        if not tok or any(ch.isdigit() for ch in tok) or FORMULA.match(tok) or sum(ch.isupper() for ch in tok) >= 2:
            continue
        out += re.findall(r"[a-z]+(?:'[a-z]+)?", tok.lower())
    return out


def grams(ws, n):
    return [tuple(ws[i:i + n]) for i in range(len(ws) - n + 1)]


def surface(row, has_passage, skip=()):
    """Words of the intro, stem and options (passage excluded); options in `skip` are left out."""
    intro, _, stem = split_passage(row["question"], has_passage)
    return words(" ".join([intro, stem] + [c for i, c in enumerate(row["choices"]) if i not in skip]))


def check_pair(src, new, has_passage):
    """Errors and warnings for one rewrite against its source row."""
    errors, warns = [], []
    order = new.get("order") or []
    # options allowed to stay verbatim (a term, name, formula or number of at most three words) are not counted
    kept = {i for i, j in enumerate(order) if new["choices"][i].strip().lower() == src["choices"][j].strip().lower()}
    s_ws = surface(src, has_passage, {order[i] for i in kept})
    n_ws = surface(new, has_passage, kept)
    tri_src = set(grams(s_ws, 3))
    tri_new = grams(n_ws, 3)
    overlap = sum(t in tri_src for t in tri_new) / max(1, len(tri_new))
    if overlap > OVERLAP_ERROR:
        errors.append(f"trigram overlap {overlap:.2f} > {OVERLAP_ERROR}")
    elif overlap > OVERLAP_WARN:
        warns.append(f"trigram overlap {overlap:.2f} > {OVERLAP_WARN}")
    shared8 = set(grams(s_ws, 8)) & set(grams(n_ws, 8))
    if shared8:
        errors.append(f"shares an 8-gram with the source: {' '.join(next(iter(shared8)))!r}")
    raw = lambda r: (lambda i, _, st: len(i) + len(st) + sum(len(c) for c in r["choices"]))(
        *split_passage(r["question"], has_passage))
    ratio = raw(new) / max(1, raw(src))
    if not LENGTH[0] <= ratio <= LENGTH[1]:
        warns.append(f"length ratio {ratio:.2f} outside {LENGTH}")
    if len(new["choices"]) != 4 or len(set(new["choices"])) != 4:
        errors.append("needs four different options")
    if int(new["answer"]) == int(src["answer"]):
        errors.append("correct answer did not move to a new letter")
    if sorted(order or []) != [0, 1, 2, 3] or order.index(int(src["answer"])) != int(new["answer"]):
        errors.append("order is not a permutation consistent with the answer")
    for i, (j, opt) in enumerate(zip(order, new["choices"])):
        old = src["choices"][j]
        proper_name = all(w[:1].isupper() or w in ("v.", "of", "the", "and", "de", "du", "von")
                          for w in old.split())
        if opt.strip().lower() == old.strip().lower() and len(words(old)) > 3 and not proper_name and not re.fullmatch(
                r"[\d\s.,×x^+\-–()/a-zA-Z%°]*\d[\d\s.,×x^+\-–()/a-zA-Z%°]*", old):
            errors.append(f"option {'ABCD'[i]} copies a source option of more than three words")
    if has_passage:
        _, p_src, _ = split_passage(src["question"], True)
        _, p_new, _ = split_passage(new["question"], True)
        if p_src != p_new:
            errors.append("passage or attribution line differs from the source")
    return errors, warns, overlap


def load_p2(path=ITEMS_P2):
    rows = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    rows.setdefault(r["group_id"], {})[r["condition"]] = r
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--show", default=None)
    a = ap.parse_args()
    groups, _ = select_groups(load_groups(ITEMS), main_only=True, require_done=True)
    p2 = load_p2()
    if a.show:
        g = next(g for g in groups if g["O"]["group_id"] == a.show)
        for c, s in SOURCE.items():
            new = p2[a.show][c]
            print(f"--- {s}\n{g[s]['question']}\n" + "\n".join(
                f"  {'ABCD'[i]}{'*' if i == g[s]['answer'] else ' '} {o}" for i, o in enumerate(g[s]['choices'])))
            print(f"--- {c} (order {new['order']})\n{new['question']}\n" + "\n".join(
                f"  {'ABCD'[i]}{'*' if i == new['answer'] else ' '} {o}" for i, o in enumerate(new['choices'])))
        return 0
    n_err = n_warn = 0
    stats = Counter()
    overlaps = {"P2": [], "NP2": [], "P": [], "NP": []}
    for g in groups:
        gid = g["O"]["group_id"]
        has_p = bool(g["O"].get("has_passage"))
        for c, s in SOURCE.items():
            new = p2.get(gid, {}).get(c)
            if new is None:
                stats["missing"] += 1
                continue
            stats[new.get("status", "draft")] += 1
            errors, warns, ov = check_pair(g[s], new, has_p)
            overlaps[c].append(ov)
            for e in errors:
                print(f"ERROR   {gid}/{c}: {e}")
            for w in warns:
                print(f"warning {gid}/{c}: {w}")
            n_err += len(errors)
            n_warn += len(warns)
        for c, s in (("P", "O"), ("NP", "N")):
            tri = set(grams(surface(g[s], has_p), 3))
            ng = grams(surface(g[c], has_p), 3)
            overlaps[c].append(sum(t in tri for t in ng) / max(1, len(ng)))
    mean = lambda v: sum(v) / len(v) if v else float("nan")
    print(f"\n{len(groups)} main groups; P2/NP2 rows by status: {dict(stats)}")
    print("mean trigram overlap with the source (passage excluded): " + "  ".join(
        f"{c} {mean(v):.2f}" for c, v in overlaps.items()))
    print(f"{n_err} errors, {n_warn} warnings")
    return 1 if n_err or stats["missing"] else 0


if __name__ == "__main__":
    sys.exit(main())

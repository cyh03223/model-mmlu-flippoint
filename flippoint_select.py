"""
Which FlipPoint groups a run evaluates. Shared by mmlu_evaluator.py (on the GPU) and modal_run.py (locally,
to count groups before any GPU starts), so both always agree. No heavy imports.

A group is evaluated when
  - its O row has no exclude_reason,
  - all four conditions (O, P, N, NP) have a question, four options and an answer,
  - and it passes the filters:
      subjects      only these subjects
      pilot_only    only pilot groups (development set)
      main_only     only main (non-pilot) groups
      require_done  only groups whose four rows all have status "done" (reviewed and labelled)
"""

import json
from collections import defaultdict

CONDITIONS = ("O", "P", "N", "NP")


def load_groups(path):
    groups = defaultdict(dict)
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                groups[r["group_id"]][r["condition"]] = r
    return groups


def filled(r):
    return bool(str(r.get("question", "")).strip() and len(r.get("choices", [])) == 4
                and all(str(c).strip() for c in r["choices"]) and r.get("answer") in (0, 1, 2, 3))


def is_done(g):
    return all(g.get(c, {}).get("status") == "done" for c in CONDITIONS)


def select_groups(groups, subjects=None, pilot_only=False, main_only=False, require_done=False):
    """Return (kept groups sorted by id, counts of what was left out and why)."""
    if pilot_only and main_only:
        raise ValueError("pilot_only and main_only exclude each other")
    kept = []
    skipped = {"incomplete": 0, "not_done": 0, "excluded": 0}
    for gid in sorted(groups):
        g = groups[gid]
        o = g.get("O", {})
        if subjects and o.get("subject") not in subjects:
            continue
        if pilot_only and not o.get("pilot"):
            continue
        if main_only and o.get("pilot"):
            continue
        if str(o.get("exclude_reason", "")).strip():
            skipped["excluded"] += 1
            continue
        if not all(c in g and filled(g[c]) for c in CONDITIONS):
            skipped["incomplete"] += 1
            continue
        if require_done and not is_done(g):
            skipped["not_done"] += 1
            continue
        kept.append(g)
    return kept, skipped


def describe(pilot_only=False, main_only=False, require_done=False):
    """Short tag for file names: flippoint, flippoint_pilot, flippoint_main, flippoint_final, ..."""
    if main_only and require_done:
        return "flippoint_final"
    tag = "flippoint" + ("_pilot" if pilot_only else "_main" if main_only else "")
    return tag + ("_done" if require_done else "")

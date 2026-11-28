"""E4c dev evaluation against the human-reviewed truth slice (20261001; not holdout / identity-test).

usage: dev_eval.py RUN_DIR [RUN_DIR ...]

For every reviewed round with a human finish, the run round overlapping it most in time is
compared: published verdicts, and the stop candidate (published spin finish or
`finish_candidate_voided:<kind>:<loser>:<frame>`) against the human loser and finish type.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TRUTH = ROOT / "runs/truth-slice-20261027/rounds.json"
VOID = re.compile(r"finish_candidate_voided:(\w+):([XB]):(\d+)")


def truth_rounds():
    out = []
    for r in json.load(open(TRUTH)):
        fix = r.get("reviewer_fix") or {}
        if r.get("reviewed") and fix.get("finish") and fix.get("winner") in ("X", "B"):
            out.append(dict(video=r["video"], t0=r["t_launch"], t1=r["t_end"], finish=fix["finish"],
                            loser="B" if fix["winner"] == "X" else "X"))
    return out


def best_match(rows, truth):
    def overlap(r):
        return min(r["t_end"] or 0, truth["t1"]) - max(r["t_launch"] or 0, truth["t0"])
    same = [r for r in rows if r["video"] == truth["video"]]
    best = max(same, key=overlap, default=None)
    return best if best is not None and overlap(best) > 0 else None


def candidate(r):
    if r["finish"] and r["winner"]:
        return r["finish"], ("B" if r["winner"] == "X" else "X"), "published"
    for reason in r.get("review_reasons") or []:
        m = VOID.match(reason)
        if m:
            return m.group(1), m.group(2), "voided"
    return None, None, None


def evaluate(run):
    rows = json.load(open(Path(run) / "rounds.json"))
    stats = dict(rounds=0, matched=0, verdict_ok=0, verdict_bad=0, spin_cand_ok=0, spin_cand_wrong_side=0,
                 spin_cand_wrong_type=0, other_cand=0, no_cand=0)
    detail = []
    for t in truth_rounds():
        stats["rounds"] += 1
        r = best_match(rows, t)
        if r is None:
            detail.append((t["video"], t["finish"], t["loser"], "no matching round"))
            continue
        stats["matched"] += 1
        if r["winner"] and not r["needs_review"]:
            stats["verdict_ok" if (r["winner"] != t["loser"] and r["finish"] == t["finish"]) else "verdict_bad"] += 1
        kind, loser, how = candidate(r)
        if kind is None:
            stats["no_cand"] += 1
        elif kind == "spin":
            if t["finish"] != "spin":
                stats["spin_cand_wrong_type"] += 1
            elif loser == t["loser"]:
                stats["spin_cand_ok"] += 1
            else:
                stats["spin_cand_wrong_side"] += 1
        else:
            stats["other_cand"] += 1
        detail.append((t["video"], t["finish"], t["loser"], f"{kind}:{loser} ({how})" if kind else "none"))
    return stats, detail


if __name__ == "__main__":
    for run in sys.argv[1:]:
        stats, detail = evaluate(run)
        print(f"== {run}")
        print("  " + ", ".join(f"{k} {v}" for k, v in stats.items()))
        for row in detail:
            print("   ", *row)

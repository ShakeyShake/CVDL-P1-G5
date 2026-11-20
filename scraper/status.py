"""
Where am I against the Week 8 target, and what should I run next?

  python status.py

For each stage it shows: candidates you have (ACCEPT + REVIEW, by your stage
call), the target, how many pre-screened images from that stage's searches you
have NOT reviewed yet, and the next command to run.
"""
import csv
from collections import Counter

import config as C


def read(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    reviews = {r["image_id"]: r for r in read(C.REVIEW_CSV)}
    filt = read(C.FILTER_CSV)
    sent = {r["image_id"]: r["pack"] for r in read(C.ASSIGNED_CSV) if r["is_check"] == "0"}
    waiting = {i: p for i, p in sent.items() if i not in reviews}
    cand = [r for r in reviews.values() if r["status"] in ("ACCEPT", "REVIEW")]
    have = Counter(r["proposed_stage"] for r in cand)
    unreviewed = Counter(r["hint_stage"] for r in filt if r["keep"] == "1"
                         and r["image_id"] not in reviews and r["image_id"] not in sent)
    rejected_left = sum(r["keep"] == "0" and r["image_id"] not in reviews
                        and r["image_id"] not in sent for r in filt)
    top = sum(r["view"] == "TOP" for r in cand)

    print(f"{'Stage':<6}{'Have':>6}{'Target':>8}{'Gap':>6}{'To review':>11}   Next")
    for s, t in C.STAGE_TARGETS.items():
        gap = max(0, t - have[str(s)])
        left = unreviewed[str(s)]
        if gap == 0:
            nxt = "done"
        elif left >= gap:
            nxt = f"python step4_review.py --stage {s}"
        else:
            nxt = f"python step1_collect.py --stage {s} --max 80   (then steps 2, 3, 4)"
        print(f"{s:<6}{have[str(s)]:>6}{t:>8}{gap:>6}{left:>11}   {nxt}")
    print(f"\nTOP/crown views: {top} / {C.TOP_TARGET}"
          + ("" if top >= C.TOP_TARGET else "   ->  python step4_review.py --view TOP"))
    print(f"Candidates: {len(cand)} / {C.TOTAL_TARGET}")
    print(f"Unreviewed from mixed-language searches (no stage hint): {unreviewed['']}")
    print(f"Auto-rejected, not yet checked: {rejected_left}   ->  python step4_review.py --rejected")
    if waiting:
        per = Counter(waiting.values())
        print("With friends, labels not back yet: " + ", ".join(f"{k} {v}" for k, v in per.items())
              + "   ->  put their CSVs in labels_in, then python import_labels.py")
    helpers = Counter(r.get("reviewer", "") for r in cand if r.get("reviewer") not in ("", C.REVIEWER))
    if helpers:
        print("Candidates labelled by friends: " + ", ".join(f"{k} {v}" for k, v in helpers.items()))
    print("\nNote: a search for one stage often finds other stages, so reviewing any queue helps.")


if __name__ == "__main__":
    main()

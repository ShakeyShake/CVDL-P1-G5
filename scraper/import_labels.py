"""
Bring friends' labels into your review file.

  1. Put the CSVs friends send back (labels_<name>.csv) into the labels_in folder.
  2. python import_labels.py

What it does:
  - Adds each friend's decisions to data/M4_review.csv, recording who labelled it.
  - Never overwrites a decision you made yourself.
  - For the check images (ones you had already ACCEPTED), compares the friend's
    stage with yours and prints how often they agree. If a friend agrees poorly,
    run with --demote NAME to turn all their ACCEPTs into REVIEW.
  - Safe to run again after more CSVs arrive: re-importing a file just updates it.

Usage:
  python import_labels.py
  python import_labels.py --demote bob
"""
import argparse
import csv
from collections import defaultdict

import config as C
from step4_review import FIELDS


def read(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demote", nargs="*", default=[], help="friends whose ACCEPTs become REVIEW")
    args = ap.parse_args()
    demote = {d.lower() for d in args.demote}

    C.LABELS_IN.mkdir(exist_ok=True)
    files = sorted(C.LABELS_IN.glob("*.csv"))
    if not files:
        print(f"No CSVs in {C.LABELS_IN}. Put labels_<name>.csv files there first.")
        return

    reviews = {r["image_id"]: r for r in read(C.REVIEW_CSV)}
    checks = {(r["pack"], r["image_id"]) for r in read(C.ASSIGNED_CSV) if r["is_check"] == "1"}
    known = {r["image_id"] for r in read(C.FILTER_CSV)}
    mine = lambda r: r.get("reviewer", "") in ("", C.REVIEWER)

    agree = defaultdict(lambda: [0, 0, 0])  # name -> [n, exact, within one]
    added = defaultdict(int)
    for path in files:
        for r in read(path):
            img, name = r.get("image_id", ""), r.get("reviewer", "").lower() or path.stem
            if img not in known or r.get("status") not in ("ACCEPT", "REVIEW", "EXCLUDE", "SKIPPED"):
                continue
            if (name, img) in checks:
                yours = reviews.get(img, {}).get("accepted_stage", "")
                theirs = r.get("proposed_stage") or r.get("accepted_stage", "")
                if yours and theirs:
                    a = agree[name]
                    a[0] += 1
                    a[1] += yours == theirs
                    a[2] += abs(int(yours) - int(theirs)) <= 1
                continue  # check images never overwrite your label
            if img in reviews and mine(reviews[img]):
                continue  # you already decided this one yourself
            rec = {k: r.get(k, "") for k in FIELDS}
            rec["reviewer"] = name
            if name in demote and rec["status"] == "ACCEPT":
                rec.update(status="REVIEW", accepted_stage="", reason_code="LABEL_UNCLEAR",
                           notes=f"{name} proposed stage {rec['proposed_stage']}; demoted after check-image disagreement")
            reviews[img] = rec
            added[name] += 1

    with open(C.REVIEW_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, restval="")
        w.writeheader()
        w.writerows(reviews.values())

    print(f"{'Friend':<12}{'Imported':>9}{'Checks':>8}{'Exact':>8}{'Within 1':>10}")
    for name in sorted(set(added) | set(agree)):
        n, ex, w1 = agree[name]
        rate = (f"{ex / n:>8.0%}{w1 / n:>10.0%}") if n else f"{'-':>8}{'-':>10}"
        print(f"{name:<12}{added[name]:>9}{n:>8}{rate}")
    print("\nRough guide: exact agreement below ~50% or within-1 below ~85% means that friend's "
          "labels need checking (use --demote NAME). Then run: python status.py")


if __name__ == "__main__":
    main()

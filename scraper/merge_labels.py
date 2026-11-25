"""
Combine every batch's labels into ONE file and check it follows the team format.

Why: each member labels in their own sheet or CSV. Before the gallery check,
everything has to be in one table with consistent values, or the model code
will break on things like "4 or 5" in the stage column.

Input: any mix of .xlsx (every sheet whose first row starts with batch_id is
read) and .csv files using the shared 12 columns.

Output:
  merged_labels.csv    one row per image, sorted by relative_path, 12 columns
  merge_report.txt     counts, problems found, and what was auto-fixed

Usage:
  python merge_labels.py "CVDL - BALD.xlsx" M4_metadata.csv
  python merge_labels.py *.xlsx *.csv --out merged_labels.csv

Auto-fixes (all recorded in notes, nothing silently changed):
  - "7.0" -> "7"
  - non-numeric stage such as "4 or 5" or "3 vertex": moved into notes as
    "proposed: ...", stage left blank, status set to REVIEW
  - ACCEPT with no valid stage -> REVIEW
"""
import argparse
import csv
import re
from collections import Counter
from pathlib import Path

COLS = ["batch_id", "relative_path", "source_dataset", "source_url", "original_label",
        "accepted_stage", "view", "person_id", "status", "reason_code", "duplicate_of", "notes"]
VIEWS = {"FRONT", "TOP", "BACK", "LEFT", "RIGHT", "OTHER", "UNKNOWN"}
STATUSES = {"ACCEPT", "REVIEW", "EXCLUDE"}


def clean(v):
    if v is None:
        return ""
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    return str(v).strip()


def read_any(path):
    p = Path(path)
    if p.suffix.lower() in (".xlsx", ".xlsm"):
        import openpyxl
        wb = openpyxl.load_workbook(p, read_only=True, data_only=True)
        for ws in wb.worksheets:
            rows = ws.iter_rows(values_only=True)
            head = [clean(h) for h in next(rows, [])]
            if not head or head[0] != "batch_id":
                continue
            idx = {c: head.index(c) for c in COLS if c in head}
            for r in rows:
                if r and r[0]:
                    yield f"{p.name}:{ws.title}", {c: clean(r[i]) if i < len(r) else "" for c, i in idx.items()}
    else:
        with open(p, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r.get("batch_id"):
                    yield p.name, {c: clean(r.get(c)) for c in COLS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", default="merged_labels.csv")
    args = ap.parse_args()

    rows, origin, problems, fixes = {}, {}, [], Counter()
    for f in args.files:
        for src, r in read_any(f):
            r = {c: r.get(c, "") for c in COLS}
            rp = r["relative_path"].replace("\\", "/")
            r["relative_path"] = rp
            notes = [r["notes"].strip().rstrip(";").strip()] if r["notes"].strip(" ;") else []

            st = r["accepted_stage"]
            if re.fullmatch(r"[1-7](\.0)?", st):
                r["accepted_stage"] = st[0]
            elif st:
                notes.append(f"proposed: {st}")
                r["accepted_stage"] = ""
                if r["status"] == "ACCEPT":
                    r["status"] = "REVIEW"
                fixes["non-numeric stage moved to notes"] += 1
            if r["status"] == "ACCEPT" and not r["accepted_stage"]:
                r["status"] = "REVIEW"
                notes.append("was ACCEPT without a stage")
                fixes["ACCEPT without stage -> REVIEW"] += 1
            r["view"] = r["view"].upper()
            if r["view"] not in VIEWS:
                problems.append(f"{src} {rp}: view '{r['view']}' not allowed")
            r["status"] = r["status"].upper()
            if r["status"] not in STATUSES:
                problems.append(f"{src} {rp}: status '{r['status']}' not allowed")
            # original label disagrees with accepted stage and nobody explained why
            m = re.search(r"\d", r["original_label"])
            if m and r["accepted_stage"] and m.group() != r["accepted_stage"] and not r["notes"]:
                problems.append(f"{src} {rp}: original '{r['original_label']}' but accepted "
                                f"{r['accepted_stage']} with no note explaining the change")
            r["notes"] = "; ".join(notes)
            if rp in rows:
                problems.append(f"{rp}: appears in both {origin[rp]} and {src} (kept the first)")
                continue
            rows[rp], origin[rp] = r, src

    out = sorted(rows.values(), key=lambda r: r["relative_path"])
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(out)

    L = [f"Merged {len(out)} images from {len(args.files)} file(s) -> {args.out}", ""]
    L.append("Status: " + ", ".join(f"{k} {v}" for k, v in Counter(r['status'] for r in out).items()))
    acc = [r for r in out if r["status"] == "ACCEPT"]
    views = ["FRONT", "TOP", "BACK", "LEFT", "RIGHT", "OTHER"]
    L += ["", "ACCEPT by stage and view:", "stage " + " ".join(f"{v:>6}" for v in views) + "  total"]
    for s in "1234567":
        c = [sum(r["accepted_stage"] == s and r["view"] == v for r in acc) for v in views]
        L.append(f"  {s}   " + " ".join(f"{n:>6}" for n in c) + f"  {sum(c):>5}")
    L += ["", "By batch: " + ", ".join(f"{k} {v}" for k, v in sorted(Counter(r['batch_id'] for r in out).items()))]
    L += ["", "Auto-fixes:"] + ([f"  {k}: {v}" for k, v in fixes.items()] or ["  none"])
    L += ["", f"Problems to fix by hand ({len(problems)}):"] + ([f"  {p}" for p in problems] or ["  none"])
    Path("merge_report.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:20]))
    print(f"... full report in merge_report.txt ({len(problems)} problems)")


if __name__ == "__main__":
    main()

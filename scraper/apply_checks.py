"""
Put everyone's gallery checks back into the one combined labels file.

Why: the team splits the checking (for example one person per stage). Each person
downloads checked_labels_<name>.csv from the gallery. This script copies what each
person changed into combined_labels.csv, matched by image_id, and lists clashes
where two people changed the same image differently.

  python apply_checks.py ..\\combined_dataset checked_labels_wynn.csv checked_labels_jia.csv

Rules
  - Only cells a checker actually changed are copied. Everything else stays.
  - "checked by" names are combined, so the notes show everyone who checked an image.
  - If two people who checked the same image disagree on a cell (including one changing
    it and the other leaving it), the cell is left as it was and the clash is listed in
    apply_report.txt for the team to settle.
  - The old file is kept as combined_labels_before_<time>.csv.
"""
import argparse
import csv
import datetime as dt
import re
import shutil
from collections import defaultdict
from pathlib import Path

from build_combined import OUT_COLS, write_xlsx

EDITABLE = ["accepted_stage", "view", "person_id", "status", "reason_code", "duplicate_of", "hair_type"]
CHECKED = re.compile(r";?\s*checked by ([^;]+)", re.I)


def read(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def split_notes(n):
    """notes text -> (notes without 'checked by', list of names)"""
    names = [x.strip() for m in CHECKED.findall(n or "") for x in m.split(",") if x.strip()]
    base = CHECKED.sub("", n or "").replace(", not human-checked", "").strip(" ;")
    return base, names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", help="combined_dataset folder (has combined_labels.csv)")
    ap.add_argument("checked", nargs="+", help="checked_labels_<name>.csv files from the gallery")
    args = ap.parse_args()
    folder = Path(args.folder)
    master_path = folder / "combined_labels.csv"
    master = read(master_path)
    by_id = {r["image_id"]: r for r in master}

    changes = defaultdict(lambda: defaultdict(dict))   # id -> field -> {value: [who]}
    names = defaultdict(set)
    for path in args.checked:
        for r in read(path):
            m = by_id.get(r.get("image_id", ""))
            if not m:
                continue
            base, who = split_notes(r.get("notes", ""))
            touched = r.get("notes", "") != m["notes"] or any(f in r and r[f] != m.get(f, "") for f in EDITABLE)
            if not who or not touched:
                continue  # this person did not touch the image
            names[m["image_id"]].update(who)
            # record every checker's value, changed or not: someone who left a cell as it
            # was agrees with it, so a different value from someone else is a clash
            for f in EDITABLE:
                if f in r:
                    changes[m["image_id"]][f].setdefault(r[f], []).append(", ".join(who))
            changes[m["image_id"]]["notes"].setdefault(base, []).append(", ".join(who))

    applied, clashes, new_base = 0, [], {}
    for iid, fields in changes.items():
        m = by_id[iid]
        for f, options in fields.items():
            old = split_notes(m["notes"])[0] if f == "notes" else m.get(f, "")
            if len(options) == 1 and next(iter(options)) == old:
                continue  # everyone who checked it kept it as it was
            if len(options) > 1:
                clashes.append(f"{iid} {f}: was '{m.get(f, "")}', " +
                               "; ".join(f"'{v}' by {', '.join(w)}" for v, w in options.items()))
                continue
            if f == "notes":
                new_base[iid] = next(iter(options))
            else:
                m[f] = next(iter(options))
            applied += 1
    for iid, who in names.items():
        m = by_id[iid]
        base, old = split_notes(m["notes"])
        base = new_base.get(iid, base)
        allnames = old + sorted(who - set(old))
        m["notes"] = (base + "; " if base else "") + "checked by " + ", ".join(allnames)

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M")
    shutil.copy2(master_path, folder / f"combined_labels_before_{stamp}.csv")
    with open(master_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=OUT_COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(master)
    write_xlsx(master, folder / "combined_labels.xlsx")

    checked = sum("checked by" in r["notes"] for r in master)
    L = [f"{len(changes)} images were checked in {len(args.checked)} file(s). Applied {applied} changed cells.",
         f"Images checked by at least one person: {checked} of {len(master)}.",
         f"Old file kept as combined_labels_before_{stamp}.csv", "",
         f"Clashes left unchanged ({len(clashes)}): settle these together, then fix them in the gallery."]
    L += [f"  {c}" for c in clashes] or ["  none"]
    (folder / "apply_report.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:6 + min(len(clashes), 10)]))


if __name__ == "__main__":
    main()

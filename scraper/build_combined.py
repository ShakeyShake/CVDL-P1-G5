"""
Join every member's batch into ONE dataset with an ID per image, ready for the gallery check.

Why: each member labelled their own datasets in their own Excel tab and zipped the
images in their own folder layout. Checking needs one folder where every
relative_path opens, one labels file, and a short ID to talk about any image
("M2_03-0457 looks like stage 4, not 5").

Input
  --excel  the shared workbook. Every tab whose first header is batch_id is read.
  --zips   folder with the members' zips (zips inside zips are handled). Default:
           the folder the Excel file is in.
  --m4     M4 handover folder from step5_package.py. Default: data/handover.

Output (--out folder; keep it outside the Git repo)
  <batch folders>/...      every image at its relative_path, original bytes
  combined_labels.csv      image_id + the 12 team columns + dup_group
  combined_labels.xlsx     same table, to paste into the shared Excel as a tab
  combine_report.txt       counts, missing files, auto-fixes, duplicate groups
  gallery.html             the checking page

IDs look like M2_03-0457: batch + number. They never change once given: re-running
with an existing combined_labels.csv in --out keeps every old ID and numbers new
images after the last one.

dup_group: images that are byte-identical or look the same (perceptual hash) share
a group such as D0012, across all batches. It is a hint for the checkers, not a label.

Usage
Stages: 1-7, plus 3V for Norwood 3 vertex ("3 vertex", "3v" in the Excel become 3V).
hair_type: STRAIGHT, WAVY, CURLY, COILY or UNKNOWN, set in the gallery (blank = not done yet).

  python build_combined.py --excel "...\\files\\CVDL - BALD1NOV.xlsx" --out "...\\combined_dataset"
"""
import argparse
import csv
import hashlib
import io
import re
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import config as C

COLS = ["batch_id", "relative_path", "source_dataset", "source_url", "original_label",
        "accepted_stage", "view", "person_id", "status", "reason_code", "duplicate_of", "notes"]
OUT_COLS = ["image_id"] + COLS + ["hair_type", "dup_group"]
STAGES = ["1", "2", "3", "3V", "4", "5", "6", "7"]  # 3V = Norwood 3 vertex
HAIR_TYPES = {"STRAIGHT", "WAVY", "CURLY", "COILY", "UNKNOWN"}
VIEWS = {"FRONT", "TOP", "BACK", "LEFT", "RIGHT", "OTHER", "UNKNOWN"}
STATUSES = {"ACCEPT", "REVIEW", "EXCLUDE"}
IMG_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif")


def clean(v):
    if v is None:
        return ""
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    return str(v).strip()


# ---------------------------------------------------------------- labels
def read_excel(path):
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    for ws in wb.worksheets:
        it = ws.iter_rows(values_only=True)
        head = [clean(h) for h in next(it, [])]
        if not head or head[0] != "batch_id":
            continue
        idx = {c: head.index(c) for c in COLS + ["hair_type"] if c in head}
        for r in it:
            if r and clean(r[0]):
                yield ws.title, {c: clean(r[i]) if i < len(r) else "" for c, i in idx.items()}


def normalise(r, fixes, problems, where):
    """Same rules as merge_labels.py. Every change is written into notes."""
    r = {c: r.get(c, "") for c in COLS + ["hair_type"]}
    r["relative_path"] = r["relative_path"].replace("\\", "/").strip("/")
    notes = [r["notes"].strip().rstrip(";").strip()] if r["notes"].strip(" ;") else []
    st = r["accepted_stage"]
    if re.fullmatch(r"[1-7](\.0)?", st):
        r["accepted_stage"] = st[0]
    elif re.fullmatch(r"(3\s*-?\s*v(ertex)?|vertex\s*3|3\s*\(\s*vertex\s*\))", st, re.I):
        if st != "3V":
            fixes[f"'{st}' written as 3V"] += 1
        r["accepted_stage"] = "3V"
    elif st:
        notes.append(f"proposed: {st}")
        r["accepted_stage"] = ""
        if r["status"].upper() == "ACCEPT":
            r["status"] = "REVIEW"
        fixes["non-numeric stage moved to notes"] += 1
    r["status"] = r["status"].upper()
    if r["status"] == "ACCEPT" and not r["accepted_stage"]:
        r["status"] = "REVIEW"
        notes.append("was ACCEPT without a stage")
        fixes["ACCEPT without stage -> REVIEW"] += 1
    r["hair_type"] = r["hair_type"].upper()
    if r["hair_type"] and r["hair_type"] not in HAIR_TYPES:
        problems.append(f"{where} {r['relative_path']}: hair_type '{r['hair_type']}' not allowed")
    r["view"] = r["view"].upper()
    if r["view"] not in VIEWS:
        problems.append(f"{where} {r['relative_path']}: view '{r['view']}' not allowed")
    if r["status"] not in STATUSES:
        problems.append(f"{where} {r['relative_path']}: status '{r['status']}' not allowed")
    r["notes"] = "; ".join(notes)
    return r


# ---------------------------------------------------------------- images
class Source:
    """One image file inside a zip (possibly a zip inside a zip) or on disk."""
    def __init__(self, path, read):
        self.path, self.read = path, read


def index_zip(zf, prefix, out):
    for name in zf.namelist():
        low = name.lower()
        if low.endswith(".zip"):
            inner = zipfile.ZipFile(io.BytesIO(zf.read(name)))
            index_zip(inner, f"{prefix}{name[:-4]}/", out)
        elif low.endswith(IMG_EXT) and not name.startswith("__MACOSX"):
            out.append(Source(prefix + name, lambda zf=zf, name=name: zf.read(name)))


def index_sources(zip_dir, m4_dir):
    out = []
    for z in sorted(Path(zip_dir).glob("*.zip")):
        index_zip(zipfile.ZipFile(z), f"{z.stem}/", out)
    if m4_dir and Path(m4_dir).exists():
        for p in Path(m4_dir).rglob("*"):
            if p.suffix.lower() in IMG_EXT:
                out.append(Source("M4_handover/" + p.relative_to(m4_dir).as_posix(),
                                  lambda p=p: p.read_bytes()))
    return out


def resolver(sources):
    """Find the file for (batch, relative_path) whatever folder layout the member zipped.

    1. a source path ending in the full relative_path (M2_03/train/x.jpg)
    2. else, a file with the same name inside a folder whose name starts with the
       batch id (M1_D01_by_person/person01_stage5/front_1.png). Must be unique.
    """
    by_suffix, by_name = {}, defaultdict(list)
    for s in sources:
        parts = s.path.split("/")
        for i in range(len(parts)):
            by_suffix.setdefault("/".join(parts[i:]).lower(), s)
        by_name[parts[-1].lower()].append(s)

    def find(batch, rel):
        s = by_suffix.get(rel.lower())
        if s:
            return s, "exact"
        b = batch.lower()
        hits = {x.path: x for x in by_name.get(rel.split("/")[-1].lower(), [])
                if any(part.lower().startswith(b) for part in x.path.split("/")[:-1])}
        if len(hits) == 1:
            return next(iter(hits.values())), "by file name"
        return None, ("ambiguous file name" if hits else "not in any zip")
    return find


# ---------------------------------------------------------------- duplicates
def dup_groups(items, max_dist):
    """items: list of (key, md5, phash_int or None). Returns key -> group id."""
    parent = {k: k for k, _, _ in items}

    def root(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    def join(a, b):
        parent[root(a)] = root(b)

    first = {}
    for k, md5, _ in items:
        if md5 in first:
            join(k, first[md5])
        else:
            first[md5] = k
    hashed = [(k, h) for k, _, h in items if h is not None]
    if hashed:
        import numpy as np
        keys = [k for k, _ in hashed]
        H = np.array([h for _, h in hashed], dtype=np.uint64)
        pop = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
        for i in range(len(H) - 1):
            x = (H[i + 1:] ^ H[i]).view(np.uint8).reshape(-1, 8)
            for j in np.nonzero(pop[x].sum(1) <= max_dist)[0]:
                join(keys[i], keys[i + 1 + j])
    groups = defaultdict(list)
    for k, _, _ in items:
        groups[root(k)].append(k)
    out, n = {}, 0
    for members in sorted((sorted(m) for m in groups.values() if len(m) > 1)):
        n += 1
        for k in members:
            out[k] = f"D{n:04d}"
    return out


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--excel", required=True)
    ap.add_argument("--zips", help="folder with the members' zips (default: the Excel file's folder)")
    ap.add_argument("--m4", default=str(C.HANDOVER), help="M4 handover folder from step5_package.py")
    ap.add_argument("--out", required=True, help="where to build combined_dataset (keep it out of Git)")
    ap.add_argument("--no-dups", action="store_true", help="skip the duplicate check (faster)")
    ap.add_argument("--force", action="store_true", help="rebuild even if gallery checks exist")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    zip_dir = Path(args.zips) if args.zips else Path(args.excel).parent

    fixes, problems = Counter(), []
    rows, seen = [], set()
    for tab, r in read_excel(args.excel):
        r = normalise(r, fixes, problems, tab)
        if r["relative_path"] in seen:
            problems.append(f"{tab} {r['relative_path']}: listed twice (kept the first)")
            continue
        seen.add(r["relative_path"])
        rows.append(r)
    batches = sorted({r["batch_id"] for r in rows})
    print(f"Read {len(rows)} rows from {len(batches)} batches: {', '.join(batches)}")

    if "M4" in batches and not Path(args.m4).exists():
        print(f"\nM4 images not found at {args.m4}. Run python import_labels.py then "
              f"python step5_package.py first, or pass --m4.")
        return

    # stable IDs: reuse the previous run's IDs, number new images after them
    prev_csv = out / "combined_labels.csv"
    ids, last = {}, Counter()
    if prev_csv.exists():
        with open(prev_csv, encoding="utf-8-sig") as f:
            prev = list(csv.DictReader(f))
        checked = sum("checked by" in p.get("notes", "") for p in prev)
        if checked and not args.force:
            print(f"\nSTOPPED: {checked} images in {prev_csv} were already checked in the gallery. "
                  "Rebuilding from the Excel would throw those checks away.\n"
                  "Use apply_checks.py to add more checks. Only rebuild with --force if you "
                  "really want to start again from the Excel labels.")
            return
        for p in prev:
                ids[p["relative_path"]] = p["image_id"]
                b, _, n = p["image_id"].rpartition("-")
                last[b] = max(last[b], int(n))
    rows.sort(key=lambda r: (r["batch_id"], r["relative_path"]))
    for r in rows:
        if r["relative_path"] not in ids:
            last[r["batch_id"]] += 1
            ids[r["relative_path"]] = f"{r['batch_id']}-{last[r['batch_id']]:04d}"
        r["image_id"] = ids[r["relative_path"]]

    print("Indexing zips ...")
    find = resolver(index_sources(zip_dir, args.m4))
    how, missing, hashes = Counter(), [], []
    try:
        from PIL import Image
        import imagehash
    except ImportError:
        Image = imagehash = None
        args.no_dups = True
        print("Pillow/imagehash not installed: skipping the duplicate check")
    for k, r in enumerate(rows, 1):
        src, method = find(r["batch_id"], r["relative_path"])
        how[(r["batch_id"], method)] += 1
        if not src:
            missing.append((r, method))
            continue
        data = src.read()
        dest = out / r["relative_path"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists() or dest.stat().st_size != len(data):
            dest.write_bytes(data)  # original bytes, never re-encoded
        if not args.no_dups:
            ph = None
            if "MASK_ONLY" not in r["reason_code"]:  # masks are mostly black and all look alike
                try:
                    with Image.open(io.BytesIO(data)) as im:
                        ph = int(str(imagehash.phash(im)), 16)
                except Exception:
                    problems.append(f"{r['relative_path']}: file does not open as an image")
            hashes.append((r["image_id"], hashlib.md5(data).hexdigest(), ph))
        if k % 500 == 0:
            print(f"  {k}/{len(rows)} images")

    groups = {} if args.no_dups else dup_groups(hashes, C.HASH_DISTANCE)
    for r in rows:
        r["dup_group"] = groups.get(r["image_id"], "")

    rows.sort(key=lambda r: r["image_id"])
    with open(prev_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=OUT_COLS)
        w.writeheader()
        w.writerows(rows)
    write_xlsx(rows, out / "combined_labels.xlsx")
    gallery = C.ROOT / "gallery.html"
    if gallery.exists():
        shutil.copy2(gallery, out / "gallery.html")
    write_report(out, rows, how, missing, fixes, problems, groups)


def write_xlsx(rows, path):
    try:
        import openpyxl
        from openpyxl.styles import Font
    except ImportError:
        return
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "COMBINED"
    ws.append(OUT_COLS)
    for r in rows:
        ws.append([int(r[c]) if c == "accepted_stage" and r[c].isdigit() else (r.get(c) or None)
                   for c in OUT_COLS])
    for c in ws[1]:
        c.font = Font(bold=True)
    for col, width in zip("ABCDEFGHIJKLMNO", [13, 9, 50, 30, 30, 14, 14, 9, 10, 10, 22, 18, 60, 11, 10]):
        ws.column_dimensions[col].width = width
    ws.freeze_panes = "B2"
    ws.auto_filter.ref = ws.dimensions
    wb.save(path)


def write_report(out, rows, how, missing, fixes, problems, groups):
    L = [f"Combined {len(rows)} images -> {out}", ""]
    views = ["FRONT", "TOP", "BACK", "LEFT", "RIGHT", "OTHER"]
    L.append("batch     images  ACCEPT  REVIEW EXCLUDE  no file")
    miss_by = Counter(r["batch_id"] for r, _ in missing)
    for b in sorted({r["batch_id"] for r in rows}):
        st = Counter(r["status"] for r in rows if r["batch_id"] == b)
        L.append(f"{b:<9}{sum(st.values()):>7}{st['ACCEPT']:>8}{st['REVIEW']:>8}{st['EXCLUDE']:>8}{miss_by[b]:>9}")
    st = Counter(r["status"] for r in rows)
    L.append(f"{'TOTAL':<9}{len(rows):>7}{st['ACCEPT']:>8}{st['REVIEW']:>8}{st['EXCLUDE']:>8}{len(missing):>9}")

    acc = [r for r in rows if r["status"] == "ACCEPT"]
    L += ["", "ACCEPT by stage and view:", "stage " + " ".join(f"{v:>6}" for v in views) + "  total"]
    for s in STAGES:
        c = [sum(r["accepted_stage"] == s and r["view"] == v for r in acc) for v in views]
        L.append(f"  {s:<3} " + " ".join(f"{n:>6}" for n in c) + f"  {sum(c):>5}")

    L += ["", "How each batch's files were found (exact path, or by file name when the zip "
              "used a different folder layout):"]
    L += [f"  {b}: {m} {n}" for (b, m), n in sorted(how.items())]

    L += ["", f"Rows with no image file ({len(missing)}). Kept in the CSV; the gallery shows them as missing:"]
    L += [f"  {r['image_id']} {r['relative_path']} [{r['status']}] {why}" for r, why in missing] or ["  none"]

    by_group = defaultdict(list)
    for r in rows:
        if r["dup_group"]:
            by_group[r["dup_group"]].append(r)
    cross = {g: m for g, m in by_group.items() if len({r["batch_id"] for r in m}) > 1}
    pairs = Counter(tuple(sorted({r["batch_id"] for r in m})) for m in cross.values())
    L += ["", f"Duplicate groups (same or near-identical image): {len(by_group)} groups, "
              f"{sum(len(m) for m in by_group.values())} images. {len(cross)} groups span more than one batch:"]
    L += [f"  {' + '.join(p)}: {n} groups" for p, n in pairs.most_common()] or ["  none"]
    both_acc = [g for g, m in by_group.items() if sum(r["status"] == "ACCEPT" for r in m) > 1]
    L += [f"  {len(both_acc)} groups have more than one ACCEPT image: decide which copy to keep, "
          "or the same photo can land in both training and test."]

    L += ["", "Auto-fixes (also written into notes):"] + ([f"  {k}: {v}" for k, v in fixes.items()] or ["  none"])
    L += ["", f"Problems to fix by hand ({len(problems)}):"] + ([f"  {p}" for p in problems] or ["  none"])
    (out / "combine_report.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:14]))
    print(f"... full report in {out / 'combine_report.txt'}")


if __name__ == "__main__":
    main()

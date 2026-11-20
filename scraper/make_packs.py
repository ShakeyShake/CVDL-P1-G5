"""
Make one labelling pack (a zip) per friend. Friends need only a web browser:
no Python, no Git, nothing to install.

Each zip contains:
  label.html     double-click to open the labeller
  images/        their share of images
  queue.csv      which images to label, in order
  HOW_TO.txt     3-step instructions

Images already reviewed by you, or already sent to someone else, are never
put in a pack, so nobody labels the same image twice (except the check images
below).

Check images: each pack also gets a few images YOU already ACCEPTED, mixed in
unmarked. When labels come back, import_labels.py compares them with yours so
you can see whether a friend's labels can be trusted.

Usage:
  python make_packs.py --names alice bob carol --per 60
  python make_packs.py --names dan --per 40 --stage 1     # only stage-1 searches
  python make_packs.py --names erin --per 40 --rejected   # rescue pass on auto-rejected images
"""
import argparse
import csv
import random
import shutil
from pathlib import Path

import config as C
from step4_review import interleave

QUEUE_COLS = ["image_id", "file", "view_guess", "pack"]
HOW_TO = """NORWOOD LABELLING PACK for {name}

1. Unzip this whole folder anywhere (right-click > Extract All).
2. Double-click label.html. It opens in your browser.
   Click "Choose pack folder" and select THIS folder (the one with label.html in it).
3. Label with the keyboard (keys are shown on screen). When finished, or whenever
   you stop, click "Download labels" and send the file labels_{name}.csv back to Shi Qi.

Your progress is saved in the browser, so you can close it and come back.
Nothing is uploaded anywhere: the images never leave your computer.
Please delete this folder once you have sent your labels back.
"""


def read(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="+", required=True, help="one pack per name")
    ap.add_argument("--per", type=int, default=60, help="images per friend (excluding check images)")
    ap.add_argument("--checks", type=int, default=8, help="images you already accepted, mixed in")
    ap.add_argument("--stage", type=int, help="only images from this stage's searches")
    ap.add_argument("--view", help="only images guessed as this view, e.g. TOP")
    ap.add_argument("--rejected", action="store_true", help="use auto-rejected images instead")
    args = ap.parse_args()

    filt = read(C.FILTER_CSV)
    reviews = {r["image_id"]: r for r in read(C.REVIEW_CSV)}
    assigned_rows = read(C.ASSIGNED_CSV)
    assigned = {r["image_id"] for r in assigned_rows if r["is_check"] == "0"}

    want = "0" if args.rejected else "1"
    pool = [r for r in filt if r["keep"] == want and r["image_id"] not in reviews
            and r["image_id"] not in assigned]
    if args.stage:
        pool = [r for r in pool if r["hint_stage"] == str(args.stage)]
    if args.view:
        pool = [r for r in pool if r["view_guess"] == args.view.upper()]
    pool = interleave(pool)
    by_id = {r["image_id"]: r for r in filt}
    accepted = [by_id[i] for i, r in reviews.items() if r["status"] == "ACCEPT" and i in by_id]

    need = args.per * len(args.names)
    if len(pool) < need:
        print(f"Only {len(pool)} unassigned images available for {need} requested; "
              f"splitting what there is.")
    C.PACKS_DIR.mkdir(parents=True, exist_ok=True)
    new_assigned = []
    for k, name in enumerate(args.names):
        name = "".join(ch for ch in name.lower() if ch.isalnum() or ch in "-_") or f"friend{k + 1}"
        share = pool[k::len(args.names)][:args.per]
        checks = random.Random(name).sample(accepted, min(args.checks, len(accepted)))
        items = share + checks
        random.Random(name + "order").shuffle(items)

        folder = C.PACKS_DIR / f"label_pack_{name}"
        shutil.rmtree(folder, ignore_errors=True)
        (folder / "images").mkdir(parents=True)
        rows = []
        for r in items:
            src = C.ROOT / r["path"]
            fname = f"{r['image_id']}{src.suffix.lower()}"
            shutil.copy2(src, folder / "images" / fname)
            rows.append({"image_id": r["image_id"], "file": fname,
                         "view_guess": r["view_guess"], "pack": name})
        with open(folder / "queue.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=QUEUE_COLS)
            w.writeheader()
            w.writerows(rows)
        shutil.copy2(C.ROOT / "label.html", folder / "label.html")
        (folder / "HOW_TO.txt").write_text(HOW_TO.format(name=name), encoding="utf-8")
        zip_path = shutil.make_archive(str(folder), "zip", root_dir=folder)
        size = Path(zip_path).stat().st_size / 1e6
        print(f"{name}: {len(share)} images + {len(checks)} check images -> {zip_path} ({size:.1f} MB)")
        new_assigned += [{"image_id": r["image_id"], "pack": name,
                          "is_check": int(r in checks)} for r in items]

    with open(C.ASSIGNED_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["image_id", "pack", "is_check"])
        w.writeheader()
        w.writerows(assigned_rows + new_assigned)
    print("\nSend each friend their zip. When CSVs come back, put them in the labels_in folder "
          "and run: python import_labels.py")


if __name__ == "__main__":
    main()

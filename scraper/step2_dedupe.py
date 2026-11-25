"""
STEP 2: drop broken/tiny downloads and near-duplicates, and flag overlaps
with the team's existing dataset.

Why: the same photo appears across many queries and sites (resized or
re-compressed), so matching file bytes is not enough. A perceptual hash (pHash)
is a 64-bit fingerprint of the image's overall structure; two images whose
fingerprints differ in only a few bits are near-duplicates.

Within your own downloads the sharpest copy is kept and the rest are dropped
before review (they never became candidates). Matches against the EXISTING
dataset are not dropped: they are flagged so step 5 records them as
DUPLICATE_POSSIBLE for the team's global duplicate check.

Usage:
  python step2_dedupe.py
  python step2_dedupe.py --existing "C:/path/to/kaggle/bald-men"   # recommended
"""
import argparse
import csv
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image
from tqdm import tqdm

import config as C

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}


def hamming(arr, h):
    """Bits that differ between hash h and every hash in arr."""
    diff = np.bitwise_xor(arr, np.uint64(h))
    return np.unpackbits(diff.view(np.uint8).reshape(-1, 8), axis=1).sum(1)


def load_rows():
    rows = []
    if C.MANIFEST.exists():
        with open(C.MANIFEST, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    known = {r["path"] for r in rows}
    for p in C.RAW_DIR.rglob("*"):  # files downloaded but not logged (crash)
        rel = p.relative_to(C.ROOT).as_posix()
        if p.suffix.lower() in IMG_EXT and rel not in known:
            rows.append({"image_id": rel.replace("/", "_"), "path": rel,
                         "source": p.relative_to(C.RAW_DIR).parts[0], "query": "",
                         "hint_stage": "", "image_url": "", "page_url": "", "page_title": "",
                         "license": C.WEB_LICENCE, "license_url": "", "creator": "",
                         "collected_date": ""})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--existing", help="folder of the team's existing images to check against "
                    "(default: the repo's data/images if it exists)")
    args = ap.parse_args()
    if not args.existing and C.EXISTING_DIR.exists():
        args.existing = str(C.EXISTING_DIR)
    print(f"Existing-dataset check: {args.existing or 'OFF (no folder found)'}")

    rows = load_rows()
    print(f"{len(rows)} downloads")
    good = []
    for r in tqdm(rows, desc="hashing"):
        try:
            with Image.open(C.ROOT / r["path"]) as im:
                fmt = (im.format or "").lower()
                im = im.convert("RGB")
                if min(im.size) < C.MIN_SIDE_PX:
                    continue
                r["width"], r["height"] = im.size
                r["format"] = "jpg" if fmt == "jpeg" else fmt
                r["phash"] = str(imagehash.phash(im))
                good.append(r)
        except Exception:
            continue
    print(f"{len(rows) - len(good)} broken or too small")

    good.sort(key=lambda r: int(r["width"]) * int(r["height"]), reverse=True)
    kept, hashes = [], np.zeros(0, dtype=np.uint64)
    for r in tqdm(good, desc="dedupe"):
        h = int(r["phash"], 16)
        if len(hashes) and hamming(hashes, h).min() <= C.HASH_DISTANCE:
            continue
        kept.append(r)
        hashes = np.append(hashes, np.uint64(h))
    print(f"{len(good) - len(kept)} near-duplicates dropped, {len(kept)} unique")

    for r in kept:
        r["existing_match"] = ""
    if args.existing:
        root = Path(args.existing)
        ex_paths, ex_hashes = [], []
        for p in tqdm([p for p in root.rglob("*") if p.suffix.lower() in IMG_EXT], desc="existing"):
            try:
                with Image.open(p) as im:
                    ex_hashes.append(int(str(imagehash.phash(im.convert("RGB"))), 16))
                    ex_paths.append(p.relative_to(root).as_posix())
            except Exception:
                pass
        if ex_hashes:
            arr = np.array(ex_hashes, dtype=np.uint64)
            n = 0
            for r in kept:
                d = hamming(arr, int(r["phash"], 16))
                if d.min() <= C.HASH_DISTANCE:
                    r["existing_match"] = ex_paths[int(d.argmin())]
                    n += 1
            print(f"{n} images look like duplicates of the existing dataset (flagged, not dropped)")

    with open(C.DEDUP_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(kept[0].keys()))
        w.writeheader()
        w.writerows(kept)
    print(f"Saved {C.DEDUP_CSV}")


if __name__ == "__main__":
    main()

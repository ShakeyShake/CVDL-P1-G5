"""
STEP 3: automatic pre-screen, so you only review plausible photos.

Why: searches return charts, cartoons, ads and collages. CLIP (Contrastive
Language-Image Pre-training) scores how well an image matches a sentence, so
we compare each image with "good photo" and "junk" sentences from config.py.
It also guesses the view (FRONT / SIDE / BACK / TOP) to pre-fill step 4.

This is a time-saver, not a label. The plan says AI assessments do not
establish ground truth, so the stage and the final view are decided by you
in step 4. CLIP cannot tell LEFT from RIGHT, so SIDE must be fixed by hand.

Output:
  data/filtered.csv    every image with keep score and view guess
  data/rejected/       copies of auto-rejected images. Skim for good photos
                       wrongly rejected; if many, lower --threshold.
"""
import argparse
import csv
import shutil

import open_clip
import torch
from PIL import Image
from tqdm import tqdm

import config as C


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=C.KEEP_THRESHOLD)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--pretrained", default=C.CLIP_PRETRAINED,
                    help="'none' = random weights, only for testing the code offline")
    args = ap.parse_args()

    with open(C.DEDUP_CSV, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    print(f"{len(rows)} images to score")

    device = pick_device()
    pre = None if args.pretrained == "none" else args.pretrained
    model, _, preprocess = open_clip.create_model_and_transforms(C.CLIP_MODEL, pretrained=pre)
    tok = open_clip.get_tokenizer(C.CLIP_MODEL)
    model = model.to(device).eval()
    print(f"CLIP on {device}")

    views = list(C.VIEW_PROMPTS)
    prompts = C.KEEP_PROMPTS + C.REJECT_PROMPTS
    nk = len(C.KEEP_PROMPTS)
    with torch.no_grad():
        def enc(p):
            t = model.encode_text(tok(p).to(device))
            return t / t.norm(dim=-1, keepdim=True)
        t_filter, t_view = enc(prompts), enc([C.VIEW_PROMPTS[v] for v in views])

    shutil.rmtree(C.REJECTED_DIR, ignore_errors=True)
    C.REJECTED_DIR.mkdir(parents=True)
    out = []
    for i in tqdm(range(0, len(rows), args.batch), desc="scoring"):
        batch, imgs = [], []
        for r in rows[i:i + args.batch]:
            try:
                imgs.append(preprocess(Image.open(C.ROOT / r["path"]).convert("RGB")))
                batch.append(r)
            except Exception:
                pass
        if not imgs:
            continue
        with torch.no_grad():
            f = model.encode_image(torch.stack(imgs).to(device))
            f = f / f.norm(dim=-1, keepdim=True)
            pf = (100 * f @ t_filter.T).softmax(-1).cpu()
            pv = (100 * f @ t_view.T).softmax(-1).cpu()
        for r, a, b in zip(batch, pf, pv):
            score = float(a[:nk].sum())
            r["keep_score"] = round(score, 3)
            r["keep"] = int(score >= args.threshold)
            r["auto_reject_reason"] = "" if r["keep"] else C.REJECT_PROMPTS[int(a[nk:].argmax())]
            r["view_guess"] = views[int(b.argmax())]
            if not r["keep"]:
                src = C.ROOT / r["path"]
                shutil.copy2(src, C.REJECTED_DIR / f"{r['image_id']}{src.suffix}")
            out.append(r)

    with open(C.FILTER_CSV, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    kept = [r for r in out if r["keep"]]
    print(f"\nPassed pre-screen: {len(kept)} / {len(out)}")
    for v in views:
        print(f"  {v:5s} {sum(r['view_guess'] == v for r in kept)}")


if __name__ == "__main__":
    main()

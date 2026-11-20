"""Shared code for the Phase 1 notebooks (Norwood-stage model comparison).

Every notebook imports this file, so all models see exactly the same data, augmentation,
training recipe and metrics. Nothing in here changes the frozen split or the original photos.

Pipeline (matches the preprocessing handover):
  original photo -> valid EXIF orientation -> RGB                       (handover, cached once)
  TRAIN only: rotate +/-10 deg (expand, black fill) -> brightness/contrast 0.9-1.1   (handover rule)
  fit + pad to a square without stretching -> model size -> ImageNet normalisation
The cache keeps the handover's fixed output (EXIF + RGB) at 512 px on the long side, without
padding, so the TRAIN augmentation still runs before fit/pad, in the handover's order.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")   # harmless Windows cache notice
warnings.filterwarnings("ignore", message="Detected call of `lr_scheduler.step()` before `optimizer.step()`")  # AMP skips a step on overflow; expected
warnings.filterwarnings("ignore", message="IProgress not found")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, ImageEnhance

# --------------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SKIP_DIRS = {".venv", "__pycache__", ".ipynb_checkpoints", "outputs", "cache_512", "runs"}


def _candidates(bases, test, depth=5):
    """Every folder (breadth-first, up to `depth` levels below each base) that passes `test`.
    Unzipping often adds wrapper folders such as combined_dataset/combined_dataset; this finds them all."""
    found, seen = [], set()
    for base in bases:
        frontier = [Path(base)]
        for _ in range(depth + 1):
            nxt = []
            for d in frontier:
                try:
                    if not d.is_dir() or d.resolve() in seen:
                        continue
                    seen.add(d.resolve())
                    if test(d):
                        found.append(d.resolve())
                    nxt += [s for s in sorted(d.iterdir()) if s.is_dir() and s.name not in SKIP_DIRS and not s.name.startswith(".")]
                except (PermissionError, OSError):
                    continue
            frontier = nxt
    return found


def set_paths(data_dir=None, verbose=False):
    """Find the handover, real photos and synthetic images. `data_dir` (optional) is searched first,
    then <project>/Data, then the project folder itself. When several copies of the photos exist
    (e.g. an old partial unzip), the folder holding the most photos listed in the split wins."""
    global DATA, HANDOVER, REAL_ROOT, SYN_ROOT
    bases = [Path(p) for p in ([data_dir] if data_dir else []) + [ROOT / "Data", ROOT]]
    DATA = next((b for b in bases if b.is_dir()), ROOT)

    hand = _candidates(bases, lambda d: (d / "preprocessing.py").is_file() and (d / "configs" / "preprocessing.json").is_file())
    if not hand:
        raise FileNotFoundError("Preprocessing handover not found (folder with preprocessing.py and configs/). "
                                "Put it under the Data folder or set DATA_DIR.")
    HANDOVER = hand[0]
    cfg = json.loads((HANDOVER / "configs" / "preprocessing.json").read_text())
    manifest = pd.read_csv((HANDOVER / "configs" / cfg["manifest_path"]).resolve(), dtype=str, keep_default_na=False)
    rel = manifest.relative_path.tolist()

    real = _candidates(bases, lambda d: (d / "M1_D01").is_dir() or (d / "M2_03").is_dir() or (d / "M4").is_dir())
    if not real:
        raise FileNotFoundError("Real photos not found (folder containing M1_D01 ... M4). Unzip combined_dataset.zip "
                                "under the Data folder or set DATA_DIR.")
    scores = {d: sum((d / p).is_file() for p in rel) for d in real}
    REAL_ROOT = max(scores, key=scores.get)

    syn = _candidates(bases, lambda d: (d / "synthetic").is_dir() and (d / "mask").is_dir())
    SYN_ROOT = max(syn, key=lambda d: len(list((d / "synthetic").glob("*")))) if syn else None

    if str(HANDOVER) not in sys.path:
        sys.path.insert(0, str(HANDOVER))
    found = scores[REAL_ROOT]
    if verbose:
        print(f"  handover    {HANDOVER}")
        print(f"  real photos {REAL_ROOT}  ({found}/{len(rel)} split photos found)")
        if len(scores) > 1:
            print(f"  (other photo folders ignored: {[str(d) for d in scores if d != REAL_ROOT]})")
        print(f"  synthetic   {SYN_ROOT}")
    if found < len(rel):
        missing = [p for p in rel if not (REAL_ROOT / p).is_file()]
        batches = pd.Series([p.split("/")[0] for p in missing]).value_counts().to_dict()
        print(f"  WARNING: {len(missing)} split photos are missing, by folder: {batches}. Re-extract combined_dataset.zip fully.")
    return {"handover": HANDOVER, "real": REAL_ROOT, "synthetic": SYN_ROOT, "found": found, "expected": len(rel)}


import multiprocessing as _mp
DATA = HANDOVER = REAL_ROOT = SYN_ROOT = None
if _mp.current_process().name == "MainProcess":      # data-loader workers only read cached files, no search needed
    set_paths(os.environ.get("CVDL_DATA_DIR"))
OUT = HERE / "outputs"
CACHE = OUT / "cache_512"
RUNS = OUT / "runs"
for _d in (OUT, CACHE, RUNS):
    _d.mkdir(parents=True, exist_ok=True)

STAGES = ("1", "2", "3", "3 vertex", "4", "5", "6", "7")       # shared class order (handover)
STAGE_TO_INDEX = {s: i for i, s in enumerate(STAGES)}
K = len(STAGES)
VIEWS = ("FRONT", "TOP", "LEFT", "RIGHT", "BACK")
SPLITS = ("TRAIN", "VALIDATION", "TEST")
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)        # ImageNet, used by every model below
PAD_RGB = (0, 0, 0)
CACHE_LONG_SIDE = 512


# --------------------------------------------------------------------------------------------
# Handover loading
# --------------------------------------------------------------------------------------------
def restore_handover_line_endings(verbose=True):
    """The handover hashed its text files with Windows (CRLF) line endings; copies passed through
    GitHub/zip can arrive with LF. Restore CRLF only when that reproduces the recorded hash exactly,
    so the split content is provably unchanged. Anything else is an error, never silently 'fixed'."""
    cfg = json.loads((HANDOVER / "configs/preprocessing.json").read_text())
    model_json = HANDOVER / "assets/orientation/models/automatic_orientation/reference_deep_calibrated_v1/model.json"
    checks = {
        HANDOVER / "manifests/split_manifest.csv": cfg["manifest_sha256"],
        model_json.parent / "reference_provenance.json": json.loads(model_json.read_text())["reference_manifest_sha256"],
    }
    report = {}
    for path, expected in checks.items():
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() == expected:
            report[path.name] = "hash OK"
            continue
        crlf = data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
        if hashlib.sha256(crlf).hexdigest() != expected:
            raise ValueError(f"{path} differs in content, not only in line endings. Get a fresh handover copy.")
        path.write_bytes(crlf)
        report[path.name] = "line endings restored, hash now OK"
    if verbose:
        for k, v in report.items():
            print(f"  {k}: {v}")
    return report


def get_preprocessor():
    from preprocessing import Preprocessor
    return Preprocessor(dataset_root=REAL_ROOT)


def load_manifest():
    """Frozen handover split (980 / 209 / 210) with an integer label column."""
    from preprocessing import Preprocessor
    proc = Preprocessor(dataset_root=REAL_ROOT)
    m = pd.read_csv(proc.manifest_path, dtype=str, keep_default_na=False)
    m = m.rename(columns={"accepted_stage": "stage"})
    assert set(m.stage) <= set(STAGES), set(m.stage) - set(STAGES)
    m["label"] = m.stage.map(STAGE_TO_INDEX).astype(int)
    m["source"] = m.source_dataset
    return m[["image_id", "relative_path", "stage", "label", "view", "split", "batch_id", "source",
              "person_id", "split_group", "source_sha256"]].reset_index(drop=True)


def cache_path(image_id):
    return CACHE / f"{image_id}.jpg"


def build_cache(manifest, force=False, progress=None):
    """Run the handover's fixed preprocessing once per photo and keep the content region
    (no padding) at 512 px long side. Also records orientation status and source size."""
    from preprocessing import close_result
    proc = get_preprocessor()
    index_path = OUT / "cache_index.csv"
    old = (pd.read_csv(index_path, dtype=str, keep_default_na=False).set_index("image_id")
           if index_path.exists() and not force else None)
    rows, t0 = [], time.time()
    for n, iid in enumerate(manifest.image_id, 1):
        p = cache_path(iid)
        if old is not None and iid in old.index and p.exists() and old.loc[iid, "error"] == "":
            rows.append({"image_id": iid, **old.loc[iid].to_dict()})
        else:
            try:
                res = proc.fixed(iid)
                geo = res["trace"]["geometry"]
                (w, h), (left, top) = geo["resized_size"], geo["padding_offset"]
                content = res["image"].crop((left, top, left + w, top + h)).convert("RGB")
                content.save(p, quality=95)
                rows.append({"image_id": iid, "orientation_status": res["orientation_status"],
                             "ready_for_model": res["ready_for_model"], "cache_w": w, "cache_h": h, "error": ""})
                close_result(res)
            except Exception as e:  # recorded, never silently dropped
                rows.append({"image_id": iid, "orientation_status": "", "ready_for_model": False,
                             "cache_w": 0, "cache_h": 0, "error": f"{type(e).__name__}: {e}"})
        if progress and (n % 50 == 0 or n == len(manifest)):
            progress(n, len(manifest), time.time() - t0)
    idx = pd.DataFrame(rows)
    idx.to_csv(index_path, index=False)
    return idx


# --------------------------------------------------------------------------------------------
# Image transforms (shared by every model)
# --------------------------------------------------------------------------------------------
def fit_pad(img, size):
    """Same rule as handover fit_and_pad: keep aspect ratio, LANCZOS, centre on a black square."""
    scale = min(size / img.width, size / img.height)
    w, h = max(1, round(img.width * scale)), max(1, round(img.height * scale))
    canvas = Image.new("RGB", (size, size), PAD_RGB)
    canvas.paste(img.resize((w, h), Image.Resampling.LANCZOS), ((size - w) // 2, (size - h) // 2))
    return canvas


def handover_augment(img, rng):
    """Handover TRAIN augmentation: clockwise rotation U(-10,10) with expand + black fill (bicubic),
    then brightness and contrast factors U(0.9,1.1). Applied before fit/pad."""
    angle = rng.uniform(-10.0, 10.0)
    img = img.rotate(-angle, Image.Resampling.BICUBIC, expand=True, fillcolor=PAD_RGB)
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.9, 1.1))
    return ImageEnhance.Contrast(img).enhance(rng.uniform(0.9, 1.1))


def to_tensor(img):
    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
    m, s = torch.tensor(MEAN)[:, None, None], torch.tensor(STD)[:, None, None]
    return (x - m) / s


class ImageDS(torch.utils.data.Dataset):
    """Reads cached photos. train=True applies the handover augmentation with a per-worker RNG."""

    def __init__(self, df, size=224, train=False, path_col=None, rot90=False):
        self.rot90 = rot90          # TRAIN only: random quarter turn (0/90/180/270) before the handover augmentation
        self.paths = [str(p) for p in (df[path_col] if path_col else df.image_id.map(cache_path))]
        self.y = df.label.astype(int).tolist()
        # optional soft targets: a list of K probabilities per row (used for conflicting-label photos)
        self.soft = [np.asarray(s, dtype=np.float32) for s in df["soft"]] if "soft" in df.columns else None
        self.size, self.train = size, train
        self.rng = random.Random(0)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            img = im.convert("RGB")
        if self.train:
            if self.rot90:
                k = self.rng.randrange(4)
                if k:
                    img = img.transpose((Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270)[k - 1])
            img = handover_augment(img, self.rng)
        target = torch.from_numpy(self.soft[i]) if self.soft is not None else self.y[i]
        return to_tensor(fit_pad(img, self.size)), target


def _worker_init(_):
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = random.Random(info.seed)       # different, reproducible stream per worker


def make_loader(df, size, train, batch_size=32, seed=42, workers=4, path_col=None, rot90=False):
    ds = ImageDS(df, size, train, path_col, rot90)
    if workers == 0:
        ds.rng = random.Random(seed)
    return torch.utils.data.DataLoader(
        ds, batch_size=batch_size, shuffle=train, num_workers=workers, pin_memory=True,
        persistent_workers=workers > 0, worker_init_fn=_worker_init if workers > 0 else None,
        generator=torch.Generator().manual_seed(seed), drop_last=False)


# --------------------------------------------------------------------------------------------
# Models (all ImageNet-1k pretrained through timm, so the pretraining data is the same)
# --------------------------------------------------------------------------------------------
MODELS = {
    # key: (timm id, family, why it is in the comparison)
    "resnet18":     ("resnet18.tv_in1k", "CNN", "team baseline A (Wynn), same torchvision weights"),
    "resnet50":     ("resnet50.tv_in1k", "CNN", "planned A1 reference CNN"),
    "efficientnet_b0": ("efficientnet_b0.ra_in1k", "CNN", "planned A2 small CNN, deployment candidate"),
    "mobilenetv3_large": ("mobilenetv3_large_100.ra_in1k", "CNN", "phone-sized CNN, speed reference"),
    "convnext_tiny": ("convnext_tiny.fb_in1k", "CNN", "modern CNN, strong on small datasets"),
    "deit_small":   ("deit_small_patch16_224.fb_in1k", "Transformer", "team baseline B (Olivia)"),
    "swin_tiny":    ("swin_tiny_patch4_window7_224.ms_in1k", "Transformer", "planned B2, local + global attention"),
}


def build_model(key, num_classes=K, pretrained=True, img_size=None):
    import timm
    kw = {}
    if img_size and img_size != 224 and MODELS[key][0].startswith(("deit", "vit")):
        kw["img_size"] = img_size          # ViT position embeddings are interpolated to the new grid
    return timm.create_model(MODELS[key][0], pretrained=pretrained, num_classes=num_classes, **kw)


# --------------------------------------------------------------------------------------------
# CORN ordinal head (Shi et al., 2021), extended to soft labels
# --------------------------------------------------------------------------------------------
def _as_probs(y):
    return y if y.ndim == 2 else torch.nn.functional.one_hot(y, K).float()


def corn_loss(logits, y, w):
    """K-1 conditional binary tasks: task k = P(stage > k | stage >= k), trained on images with stage >= k.
    With soft labels t, the target is P(>k)/P(>=k) and the task weight is P(>=k), so a one-hot label gives
    exactly the original CORN loss. Per-image class weight = sum_j t_j * w_j (same class weighting as CE)."""
    t = _as_probs(y)
    gt = 1 - torch.cumsum(t, 1)[:, :K - 1]                 # P(stage > k)
    ge = gt + t[:, :K - 1]                                   # P(stage >= k)
    target = torch.where(ge > 0, gt / ge.clamp_min(1e-8), torch.zeros_like(gt))
    m = ge * (t * w[None, :]).sum(1, keepdim=True)
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
    return (bce * m).sum() / m.sum().clamp_min(1e-8)


def decode(scores, head="ce"):
    """Predicted stage from saved class scores. CE: most likely stage. CORN: median of the predicted
    distribution, which equals CORN's standard rule (count of P(stage > k) > 0.5)."""
    scores = np.asarray(scores)
    if head != "corn":
        return scores.argmax(1)
    cdf = np.cumsum(softmax_np(scores), 1)
    return (cdf < 0.5).sum(1).clip(0, K - 1)


def run_preds(run, split="val"):
    return decode(run[f"{split}_logits"], run.get("recipe", {}).get("head", "ce"))


def corn_log_probs(logits):
    """CORN outputs -> log class probabilities, so argmax / softmax work like an ordinary classifier."""
    s = torch.cumprod(torch.sigmoid(torch.as_tensor(logits, dtype=torch.float32)), 1)   # P(stage > k)
    one = torch.ones(s.shape[0], 1)
    p = torch.cat([one, s], 1) - torch.cat([s, torch.zeros(s.shape[0], 1)], 1)
    p = p.clamp_min(1e-9)
    return torch.log(p / p.sum(1, keepdim=True)).numpy()


# --------------------------------------------------------------------------------------------
# Soft labels for conflicting groups (Phase 3 decision) and NorwoodScore v2
# --------------------------------------------------------------------------------------------
def soft_label_train(man):
    """TRAIN rows with a 'soft' target: photos in a group with conflicting stages get the group's label mix
    (e.g. 50% 6 / 50% 7); all others one-hot. Same rule as notebook 07's soft_all arm."""
    tr = man[man.split == "TRAIN"].copy()
    eye = np.eye(K, dtype=np.float32)
    conflict = tr.groupby("split_group").stage.transform("nunique") > 1
    mix = tr[conflict].groupby("split_group").label.agg(lambda s: np.mean([eye[k] for k in s], 0))
    tr["soft"] = [mix[g] if c else eye[k] for g, c, k in zip(tr.split_group, conflict, tr.label)]
    return tr


HARD_PAIRS = [("1", "2"), ("2", "3"), ("3 vertex", "4"), ("4", "5"), ("6", "7")]   # labellers split on >= 10% (findings 5c)
NEIGHBOURS = [(i, i + 1) for i in range(K - 1)]


def hard_pair_acc(y, p):
    ok = np.eye(K, dtype=bool)
    for a, b in HARD_PAIRS:
        ok[STAGE_TO_INDEX[a], STAGE_TO_INDEX[b]] = ok[STAGE_TO_INDEX[b], STAGE_TO_INDEX[a]] = True
    return float(ok[np.asarray(y), np.asarray(p)].mean())


def softmax_np(z):
    z = np.asarray(z, dtype=np.float64); z = z - z.max(1, keepdims=True); e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def _auc(pos, scores):
    """Rank-based ROC AUC (Mann-Whitney), identical to sklearn's roc_auc_score incl. ties; 0.5 if one class is absent."""
    from scipy.stats import rankdata
    n1 = int(pos.sum()); n0 = len(pos) - n1
    if n1 == 0 or n0 == 0:
        return 0.5
    r = rankdata(scores)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def pair_aucs(y, probs):
    y = np.asarray(y); out = []
    for a, b in NEIGHBOURS:
        s = (y == a) | (y == b)
        out.append(_auc(y[s] == b, probs[s, b] / (probs[s, a] + probs[s, b] + 1e-12)))
    return np.array(out)


def norwood_score(y, logits, head="ce"):
    """NorwoodScore v2 = mean(macro-F1, hard-pair-aware accuracy, mean neighbour-pair AUC). See findings 5c."""
    p = decode(logits, head); probs = softmax_np(logits); A = pair_aucs(y, probs)
    f1, hp = _fast_macro_f1(np.asarray(y, dtype=int), np.asarray(p, dtype=int)), hard_pair_acc(y, p)
    return {"norwood": (f1 + hp + A.mean()) / 3, "macro_f1": f1, "hard_pair_acc": hp, "pair_auc_mean": float(A.mean()),
            "pair_auc": A.tolist(), "acc": float((np.asarray(y) == p).mean())}


def count_params(model):
    return sum(p.numel() for p in model.parameters())


# --------------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------------
def macro_f1(y, p):
    from sklearn.metrics import f1_score
    return float(f1_score(y, p, average="macro", labels=list(range(K)), zero_division=0))


def qwk(y, p):
    from sklearn.metrics import cohen_kappa_score
    return float(cohen_kappa_score(y, p, labels=list(range(K)), weights="quadratic"))


def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return {"macro_f1": macro_f1(y, p), "acc": float((y == p).mean()), "mae": float(np.abs(y - p).mean()),
            "within1": float((np.abs(y - p) <= 1).mean()), "qwk": qwk(y, p)}


def per_class_f1(y, p):
    from sklearn.metrics import precision_recall_fscore_support
    return precision_recall_fscore_support(y, p, labels=list(range(K)), zero_division=0)[2]


def group_acc(y, p, groups):
    y, p, g = np.asarray(y), np.asarray(p), np.asarray(groups)
    return {k: (float((y[g == k] == p[g == k]).mean()), int((g == k).sum())) for k in pd.unique(g)}


def _fast_macro_f1(y, p):
    """Same value as sklearn macro F1 over all K labels (zero_division=0), but vectorised."""
    cm = np.bincount(y * K + p, minlength=K * K).reshape(K, K)
    tp = np.diag(cm).astype(float); fp = cm.sum(0) - tp; fn = cm.sum(1) - tp
    denom = 2 * tp + fp + fn
    return float(np.mean(np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)))


def bootstrap(y, preds_per_seed, ref_preds_per_seed=None, n=2000, seed=0):
    """95% CI of macro-F1 (seed-averaged) by resampling images. With ref_*, also the paired
    difference (this - ref) on the same resampled images, which is what decides 'is it better'."""
    y = np.asarray(y, dtype=int)
    P = [np.asarray(p, dtype=int) for p in preds_per_seed]
    R = [np.asarray(p, dtype=int) for p in ref_preds_per_seed] if ref_preds_per_seed is not None else None
    rng = np.random.default_rng(seed)
    vals, diffs = [], []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        a = np.mean([_fast_macro_f1(y[idx], p[idx]) for p in P])
        vals.append(a)
        if R is not None:
            diffs.append(a - np.mean([_fast_macro_f1(y[idx], p[idx]) for p in R]))
    out = {"ci_low": float(np.percentile(vals, 2.5)), "ci_high": float(np.percentile(vals, 97.5))}
    if diffs:
        d = np.asarray(diffs)
        out |= {"diff_low": float(np.percentile(d, 2.5)), "diff_high": float(np.percentile(d, 97.5)),
                "p_better": float((d > 0).mean())}
    return out


# --------------------------------------------------------------------------------------------
# Training (one recipe for every model)
# --------------------------------------------------------------------------------------------
RECIPE = dict(epochs=20, batch_size=32, img_size=224, weight_decay=1e-4, warmup_epochs=1,
              grad_clip=1.0, amp=True, class_weights="inverse_frequency", select_on="val macro-F1", rot90=False,
              head="ce")


def class_weights(labels):
    cnt = np.bincount(labels, minlength=K)
    return torch.tensor(cnt.sum() / (K * np.maximum(cnt, 1)), dtype=torch.float)


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict_logits(model, loader, device, amp=True):
    model.eval()
    out = []
    for x, _ in loader:
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp and device == "cuda"):
            out.append(model(x.to(device, non_blocking=True)).float().cpu())
    return torch.cat(out).numpy()


def run_tag(key, lr, seed, extra=""):
    return f"{key}_lr{lr:g}_s{seed}{extra}"


SYN_CACHE = OUT / "cache_syn_512"


def load_synthetic():
    """Belle's 739 synthetic images (M5). Stage = the stage REQUESTED in the prompt (never human-reviewed).
    Always TRAIN-only: validation and test stay real photos."""
    meta = pd.read_excel(SYN_ROOT / "M5_synthetic_metadata.xlsx", sheet_name="images")
    s = pd.DataFrame({
        "image_id": meta.id.map(lambda i: f"M5-{int(i):04d}"),
        "relative_path": meta.synthetic_file,
        "stage": meta.norwood_stage.astype(str).str.strip(),
        "view": meta.view.str.upper(),
        "split": "TRAIN", "batch_id": "M5", "source": "SYNTHETIC",
        "seg_status": meta.seg_status, "hair_type": meta.hair_type,
    })
    assert set(s.stage) <= set(STAGES), set(s.stage) - set(STAGES)
    s["label"] = s.stage.map(STAGE_TO_INDEX).astype(int)
    s["path"] = s.image_id.map(lambda i: str(SYN_CACHE / f"{i}.jpg"))
    return s


def build_syn_cache(syn, progress=None):
    """Same fixed steps as the real photos: valid EXIF, RGB, 512 px long side, no padding."""
    from PIL import ImageOps
    SYN_CACHE.mkdir(parents=True, exist_ok=True)
    t0, errors = time.time(), []
    for n, r in enumerate(syn.itertuples(), 1):
        if not Path(r.path).exists():
            try:
                with Image.open(SYN_ROOT / r.relative_path) as im:
                    img = ImageOps.exif_transpose(im).convert("RGB")
                scale = CACHE_LONG_SIDE / max(img.size)
                img = img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))), Image.Resampling.LANCZOS)
                img.save(r.path, quality=95)
            except Exception as e:
                errors.append((r.image_id, f"{type(e).__name__}: {e}"))
        if progress and (n % 50 == 0 or n == len(syn)):
            progress(n, len(syn), time.time() - t0)
    return errors


def train_run(key, lr, seed, data, recipe=None, tag=None, epochs=None, workers=4, log=print,
              save_weights=True, train_df=None, meta=None):
    """Fine-tune one model. Saves runs/<tag>/result.json (+ val/test logits, best weights).
    Skips if result.json already exists, so an interrupted sweep resumes where it stopped."""
    r = dict(RECIPE, **(recipe or {}))
    if epochs is not None:
        r["epochs"] = epochs
    tag = tag or run_tag(key, lr, seed)
    d = RUNS / tag
    if (d / "result.json").exists():
        return json.loads((d / "result.json").read_text())
    d.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(seed)

    tr_df = train_df if train_df is not None else data[data.split == "TRAIN"]
    va_df, te_df = data[data.split == "VALIDATION"], data[data.split == "TEST"]
    path_col = "path" if "path" in tr_df.columns else None
    tr = make_loader(tr_df, r["img_size"], True, r["batch_size"], seed, workers, path_col, r.get("rot90", False))
    va = make_loader(va_df, r["img_size"], False, 64, seed, min(2, workers))
    te = make_loader(te_df, r["img_size"], False, 64, seed, min(2, workers))

    corn = r.get("head", "ce") == "corn"
    model = build_model(key, K - 1 if corn else K, img_size=r["img_size"]).to(device)
    w = (class_weights(tr_df.label.astype(int).values) if r.get("class_weights", "inverse_frequency") != "none"
         else torch.ones(K)).to(device)                                   # "none" = every stage weighted equally
    to_lp = (lambda a: corn_log_probs(a)) if corn else (lambda a: a)   # saved "logits" are always class scores

    def crit(logits, y):
        if corn:
            return corn_loss(logits, y, w)
        """Class-weighted cross-entropy, normalised by the summed weights. For class-index targets this is
        exactly nn.CrossEntropyLoss(weight=w); soft (probability) targets use the same normalisation, so
        soft-label runs are on the same loss scale as ordinary runs."""
        t = y if y.ndim == 2 else torch.nn.functional.one_hot(y, K).float()
        wt = t * w[None, :]
        return -(wt * torch.log_softmax(logits, 1)).sum() / wt.sum()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=r["weight_decay"])
    steps = r["epochs"] * len(tr); warm = r["warmup_epochs"] * len(tr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=r["amp"] and device == "cuda")
    y_va = va_df.label.values.astype(int)

    hist, best, best_state = [], -1.0, None
    t_start = time.time()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for ep in range(r["epochs"]):
        t0 = time.time(); model.train(); tot = cor = 0; ls = 0.0
        for x, y in tr:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=r["amp"] and device == "cuda"):
                out = model(x); loss = crit(out.float(), y)   # y: class index, or K probabilities (soft label)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), r["grad_clip"])
            scaler.step(opt); scaler.update(); sched.step()
            hard = y.argmax(1) if y.ndim == 2 else y
            pred = (torch.sigmoid(out.float()).cumprod(1) > 0.5).sum(1) if corn else out.argmax(1)
            ls += loss.item() * len(y); cor += (pred == hard).sum().item(); tot += len(y)
        lv = to_lp(predict_logits(model, va, device, r["amp"]))
        m = metrics(y_va, decode(lv, r.get("head", "ce")))
        row = {"epoch": ep, "train_loss": ls / tot, "train_acc": cor / tot, **{f"val_{k}": v for k, v in m.items()},
               "sec": time.time() - t0}
        hist.append(row)
        if m["macro_f1"] > best:
            best = m["macro_f1"]; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        log(f"{tag} | ep {ep + 1:2d}/{r['epochs']} | loss {row['train_loss']:.3f} | train acc {row['train_acc']:.3f} | "
            f"val F1 {m['macro_f1']:.3f} | val MAE {m['mae']:.2f} | best {best:.3f} | {row['sec']:.0f}s")

    model.load_state_dict(best_state)
    if save_weights:
        torch.save(best_state, d / "best.pt")
    lv, lt = to_lp(predict_logits(model, va, device, r["amp"])), to_lp(predict_logits(model, te, device, r["amp"]))
    np.savez_compressed(d / "logits.npz", val=lv, test=lt, val_ids=va_df.image_id.to_numpy(dtype=str), test_ids=te_df.image_id.to_numpy(dtype=str))
    res = {"tag": tag, "model": key, "timm_id": MODELS[key][0], "family": MODELS[key][1], "lr": lr, "seed": seed,
           "recipe": r, "params_M": count_params(model) / 1e6, "history": hist,
           "best_epoch": int(max(hist, key=lambda h: h["val_macro_f1"])["epoch"]),
           "val": metrics(y_va, decode(lv, r.get("head", "ce"))), "train_time_s": time.time() - t_start,
           "peak_vram_GB": torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0,
           "n_train": len(tr_df), "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
           "train_stage_counts": tr_df.stage.value_counts().reindex(list(STAGES), fill_value=0).astype(int).tolist(),
           **(meta or {})}
    (d / "result.json").write_text(json.dumps(res, indent=1))
    del model, opt
    if device == "cuda":
        torch.cuda.empty_cache()
    return res


def predict_df(key, weights, df, img_size=224, head="ce", workers=2):
    """Class scores (log-probabilities for CORN, logits for CE) for any photos, from saved weights.
    Used for held-out people in group cross-validation and by the apps."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    corn = head == "corn"
    model = build_model(key, K - 1 if corn else K, pretrained=False, img_size=img_size).to(device)
    model.load_state_dict(torch.load(weights, map_location=device))
    loader = make_loader(df, img_size, False, 64, workers=workers, path_col="path" if "path" in df.columns else None)
    out = predict_logits(model, loader, device)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return corn_log_probs(out) if corn else out


def load_runs(runs_dir=None):
    """All finished runs as a list of result dicts (with logits attached)."""
    out = []
    for f in sorted(Path(runs_dir or RUNS).glob("*/result.json")):
        r = json.loads(f.read_text())
        z = np.load(f.parent / "logits.npz", allow_pickle=True)
        r["val_logits"], r["val_ids"] = z["val"], z["val_ids"]
        r["test_logits"], r["test_ids"] = z["test"], z["test_ids"]
        out.append(r)
    return out


@torch.no_grad()
def cpu_latency_ms(key, size=224, n=30, threads=4):
    """Batch-1 CPU inference time (model only), the number that matters for local/cloud hosting."""
    torch.set_num_threads(threads)
    model = build_model(key, pretrained=False).eval()
    x = torch.randn(1, 3, size, size)
    for _ in range(5):
        model(x)
    t = []
    for _ in range(n):
        t0 = time.perf_counter(); model(x); t.append(time.perf_counter() - t0)
    return float(np.median(t) * 1000)

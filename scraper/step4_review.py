"""
STEP 4: review each image and decide status, stage and view.

Your decisions follow the team's Group A rules:
  ACCEPT   you are confident of the stage and the image is usable
  REVIEW   usable but uncertain (stage unclear, overlay, or two photos in one)
  EXCLUDE  irrelevant, unusable collage, poor visibility, or a possible minor
The search query is hidden on purpose so it cannot bias your stage call.

Keys
  1-7      stage. Saves and moves on.
             ACCEPT if no flag is on. If a flag is on: REVIEW, stage kept only
             as "proposed" in notes (accepted_stage stays blank).
  u        flag: unsure of stage (toggle)               -> REVIEW, LABEL_UNCLEAR
  w        flag: text/label overlay (toggle)            -> REVIEW, OVERLAY
  g        flag: 2+ photos of the SAME person in one image (toggle)
                                                        -> REVIEW, COLLAGE
           (the team can split it into separate views later; we never crop here)
  n        cannot judge the stage at all                -> REVIEW, LABEL_UNCLEAR
  f t b l r o   view: FRONT TOP BACK LEFT RIGHT OTHER (pre-filled guess)
  x        EXCLUDE: IRRELEVANT          c   EXCLUDE: COLLAGE (different people / unusable)
  p        EXCLUDE: POOR_VISIBILITY     m   EXCLUDE: possible minor
  s        skip (not used as a candidate)
  SPACE    (only with --revisit) keep the current decision, go to next
  z        undo last         q   quit and save (run again to continue)

Usage
  python step4_review.py                  # new images that passed the pre-screen
  python step4_review.py --rejected       # rescue images the pre-screen rejected
  python step4_review.py --revisit        # go through everything you already decided
  python step4_review.py --revisit REVIEW # only the ones you marked REVIEW (or ACCEPT, EXCLUDE, SKIPPED)
  python step4_review.py --stage 6        # only images from stage-6 searches
  python step4_review.py --view TOP       # only images guessed as top view
"""
import argparse
import csv
import random
import time
from collections import defaultdict

import cv2
import numpy as np
from PIL import Image

import config as C

VIEW_KEYS = {"f": "FRONT", "t": "TOP", "b": "BACK", "l": "LEFT", "r": "RIGHT", "o": "OTHER"}
EXCLUDE_KEYS = {"x": ("IRRELEVANT", ""), "c": ("COLLAGE", ""), "p": ("POOR_VISIBILITY", ""),
                "m": ("IRRELEVANT", "possible minor")}
FIELDS = ["image_id", "status", "accepted_stage", "proposed_stage", "view",
          "reason_code", "notes", "reviewed_at", "reviewer"]
MAX_W, MAX_H = 1000, 760


def interleave(rows):
    """Mix search groups so you see a variety of stages, not 50 of one in a row."""
    groups = defaultdict(list)
    for r in sorted(rows, key=lambda r: r["image_id"]):
        groups[r["hint_stage"]].append(r)
    rng = random.Random(42)
    for g in groups.values():
        rng.shuffle(g)
    queue, lists = [], list(groups.values())
    while any(lists):
        for g in lists:
            if g:
                queue.append(g.pop())
    return queue


def load_queue(args, done):
    with open(C.FILTER_CSV, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if args.revisit is not None:
        rows = [r for r in rows if r["image_id"] in done and
                (args.revisit == "ALL" or done[r["image_id"]]["status"] == args.revisit)]
    else:
        want = "0" if args.rejected else "1"
        sent = set()  # images sent to friends in labelling packs: don't label them twice
        if C.ASSIGNED_CSV.exists() and not args.include_assigned:
            with open(C.ASSIGNED_CSV, encoding="utf-8") as f:
                sent = {r["image_id"] for r in csv.DictReader(f) if r["is_check"] == "0"}
        rows = [r for r in rows if r["keep"] == want and r["image_id"] not in done
                and r["image_id"] not in sent]
    if args.stage:
        rows = [r for r in rows if r["hint_stage"] == str(args.stage)]
    if args.view:
        rows = [r for r in rows if r["view_guess"] == args.view.upper()]
    if args.revisit is not None:  # revisit in the order you first reviewed them
        return sorted(rows, key=lambda r: int(done[r["image_id"]]["reviewed_at"]))
    return interleave(rows)


def progress(done):
    cand = [d for d in done.values() if d["status"] in ("ACCEPT", "REVIEW")]
    per = {s: sum(d["proposed_stage"] == str(s) for d in cand) for s in C.STAGE_TARGETS}
    top = sum(d["view"] == "TOP" for d in cand)
    stages = " ".join(f"S{s}:{per[s]}/{t}" for s, t in C.STAGE_TARGETS.items())
    return f"{stages}  TOP:{top}/{C.TOP_TARGET}  candidates:{len(cand)}/{C.TOTAL_TARGET}"


def describe(d):
    if not d:
        return ""
    stage = d["accepted_stage"] or (f"proposed {d['proposed_stage']}" if d["proposed_stage"] else "-")
    return f"NOW: {d['status']} stage {stage} {d['view']} {d['reason_code']}  (SPACE keeps)"


def load_bgr(path):
    with Image.open(path) as im:
        return cv2.cvtColor(np.array(im.convert("RGB")), cv2.COLOR_RGB2BGR)


def render(img, lines):
    h, w = img.shape[:2]
    s = min(MAX_W / w, MAX_H / h, 1.0)
    img = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))))
    width = max(img.shape[1], 960)
    canvas = np.zeros((img.shape[0], width, 3), np.uint8)
    canvas[:, :img.shape[1]] = img
    bar = np.full((26 * len(lines) + 10, width, 3), 30, np.uint8)
    for i, t in enumerate(lines):
        cv2.putText(bar, t, (10, 24 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, canvas])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int)
    ap.add_argument("--view")
    ap.add_argument("--rejected", action="store_true", help="review images the pre-screen rejected")
    ap.add_argument("--include-assigned", action="store_true",
                    help="also show images already sent to friends in packs")
    ap.add_argument("--revisit", nargs="?", const="ALL", type=str.upper,
                    choices=["ALL", "ACCEPT", "REVIEW", "EXCLUDE", "SKIPPED"],
                    help="go through images you already decided")
    args = ap.parse_args()

    done = {}
    if C.REVIEW_CSV.exists():
        with open(C.REVIEW_CSV, encoding="utf-8") as f:
            done = {r["image_id"]: r for r in csv.DictReader(f)}
    todo = load_queue(args, done)
    mode = "revisit" if args.revisit else ("rejected" if args.rejected else "new")
    print(f"{len(done)} already reviewed, {len(todo)} in this queue ({mode})")

    def save():
        with open(C.REVIEW_CSV, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, restval="")
            w.writeheader()
            w.writerows(done.values())

    win = "M4 review"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    history, i = [], 0  # history: (index, previous record or None)
    while i < len(todo):
        r = todo[i]
        try:
            img = load_bgr(C.ROOT / r["path"])
        except Exception:
            i += 1
            continue
        prev = done.get(r["image_id"])
        view = prev["view"] if prev and prev["view"] not in ("", "UNKNOWN") else r["view_guess"]
        unsure = overlay = multi = False
        msg, rec, undo, keep = "", None, False, False
        while rec is None and not (undo or keep):
            flags = ("UNSURE " if unsure else "") + ("OVERLAY " if overlay else "") + \
                    ("2-PHOTOS " if multi else "")
            extra = "  ! looks like an existing dataset image" if r.get("existing_match") else ""
            lines = [progress(done),
                     f"[{i + 1}/{len(todo)}] {mode}  view: {view}   flags: {flags or '-'}  {msg}{extra}",
                     "1-7 stage | u unsure | w overlay | g 2 photos same person | n can't judge | f t b l r o view",
                     "x irrelevant | c collage | p poor visibility | m minor | s skip | z undo | q quit"]
            if prev:
                lines.append(describe(prev))
            cv2.imshow(win, render(img, lines))
            k = cv2.waitKey(0) & 0xFF
            ch = chr(k) if k < 128 else ""
            base = {"image_id": r["image_id"], "view": view, "accepted_stage": "",
                    "proposed_stage": "", "notes": "", "reviewer": C.REVIEWER,
                    # keep the first review time so handover numbering does not change
                    "reviewed_at": prev["reviewed_at"] if prev else int(time.time())}
            if ch in VIEW_KEYS:
                view, msg = VIEW_KEYS[ch], ""
            elif ch == "u":
                unsure = not unsure
            elif ch == "w":
                overlay = not overlay
            elif ch == "g":
                multi = not multi
            elif ch and ch in "1234567":
                if view == "SIDE":
                    msg = "set view first: l or r"
                    continue
                base["proposed_stage"] = ch
                if unsure or overlay or multi:
                    codes = (["LABEL_UNCLEAR"] if unsure else []) + \
                            (["OVERLAY"] if overlay else []) + (["COLLAGE"] if multi else [])
                    note = f"M4 proposed stage {ch}"
                    if multi:
                        note += "; several photos of the same person in one image, split into views before training"
                    rec = {**base, "status": "REVIEW", "reason_code": ";".join(codes), "notes": note}
                else:
                    rec = {**base, "status": "ACCEPT", "accepted_stage": ch, "reason_code": "OK",
                           "notes": "Stage assigned by M4 visual review"}
            elif ch == "n":
                if view == "SIDE":
                    msg = "set view first: l or r"
                    continue
                codes = ["LABEL_UNCLEAR"] + (["OVERLAY"] if overlay else []) + (["COLLAGE"] if multi else [])
                rec = {**base, "status": "REVIEW", "reason_code": ";".join(codes),
                       "notes": "M4 could not judge stage"}
            elif ch in EXCLUDE_KEYS:
                code, note = EXCLUDE_KEYS[ch]
                rec = {**base, "status": "EXCLUDE", "reason_code": code,
                       "view": "UNKNOWN" if view == "SIDE" else view, "notes": note}
            elif ch == "s":
                rec = {**base, "status": "SKIPPED", "reason_code": "", "notes": ""}
            elif ch == " " and prev:
                keep = True
            elif ch == "z" and history:
                undo = True
            elif ch == "q":
                save()
                cv2.destroyAllWindows()
                print(progress(done))
                return
        if undo:
            i, old = history.pop()
            if old is None:
                done.pop(todo[i]["image_id"], None)
            else:
                done[todo[i]["image_id"]] = old
            continue
        history.append((i, prev))
        if rec is not None:
            done[r["image_id"]] = rec
        i += 1
        if i % 10 == 0:
            save()
    save()
    cv2.destroyAllWindows()
    print("Queue finished.", progress(done))


if __name__ == "__main__":
    main()

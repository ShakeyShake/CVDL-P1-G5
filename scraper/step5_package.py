"""
STEP 5: build the M4 handover exactly in the team's format.

Output (data/handover/):
  M4/real/M4_000001.jpg ...  original bytes, original format, never resized
  M4_metadata.csv            shared 12 columns, one row per image, sorted by relative_path
  M4_provenance.csv          origin, source page, label evidence, licence/terms, date checked
  M4_summary.md              counts, stage/view table, storage, issues, checks done/not done

Only images you reviewed in step 4 are candidates. SKIPPED images are left out.
Re-running rebuilds the handover from scratch, so numbering stays stable as
long as M4_review.csv is unchanged.
"""
import csv
import datetime as dt
import shutil
from collections import Counter

from PIL import Image

import config as C

META_COLS = ["batch_id", "relative_path", "source_dataset", "source_url", "original_label",
             "accepted_stage", "view", "person_id", "status", "reason_code", "duplicate_of", "notes"]
PROV_COLS = ["batch_id", "relative_path", "data_origin", "source_name", "source_page_url",
             "image_url", "search_query", "page_title", "label_evidence", "license", "license_url",
             "terms_url", "usage_restrictions", "collected_date", "date_checked", "reviewer"]
SOURCE_NAMES = {"bing": "Bing Images web search", "baidu": "Baidu Images web search",
                "google": "Google Images web search", "openverse": "Openverse (Creative Commons)"}
VIEWS = ["FRONT", "TOP", "BACK", "LEFT", "RIGHT", "OTHER", "UNKNOWN"]


def read(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    today = dt.date.today().isoformat()
    meta = {r["image_id"]: r for r in read(C.FILTER_CSV)}
    reviews = [r for r in read(C.REVIEW_CSV) if r["status"] != "SKIPPED"]
    reviews.sort(key=lambda r: int(r["reviewed_at"]))  # stable numbering = review order

    shutil.rmtree(C.HANDOVER, ignore_errors=True)
    img_dir = C.HANDOVER / C.BATCH_ID / "real"
    img_dir.mkdir(parents=True)

    meta_rows, prov_rows, problems = [], [], []
    for n, rv in enumerate(reviews, 1):
        m = meta[rv["image_id"]]
        src = C.ROOT / m["path"]
        ext = m.get("format") or src.suffix.lstrip(".").lower() or "jpg"
        rel = f"{C.BATCH_ID}/real/{C.BATCH_ID}_{n:06d}.{ext}"
        shutil.copy2(src, C.HANDOVER / rel)  # byte-for-byte copy, no re-encoding

        status, codes = rv["status"], [c for c in rv["reason_code"].split(";") if c]
        notes = [rv["notes"]] if rv["notes"] else []
        dup = ""
        if m.get("existing_match"):
            dup = m["existing_match"]
            if status == "ACCEPT":
                status = "REVIEW"
                codes = [c for c in codes if c != "OK"]
                notes = [f"M4 proposed stage {rv['proposed_stage']}"]
            codes.append("DUPLICATE_POSSIBLE")
            notes.append("near-duplicate of existing dataset image (path relative to existing dataset root)")
        meta_rows.append({
            "batch_id": C.BATCH_ID, "relative_path": rel,
            "source_dataset": SOURCE_NAMES.get(m["source"], m["source"]),
            "source_url": m["page_url"] or m["image_url"],
            "original_label": "",  # web pages carry no verified Norwood label
            # team convention (Wynn's sheets, gallery grouping): REVIEW rows carry the
            # proposed stage too. Only status == ACCEPT counts as a confirmed label.
            "accepted_stage": (rv["accepted_stage"] if status == "ACCEPT" else
                               rv["proposed_stage"] if status == "REVIEW" else ""),
            "view": rv["view"] if rv["view"] in VIEWS else "UNKNOWN",
            "person_id": "", "status": status, "reason_code": ";".join(codes) or "OK",
            "duplicate_of": dup, "notes": "; ".join(notes),
        })
        is_web = m["source"] != "openverse"
        who = rv.get("reviewer") or C.REVIEWER
        prov_rows.append({
            "batch_id": C.BATCH_ID, "relative_path": rel, "data_origin": "REAL",
            "source_name": SOURCE_NAMES.get(m["source"], m["source"]),
            "source_page_url": m["page_url"], "image_url": m["image_url"],
            "search_query": m["query"], "page_title": m["page_title"],
            "label_evidence": ("No source label. Search query is not a label. "
                               + (f"Visual review by {who}: stage {rv['proposed_stage']}."
                                  if rv["proposed_stage"] else f"Visual review by {who}: no stage.")),
            "license": m["license"], "license_url": m["license_url"],
            "terms_url": C.TERMS_URLS.get(m["source"], ""),
            "usage_restrictions": C.WEB_RESTRICTIONS if is_web else
                f"Follow {m['license']} terms; credit creator '{m['creator']}' if displayed",
            "collected_date": m["collected_date"], "date_checked": today,
            "reviewer": who,
        })
        try:  # integration rule: every recorded path must open the correct image
            with Image.open(C.HANDOVER / rel) as im:
                im.verify()
        except Exception:
            problems.append(rel)

    meta_rows.sort(key=lambda r: r["relative_path"])
    prov_rows.sort(key=lambda r: r["relative_path"])
    for name, cols, rows in [("metadata", META_COLS, meta_rows), ("provenance", PROV_COLS, prov_rows)]:
        with open(C.HANDOVER / f"{C.BATCH_ID}_{name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)

    write_summary(meta_rows, reviews, problems, today)
    write_xlsx(meta_rows)
    print(f"Handover built in {C.HANDOVER}")


def write_xlsx(rows):
    """Same 12 columns as M4_metadata.csv, laid out like the team's shared Excel tabs
    (header in row 1, summary block in column O), ready to copy in as a new tab."""
    try:
        import openpyxl
        from openpyxl.styles import Font
    except ImportError:
        print("openpyxl not installed, skipped M4_metadata.xlsx (pip install openpyxl)")
        return
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = C.BATCH_ID
    ws.append(META_COLS)
    for r in rows:
        ws.append([int(r[c]) if c == "accepted_stage" and r[c].isdigit() else (r[c] or None)
                   for c in META_COLS])
    for col, width in zip("ABCDEFGHIJKL", [9, 26, 24, 45, 13, 14, 9, 10, 10, 22, 26, 60]):
        ws.column_dimensions[col].width = width
    ws.freeze_panes = "A2"

    by = lambda s, st: sum(r["accepted_stage"] == s and r["status"] == st for r in rows)
    st = Counter(r["status"] for r in rows)
    ai = [r["status"] for r in rows if "AI pre-label" in r["notes"]]
    side = [("Dataset used: Bing and Baidu image search, scraped and pre-screened by the M4 pipeline", None),
            ("Final numbers:", None)]
    side += [(None, f"Stage {s}: {by(s, 'ACCEPT')} accept, {by(s, 'REVIEW')} review") for s in "1234567"]
    side += [(None, None), ("Total:", f"{st['ACCEPT']} accept"),
             (None, f"{st['REVIEW']} review ({sum(r['status'] == 'REVIEW' and not r['accepted_stage'] for r in rows)} with no stage)"),
             (None, f"{st['EXCLUDE']} exclude"), (None, f"{len(rows)} images"), (None, None),
             ("Notes:", f"{len(ai)} rows are AI pre-labels ({ai.count('REVIEW')} review, "
                        f"{ai.count('EXCLUDE')} exclude, none accepted). A person must check them in the gallery."),
             (None, "Only status ACCEPT counts as a confirmed label.")]
    for i, (o, p) in enumerate(side, 1):
        if o:
            ws.cell(i, 15, o)
        if p:
            ws.cell(i, 16, p)
    for c in ws[1][:12]:
        c.font = Font(bold=True)
    wb.save(C.HANDOVER / f"{C.BATCH_ID}_metadata.xlsx")


def write_summary(rows, reviews, problems, today):
    st = Counter(r["status"] for r in rows)
    total = len(rows)
    acc = [r for r in rows if r["status"] == "ACCEPT"]
    proposed = Counter(rv["proposed_stage"] for rv in reviews
                       if rv["status"] in ("ACCEPT", "REVIEW") and rv["proposed_stage"])
    top = sum(r["view"] == "TOP" for r in rows if r["status"] != "EXCLUDE")
    storage = sum(p.stat().st_size for p in (C.HANDOVER / C.BATCH_ID).rglob("*") if p.is_file())
    n_raw = len(read(C.MANIFEST)) if C.MANIFEST.exists() else 0
    n_dedup = len(read(C.DEDUP_CSV))
    filt = read(C.FILTER_CSV)
    n_kept = sum(r["keep"] == "1" for r in filt)
    n_skipped = len(read(C.REVIEW_CSV)) - len(reviews)
    srcs = Counter(r["source_dataset"] for r in rows)
    by_reviewer = Counter(rv.get("reviewer") or C.REVIEWER for rv in reviews)
    reasons = Counter(c for r in rows if r["status"] != "ACCEPT" for c in r["reason_code"].split(";"))

    L = [f"# {C.BATCH_ID} summary (real-image collection)", "",
         f"Reviewer: {C.REVIEWER}. Generated {today}.", "",
         "## Dataset and label-mapping findings",
         "- Sources: " + ", ".join(f"{k} ({v})" for k, v in srcs.items()) + ".",
         "- No source provides a verified Norwood label. Search queries were used only to find "
         "images and are not recorded as labels.",
         "- `accepted_stage` comes from one reviewer per image comparing it with the "
         "Hamilton-Norwood chart: " + ", ".join(f"{k} {v}" for k, v in by_reviewer.items()) +
         " images (see `reviewer` in provenance). Helpers' agreement was checked on images M4 had "
         "already labelled. Uncertain calls and all AI pre-labels are REVIEW: their proposed stage is "
         "in `accepted_stage` but only ACCEPT rows are confirmed labels.",
         "- No person IDs: scraped images come from unrelated pages, so `person_id` is blank.", "",
         "## Counts",
         f"- Pipeline: {n_raw} downloaded, {n_dedup} after removing broken/tiny/near-duplicate "
         f"files, {n_kept} passed the automatic pre-screen, {len(reviews)} reviewed as candidates, "
         f"{n_skipped} skipped.",
         f"- Total image files: {total}. ACCEPT {st['ACCEPT']}, REVIEW {st['REVIEW']}, "
         f"EXCLUDE {st['EXCLUDE']}. Check: {st['ACCEPT'] + st['REVIEW'] + st['EXCLUDE']} = {total} "
         f"({'OK' if st['ACCEPT'] + st['REVIEW'] + st['EXCLUDE'] == total else 'MISMATCH'}).",
         f"- Non-ACCEPT reason codes: " + (", ".join(f"{k} {v}" for k, v in reasons.items()) or "none") + ".",
         "", "## Accepted counts by stage and view", "",
         "| Stage | " + " | ".join(VIEWS[:6]) + " | Total |",
         "|---|" + "---|" * 7]
    for s in "1234567":
        c = [sum(r["accepted_stage"] == s and r["view"] == v for r in acc) for v in VIEWS[:6]]
        L.append(f"| {s} | " + " | ".join(map(str, c)) + f" | {sum(c)} |")
    L += ["", "## Against the Week 8 target (ACCEPT + REVIEW candidates, by M4 proposed stage)", "",
          "| Stage | Target | Candidates | Gap |", "|---|---|---|---|"]
    for s, t in C.STAGE_TARGETS.items():
        got = proposed[str(s)]
        L.append(f"| {s} | {t} | {got} | {max(0, t - got)} |")
    L += [f"| TOP/crown views | {C.TOP_TARGET} | {top} | {max(0, C.TOP_TARGET - top)} |", "",
          f"Storage used: {storage / 1e6:.1f} MB.", "",
          "## Unresolved issues for group review",
          "- Labels are single-reviewer. A Group A member should spot-check ACCEPT images and settle REVIEW cases.",
          "- Web-search images (Bing/Baidu) have unknown licences. Use for internal training only; do not "
          "publish or show them without permission. Openverse images carry CC licences (see provenance).",
          "- The same person may appear in several images from different pages. This cannot be detected "
          "without person IDs, so keep scraped images out of validation/test or split by source page.",
          "- Ethnicity was not recorded or guessed. Non-English queries were used to widen coverage, "
          "but the actual mix is unknown.",
          "- Global duplicate check against other members' batches still needs to be run after merging."]
    if problems:
        L.append(f"- {len(problems)} files failed to open after copying: " + ", ".join(problems))
    L += ["", "## Checks performed",
          "- Broken, corrupt and tiny (< %d px) files removed before review." % C.MIN_SIDE_PX,
          "- Near-duplicates within this batch removed (perceptual hash, distance <= %d)." % C.HASH_DISTANCE,
          "- Automatic CLIP pre-screen for irrelevant images (used only to shortlist, not as a label).",
          "- Every candidate reviewed by eye for stage, view, usability and overlays.",
          "- Every recorded path re-opened after copying.",
          "- ACCEPT + REVIEW + EXCLUDE equals total file count.",
          "", "## Checks not performed",
          "- Second-reviewer label check.",
          "- Duplicate check against other members' batches (only against the existing dataset if "
          "step 2 was run with --existing).",
          "- Per-image licence verification beyond recording source and terms."]
    (C.HANDOVER / f"{C.BATCH_ID}_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

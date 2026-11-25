# M4 real-image collection (Week 8)

Builds Shi Qi's M4 handover in the team's shared format: `M4/real/`, `M4_metadata.csv`, `M4_provenance.csv`, `M4_summary.md`.

Target: 100 candidates. 40 Stage 1, about 10 each for Stages 2 to 7, at least 30 top/crown.

## Steps

| Step | Script | Why it exists | Output |
|---|---|---|---|
| 1. Collect | `step1_collect.py` | Download images and record the source page, licence and query | `data/raw/`, `data/manifest.csv` |
| 2. Dedupe | `step2_dedupe.py` | The same photo turns up on many sites. Also flags overlaps with the existing dataset | `data/dedup.csv` |
| 3. Pre-screen | `step3_filter.py` | Drops charts, cartoons and ads before you look, and guesses the view. Only shortlists, never labels | `data/filtered.csv`, `data/rejected/` |
| 4. Review | `step4_review.py` | You set status, stage and view by eye, following Group A rules. Shows live progress against the targets | `data/M4_review.csv` |
| 5. Package | `step5_package.py` | Writes the handover in the exact team format and checks counts | `data/handover/` |

## Setup (Windows, once)

```bat
python -m venv C:\venvs\cvdl
C:\venvs\cvdl\Scripts\activate
cd "<this folder>"
pip install -r requirements.txt
```

## Run

```bat
:: Plan step 2: pilot (1 query, 1 suffix, 1 source, 20 images)
python step1_collect.py --pilot
python step2_dedupe.py
:: first step3 run downloads the CLIP model, about 600 MB
python step3_filter.py
:: check the pilot looks sensible, then press q
python step4_review.py

:: Plan step 4: full collection (already-downloaded queries are skipped)
python step1_collect.py
python step2_dedupe.py
python step3_filter.py
:: press q once the progress bar hits the targets
python step4_review.py

:: Top up a short stage or view
python step1_collect.py --stage 6 --max 80
python step2_dedupe.py
python step3_filter.py
python step4_review.py --stage 6
python step4_review.py --view TOP

:: Plan step 5 and 6: build the handover
python step5_package.py
```

Submit the whole `data/handover/` folder.

## Hitting the targets

Run `python status.py` at any time. It shows, per stage, how many candidates you have, the gap, how many downloaded images are still unreviewed, and the next command to run.

`python step1_collect.py --stage 6 --max 80` downloads MORE for stage 6: searches that already have fewer than 80 images continue further down the results. Always follow a download with steps 2, 3 and 4.

Step 2 automatically checks against the team repo's `data\images` if the repo folder sits next to `norwood_scraper` (as in `CVDL_Project`). Otherwise pass `--existing "<folder>"`.

## Getting friends to help label

Friends need only a web browser. No Python, Git or GitHub account.

| Who | Does |
|---|---|
| You | `python make_packs.py --names alice bob --per 60` makes `packs/label_pack_<name>.zip` for each friend |
| You | Send each friend their zip (Telegram, OneDrive, email) |
| Friend | Unzip, double-click `label.html`, click "Choose pack folder", pick the unzipped folder, label with the same keys, click "Download labels", send back `labels_<name>.csv` |
| You | Drop the CSVs into the `labels_in` folder, run `python import_labels.py`, then `python status.py` |

- Images sent to a friend are hidden from your own `step4_review.py` queue so nobody labels them twice (`--include-assigned` shows them anyway).
- Each pack hides a few images you already ACCEPTED. `import_labels.py` prints how often each friend agrees with you. If agreement is poor, `python import_labels.py --demote NAME` turns that friend's ACCEPTs into REVIEW.
- Your own decisions are never overwritten. Every image records who labelled it (`reviewer` column, carried into `M4_provenance.csv`).
- Labelling progress is saved in the friend's browser. If they switch computers, "Load saved labels CSV" resumes from a downloaded file.
- Ask friends to delete the pack after sending labels back: the images are for this project only.

## AI pre-labels

The team agreed to AI-label first, then check by hand in the gallery. `labels_in/ai_labels.csv` holds AI pre-labels for the 422 pre-screened images that were not yet reviewed.

1. `python import_labels.py` adds them with reviewer `ai (claude)`. Your own decisions are never overwritten.
2. `python step5_package.py` builds the handover. It also writes `M4_metadata.xlsx`, laid out like the team's Excel tabs, to copy in as a new tab.
3. AI rows are never ACCEPT: they are REVIEW (stage in `accepted_stage`, confidence in `notes`) or EXCLUDE. Check them in the gallery before training.

## Combining every batch and checking in the gallery

`build_combined.py` joins every member's batch into one folder, gives each image an ID such as `M2_03-0457`, and finds copies of the same photo across batches.

| Step | Who | Command or action |
|---|---|---|
| 1. Build M4 | You | `python import_labels.py`, then `python step5_package.py` |
| 2. Combine | You | `python build_combined.py --excel "<files>\CVDL - BALD1NOV.xlsx" --out "<somewhere outside Git>\combined_dataset"`. The zips are read from the Excel file's folder (`--zips` to change). |
| 3. Share | You | Zip `combined_dataset` and send it (OneDrive or Google Drive) |
| 4. Check | Everyone | Unzip, double-click `gallery.html`, choose the `combined_dataset` folder, load `combined_labels.csv`, type your name, check, click "Download checked CSV" |
| 5. Merge checks | You | `python apply_checks.py "<path>\combined_dataset" checked_labels_*.csv`, then read `apply_report.txt` |

What the build writes into `combined_dataset`:

| File | What it is |
|---|---|
| `<batch>/...` | every image at its `relative_path`, original bytes. Zips with a different folder layout (`M1_D01_by_person`) are matched by file name |
| `combined_labels.csv` / `.xlsx` | `image_id` + the 12 team columns + `hair_type` + `dup_group` |
| `combine_report.txt` | counts per batch, rows with no image file, duplicate groups, auto-fixes |
| `gallery.html` | the checking page |

- IDs never change. Re-running the build on the same `--out` keeps old IDs and numbers new images after them.
- `dup_group` (such as `D0012`) marks images that are the same photo, across batches. It is a hint, not a label. Group the gallery by "duplicate group" to decide which copy to keep. Two ACCEPT copies of one photo can end up in both training and test.
- Stages are 1-7 plus `3V` (Norwood 3 vertex). "3 vertex" or "3v" in the Excel becomes `3V`. Other non-numeric stages ("4 or 5", "cant tell") are moved into notes as "proposed: ..." and the row becomes REVIEW.
- `hair_type` is STRAIGHT, WAVY, CURLY, COILY or UNKNOWN (can't tell, for example shaved or blurry). Blank means not done yet. It is set in the gallery.
- Once anyone's checks have been merged, `build_combined.py` refuses to rebuild (that would throw the checks away). Use `apply_checks.py` from then on.

Gallery keys: click an image, press a hair type key first (`s` straight, `w` wavy, `c` curly, `k` coily, `n` can't tell; it stays on the image), then `Enter` (looks right: a REVIEW row with a stage, such as an AI pre-label, becomes ACCEPT) or `1`-`7` / `v` (set stage, `v` = 3 vertex), which moves to the next image. Also `u` (unsure), `x` / `p` (exclude), `f t b l r o` (view). `Ctrl`/`Shift`-click to apply one key to many images. `Space` enlarges. Type an ID in the search box to jump to it. Every touched row gets "checked by NAME" in notes.

`apply_checks.py` copies only what each person changed. If two people who checked the same image disagree, that cell is left alone and listed as a clash.

Split the checking by stage (one person per stage or two) so it goes quickly.

## Review keys (step 4)

| Key | Result |
|---|---|
| `1`-`7` | Stage. ACCEPT if no flag is on |
| `u` then `1`-`7` | Unsure: REVIEW, LABEL_UNCLEAR, your stage goes in notes only |
| `w` then `1`-`7` | Text or label printed on the image: REVIEW, OVERLAY |
| `g` then `1`-`7` | Two or more photos of the same person in one image: REVIEW, COLLAGE (team splits it later) |
| `n` | Can't judge the stage: REVIEW, LABEL_UNCLEAR |
| `f t b l r o` | View: FRONT TOP BACK LEFT RIGHT OTHER. SIDE guesses must be set to `l` or `r` |
| `x` / `c` / `p` / `m` | EXCLUDE: irrelevant / collage / poor visibility / possible minor |
| `s` | Skip (not counted as a candidate) |
| `SPACE` | With `--revisit`: keep the current decision |
| `z` / `q` | Undo / save and quit |

Extra modes: `--rejected` reviews images the pre-screen rejected (to rescue good ones). `--revisit` goes back through images you already decided (`--revisit REVIEW` for just one status). `data/rejected/` is only a copy for skimming; originals always stay in `data/raw/`.

The search query is hidden while you review so it can't bias your stage call. Keep the Hamilton-Norwood chart open next to you.

## Rules this follows (from the team plan)

- Original files are copied byte for byte. Nothing is resized, cropped or re-encoded.
- `original_label` is blank: web pages carry no verified Norwood label. Search terms are never written as labels.
- Only `status == ACCEPT` is a confirmed label. REVIEW rows (unsure calls, AI pre-labels) carry their proposed stage in `accepted_stage`, the same way the team's shared Excel does, so the gallery can group them by stage.
- `person_id` is blank: scraped images come from unrelated pages.
- No train/validation/test splits are made.
- Near-duplicates of the existing dataset are kept but marked REVIEW + DUPLICATE_POSSIBLE with `duplicate_of`.

## Licence and sharing

- Bing/Baidu images have unknown licences. They are recorded as internal training use only, under the Singapore Copyright Act 2021 computational data analysis exception. Don't publish them on the poster or GitHub. Use Openverse (Creative Commons) images, with credit, if you need pictures to show.
- Openverse's terms say it doesn't verify licences itself, so spot-check the licence on the source page for any image you display.
- `data/` is in `.gitignore`. Never commit images.

## For teammates

**Running the scraper yourself:** from this folder, `python -m venv .venv`, then `.venv\Scripts\python -m pip install -r requirements.txt`, then follow "Run" above. Change `BATCH_ID` and `REVIEWER` in `config.py` first so batches don't clash.

**Using the M4 handover** (shared separately, never in Git):

1. Unzip it into your shared collection root so the paths in `M4_metadata.csv` (`M4/real/M4_000001.jpg`) open from that root, next to the other batches (`M1_D01/...`, `M5/...`).
2. `M4_metadata.csv` uses the same 12 columns as every other batch, so batches combine by stacking the CSVs (for example `pandas.concat`).
3. Train or evaluate only on `status == ACCEPT` rows. REVIEW rows need a person's decision first: their proposed stage is in `accepted_stage`. COLLAGE rows must be split into single views before use.
4. Run the global duplicate check across all batches after combining.
5. Bing/Baidu images have unknown licences: internal training only, never on the poster, slides or GitHub. Openverse rows carry Creative Commons licences in `M4_provenance.csv`.

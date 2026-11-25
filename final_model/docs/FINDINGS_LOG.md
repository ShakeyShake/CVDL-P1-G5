# Norwood-stage classifier — findings log (final-model work)

Running record of everything checked and found while building the final model, with the evidence behind each point.
Written so it can be copied into the report and shared with the team. Numbers are on the **frozen handover split**
(`split_manifest.csv`, dataset `reviewed_v2_prepared_001/split_001`: TRAIN 980 / VALIDATION 209 / TEST 210),
**VALIDATION only**. TEST is still sealed.

Last updated: 2026-11-21 (final TEST evaluation done, §5g). **Section 9 walks through every step critically.**

---

## 1. Data checks

| # | Finding | Evidence | Consequence |
|---|---|---|---|
| D1 | All 1,399 split photos are present and **byte-identical** to the hashes recorded in the manifest. | SHA-256 check of every file (Phase 1, notebook 1 / data check). | The local data matches what the baselines used. |
| D2 | The handover manifest only fails its hash check because of **line endings** (LF vs CRLF). Restoring CRLF reproduces the recorded hash exactly. | `restore_handover_line_endings()` in `cvdl_lib.py`. | Split content unchanged; no one should "update the hash" to make it load. |
| D3 | All 1,399 photos are `UNRESOLVED_EXIF_ONLY` (automatic orientation is disabled in the handover). | `outputs/cache_index.csv`. | Some photos may be sideways; applies equally to every model. Known handover limitation. |
| D4 | **Source shortcut risk:** 153 of 170 stage-1 photos come from M4 (web scrape); 3 vertex is mostly TOP view (46/78); stages 1–2 are mostly FRONT. | Notebook 1, source × stage and view × stage tables. | A model could learn source/angle instead of hair loss, so it was tested (D5). |
| D5 | A model that sees **only the source dataset and view (no pixels)** scores val macro-F1 **0.271**; always guessing the commonest stage scores **0.038**. | `outputs/shortcut_baselines.csv`. | Every fine-tuned model (0.40–0.56) clearly beats the shortcut, so the models read the scalp. Per-source accuracy shows no source that is suspiciously easy. |
| D6 | **Near-duplicates across splits:** 7 flagged pairs; on inspection only **2 are real**: M2_03-1285 (VAL) = M3_D03-1090 (TRAIN), the same photo mirrored; M1_D02-0150 (VAL) / M1_D02-0176 (TRAIN), the same man in 2018 and 2021. | dHash incl. mirror, ≤ 6 bits; `outputs/near_duplicates_across_splits.csv` + visual check. | 1–2 leaked photos out of 419: negligible; mention as a limitation. |
| D7 | **Validation and test contain no person with more than one photo**: all 192 multi-photo groups ended up in TRAIN. Only **53 people have 2+ views** (142 photos), only 10 have 4–5 views. | Group counts from the manifest. | Multi-view fusion cannot be evaluated on the frozen VAL/TEST; it needs group cross-validation inside TRAIN (or a team re-split). |
| D8 | 905 photos have no person ID, so unrecorded person overlap between splits cannot be fully ruled out. | Handover `split_summary.json`. | Limitation (also stated in the handover). |
| D9 | **Many photos are sideways or upside down.** In a random sample of 48 photos, about 6 (≈ 12%, roughly 170 in the dataset) are rotated 90° or 180°. In 5 of 10 sampled conflict pairs at least one copy was rotated. | Visual check (Phase 3 notebook 8, Part C; conflict sheets). | Fix candidates: run the handover's orientation checker, correct manually, or train with 90°/180° rotations so the model doesn't care. To be tested. |
| D10 | Many M3_D03 copies are **mirrored or rotated augmentations** of M2_03 photos but keep the same view label (a mirrored LEFT is really a RIGHT). | Conflict picture sheets. | Matters for view-aware fusion; another reason to keep only one copy (prefer_source). |
| D11 | Several stage-1 / early-stage photos from the web scrape (M4) are **studio or stock portraits**, some possibly AI-generated, unlike the phone photos elsewhere. | Orientation sample (e.g. O34, O35, O38, O39). | Style shortcut risk for stage 1 (see D4); per-source accuracy did not show it, but worth noting. |
| D12 | One sampled TOP photo (O15 in notebook 8's fixed sample) looks like an egg-shaped object rather than a head; needs a check. | Visual check. | Possible irrelevant image to EXCLUDE. |

## 2. Label quality (the main performance ceiling)

| # | Finding | Evidence | Consequence |
|---|---|---|---|
| L1 | **99 groups (207 photos, 15% of the dataset, all in TRAIN)** contain the same person or picture with **different stage labels**. 79 of them are two photos from the **same view**, almost certainly the same picture. | `Phase 2 - synthetic data/outputs/label_conflicts.csv` (notebook 6). | The model is trained on contradictions; no model can be more consistent than its labels. |
| L2 | The most common clashes are **6 vs 7 (37 groups)** and **2 vs 3 (12)**, the same pairs the models confuse most. | Notebook 6 table. | Explains much of the remaining error. |
| L3 | **86 of the 99 groups are the same Roboflow photo in two batches:** **M2_03** = Roboflow "hair-loss v1" (`universe.roboflow.com/uze/hair-loss-nq8hh`), stage from the dataset's own `LEVEL_2…LEVEL_7` labels (prepared by M2); **M3_D03** = Roboflow "hair loss Computer Vision Model" (`universe.roboflow.com/project-gpxkn/hair-loss-tpmzv`), which has **no Norwood labels**, only C/M/U/V hairline-shape tags. Its stages were typed in by hand by a team member (notes: "accepted_stage entered from user manual annotation, not a verified source label"; M3 batches were assigned to Jia Shin in the planning doc). | Identical filename stems (e.g. `22-Right_jpg.rf.…`) in both batches; `combined_labels.csv` notes; combine report: 370 duplicate groups span M2_03 + M3_D03. | The hand-entered label is usually **one stage higher** than the M2_03 label (e.g. 6 → 7). |
| L4 | The hand-entered M3_D03 stages follow the C/M/U/V tags very closely (102 of 110 "U" → stage 7; "M" → stages 1–3). The planning doc says **not** to convert C/M/U/V tags into Norwood stages. | Cross-table of `original_label` vs `accepted_stage` for M3_D03 ACCEPT photos. | **Ask the team (Jia Shin)** whether the stages were judged by eye or derived from the tags. |
| L5 | In the frozen split, **179 of 457 M2_03 photos have a stage different from the dataset's own `LEVEL_n` label**, mostly one stage higher (LEVEL_5 → 6: 35; LEVEL_3 → 3 vertex: 26; LEVEL_2 → 3: 25; LEVEL_4 → 3: 21, → 5: 16). Earlier notes on these rows say "need confirmation". | Manifest stage vs `combined_labels.csv` `original_label`. | **Ask the team to confirm** these were deliberate corrections in the label review (reviewed_v2). They affect VAL/TEST too, so they are not changed in any experiment. |
| L5b | A visual check of 10 changed photos suggests the review mostly labelled **what each photo shows**: e.g. a FRONT photo with LEVEL_4 became 3 (crown not visible); a TOP photo with crown thinning became 3 vertex instead of LEVEL_3. A few look doubtful (a man in glasses LEVEL_4 → 6 looks like 3–4; two TOP photos of the same man became 4 and 3 vertex). | Picture sheets; Phase 3 notebook 8, Part B. | Labels are per photo, not per person, which supports view-aware fusion. Confirmed in our own review: team labels are kept as the reference. |
| L6 | Even so, **91% of predictions are within one stage** (best model), with QWK 0.89. Exact-stage errors are mostly near misses: 60% exact, 30% off by one, 9% off by two or more. | ConvNeXt-Tiny, 3 seeds, validation. | Report within-one-stage accuracy and QWK next to macro-F1; consider a "stage X (likely X–X+1)" output in the app. |

## 3. Review of the team's earlier comparisons

| # | Finding | Consequence |
|---|---|---|
| R1 | Differences between the earlier baselines (ResNet-18 0.52–0.54, ResNet-18+CORN 0.56, DeiT 0.54 on validation) were within run-to-run noise (about ±0.03 with 209 validation photos, 12 photos of 3 vertex). | Phase 1 re-ran everything with 3 seeds and confidence intervals. |
| R2 | Test results were printed for every experiment in all three notebooks, which turns TEST into a second validation set. | From Phase 1 on, TEST is sealed until the final model is chosen. |
| R3 | Belle's notebook ends with a **second, different split** (balanced 120/120 + synthetic). It is not comparable with the frozen split. | All work uses the frozen handover split. |
| R4 | The CORAL CNN (79k parameters, from scratch, no batch norm) never learned (train accuracy 18%). It does **not** show that ordinal methods fail; Wynn's ResNet-18 + CORN is the valid ordinal test (it reduced MAE). | CORN on the best backbone is part of Phase 3. |
| R5 | Earlier comparisons changed several things at once (pipeline, learning rate, seeds; "strong augmentation" also changed weight decay and label smoothing); DeiT used the ResNet learning rate. | Phase 1 used one recipe and gave each model its own best learning rate (3-point grid). |
| R6 | Masked input (MediaPipe hair/scalp masks) scored lower than plain images (0.484 vs 0.539, 1 seed), and real and synthetic mask statistics disagree (synthetic stage-1 scalp fraction 0.09 vs real 0.30). | Plain RGB input kept. |

## 4. Phase 1: fair model comparison (`Phase 1 - model comparison/`)

Same split, same handover preprocessing and augmentation (±10° rotation, brightness/contrast 0.9–1.1, applied
before fit-and-pad), class-weighted cross-entropy, AdamW, 1 warm-up epoch + cosine, 20 epochs, batch 32, mixed
precision, best epoch by validation macro-F1. Each model tried learning rates 3e-4 / 1e-4 / 3e-5 (seed 42), then
2 more seeds at its best rate. RTX 2060 SUPER (8 GB), about 2–3 min per run.

| Model | LR | Val macro-F1 (3 seeds) | 95% CI | MAE | QWK | Within ±1 | CPU ms* | Params |
|---|---|---|---|---|---|---|---|---|
| **ConvNeXt-Tiny** | 3e-4 | **0.559 ± 0.017** | 0.50–0.61 | **0.59** | **0.89** | 0.91 | 62 | 27.8M |
| DeiT-Small | 1e-4 | 0.548 ± 0.022 | 0.48–0.60 | 0.64 | 0.88 | 0.89 | 47 | 21.7M |
| Swin-T | 3e-4 | 0.534 ± 0.027 | 0.47–0.59 | 0.64 | 0.89 | 0.88 | 65 | 27.5M |
| ResNet-50 | 3e-4 | 0.527 ± 0.021 | 0.46–0.58 | 0.74 | 0.84 | 0.86 | 55 | 23.5M |
| ResNet-18 (team baseline) | 3e-4 | 0.514 ± 0.018 | 0.45–0.57 | 0.86 | 0.80 | 0.82 | 26 | 11.2M |
| MobileNetV3-Large | 3e-4 | 0.459 ± 0.030 | 0.40–0.51 | 0.92 | 0.80 | 0.81 | 13 | 4.2M |
| EfficientNet-B0 | 1e-4 | 0.405 ± 0.048 | 0.35–0.45 | 1.08 | 0.74 | 0.78 | 20 | 4.0M |
| *Linear probe, frozen DINOv2 ViT-S/14* | – | *0.454* | | 1.10 | 0.70 | 0.75 | | |
| *Linear probe, frozen ResNet-50* | – | *0.440* | | 1.19 | 0.66 | 0.74 | | |
| *k-NN, frozen ResNet-50 (k=30)* | – | *0.408* | | | | | | |
| *Source + view only (no image)* | – | *0.271* | | | | | | |
| *Majority class* | – | *0.038* | | | | | | |

\*Model-only CPU time, batch 1, 4 threads. Handover preprocessing adds about 250 ms per photo (measured by the team on Colab).

* **P1-a** On macro-F1 the top five are **statistically tied** (paired bootstrap intervals vs the leader include 0).
* **P1-b** ConvNeXt-Tiny's mistakes are **significantly closer** to the true stage than ResNet-18's (MAE 0.59 vs 0.86; paired 95% interval of the difference −0.39 to −0.16). Against DeiT-Small the MAE gap is within noise.
* **P1-c** Fine-tuning clearly beats frozen features (0.56 vs 0.45).
* **P1-d** Weak spots for every model: **3 vertex** (F1 about 0.3; 12 validation photos), **stage 5**, and the **BACK view** (about 50% accuracy).
* **P1-e** Five of seven models were best at the highest learning rate tried (3e-4), so a higher rate is worth testing.
* **P1-f** Automatic pick: cloud = ConvNeXt-Tiny; local = ResNet-18 (fastest model tied on F1). Caveat: model time (26 vs 62 ms) is small next to 250 ms of preprocessing, and ResNet-18's errors are significantly further off, so ConvNeXt-Tiny or DeiT-Small with 8-bit ONNX may be the better local model. **Team decision.**

## 5. Phase 2: real vs real + synthetic (`Phase 2 - synthetic data/`)

TRAIN = real 980 (Phase 1 runs) vs + all 739 synthetic vs + "top-up" (synthetic only where a stage has fewer
real photos than stage 7's 180). Same models, learning rates and seeds; validation real-only.

| Model | Real | + all synthetic | + top-up | Best change (95% CI) |
|---|---|---|---|---|
| ConvNeXt-Tiny | **0.559** | 0.535 | 0.545 | −0.014 (−0.054 to +0.025) |
| DeiT-Small | 0.548 | 0.545 | **0.555** | +0.008 (−0.031 to +0.048) |
| ResNet-18 | **0.514** | 0.480 | 0.490 | −0.024 (−0.065 to +0.016) |
| Trained on synthetic only | 0.194 / 0.188 / 0.177 (ConvNeXt / DeiT / ResNet-18) | | | |

* **P2-a** No synthetic arm improved any model beyond chance, so the **final model trains on real photos only**.
* **P2-b** The **realism gap** is large: synthetic-only models reach 0.18–0.19 on real photos (random = 0.125).
* **P2-c** The weakest class, 3 vertex, changed inconsistently (+0.07 to −0.10), which is noise at n = 12.
* **P2-d** Possible small upside, not tested for significance: synthetic data slightly reduced far-off errors for DeiT and ResNet-18 (ResNet-18 MAE 0.86 → 0.79; DeiT QWK 0.88 → 0.90).
* Report wording: *"Text-to-image synthetic data (FLUX.2 [klein] 4B, 739 images, requested-stage labels not human-reviewed) did not improve real-photo validation performance for three architectures; a model trained only on synthetic images reaches 0.19 macro-F1 on real photos, indicating a large realism gap."*

## 5b. Phase 3, notebook 07: label decisions and rotation training (`Phase 3 - improvements/`)

ConvNeXt-Tiny and DeiT-Small, 3 seeds each, same recipe; only TRAIN labels or rotation training change. Validation
labels are untouched. Paired 95% intervals are against the original labels (same model and seed).

| Arm | ConvNeXt-Tiny | DeiT-Small | Pooled change, both models (95% CI) |
|---|---|---|---|
| original labels | 0.559 | 0.548 | – |
| team labels win (our review decision) | 0.561 | 0.563 | +0.008 (−0.018 to +0.034) |
| prefer the dataset's own label | 0.559 | 0.573 | – |
| **soft labels for every conflict group** | **0.581** | **0.581** | **+0.027 (+0.001 to +0.055), P(better) 0.98** |
| rotation training (upright photos) | 0.562 | 0.553 | +0.004 (−0.029 to +0.037) |
| team labels + rotation | 0.547 | 0.539 | – |

**Rotated-photo check** (seed 42, validation macro-F1 averaged over 0°/90°/180°/270° turns):
ConvNeXt-Tiny 0.470 → **0.521** with rotation training (at 180°: 0.398 → 0.517); DeiT-Small 0.455 → **0.522**.

* **P3-a Team labels do no harm** (+0.002 / +0.015, not significant), and neither does the opposite choice. **The conclusions do not depend on whose labels are right**, which is the robustness argument for the report.
* **P3-b Soft labels for every disputed photo are the best label option for both models** (+0.022 and +0.033), and the only option that also lowered MAE for both. Per model the gain just misses the pre-set threshold (P(better) 0.90 / 0.97 vs 0.975); pooled over both models it is significant (+0.027, CI +0.001 to +0.055). Disclose that the pooled test was added after seeing the per-model results.
* **P3-c Rotation training costs nothing on upright photos** and makes the model much more robust to sideways or upside-down photos (+0.05 to +0.07 averaged over rotations). Adopted.
* **P3-d Combining team labels with rotation** was slightly lower on upright photos (−0.01, not significant). **Soft labels + rotation** was added as a final arm to confirm the proposed recipe.
* **P3-e Soft labels + rotation** (final arm): upright 0.560 (ConvNeXt) / 0.549 (DeiT), the same as the original labels. Adding rotation training **cancels the soft-label gain on upright photos**, while keeping rotated-photo performance (mean over 4 turns: ConvNeXt 0.530, DeiT 0.528). This is a real trade-off.
* **P3-f DeiT-Small with soft labels alone is already fairly rotation-robust** (mean over 4 turns 0.528, the same as with rotation training) and keeps the best upright score (0.581). ConvNeXt with soft labels alone is not (0.485). Rotated-photo numbers are from seed 42 only.
* Interpretation: the disputed photos genuinely sit between two stages; telling the model "between" works better than forcing either label. This also fits the planned "between" answers (prediction sets).

## 5c. Where the models fail, and a custom "Norwood score"

**Per-stage behaviour, best model (ConvNeXt-Tiny, soft labels, validation, 3 seeds):** exact / off by one / off by 2+
1: 0.83 / 0.14 / 0.03 · 2: 0.61 / 0.33 / 0.05 · 3: 0.67 / 0.23 / 0.11 · **3 vertex: 0.31 / 0.58 / 0.11** · 4: 0.60 / 0.32 / 0.08 ·
**5: 0.33 / 0.51 / 0.16** · 6: 0.57 / 0.25 / 0.17 · 7: 0.74 / 0.24 / 0.03.
* Stages 1 and 7 (the extremes) are easy. Most errors are between neighbours: 2↔1, 3↔2, **3 vertex → 4**, **5 → 4/6**, **6 ↔ 7**.
* **3 vertex vs 4 is the hardest pair for almost every model** (neighbour AUC about 0.65); 3 vertex has only 12 validation and 54 TRAIN photos.
* Far misses (2+ stages off) come mostly from **side and back views** (LEFT 19%, BACK 12% of photos vs TOP 5%), consistent with those views not showing the whole pattern. This supports view-aware fusion.

**Custom metric (defined 2026-11-20, applied to every model already trained, no retraining):**
`NorwoodScore = mean(macro-F1, within-one-stage accuracy, mean neighbour-pair AUC)`.
* macro-F1: exact stage, every stage weighted equally (team's agreed metric).
* within-one-stage accuracy: counts near misses as correct, because neighbouring stages are subjective (L1–L6).
* neighbour-pair AUC: for each neighbouring pair (1–2, 2–3, 3–3V, 3V–4, 4–5, 5–6, 6–7), using only photos of those two stages, how well the model ranks them (0.5 = coin flip, 1 = perfect). It measures whether the model can **tell every pair of stages apart**, independent of decision thresholds. The worst pair is reported too.

| Model | macro-F1 | Within ±1 | Mean pair AUC | Worst pair (AUC) | NorwoodScore |
|---|---|---|---|---|---|
| **ConvNeXt-Tiny, soft labels** | 0.581 | 0.914 | 0.820 | 3V–4 (0.650) | **0.772** |
| DeiT-Small, soft labels | 0.581 | 0.887 | 0.814 | 3V–4 (0.647) | 0.761 |
| ConvNeXt-Tiny, original labels | 0.559 | 0.909 | 0.799 | 3V–4 (0.631) | 0.756 |
| DeiT-Small, original labels | 0.548 | 0.890 | 0.774 | 3V–4 (0.638) | 0.737 |
| Swin-T | 0.534 | 0.880 | 0.777 | 3V–4 (0.692) | 0.731 |
| ResNet-50 | 0.527 | 0.858 | 0.791 | 3V–4 (0.643) | 0.725 |
| ResNet-18 (team baseline) | 0.514 | 0.818 | 0.769 | 6–7 (0.700) | 0.701 |
| DINOv2 frozen probe | 0.454 | 0.746 | 0.769 | 3V–4 (0.671) | 0.657 |

Pair AUCs for ConvNeXt, soft labels: 1–2 0.88 · 2–3 0.87 · 3–3V 0.90 · **3V–4 0.65** · 4–5 0.74 · 5–6 0.89 · 6–7 0.81.

**NorwoodScore v2 (adopted, replaces v1):** near-miss credit only for pairs that are *demonstrably* hard for humans, not for every neighbour.
* **Which pairs are "hard":** measured from our own data. 161 pairs of labels exist for the same person and the same view: 124 of them are the **same picture re-published in two datasets** (cross-batch), and 37 are photos of the same person within one batch. The two labels are identical only **48%** of the time. All of these are TRAIN photos, so the rule is derived without looking at validation. Per neighbouring pair, the share of double-labelled pictures where labellers split between the two stages:
  **6 vs 7: 55%** · 1 vs 2: 19% · 2 vs 3: 15% · 3 vertex vs 4: 15% · 4 vs 5: 14% · 5 vs 6: 9% · 3 vs 3 vertex: 7% (non-neighbour 3 vs 4: 10%).
* **Rule (fixed before rescoring):** a neighbouring pair is "hard" if labellers disagreed on it in ≥ 10% of double-labelled pictures, giving **1–2, 2–3, 3 vertex–4, 4–5, 6–7**. Predicting the other stage of a hard pair counts as correct; **5–6 and 3–3 vertex must be exact**, as must everything else.
* `NorwoodScore v2 = mean(macro-F1, hard-pair-aware accuracy, mean neighbour-pair AUC)`.
* Caveat: the disagreement counts are small (5–30 per pair), so the 10% cut-off separates clear cases (6–7) from borderline ones; it is stated, not tuned.

| Model | Exact acc | macro-F1 | Hard-pair-aware acc | Pair AUC mean | Worst pair | **NorwoodScore v2** |
|---|---|---|---|---|---|---|
| **ConvNeXt-Tiny, soft labels** | 0.622 | 0.581 | 0.877 | 0.820 | 3V–4 0.65 | **0.759** |
| DeiT-Small, soft labels | 0.609 | 0.581 | 0.853 | 0.814 | 3V–4 0.65 | 0.749 |
| ConvNeXt-Tiny, original labels | 0.604 | 0.559 | 0.874 | 0.799 | 3V–4 0.63 | 0.744 |
| DeiT-Small, original labels | 0.582 | 0.548 | 0.852 | 0.774 | 3V–4 0.64 | 0.724 |
| Swin-T | 0.585 | 0.534 | 0.837 | 0.777 | 3V–4 0.69 | 0.716 |
| ResNet-50 | 0.579 | 0.527 | 0.829 | 0.791 | 3V–4 0.64 | 0.716 |
| ResNet-18 (team baseline) | 0.552 | 0.514 | 0.793 | 0.769 | 6–7 0.70 | 0.692 |
| DINOv2 frozen probe | 0.493 | 0.454 | 0.727 | 0.769 | 3V–4 0.67 | 0.650 |

The ranking matches macro-F1 at the top, so earlier choices are unchanged. Reported alongside macro-F1 (still the primary, agreed metric).

**Published context for label disagreement (for the report):**
* Guarrera et al., *Reliability of Hamilton-Norwood classification*: dermatologist appraisers reached ICC 0.63–0.68, and the authors judged reliability unsatisfactory even for experts; fewer classes improve reliability. https://pmc.ncbi.nlm.nih.gov/articles/PMC2938573/
* BMC Public Health 2004, 4:60 (Western Australia): two *trained* observers reached 85% exact agreement (κ = 0.83); men's self-assessment only 48–55% exact (κ 0.39–0.46). https://www.biomedcentral.com/1471-2458/4/60
* Our same-picture label agreement (48%) is at the level of untrained self-assessment, far below trained observers, which is consistent with crowd-sourced labels from different datasets.

## 5d. Phase 3, notebook 09: CORN head, 320 px, ensembles (all with soft labels)

Adoption rule (set before running): NorwoodScore P(better) ≥ 0.975 against the soft-label recipe, and macro-F1 not significantly worse.

| Option | NorwoodScore | macro-F1 | AUC 3V–4 | MAE | CPU ms/photo (model only) | P(Norwood better) |
|---|---|---|---|---|---|---|
| ConvNeXt-Tiny single (reference) | 0.759 | 0.581 | 0.65 | 0.57 | 50 | – |
| ConvNeXt + CORN, single | 0.769 | 0.589 | 0.63 | 0.55 | 50 | 0.80 |
| ConvNeXt 320 px, single | 0.761 | 0.588 | **0.73** | 0.59 | 97 | 0.58 |
| ConvNeXt seed ensemble (3) | 0.770 | 0.596 | 0.66 | 0.54 | 151 | 0.96 |
| DeiT-Small single | 0.749 | 0.581 | 0.65 | 0.62 | 46 | – |
| DeiT seed ensemble (3) | 0.762 | 0.606 | 0.64 | 0.57 | 137 | 0.97 (vs DeiT single) |
| **ConvNeXt + DeiT ensemble (6)** | **0.774** | **0.610** | 0.69 | 0.56 | ~290 | 0.93 (vs ConvNeXt single) |
| ConvNeXt + DeiT, CORN (6) | 0.776 | 0.604 | 0.66 | 0.54 | ~290 | 0.59 (vs ensemble) |
| ConvNeXt + DeiT, 320 px (6) | 0.775 | 0.612 | 0.75 | 0.56 | ~590 | 0.53 (vs ensemble) |

* **P9-a CORN:** small, non-significant gains (+0.009 / +0.003 macro-F1), no gain once ensembled. **Not adopted**; it adds complexity for no measurable benefit. Consistent with Wynn's earlier result (CORN helps MAE slightly, not exact-stage accuracy).
* **P9-b 320 px:** no overall gain, 2× CPU cost. **Not adopted.** But it gives the **best separation of the hardest pair, 3 vertex vs 4** (0.65 → 0.73 single; 0.75 ensembled), which fits the idea that crown thinning is fine detail. Future work: higher resolution targeted at TOP/BACK views.
* **P9-c Ensembles:** the only change that improves **in the same direction in every comparison** (both architectures, every metric), with P(better) just below the threshold (0.93–0.97). The averaging also removes the dependence on a lucky or unlucky seed (seed spread was ±0.02 throughout).
* **P9-d** No single change crossed the pre-set threshold, so the **simplest recipe stays the default**: soft labels, standard head, 224 px.

## 5d-2. Notebook 09b: weighted vs unweighted loss (planned ablation, run before TEST)

| Model | Loss | NorwoodScore | macro-F1 | Recall 3 vertex | Recall 5 | MAE |
|---|---|---|---|---|---|---|
| ConvNeXt-Tiny | weighted (frozen) | 0.759 | 0.581 | 0.31 | 0.33 | 0.57 |
| ConvNeXt-Tiny | unweighted | 0.755 | 0.578 | 0.19 | 0.33 | 0.56 |
| DeiT-Small | weighted (frozen) | 0.749 | 0.581 | 0.36 | 0.40 | 0.62 |
| DeiT-Small | unweighted | 0.754 | 0.583 | 0.36 | 0.40 | 0.62 |

* Differences are tiny and not significant (NorwoodScore −0.004 / +0.004; 95% CIs about ±0.02). **Weighted loss kept** (pre-set rule).
* The one visible effect is where weighting is meant to act: ConvNeXt's **3 vertex recall drops from 0.31 to 0.19 without weighting** (12 validation photos, so indicative). Keeping the weighted loss is consistent with the planning doc's rationale.

## 5e. Decisions after notebook 09 (agreed 2026-11-20)

* **Local model:** ConvNeXt-Tiny, soft labels, CE head, 224 px, **seed 42** (fixed in advance, not the best seed, to avoid choosing on validation luck). About 50 ms per photo on CPU (model only).
* **Cloud model:** ConvNeXt-Tiny + DeiT-Small, soft labels, 3 seeds each (6 models), probabilities averaged. Consistently best but **not significantly** better than the single model (P(better) 0.93); justified on the server by stability against seed luck, at about 290 ms per photo.
* **Person-level label for multi-photo fusion:** the most advanced stage seen in any of the person's photos (labels describe what each photo shows, L5b).

## 5f. System-level additions (notebooks 10 and 11) — measured separately from the model

These change **how the model's outputs are used**, not the model. They are reported as *system* results, separately
from the single-photo model results, so they don't inflate the model's score.

**Notebook 10, multi-photo fusion.** Validation and test have no multi-photo people (D7), so: 5-fold **group
cross-validation inside TRAIN** over the 53 people with 2+ views; each fold's model is trained without those people
(checkpoints still chosen on the normal validation set) and predicts them. Compared per person: single photo, best
view only, simple average of probabilities, and **visibility rules** (FRONT/LEFT/RIGHT get no vote between 3 and
3 vertex; BACK gets no vote among 1/2/3; remaining votes weighted by each view's measured validation accuracy).
Paired bootstrap over people. Limitation: 53 people, so indicative.

**Notebook 10 results (53 held-out people, local-model recipe):**

| Method | Exact | Hard-pair-aware | Within ±1 | MAE |
|---|---|---|---|---|
| single photo (each photo alone) | 0.461 | 0.767 | 0.802 | 0.92 |
| best view only | 0.377 | 0.717 | 0.755 | 1.09 |
| simple average | 0.472 | 0.811 | 0.830 | 0.85 |
| **visibility rules** | **0.509** | **0.830** | **0.849** | **0.77** |

* **P10-a** Visibility rules are best on **every** per-person metric: +0.049 exact vs a single photo (P(better) 0.87), +0.038 vs a simple average (0.78). Neither crosses the 0.975 threshold with 53 people, so this is **consistent but not significant** evidence; the direction matches the Norwood definitions.
* **P10-b** "Best view only" is clearly worse than visibility rules (+0.132, CI +0.019 to +0.245, P 0.98): **using every photo, with each view limited to what it can see, beats picking one view.**
* **P10-c** Per-person exact accuracy (0.46–0.51) is lower than single-photo validation accuracy (about 0.62) because the person label is the *most advanced* stage across views, which single views often cannot see (e.g. a FRONT photo of a 3 vertex person). This is the problem fusion is meant to address.
* **P10-d** The measured view reliability (RIGHT 0.67, FRONT 0.65, LEFT 0.62, TOP 0.60, BACK 0.56 on validation) differs from the intuition that TOP is most reliable; the weights follow the data, while the visibility rules carry the domain knowledge.
* Adopted for the app: **visibility rules** when the user provides several photos (state: indicative, 53 people).

**Notebook 11, "between" answers (conformal prediction).**
* First attempt (rule: grow a range of neighbouring stages until it holds X% probability) **failed in practice**: to reach 90% coverage it needed ranges of about 5 of the 8 stages (most common answer "1–7"), because the models are sometimes confidently wrong. Kept in the notebook as a documented comparison.
* **Adopted:** temperature scaling (the models are over-confident; fitted temperature about 1.9 local / 1.6 cloud) + the **LAC** rule (include every stage with probability ≥ a calibrated cut-off, filled to a range), calibrated on validation (split conformal).
* Honest estimate from repeated half-splits of validation (calibrate on one half, check the other):

| Model | Target | Coverage | Avg stages | Single-stage answers |
|---|---|---|---|---|
| local | 90% | 0.93 | 3.2 | 16% |
| local | 80% | 0.82 | 1.8 | 44% |
| cloud | 90% | 0.92 | 2.8 | 16% |
| cloud | 80% | 0.82 | 1.7 | 46% |
| reference: always "best guess ±1" | – | 0.91 | 2.7 | 0% |

* **The most common range is "6–7"**, the same pair human labellers disagree on most (55%, §5c): the model is uncertain where humans are.
* **Limitation:** coverage holds on average but is uneven across stages. It is lower for 3 vertex and 5 (about 0.4–0.6 at the 80% target), because those stages are rare and harder; per-stage calibration would need more photos of them. The guarantee also assumes new photos resemble the dataset (not guaranteed for arbitrary user uploads).
* Default target for the app: **80%** proposed (more single answers, typical range of 2 neighbouring stages); 90% values are stored too. TEST coverage is reported once at the final evaluation.

## 5g. FINAL TEST RESULTS (opened once, 2026-11-21 00:50, settings fingerprint e7375fd6…)

All models, ensembles, temperatures, range cut-offs and fusion rules were frozen in `final_inference.json` before TEST
was opened (`Phase 4 - final evaluation/outputs/TEST_OPENED.json`). 210 TEST photos, never used for any decision.

**Model level (single photo):**

| System | macro-F1 (95% CI) | NorwoodScore (95% CI) | Exact | Hard-pair-aware | Within ±1 | QWK | MAE |
|---|---|---|---|---|---|---|---|
| **Cloud**: ConvNeXt + DeiT, 6 models | **0.522** (0.446–0.589) | **0.732** (0.686–0.773) | 0.552 | 0.848 | 0.895 | 0.847 | 0.72 |
| **Local**: ConvNeXt-Tiny, seed 42 | 0.488 (0.413–0.555) | 0.711 (0.665–0.755) | 0.524 | 0.843 | 0.910 | 0.852 | 0.74 |
| Baseline: ResNet-18 team recipe, our pipeline, seed 42 | 0.390 (0.320–0.454) | 0.614 (0.565–0.663) | 0.433 | 0.738 | 0.762 | 0.724 | 1.15 |

* **vs baseline (paired, same photos):** local +0.096 macro-F1 (CI +0.011 to +0.175, P 0.99), +0.096 NorwoodScore (P 1.00); cloud +0.131 macro-F1 (CI +0.048 to +0.212, P 0.999), +0.117 NorwoodScore (P 1.00).
* **Validation → TEST drop:** macro-F1 −0.09 for both (local 0.577 → 0.488; cloud 0.610 → 0.522), as expected after many validation-based choices. **Within-one-stage accuracy did not drop** (local 0.909 → 0.910).
* **Seed spread on TEST:** local recipe 0.488 / 0.507 / 0.523 (seeds 42/43/44; seed 42 was fixed in advance). Baseline ResNet-18 in our pipeline: 0.390 / 0.354 / 0.374.
* **Honest comparison with the team's own earlier TEST numbers** (different pipelines): ResNet-18 0.463 (1 seed), 3-seed 0.453; ResNet-18 + CORN 0.453; DeiT-Small 0.499 (1 seed). Our ResNet-18 re-run scored lower on TEST than theirs, so against the team's *reported* numbers the gain is smaller: local recipe 3-seed mean ≈ 0.506, cloud 0.522. **Headline: clearly better than the baseline under identical conditions; modestly better than the team's earlier reported results.**
* **Per stage (cloud, TEST):** exact / within ±1: 1 0.68/0.96 · 2 0.61/0.97 · 3 0.54/0.86 · 3 vertex 0.25/0.92 · 4 0.55/0.85 · **5 0.32/0.79** · 6 0.52/0.83 · 7 0.67/0.95.
* **Per view (cloud, TEST):** FRONT 0.56 (n 72) · TOP 0.59 (54) · LEFT 0.48 (31) · RIGHT 0.66 (29) · **BACK 0.42 (24)**.
* **Per source (cloud, TEST):** 0.52–0.71 across batches; no source stands out, so no sign of a source shortcut.

**System level, "between" answers on TEST:**

| System | Target | TEST coverage (95% CI) | Avg stages | Single-stage answers |
|---|---|---|---|---|
| local | 80% | 0.810 (0.75–0.86) | 1.9 | 41% |
| local | 90% | 0.943 (0.91–0.97) | 3.3 | 11% |
| cloud | 80% | 0.781 (0.72–0.83) | 1.9 | 41% |
| cloud | 90% | 0.905 (0.86–0.94) | 2.7 | 18% |

The calibrated coverage **held on unseen photos** (every CI contains the target). Coverage for 3 vertex at 80% stays low for the cloud model (0.42), as on validation.

## 5h. Is this good enough? Critical real-world assessment (TEST)

**Not guessing:** chance is 12.5% exact (8 stages); always answering the most common stage gives 18.6%. The models get
52–55% exact, **90% within one stage**, QWK 0.85 (usually read as "almost perfect" ordinal agreement), and only
**9–10% of photos are 2+ stages off** (baseline: 24%).

**Coarser, practical questions (TEST, same predictions):**

| Question | Cloud | Local | Baseline ResNet-18 |
|---|---|---|---|
| 8 exact stages, exact | 0.55 | 0.52 | 0.43 |
| **3 groups** (mild 1–2 / moderate 3, 3V, 4 / advanced 5–7), exact | **0.83** | **0.83** | 0.74 |
| 3 groups, Cohen's kappa | 0.75 | 0.75 | 0.61 |
| **Advanced (5–7) or not** | **0.91** | **0.91** | 0.85 |
| **Crown involved (3 vertex and above) or not** | **0.89** | **0.91** | 0.82 |

Cloud 3-group confusion: advanced → 79 of 87 right (7 called moderate); mild → 49 of 56 right; moderate → 47 of 67 right
(12 called mild, 8 called advanced). The weakest boundary is moderate vs mild.

**Comparison with humans (§5c):** our own same-picture label agreement is 48% exact; men rating themselves agree with
trained observers 48–55% exact; trained observers reach 85% exact (κ 0.83); dermatologists' reliability on the full
scale was judged unsatisfactory (ICC 0.63–0.68). On exact stages the model sits at roughly the level of an untrained
rater; on coarse groups and near misses it is much better.

**Would it work in real life?**
* As a **self-check or screening aid** ("mild / moderate / advanced", "is the crown involved?", a likely range of stages): plausibly yes; that is where TEST accuracy is 83–91%.
* As an **exact-stage clinical tool**: no. Not validated against clinician labels; exact-stage accuracy is about 52–55%.
* **Real-world performance is likely lower than TEST**: TEST photos come from the same web/Roboflow sources as training, while real users' phone photos, lighting, hair types and skin tones may differ (distribution shift); the coverage guarantee of the ranges also assumes similar photos.

**Is this the best we could have done?** Within this dataset, the main levers were tried (architectures, learning
rates, seeds, label handling, synthetic data, ordinal head, resolution, loss weighting, ensembles, fusion); most later
changes moved results by ≤ 0.03, a sign of a **data/label ceiling** rather than a modelling one. Not tried, with
expected effect:
1. **Re-labelling with a clear protocol** (two raters with a Norwood chart, adjudication; at least validation/test): the largest lever. It improves the training signal *and* makes the evaluation meaningful. Unknown size; possibly large.
2. **More photos of the weak cases** (3 vertex, stage 5, BACK view): targeted collection.
3. **Stronger pretraining** (ImageNet-22k ConvNeXt, fine-tuned DINOv2 or similar): plausibly +0.02–0.05; untested to keep the comparison fair.
4. **Higher resolution for TOP/BACK only** (320 px helped 3 vertex vs 4: AUC 0.65 → 0.73).
5. **Multi-photo input as the default in the app** (+0.05 per-person exact in notebook 10, indicative).
6. **Reporting with fewer classes**, as the reliability literature recommends: 3 groups at 83% on TEST.

## 6. Design decisions agreed so far (with justification)

| Decision | Justification |
|---|---|
| One shared model for all views, not one per view | Per-view training sets would be tiny (BACK about 112 TRAIN photos; only 7 FRONT photos of 3 vertex in total). |
| View-aware combination of a person's photos at prediction time | Norwood stage combines hairline (seen from FRONT/sides/TOP) and crown (seen from TOP/BACK). Rules encode what each view cannot see (FRONT/sides cannot separate 3 from 3 vertex; BACK cannot see stages 1–3 differences), confirmed by the team's own synthetic view descriptions; weights within that come from per-view validation accuracy. To be evaluated with group cross-validation on the 53 multi-view people (D7). |
| "Between" answers (e.g. "6–7") | Conformal prediction sets calibrated on validation (target coverage about 90%), so ranges have a stated guarantee instead of an arbitrary threshold. |
| Label-conflict fixes tested, not assumed | Phase 3 notebook 07: prefer source-provided labels (planning-doc rule), soft labels, or drop conflicts; adopted only if significantly better. |
| Real photos only for training | P2-a. |
| Select on validation, TEST sealed | Planning doc rule; R2. |

## 7. Decisions we are making ourselves (agreed 2026-11-20: decide in this workstream, redo parts if the data changes)

**Made after our own visual review (Phase 3 notebook 8, 2026-11-20):**

| Decision | Rule | Effect on TRAIN | Justification |
|---|---|---|---|
| **Team labels win** (Parts A and B) | In a conflict group, if team-assigned labels (typed in for M3_D03, or changed in review for M2_03) agree, every copy gets that stage; if two team labels disagree, the copies get a 50/50 "between" label; groups with no team label are kept. | 64 groups relabelled (64 photos change stage; mostly 6 → 7: stage 6 goes 137 → 115, stage 7 goes 180 → 209); 26 groups (54 photos) soft-labelled; 9 groups (22 photos) unchanged. | The team reviewed each photo against the Norwood definitions and labelled what the photo shows; the original Roboflow labels have unknown provenance. The review of the M2_03 changes (Part B) found the same pattern. |
| **3 vertex stays its own class** | Stage 3 from the front, with crown thinning visible from above, not yet stage 4. | none | Standard Hamilton–Norwood class; it separates two cases that look alike from the front. |
| **Rotation-robust training instead of fixing photos** (Part C) | Random 0/90/180/270° turn of each TRAIN photo, before the handover augmentation. | none (training only) | About 8 of 48 sampled photos (≈ 17%) are sideways or upside down; uploads can arrive at any angle. A Phase 1 DeiT-Small falls from 0.573 to about 0.41 macro-F1 when validation photos are turned 90° or 180°. |

Both are tested in Phase 3 notebook 07 (arms team_labels, rot90, team_rot90, against prefer_source and soft_all).
VALIDATION/TEST labels are unchanged, because every conflict group is in TRAIN.

**Final training-label rule (after notebook 07):** the model trains on **soft labels for every conflict group**
(each photo gets the group's label mix). Our team-label review stays the documented record, and it already used
50/50 wherever two team labels disagreed; the soft-label rule extends the same idea to team-vs-dataset disagreements.
Why it replaced "team labels win": the pre-set check for team labels was only "not significantly worse" (passed), but
soft labels were better for both models (+0.022 / +0.033; pooled +0.027, CI +0.001 to +0.055). This is reported as an
evidence-based change of plan, not hidden.

**Rotation (Option A, chosen 2026-11-20):** no rotation training; orientation is handled in the app (EXIF correction
plus a rotate button with a preview). Reason: rotation training cancelled the soft-label gain on upright photos
(P3-e), while DeiT with soft labels is already fairly rotation-robust (P3-f).

**Still open:**
1. **L1–L5:** confirmed by notebook 07 results (team labels adopted unless significantly harmful).
2. **D9:** confirmed by notebook 07 (rotation training adopted if upright accuracy is not significantly worse and rotated accuracy improves).
3. **P1-f local app:** the local app runs on localhost; the model is our choice, made after Phase 3 on accuracy, MAE and CPU speed.
4. **D7 multi-view:** if the data is revised (labels, orientation, duplicate copies), create one new dataset version and re-split it so that some multi-view people are in VALIDATION/TEST; then re-run the top models once. Otherwise evaluate fusion by group cross-validation inside TRAIN.
5. Still worth telling the team (for the report): L4 (C/M/U/V-derived stages) and L5 (review changes to M2_03).

## 9. Method walkthrough and critical review (how to explain every step)

For each step: **what we did → why → evidence → what can be challenged → our answer**. Written so any team member
can defend the choices in the presentation.

### 9.1 Data and split
* **What:** used the team's frozen handover split (980/209/210) and preprocessing (EXIF orientation, RGB, aspect-preserving pad) unchanged; verified all 1,399 files by SHA-256.
* **Why:** every earlier baseline used it; changing it would make all results incomparable.
* **Challenge:** *"Validation/test contain no person with more than one photo, and some batches are absent from them."* (D7)
  **Answer:** a known property of the group-preserving split (multi-photo groups ended up in TRAIN). It means validation measures **single-photo** performance, which is what the app does; multi-view fusion must be evaluated separately (group cross-validation inside TRAIN).
* **Challenge:** *"Your cached images are 512 px JPEGs, not the originals."*
  **Answer:** the cache keeps the handover's own fixed output (EXIF + RGB) at 512 px long side, and the training augmentation still runs **before** fit-and-pad as the handover specifies. Models see 224 px anyway. Evidence it doesn't matter: our DeiT-Small (val 0.548 ± 0.022, 3 seeds) matches Olivia's DeiT run on the original-resolution pipeline (0.543, 1 seed).
* **Challenge:** *"About 1 in 6 photos is sideways."* (D9) **Answer:** measured (8/48 sample, so roughly 7–30%); the same photos are in every model's input, so comparisons stay fair; for users, the app corrects orientation (EXIF + rotate button).
* **Leakage:** 2 real cross-split duplicates out of 419 VAL/TEST photos (D6): negligible, but stated.

### 9.2 Fair model comparison (Phase 1)
* **What:** 7 ImageNet-1k models with one recipe, a 3-point learning-rate search per model, then 3 seeds; 5 simple baselines.
* **Why:** earlier team comparisons changed several things at once and used 1 seed (R1–R5); a single seed swings ±0.02–0.04.
* **Evidence:** confidence intervals show the top 5 are tied on macro-F1; ConvNeXt makes significantly closer mistakes than ResNet-18.
* **Challenge:** *"The learning rate was chosen with seed 42, and seed 42 is also in the reported mean."* **Answer:** true, a small optimistic bias, but the same for every model, so the ranking is fair; the sealed test set gives the unbiased final number.
* **Challenge:** *"Why only ImageNet-1k weights? ConvNeXt with ImageNet-22k might be better."* **Answer:** a deliberate choice so that every model had the same pretraining data (fair comparison). Stronger pretraining is listed as future work.
* **Challenge:** *"Why didn't you test augmentation on/off or unweighted loss, as the plan's ablations said?"* **Answer:** not repeated here; Wynn's notebook already tested strong vs basic augmentation (no effect). Weighted vs unweighted loss was tested in notebook 09b (§5d-2): no significant difference.

### 9.3 Synthetic data (Phase 2)
* **What:** real vs real + all 739 synthetic vs real + "top-up", 3 models × 3 seeds, plus a synthetic-only check.
* **Evidence:** no significant gain anywhere; synthetic-only scores 0.18–0.19 on real photos (large realism gap).
* **Challenge:** *"Maybe synthetic data would help if used differently."* **Answer:** possible. We tested the two standard ways the plan described (add to training, fill under-represented stages). Pre-training on synthetic then fine-tuning on real, or using human-reviewed synthetic labels, are untested and listed as future work. The plan itself allows "revise or defer".

### 9.4 Label quality and label fixes (Phase 3, notebooks 6–8, 07)
* **What:** found 99 conflict groups (15% of TRAIN); traced them to the same Roboflow photos in two datasets; reviewed samples ourselves; tested 5 training-label options.
* **Why:** a model cannot be more consistent than its labels, and the literature shows Norwood staging is only moderately reliable even for dermatologists (§5c).
* **Evidence:** our own same-person, same-view label agreement is only 48% (124 of the 161 pairs are literally the same picture). Results are almost identical whichever label choice is used (team labels, dataset labels, original), so **conclusions do not depend on whose labels are right**. Soft labels for disputed photos were best for both models.
* **Challenge:** *"You changed the labels to make your model look better."* **Answer:** no VALIDATION or TEST label was changed (all conflict groups are in TRAIN); every option was scored on the same untouched validation labels; the rules were written before the runs.
* **Challenge:** *"Your pre-set check for team labels was 'not worse', yet you adopted soft labels instead."* **Answer:** correct, and stated openly (§7): soft labels were better for both models, and pooled across models the gain is significant. The pooled test was added after seeing per-model results, so it is reported as supporting, not decisive, evidence.
* **Note for the report:** validation and test labels include 44 team-reviewed M2_03 labels (24 VAL, 20 TEST) that differ from the dataset's LEVEL label (L5). Evaluation therefore follows the team's labelling convention, the same convention the soft-label TRAIN set follows. That is consistent, but it means "accuracy" is measured against our team's judgement, not a clinician's.

### 9.5 Rotation
* **What:** tested random 90°-turn training; chose Option A (no rotation training; orientation handled in the app).
* **Evidence:** rotation training costs nothing with the original labels but cancels the soft-label gain; DeiT + soft labels is already fairly robust (0.528 averaged over 4 turns, from seed 42 only).
* **Challenge:** *"Then the model fails on sideways photos."* **Answer:** the app applies EXIF orientation and shows a preview with a rotate button before predicting, so the model receives an upright photo. The rotated-photo numbers come from one seed, so they are indicative.

### 9.6 Custom metric (NorwoodScore v2)
* **What:** mean of macro-F1, hard-pair-aware accuracy and neighbour-pair AUC; near-miss credit only for pairs that labellers disagreed on in ≥ 10% of double-labelled TRAIN pictures (1–2, 2–3, 3V–4, 4–5, 6–7).
* **Why:** macro-F1 punishes a 6↔7 mix-up as hard as a 1↔7 one, even though humans split 55% of the time on 6 vs 7; but a blanket "±1 is fine" would also excuse pairs humans agree on (5–6, 3–3V).
* **Challenge:** *"You invented a metric after seeing results."* **Answer:** (1) macro-F1 remains the primary, agreed metric; (2) the hard pairs come from TRAIN label statistics, not from model results; (3) it was applied to every model retroactively without retraining, and it does not change the ranking at the top; (4) ordinal-aware scoring (within-one accuracy, quadratic-weighted kappa) is common practice for graded medical images.
* **Weaknesses to state:** equal weighting of the three parts is a simple, unoptimised choice; the 10% cut-off is a stated rule, and disagreement counts per pair are small (5–30).

### 9.7 Statistics used throughout
* **Paired bootstrap** over the validation photos (same photos, same seeds) for every "is A better than B" claim; a change counts only if P(better) ≥ 0.975 (two-sided 95%).
* **Limitations to state:** (1) many comparisons were made on the same 209 photos with no multiple-comparison correction, so a few "wins" could be chance; (2) the bootstrap captures photo-sampling noise; seed noise is handled by averaging 3 seeds, but 3 seeds is a small sample; (3) **validation has been used for many decisions, so validation scores are optimistic** (winner's curse). The **sealed TEST set**, opened once for the final models, is the honest estimate.

### 9.8 What the final evaluation must do (to keep it defensible)
* Freeze the final recipe(s) **before** opening TEST: the local model, the cloud model, inference rules (ensemble, "between" answers) and the decision thresholds.
* Run TEST **once**; report macro-F1, NorwoodScore v2, within-one accuracy, QWK, per-stage and per-view results with counts, plus bootstrap CIs.
* Report validation and test side by side; a drop on TEST is expected and should be explained, not tuned away.

## 10. Remaining work and known gaps

| Item | Status |
|---|---|
| CORN head, 320 px, ensembles | done (§5d): none adopted; ensemble used for cloud |
| View-aware fusion of several photos of one person | done (§5f): visibility rules adopted for the app, indicative evidence |
| "Between" answers (conformal prediction sets) | notebook 11 built and checked (§5f); final run after notebook 10 |
| Weighted vs unweighted loss ablation (planned in the team doc) | done (§5d-2): no significant difference; weighted kept |
| Final TEST evaluation (once) | **done** 2026-11-21 00:50 (§5g) |
| Local app (localhost, CPU) and cloud app | after the final evaluation; include EXIF + rotate button (Option A) |
| Tell the team: L4 (C/M/U/V-derived stages), L5 (review changes), D11/D12 (portrait style, possible non-head image) | for the report |

## 11. Where everything is

| Folder / file | Contents |
|---|---|
| `Phase 1 - model comparison/cvdl_lib.py` | Shared data, augmentation, training, metrics code (all notebooks use it). |
| `Phase 1 …/01–04_*.ipynb` | Data checks and cache, simple baselines, fine-tuning comparison, report. |
| `Phase 1 …/outputs/phase1_leaderboard.csv`, `phase1_speed.csv`, `phase1_choice.json` | Phase 1 results. |
| `Phase 1 …/outputs/near_duplicates_across_splits.csv`, `shortcut_baselines.csv`, `cache_index.csv` | Data audit outputs. |
| `Phase 2 - synthetic data/05_real_vs_synthetic.ipynb`, `outputs/phase2_*.csv/json` | Synthetic-data experiment. |
| `Phase 2 …/06_label_conflicts_for_team.ipynb`, `outputs/label_conflicts.csv` | Label-conflict report. |
| `Phase 3 - improvements/07_label_fixes.ipynb`, `outputs/phase3_label_rotation_*` | Label decisions and rotation experiment (done). |
| `Phase 3 …/08_review_labels_yourself.ipynb`, `outputs/review_cases.csv` | Our own visual review of conflicts, review changes and orientation. |
| `Phase 3 …/09_corn_resolution_ensembles.ipynb`, `outputs/phase3_corn_res_ensemble_*` | CORN head, 320 px, ensembles, CPU cost (running). |
| `PROJECT_FINDINGS.md` | This document. |

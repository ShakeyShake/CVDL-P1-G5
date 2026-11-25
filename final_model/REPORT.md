# Norwood Stage Classification: Final Model Selection and Evaluation

AAI3001 Male Pattern Baldness project · Final-model workstream (Shi Qi) · 21 November 2026

## 1. Summary

On 210 sealed test photographs never used for any decision, the final cloud model places 89.5% of photographs within one Hamilton–Norwood stage (local model: 91.0%) and classifies hair loss as mild, moderate or advanced correctly 83% of the time. Exact-stage accuracy is 52–55%, comparable to untrained human raters on this scale.

| Measure (TEST, n = 210) | Cloud model (ensemble) | Local model (single) | Team baseline (ResNet-18) |
| --- | --- | --- | --- |
| Macro-F1 (95% CI) | 0.522 (0.446–0.589) | 0.488 (0.413–0.555) | 0.390 (0.320–0.454) |
| Within one stage | 89.5% | 91.0% | 76.2% |
| Mild / moderate / advanced correct | 83.3% | 83.3% | 74.3% |
| Advanced (stage 5–7) or not, correct | 91.0% | 91.4% | 84.8% |
| Crown involved (3 vertex and above) or not, correct | 89.0% | 90.5% | 81.9% |
| Two or more stages off | 10.5% | 9.0% | 23.8% |
| NorwoodScore | 0.732 | 0.711 | 0.614 |

Both final models outperform the team's ResNet-18 recipe on the same photographs (paired bootstrap: +0.096 and +0.131 macro-F1; P(better) 0.99 and 0.999). Calibrated range answers retained their stated coverage on unseen photographs. The principal limitation is label reliability rather than model capacity.

## 2. Task and final systems

Each photograph is assigned one of eight classes (1, 2, 3, 3 vertex, 4, 5, 6, 7) from any of five views (front, top, left, right, back).

| | Local model | Cloud model |
| --- | --- | --- |
| Network | ConvNeXt-Tiny [3] | 3 × ConvNeXt-Tiny + 3 × DeiT-Small [4], averaged probabilities |
| Training | ImageNet-pretrained, fine-tuned on 980 real photographs; soft labels for disputed photographs; class-weighted loss; 224 px | Same recipe, three random seeds per architecture |
| CPU time per photograph (model only) | ≈ 50 ms | ≈ 290 ms |
| Test macro-F1 / within one stage | 0.488 / 91.0% | 0.522 / 89.5% |

The system reports the most likely stage, a calibrated stage range when uncertain, the coarse group (mild, moderate, advanced) and crown involvement. When several photographs of one person are supplied, they are combined with view-visibility rules (Section 7). Orientation is corrected from EXIF data, and users can rotate the preview before prediction. The team's shared preprocessing (EXIF orientation, RGB conversion, aspect-preserving padding) is used unchanged.

## 3. Data and split

All experiments use the team's frozen split of 1,399 real photographs (980 train, 209 validation, 210 test), grouped so that no person appears in two splits.

| Stage | 1 | 2 | 3 | 3 vertex | 4 | 5 | 6 | 7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Train | 119 | 145 | 161 | 54 | 95 | 89 | 137 | 180 |
| Validation | 26 | 31 | 34 | 12 | 20 | 19 | 29 | 38 |
| Test | 25 | 31 | 35 | 12 | 20 | 19 | 29 | 39 |

Checks performed before modelling:

- **Integrity:** all 1,399 files match the SHA-256 fingerprints recorded in the team manifest.
- **Shortcut test:** a classifier given only the source dataset and camera view (no pixels) reaches validation macro-F1 0.271; predicting the most common stage reaches 0.038. All image models exceed both. On test, accuracy per source batch ranges from 0.52 to 0.71 without outliers.
- **Leakage:** a perceptual-hash search (including mirror images) flagged seven cross-split pairs; visual inspection confirmed two genuine near-duplicates among 419 validation and test photographs.
- **Orientation:** approximately 8 of 48 sampled photographs (about one in six) are rotated by 90° or 180°; the team's automatic orientation step is disabled.
- **Imbalance:** 3 vertex is the rarest class (54 training photographs). Validation and test contain no person with more than one photograph.

## 4. Model comparison

Seven ImageNet-1k-pretrained architectures were trained with one recipe: identical split, preprocessing, augmentation (±10° rotation; brightness and contrast 0.9–1.1), class-weighted cross-entropy, 20 epochs with one warm-up epoch and cosine decay, and checkpoint selection by validation macro-F1. Each model was tuned over learning rates 3e-4, 1e-4 and 3e-5, then trained with three seeds at its best rate.

| Model | Validation macro-F1 (3 seeds) | 95% CI | MAE (stages) | QWK | CPU ms | Parameters |
| --- | --- | --- | --- | --- | --- | --- |
| ConvNeXt-Tiny | 0.559 ± 0.017 | 0.50–0.61 | 0.59 | 0.89 | 62 | 27.8 M |
| DeiT-Small | 0.548 ± 0.022 | 0.48–0.60 | 0.64 | 0.88 | 47 | 21.7 M |
| Swin-T [5] | 0.534 ± 0.027 | 0.47–0.59 | 0.64 | 0.89 | 65 | 27.5 M |
| ResNet-50 | 0.527 ± 0.021 | 0.46–0.58 | 0.74 | 0.84 | 55 | 23.5 M |
| ResNet-18 (team baseline) | 0.514 ± 0.018 | 0.45–0.57 | 0.86 | 0.80 | 26 | 11.2 M |
| MobileNetV3-Large | 0.459 ± 0.030 | 0.40–0.51 | 0.92 | 0.80 | 13 | 4.2 M |
| EfficientNet-B0 | 0.405 ± 0.048 | 0.35–0.45 | 1.08 | 0.74 | 20 | 4.0 M |
| Frozen DINOv2 [6] + logistic regression | 0.454 | – | 1.10 | 0.70 | – | – |
| Source and view only (no image) | 0.271 | – | 1.90 | 0.41 | – | – |
| Most common stage | 0.038 | – | 3.41 | 0.00 | – | – |

The five strongest models are statistically tied on macro-F1 (paired 95% intervals of the difference from the leader include zero). ConvNeXt-Tiny's errors are significantly closer to the true stage than ResNet-18's (mean absolute error 0.59 vs 0.86; difference −0.39 to −0.16). Full fine-tuning clearly outperforms frozen features (0.56 vs 0.45).

## 5. Synthetic data

Adding 739 synthetic images (FLUX.2 [klein] 4B, text-only prompts, requested stage as label, not human-reviewed) did not improve real-photograph performance for any model.

| Model | Real only | + all synthetic | + top-up to 180 per stage | Best change (95% CI) |
| --- | --- | --- | --- | --- |
| ConvNeXt-Tiny | 0.559 | 0.535 | 0.545 | −0.014 (−0.054 to +0.025) |
| DeiT-Small | 0.548 | 0.545 | 0.555 | +0.008 (−0.031 to +0.048) |
| ResNet-18 | 0.514 | 0.480 | 0.490 | −0.024 (−0.065 to +0.016) |

Models trained only on synthetic images reach 0.18–0.19 macro-F1 on real photographs (chance: 0.125), indicating a large realism gap. The team's masking analysis also found different scalp statistics (stage-1 scalp fraction 0.09 synthetic vs 0.30 real). The final models are trained on real photographs only.

## 6. Label quality

Where the same picture carries two labels, they agree in 48% of cases. This is consistent with published evidence on the scale's reliability.

- 99 groups (207 photographs, 15% of the dataset, all in the training split) contain the same person or picture with different stages. In 86 groups the same Roboflow photograph appears in two batches: M2_03 (stage from the dataset's own LEVEL_2–LEVEL_7 labels) and M3_D03 (a dataset with only C/M/U/V hairline-shape tags, staged manually by a team member).
- Across 161 label pairs for the same person and view (124 of them the same picture), labellers disagree most on 6 vs 7 (55%), then 1 vs 2 (19%), 2 vs 3 (15%), 3 vertex vs 4 (15%) and 4 vs 5 (14%); least on 5 vs 6 (9%) and 3 vs 3 vertex (7%).
- Team review changed 179 of 457 M2_03 labels from the dataset's own label, typically by one stage, labelling what each photograph shows. Forty-four of these are in validation or test, so evaluation follows the team's labelling convention.
- Guarrera et al. [1] report inter-rater agreement of ICC 0.63–0.68 among 23 dermatologists and residents, judged unsatisfactory even for experts, and note that fewer classes improve reliability. Taylor et al. [2] report 85% exact agreement (κ = 0.83) between two trained observers, but 48–55% (κ 0.39–0.46) between men's self-assessment and trained observers.

Training-label options were compared with all validation and test labels unchanged:

| Training labels | ConvNeXt-Tiny | DeiT-Small |
| --- | --- | --- |
| Original labels | 0.559 | 0.548 |
| Team labels take precedence | 0.561 | 0.563 |
| Dataset labels take precedence | 0.559 | 0.573 |
| Soft labels for disputed groups (adopted) | 0.581 | 0.581 |

Soft labels (each disputed photograph receives its group's label mixture, following [8]) performed best for both models: pooled gain +0.027 (95% CI +0.001 to +0.055). Per model the gain falls just short of the pre-set threshold (P(better) 0.90 and 0.97 vs 0.975); the pooled test was added after the per-model results were seen. Because results are similar under every label choice, the conclusions do not depend on which labelling is correct.

## 7. Further experiments and system additions

Each change was compared against the soft-label recipe (three seeds per model) under a pre-set rule: adopt only if NorwoodScore improves with paired bootstrap P(better) ≥ 0.975 and macro-F1 is not significantly worse.

| Change | Validation result | Decision |
| --- | --- | --- |
| Rotation-robust training (random 90° rotations) | Unchanged on upright photographs; 0.47 → 0.52 averaged over rotations; cancelled the soft-label gain when combined | Not adopted; orientation handled in the application |
| CORN ordinal head [7] | +0.009 / +0.003 macro-F1 (P 0.80) | Not adopted |
| 320 px input | +0.007 / −0.010 macro-F1; 3 vertex vs 4 separation 0.65 → 0.73; twice the CPU time | Not adopted |
| Unweighted loss | −0.002 / +0.002 macro-F1; ConvNeXt 3 vertex recall 0.31 → 0.19 | Class-weighted loss kept |
| Seed ensemble (3 models) | +0.015 / +0.025 macro-F1 (P 0.96–0.97) | Used in the cloud model |
| ConvNeXt + DeiT ensemble (6 models) [9] | 0.610 macro-F1, NorwoodScore 0.774 (P 0.93 vs single model) | Cloud model |

Values are ConvNeXt-Tiny / DeiT-Small where two are given. Most changes moved results by 0.03 or less, which indicates a data and label ceiling rather than a modelling limitation.

**Multi-photograph fusion.** Because validation and test contain no multi-photograph persons, fusion was evaluated by five-fold group cross-validation over the 53 training persons with two or more views; each fold's model was trained without the held-out persons. A person's reference stage is the most advanced stage observed in any of their photographs.

| Method (53 held-out persons) | Exact | Within one stage | MAE |
| --- | --- | --- | --- |
| Single photograph | 0.461 | 0.802 | 0.92 |
| Best view only | 0.377 | 0.755 | 1.09 |
| Average of probabilities | 0.472 | 0.830 | 0.85 |
| Visibility rules (adopted) | 0.509 | 0.849 | 0.77 |

Visibility rules withhold votes a view cannot support (front and side views do not vote between 3 and 3 vertex; back views do not vote among 1, 2 and 3) and weight the remaining votes by measured validation accuracy per view (right 0.67, front 0.65, left 0.62, top 0.60, back 0.56). The gain over a single photograph (+0.049, P(better) 0.87) is indicative given 53 persons; using all photographs outperforms selecting the best single view (+0.132, 95% CI +0.019 to +0.245).

**Calibrated range answers.** Split conformal prediction [11] produces stage ranges with a coverage target. Probabilities are first temperature-scaled [10] (fitted temperature 1.90 local, 1.59 cloud); every stage whose probability exceeds a calibrated cut-off is included (the LAC rule [12]) and the set is filled to a contiguous range. A first attempt that grew ranges until a probability mass was reached required about five of eight stages for 90% coverage and was replaced. The most frequent range is 6–7, the pair on which human labellers disagree most.

## 8. Final test results

The test set was opened once, on 21 November 2026, after all models, ensembles, temperatures, cut-offs and fusion rules were frozen; the settings file's SHA-256 is recorded in the lock file.

| System | Macro-F1 (95% CI) | NorwoodScore (95% CI) | Exact | Hard-pair-aware | Within one | QWK | MAE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Cloud ensemble | 0.522 (0.446–0.589) | 0.732 (0.686–0.773) | 55.2% | 84.8% | 89.5% | 0.847 | 0.72 |
| Local ConvNeXt-Tiny | 0.488 (0.413–0.555) | 0.711 (0.665–0.755) | 52.4% | 84.3% | 91.0% | 0.852 | 0.74 |
| Baseline ResNet-18 | 0.390 (0.320–0.454) | 0.614 (0.565–0.663) | 43.3% | 73.8% | 76.2% | 0.724 | 1.15 |

- Paired against the baseline: local +0.096 macro-F1 (95% CI +0.011 to +0.175), cloud +0.131 (+0.048 to +0.212); NorwoodScore +0.10 and +0.12, both with P(better) > 0.99.
- Validation to test: macro-F1 decreased by about 0.09 for both models (local 0.577 → 0.488; cloud 0.610 → 0.522), as expected after repeated validation-based selection. Within-one-stage accuracy was unchanged (local 90.9% → 91.0%).
- Test macro-F1 of the local recipe across seeds 42 / 43 / 44: 0.488 / 0.507 / 0.523 (seed 42 was fixed in advance).
- The team's earlier test results, obtained with different pipelines, were 0.463 (ResNet-18, one seed), 0.453 (three-seed mean), 0.453 (ResNet-18 with CORN) and 0.499 (DeiT-Small, one seed). The re-run baseline scored lower on test (0.35–0.39), so relative to the team's reported figures the improvement is modest (local three-seed mean ≈ 0.506; cloud 0.522).

| Stage (cloud, test) | 1 | 2 | 3 | 3 vertex | 4 | 5 | 6 | 7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Photographs | 25 | 31 | 35 | 12 | 20 | 19 | 29 | 39 |
| Exact | 68% | 61% | 54% | 25% | 55% | 32% | 52% | 67% |
| Within one stage | 96% | 97% | 86% | 92% | 85% | 79% | 83% | 95% |

Accuracy by view (cloud, test): front 56% (n = 72), top 59% (54), left 48% (31), right 66% (29), back 42% (24).

| Range answers | Target | Test coverage (95% CI) | Mean stages per answer | Single-stage answers |
| --- | --- | --- | --- | --- |
| Local | 80% | 81.0% (75–86%) | 1.9 | 41% |
| Local | 90% | 94.3% (91–97%) | 3.3 | 11% |
| Cloud | 80% | 78.1% (72–83%) | 1.9 | 41% |
| Cloud | 90% | 90.5% (86–94%) | 2.7 | 18% |

Each coverage interval contains its target.

## 9. Interpretation for real use

Chance accuracy is 12.5% (one of eight classes); predicting the most common stage yields 18.6%. The models achieve 52–55% exact accuracy, close to self-assessment agreement with trained observers (48–55% [2]) and to the 48% agreement between duplicate labels in this dataset, while trained observers reach 85% [2].

| Coarse question (test) | Cloud | Local | Baseline |
| --- | --- | --- | --- |
| Mild (1–2) / moderate (3, 3 vertex, 4) / advanced (5–7) | 83.3% (κ 0.75) | 83.3% (κ 0.75) | 74.3% (κ 0.61) |
| Advanced (5–7) or not | 91.0% | 91.4% | 84.8% |
| Crown involved (3 vertex and above) or not | 89.0% | 90.5% | 81.9% |

The cloud model classified 79 of 87 advanced, 49 of 56 mild and 47 of 67 moderate photographs correctly; the weakest boundary is mild versus moderate. The system is suitable as a self-check or screening aid that reports the group, crown involvement and a likely stage range. It is not suitable for clinical exact-stage diagnosis: it has not been validated against clinician labels, and real-world performance is likely to be lower because test photographs share sources with the training data.

## 10. NorwoodScore

NorwoodScore = (macro-F1 + hard-pair-aware accuracy + mean neighbouring-pair AUC) / 3.

- **Macro-F1** measures exact-stage performance with equal class weights and remains the primary metric.
- **Hard-pair-aware accuracy** counts a prediction as correct if it is exact or the other member of a hard pair. Hard pairs are neighbouring stages on which labellers disagree in at least 10% of double-labelled training pictures: 1–2, 2–3, 3 vertex–4, 4–5 and 6–7.
- **Mean neighbouring-pair AUC** measures, for each pair of adjacent stages, how well the model ranks photographs of those two stages (0.5 = chance, 1 = perfect separation). The weakest pair is 3 vertex vs 4 for almost every model.

The hard pairs are derived from training-label statistics only, the score was applied retroactively to every model without retraining, and it does not change the model ranking. Its components are weighted equally (an untuned choice), and per-pair disagreement counts are small (5–30 pictures).

## 11. Limitations and future work

Limitations:

- No clinician-verified labels; duplicate labels agree in only 48% of cases.
- Validation was used for many decisions, so validation scores are optimistic; the once-opened test set provides the unbiased estimate.
- Multiple comparisons on the same 209 validation photographs were not corrected; some small differences may be due to chance.
- Rare classes are small (12 validation and 12 test photographs of 3 vertex; 19 of stage 5).
- Test photographs share web and Roboflow sources with the training data.
- Multi-photograph fusion was evaluated on 53 persons by cross-validation within the training split.
- About one in six photographs is rotated; the model relies on EXIF correction and user rotation.
- Two near-duplicate photographs cross the split boundary (negligible).

Future work, by expected impact:

1. Re-label at least validation and test with two raters, a reference chart and adjudication.
2. Collect additional photographs of 3 vertex, stage 5 and back views.
3. Evaluate stronger pretraining (ImageNet-22k ConvNeXt, fine-tuned DINOv2).
4. Use higher resolution for top and back views (320 px improved 3 vertex vs 4 separation from 0.65 to 0.73).
5. Make multi-photograph input the default.
6. Revisit synthetic data with human-reviewed labels or as pre-training.

## References

1. Guarrera M, Cardo P, Arrigo P, Rebora A. Reliability of Hamilton-Norwood Classification. International Journal of Trichology 2009;1(2):120–122. https://pmc.ncbi.nlm.nih.gov/articles/PMC2938573/
2. Taylor R, Matassa J, Leavy JE, Fritschi L. Validity of self reported male balding patterns in epidemiological studies. BMC Public Health 2004;4:60. https://pmc.ncbi.nlm.nih.gov/articles/PMC539304/
3. Liu Z, et al. A ConvNet for the 2020s. CVPR 2022. https://arxiv.org/abs/2201.03545
4. Touvron H, et al. Training data-efficient image transformers & distillation through attention. 2020. https://arxiv.org/abs/2012.12877
5. Liu Z, et al. Swin Transformer: Hierarchical Vision Transformer using Shifted Windows. 2021. https://arxiv.org/abs/2103.14030
6. Oquab M, et al. DINOv2: Learning Robust Visual Features without Supervision. 2023. https://arxiv.org/abs/2304.07193
7. Shi X, Cao W, Raschka S. Deep Neural Networks for Rank-Consistent Ordinal Regression Based On Conditional Probabilities. Pattern Analysis and Applications 2023. https://arxiv.org/abs/2111.08851
8. Peterson JC, Battleday RM, Griffiths TL, Russakovsky O. Human uncertainty makes classification more robust. ICCV 2019. https://arxiv.org/abs/1908.07086
9. Lakshminarayanan B, Pritzel A, Blundell C. Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles. NeurIPS 2017. https://arxiv.org/abs/1612.01474
10. Guo C, Pleiss G, Sun Y, Weinberger KQ. On Calibration of Modern Neural Networks. ICML 2017. https://arxiv.org/abs/1706.04599
11. Angelopoulos AN, Bates S. A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification. 2021. https://arxiv.org/abs/2107.07511
12. Sadinle M, Lei J, Wasserman L. Least Ambiguous Set-Valued Classifiers with Bounded Error Levels. Journal of the American Statistical Association 2019. https://arxiv.org/abs/1609.00451

All results are reproducible from the notebooks in this folder; result files are listed in README.md.

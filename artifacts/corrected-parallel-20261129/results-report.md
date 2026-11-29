# LiDAR smoke model comparison results

G1 led the held-out car test with **0.943 average precision (AP)** and **0.859 F1**. LP-30cm led the external ARC-6 test with **0.301 AP** and **0.261 F1**, narrowly ahead of LV-30cm. The largest improvement repeated across model families came from providing neighboring voxel context to the local PointNets. All seven runs used seed `20260920`. [Comparison CSV](comparison.csv)

## Experiment

Training used surface-v2 car labels and clean ARC-5, with the existing whole-recording car splits. The sampling schedule targeted 50% smoke-car frames, 35% clean-car frames and 15% clean ARC-5 frames. Towel data, synthetic smoke copying and background masking were excluded. Car selection AP determined the checkpoint, a separate car partition supplied calibration, and the threshold maximized F1 on car selection. Each model used that same threshold on both tests. [Training protocol](../../trainer/README.md#corrected-model-comparison)

All variants were evaluated on the same target frames and scored point counts within each test. Car contained **760 frames**, **9,787,825 scored points** and **67,017 positives (0.685%)**. ARC-6 contained **3,581 frames**, **46,916,532 scored points** and **218,274 positives (0.465%)**. G1 uses a single full scan and GT uses the target and four preceding scans. L1 uses hand-built features within a 10 cm voxel. LV scores each central voxel, and LP scores each point using local features. The 30 cm configurations add the surrounding voxels of a 3 x 3 x 3 neighborhood on the same 10 cm grid. [Run configurations](setup/jobs.json)

## Test results

AP and ROC AUC summarize the ordering of scores across thresholds. Precision, recall, F1 and false-positive rate (FPR) use the threshold fixed on car selection. Brier score is mean squared error of the calibrated probability and the binary label. Lower values are better for FPR and Brier score.

### Held-out car test

| Model | AP | ROC AUC | Precision | Recall | F1 | FPR | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L1 | 0.842 | 0.99866 | 0.517 | 0.971 | 0.675 | 0.625% | 0.00279 |
| G1 | 0.943 | 0.99955 | 0.770 | 0.973 | 0.859 | 0.201% | 0.00193 |
| GT | 0.926 | 0.99948 | 0.723 | 0.978 | 0.832 | 0.258% | 0.00267 |
| LV-10cm | 0.574 | 0.99110 | 0.582 | 0.607 | 0.595 | 0.300% | 0.00436 |
| LV-30cm | 0.883 | 0.99815 | 0.773 | 0.855 | 0.812 | 0.173% | 0.00218 |
| LP-10cm | 0.584 | 0.99142 | 0.571 | 0.627 | 0.598 | 0.324% | 0.00431 |
| LP-30cm | 0.891 | 0.99839 | 0.791 | 0.843 | 0.816 | 0.154% | 0.00212 |

### External ARC-6 test

| Model | AP | ROC AUC | Precision | Recall | F1 | FPR | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L1 | 0.134 | 0.83424 | 0.039 | 0.649 | 0.074 | 7.479% | 0.02307 |
| G1 | 0.021 | 0.65732 | 0.024 | 0.202 | 0.042 | 3.892% | 0.03729 |
| GT | 0.022 | 0.66206 | 0.023 | 0.204 | 0.041 | 4.124% | 0.04389 |
| LV-10cm | 0.092 | 0.93093 | 0.063 | 0.458 | 0.111 | 3.181% | 0.02308 |
| LV-30cm | 0.284 | 0.96060 | 0.157 | 0.607 | 0.249 | 1.529% | 0.01465 |
| LP-10cm | 0.109 | 0.93371 | 0.066 | 0.478 | 0.116 | 3.149% | 0.02156 |
| LP-30cm | 0.301 | 0.96006 | 0.167 | 0.593 | 0.261 | 1.382% | 0.01497 |

![Average precision and F1 for the seven configurations on both test sets](test-performance.png)

## What the comparison shows

1. **The 30 cm neighborhood gave the clearest gain.** Relative to 10 cm, LV gained 0.310 AP on car and 0.192 on ARC-6. LP gained 0.307 on car and 0.192 on ARC-6. On ARC-6, the 30 cm versions also roughly halved the FPR. The wider versions add pooled context to their prediction heads, so the result applies to these configurations as a whole.
2. **The global models performed well on held-out car recordings and transferred poorly to ARC-6.** G1 and GT exceeded 0.92 car AP but both were near 0.02 on ARC-6 and detected about 20% of its labeled positives at their car thresholds. Their ARC-6 AP and ROC AUC were both below those of the local models and L1. The ranking itself weakened on ARC-6, so threshold recalibration alone cannot recover the missing AP. In this run, adding four earlier scans gave GT a small gain in ARC-6 AP over G1 and lower car AP and F1.
3. **LP-30cm trades some recall for higher precision.** LP-30cm had higher ARC-6 precision (16.70% vs 15.66%) and lower FPR (1.382% vs 1.529%), while LV-30cm recovered more labeled positives (60.73% vs 59.26%). L1 recovered the largest share (64.92%), with 3.49 million false positives. The point-level operating cost remains substantial even for LP-30cm, with 645,420 false positives for 129,354 true positives, or about five to one. That count is for individual points and does not measure the number of false alarms.
4. **Class imbalance puts the high ROC AUC in context.** Both 30 cm variants reached about 0.960 ARC-6 ROC AUC. With fewer than five positive labels per thousand scored points, even an FPR near 1.4% can dominate the set of points flagged as smoke. AP, precision and the false-positive count are more revealing for this use case.

## Training and checkpoint selection

All seven runs ended five epochs after their best selection score, consistent with the configured patience. The two 10 cm PointNets peaked at epoch 4 and about 0.715 selection AP. The two 30 cm PointNets peaked at epoch 19 and about 0.965. The loss includes alignment regularization for the global models when configured, so the curves are best read within each model. Markers on the AP plot identify the exported checkpoints.

| Model | Epochs | Best epoch | Best selection AP | Training loss, first to last | Threshold | Resumed |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| L1 | 15 | 10 | 0.9318 | 0.1178 to 0.0152 | 0.174 | No |
| G1 | 13 | 8 | 0.9939 | 0.0779 to 0.0174 | 0.626 | No |
| GT | 13 | 8 | 0.9937 | 0.0802 to 0.0166 | 0.699 | Yes |
| LV-10cm | 9 | 4 | 0.7144 | 0.1390 to 0.0680 | 0.477 | No |
| LV-30cm | 24 | 19 | 0.9643 | 0.0988 to 0.0197 | 0.568 | Yes |
| LP-10cm | 9 | 4 | 0.7149 | 0.1400 to 0.0669 | 0.440 | No |
| LP-30cm | 24 | 19 | 0.9651 | 0.0944 to 0.0190 | 0.636 | Yes |

![Selection average precision and training loss by epoch for all seven runs](training-history.png)

GT, LV-30cm and LP-30cm resumed from full-epoch checkpoints after a Windows file-sharing error in the progress monitor. Their completed histories, both evaluation reports and their recovery logs are preserved. [Run status](status.json) | [Worker logs](logs)

## Scope of the conclusions

The strongest result in this comparison is the repeated improvement from neighborhood context in both local PointNet families. The smaller gap between LP-30cm and LV-30cm, and the differences between G1 and GT, are measured from one seed. ARC-6 is one external recording and has been used in prior experiments. Scores are against the reviewed ARC-6 reference-derived pseudo-labels and the car surface-v2 pilot labels. The comparison does not isolate which scene or labeling differences account for the lower external scores. [Car label notes](../../artifacts/car-training-options-v1/README.md) | [ARC-6 label method](../../labeler/README.md#training-export)

## Counts at the selected threshold

TP is a labeled positive flagged by the model, FP is a labeled negative flagged as positive, and FN is a labeled positive that the model missed. Counts refer to scored points. True negatives and full-precision metrics are in the original test reports alongside each model bundle.

| Model | Car TP | Car FP | Car FN | ARC-6 TP | ARC-6 FP | ARC-6 FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| L1 | 65,085 | 60,708 | 1,932 | 141,693 | 3,492,601 | 76,581 |
| G1 | 65,186 | 19,521 | 1,831 | 44,012 | 1,817,632 | 174,262 |
| GT | 65,538 | 25,055 | 1,479 | 44,478 | 1,925,641 | 173,796 |
| LV-10cm | 40,703 | 29,208 | 26,314 | 99,992 | 1,485,699 | 118,282 |
| LV-30cm | 57,297 | 16,854 | 9,720 | 132,567 | 714,013 | 85,707 |
| LP-10cm | 41,994 | 31,533 | 25,023 | 104,368 | 1,470,606 | 113,906 |
| LP-30cm | 56,524 | 14,970 | 10,493 | 129,354 | 645,420 | 88,920 |

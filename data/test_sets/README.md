# Held-out test sets

These two test sets are used only for evaluation, never for training or threshold tuning. The images are not redistributed here; each `manifest.csv` lists the exact source images, and `scripts/build_test_sets.py` rebuilds the sets from the public datasets.

| Set | Group | Images | Source |
|---|---|---:|---|
| v1 | `ealpr_egypt` | 50 | EALPR Vehicles (Egypt, Arabic-script plates) |
| v1 | `openalpr_us` | 50 | OpenALPR benchmarks, `endtoend/us` |
| v2 | `openalpr_eu` | 50 | OpenALPR benchmarks, `endtoend/eu` |
| v2 | `openalpr_br` | 50 | OpenALPR benchmarks, `endtoend/br` |

Images were sampled at random (seed 42 for v1, seed 7 for v2). Labels are YOLO format, one line per plate: `0 cx cy w h`, normalized to 0–1.

## Known limitations

- **Unlabelled plates.** Each OpenALPR image has one labelled plate, and some EALPR images show unlabelled plates in the background, so reported precision is a lower bound.
- **Label style.** OpenALPR boxes cover mainly the characters rather than the full plate frame, so a correct full-plate box can have IoU below 0.5. The evaluation notebooks also report recall at IoU ≥ 0.3.
- **Possible overlap with pretraining.** Both datasets are public, so the pretrained detectors may have seen some of these images.

## Licences

- OpenALPR benchmarks: AGPL-3.0. https://github.com/openalpr/benchmarks
- EALPR: no licence file; academic use with citation. Youssef, A. R., Sayed, F. R., & Ali, A. A. (2022). A new benchmark dataset for Egyptian license plate detection and recognition. *7th Asia-Pacific Conference on Intelligent Robot Systems (ACIRS)*, 106–111. https://github.com/ahmedramadan96/EALPR

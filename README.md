# Privacy-Preserving Federated License-Plate Detection

Federated fine-tuning of a YOLOv11n license-plate detector across five camera sites in Lebanon, Spain and Egypt, with **CKKS homomorphic encryption** so that the aggregation server never sees an individual site's model update.

This repository contains the license-plate detection application of the AUB EECE 501 Final Year Project *Efficient Privacy-Preserving Federated Learning* (team of four, advisor Prof. Jihad Fahs). The overall project builds a federated learning system that protects client updates with homomorphic encryption and, as its next stage, reduces communication with zeroth-order optimization, evaluated across three applications. The license-plate application in this repository was developed by **Majd Aboul Hosn**.

## Highlights

- **Federated learning works without sharing images.** FedAvg across 5 non-IID sites reaches **83.4% recall, 95.4% of centralized training** (87.4%), averaged over 3 seeds. A site training alone reaches 74.5% on average.
- **Encryption costs traffic, not accuracy.** In a matched run, CKKS changes recall from 83.7% to 83.9% and F1 from 86.3% to 86.2%, within seed noise (±0.8 points). The server only adds ciphertexts.
- **Encrypted traffic cut 10.8×.** Choosing fewer, longer rounds, sending only the neck and head, and the minimal CKKS modulus chain reduces a whole encrypted run from 20.3 GB to 1.9 GB.

## Results

All numbers are plate-weighted over 30 held-out test groups at IoU ≥ 0.5 and come from the CSV files in [`results/`](results). Run `python scripts/summarize_results.py` to regenerate this table.

| Method | Recall | Precision | F1 |
|---|---:|---:|---:|
| Pretrained YOLOv11n (no training) | 75.5% | 89.1% | 81.7% |
| Each site training alone (mean of 5) | 74.5% | 84.0% | 78.7% |
| **Centralized fine-tuning** (all images pooled) | **87.4%** | 92.7% | **90.0%** |
| **FedAvg**, 10 rounds × 2 local epochs (mean of 3 seeds) | **83.4%** | 86.1% | **84.7%** |
| FedAvg, IID control split | 84.4% | 86.6% | 85.5% |
| FedAvg, 5 rounds × 4 local epochs, plaintext | 83.7% | 89.1% | 86.3% |
| FedAvg, 5 rounds × 4 local epochs, **CKKS-encrypted** | 83.9% | 88.6% | 86.2% |

### Communication experiments

Each experiment changes one setting from the 10 × 2 baseline. Data sent is the total over the run for all sites, uploads plus downloads.

| Setting | Recall | mAP50 | Data sent |
|---|---:|---:|---:|
| Baseline: 10 rounds × 2 epochs, whole model | 82.8% | 0.873 | 994 MB |
| 20 rounds × 1 epoch | 81.4% | 0.860 | 1,988 MB |
| 5 rounds × 4 epochs | 83.7% | 0.885 | 497 MB |
| 4 rounds × 5 epochs | 83.5% | 0.885 | 398 MB |
| Send neck + head only | 81.4% | 0.869 | 470 MB |
| Send detection head only | 79.7% | 0.829 | 165 MB |
| 3 of 5 sites per round | 84.6% | 0.880 | 596 MB |
| 5 rounds × 4 epochs, neck + head only | 81.3% | 0.870 | 235 MB |

Single-seed runs; the seed-to-seed standard deviation of recall is 0.8 points, so differences under about 1.6 points are within noise. Full table: [`results/04_fedavg_experiments/experiments_summary.csv`](results/04_fedavg_experiments/experiments_summary.csv).

### Cost of CKKS encryption

Measured with TenSEAL 0.3.16, ring size N = 8192, 128-bit security, on real site updates (2.61 M values per site, packed 4,096 per ciphertext into 637 ciphertexts).

| Modulus chain | Size vs plaintext | MB per site per direction | Encryption time per round | Max error |
|---|---:|---:|---:|---:|
| Standard [60, 40, 40, 60] | 20.4× | 203 | 5.8 s | 3.0e-8 |
| Compact [60, 40, 60] | 14.4× | 143 | 3.4 s | 2.7e-8 |
| **Minimal [60, 60]** (used) | **8.0×** | **80** | **1.9 s** | 3.3e-8 |

FedAvg only adds updates, so the minimal chain, which has no multiplication budget, is enough. All three settings gave identical validation accuracy. In real training, encryption added about 10 seconds to a 22-minute run.

<p align="center">
  <img src="results/04_fedavg_experiments/baseline_curves.png" width="49%" alt="Validation mAP per FedAvg round for non-IID and IID sites">
  <img src="results/06_fedavg_ckks_encrypted/experiments_accuracy_vs_MB.png" width="44%" alt="Validation mAP against total data sent, with and without CKKS">
</p>

## Method

**Task and model.** Single-class license-plate detection with YOLOv11n (2.59 M parameters), starting from a public pretrained plate detector. YOLOv8n and YOLOv11n were first compared on 100 held-out Egyptian and US images: both reached 98% recall on Egyptian plates, and YOLOv11n drew tighter boxes (mAP50-95 0.688 vs 0.429), so it was selected.

**Data and sites.** 3,526 training images, split into five non-IID sites by country and condition. "Hard" sites contain night, distant, motion-blurred and low-quality images.

| Site | Source | Training images |
|---|---|---:|
| Lebanon | Lebanese Plates Detection (Roboflow Universe) | 403 |
| Spain, day | UC3M-LP | 234 |
| Spain, hard | UC3M-LP | 1,156 |
| Egypt, day | EALPR | 347 |
| Egypt, hard | EALPR | 1,386 |

The Lebanese and Egyptian splits group near-duplicate images (same car or listing), so no car appears in both training and test data; Spain uses the official UC3M-LP split.

**Evaluation.** 30 held-out test groups: Lebanese, Spanish and Egyptian test images; synthetic hard versions of each (small, night, blur, heavy JPEG compression, sideways); real night photos; and US plates the model was never trained on. A detection is correct at IoU ≥ 0.5 (confidence ≥ 0.2). The best FedAvg round is chosen on validation data using the Ultralytics fitness score, which weights mAP50-95 most heavily.

**Federated training.** FedAvg with sample-weighted averaging of all weights and BatchNorm statistics. Optimizer SGD, learning rate 0.005, batch 16, 640 × 640 images. The default training budget is 20 epochs, the same as centralized training.

**Encrypted aggregation.**
1. Each site multiplies its update by its weight n_k / N and encrypts it with the shared public key.
2. The server holds only the public context and adds the ciphertexts.
3. The sites decrypt the sum, which is already the weighted average, and continue training.

Only additions happen under encryption.

## Threat model and limitations

- **Honest-but-curious server.** The server cannot decrypt any update. In this prototype the sites share the secret key, so a site that colluded with the server could read another site's update. A separate decryptor, or threshold or multi-key CKKS, would remove this; it is planned as the next design.
- **Simulation.** All sites were simulated on one GPU workstation (NVIDIA RTX 4000 Ada). Network transfer time is not measured; data sent is computed from float32 sizes (plaintext) and serialized ciphertext sizes (CKKS).
- **Seeds.** Only the baseline was repeated over 3 seeds. The other experiments are single runs and should be read against the ±0.8-point seed noise.
- **Data scale.** The Lebanese site has 403 training images; results on Lebanese plates are indicative rather than conclusive.

## Reproducing

### 1. Environment

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Results were produced with PyTorch 2.11 (CUDA 12.8), Ultralytics 8.4 and TenSEAL 0.3.16. Notebooks 01–02 were run on Google Colab, notebooks 03–06 on a local GPU.

### 2. Data

Datasets are not redistributed in this repository.

```bash
git clone https://github.com/ahmedramadan96/EALPR
git clone https://github.com/openalpr/benchmarks
python scripts/build_test_sets.py --ealpr EALPR --openalpr benchmarks --out notebooks
```

This rebuilds the two held-out test sets used in every notebook, `ALPR_test_set_v1.zip` and `ALPR_test_set_v2_new_regions.zip`, exactly from their manifests in [`data/test_sets/`](data/test_sets).

Then download *Lebanese Plates Detection* v5 from [Roboflow Universe](https://universe.roboflow.com/gg-6ss5j/lebanese-plates-detection) in YOLOv11 format and place `Lebanese_Plates_Detection_v5i_yolov11.zip` in `notebooks/`. EALPR and UC3M-LP training images are downloaded by notebook 03 on its first run.

### 3. Notebooks

Run them in order from the `notebooks/` folder. Each notebook writes its results to a zip, and later notebooks reuse the work folders of earlier ones.

| Notebook | What it does | Results | Runtime |
|---|---|---|---|
| `01_compare_pretrained_detectors` | YOLOv8n vs YOLOv11n on the held-out test set | `results/01_*` | minutes (Colab) |
| `02_stress_test` | Both detectors under small, night, blur and low-quality conditions | `results/02_*` | minutes (Colab) |
| `03_centralized_finetuning` | Builds the 3,526-image training set and fine-tunes YOLOv11n centrally | `results/03_*` | ~30 min |
| `04_fedavg_experiments` | FedAvg baseline, sites alone, IID control and experiments A–F | `results/04_*` | ~6 h |
| `05_ckks_feasibility` | CKKS cost, error and accuracy for three parameter settings | `results/05_*` | minutes |
| `06_fedavg_ckks_encrypted` | Encrypted FedAvg (experiment G) with matched plaintext runs | `results/06_*` | ~45 min |

Runtimes for notebooks 03–06 are on an RTX 4000 Ada (excluding the first dataset download). Those notebooks have a `RUN_SIZE = 'smoke'` setting for a quick end-to-end check before a full run.

**Model weights** are not included because they are derived from datasets with academic-use terms. They are available on request.

## Repository structure

```
├── notebooks/        six notebooks, run in order
├── results/          metrics, logs and figures produced by each notebook
├── scripts/
│   ├── build_test_sets.py     rebuilds the held-out test sets from public sources
│   └── summarize_results.py   regenerates the results table above
├── data/test_sets/   manifests of the held-out test images (no images)
├── requirements.txt
└── LICENSE
```

## Data sources and licences

| Dataset | Use | Licence and terms |
|---|---|---|
| [Lebanese Plates Detection v5](https://universe.roboflow.com/gg-6ss5j/lebanese-plates-detection) | Lebanon site and test | ODbL v1.0 |
| [UC3M-LP](https://github.com/ramajoballester/UC3M-LP) | Spain sites and test | ODbL; academic use |
| [EALPR](https://github.com/ahmedramadan96/EALPR) | Egypt sites and test | No licence file; academic use with citation |
| [OpenALPR benchmarks](https://github.com/openalpr/benchmarks) | US, EU and Brazil test sets | AGPL-3.0 |
| [YOLOv11n plate detector](https://huggingface.co/morsetechlab/yolov11-license-plate-detection) | Starting model | AGPL-3.0 |

- UC3M-LP: Ramajo-Ballester, Á., Armingol Moreno, J. M., & de la Escalera Hueso, A. (2024). *Robotics and Autonomous Systems*, 172, 104608.
- EALPR: Youssef, A. R., Sayed, F. R., & Ali, A. A. (2022). A new benchmark dataset for Egyptian license plate detection and recognition. *7th Asia-Pacific Conference on Intelligent Robot Systems (ACIRS)*, 106–111.

## Licence

The code is released under the [GNU AGPL-3.0](LICENSE), as required by its Ultralytics and pretrained-model dependencies. Datasets keep their own licences, listed above.

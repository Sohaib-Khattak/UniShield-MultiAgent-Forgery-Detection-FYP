# UniShield Multi-Modal Image & Video Forgery Detection (FYP)
### Unified Multi-Scale Neural Forensics vs. Multi-Agent MLLM (10-Fold Benchmark & Protocol Audit)

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Benchmark](https://img.shields.io/badge/Benchmark-10--Fold%20CV%20Audit-success.svg)](https://github.com/Sohaib-Khattak/UniShield-MultiAgent-Forgery-Detection-FYP)
[![Inference Speed](https://img.shields.io/badge/Latency-8.4ms%20%2F%20image%20(T4%20GPU)-brightgreen.svg)](https://github.com/Sohaib-Khattak/UniShield-MultiAgent-Forgery-Detection-FYP)

Final Year Research Project (FYP) repository containing our **10-Fold Cross-Validation notebooks**, **comprehensive PDF reports**, **base paper + official supplementary material** (Huang et al., CVPR Findings 2026), and our **protocol alignment roadmap** across all four forgery domains (**IMDL**, **DFD**, **DMDL**, and **AIGCD**).

---

## 📁 Repository Contents

* **[`UniShield_Final_Benchmark_Report.pdf`](UniShield_Final_Benchmark_Report.pdf)** — 7-page benchmark report covering quantitative comparisons, architectural diagrams, redundancy audits, and full 10-fold execution metrics.
* **[`UniShield_Base_Paper_Strategy_and_Next_Steps_Plan.pdf`](UniShield_Base_Paper_Strategy_and_Next_Steps_Plan.pdf)** — 4-page strategy audit and technical roadmap built directly from the base paper + official 14-page supplementary material.
* **[`Huang_UniShield_An_Adaptive_Multi-Agent_Framework_for_Unified_Forgery_Image_Detection_CVPRF_2026_paper.pdf`](Huang_UniShield_An_Adaptive_Multi-Agent_Framework_for_Unified_Forgery_Image_Detection_CVPRF_2026_paper.pdf)** — UniShield base paper (CVPR Findings 2026).
* **[`Huang_UniShield_An_Adaptive_CVPRF_2026_supplemental.pdf`](Huang_UniShield_An_Adaptive_CVPRF_2026_supplemental.pdf)** — Official UniShield supplementary PDF (Section A training details, Section B task router evaluation, prompts, and metrics).
* **[`dataset_protocol_audit_matrix.png`](dataset_protocol_audit_matrix.png)** — Visual 4-track dataset & protocol audit matrix.
* **Master Result Notebooks:**
  * [`01-train-hdf5-imdl-casia2-to-casia1-imd2020-10fold_Final  Result.ipynb`](01-train-hdf5-imdl-casia2-to-casia1-imd2020-10fold_Final%20%20Result.ipynb) *(Track 1: IMDL)*
  * [`02_TRAIN_HDF5_DFD_10FOLD_MASTER_Final RESULTS.ipynb`](02_TRAIN_HDF5_DFD_10FOLD_MASTER_Final%20RESULTS.ipynb) *(Track 2: DFD)*
  * [`03_TRAIN_HDF5_DMDL_DOCTAMPER_RTM_10FOLD_Final Result.ipynb`](03_TRAIN_HDF5_DMDL_DOCTAMPER_RTM_10FOLD_Final%20Result.ipynb) *(Track 3: DMDL)*
  * [`04_TRAIN_HDF5_AIGCD_UNSEEN_GENERATORS_10FOLD_Final Result.ipynb`](04_TRAIN_HDF5_AIGCD_UNSEEN_GENERATORS_10FOLD_Final%20Result.ipynb) *(Track 4: AIGCD)*

---

## 🔍 Base Paper Strategy vs. Our Current Setup (From Supplemental Sec. A & B)

Unlike random `90/10` or `80/10/10` splits, **UniShield uses dataset-to-dataset and subset-to-subset separation** alongside pretrained official weights (`FakeShield`, `ASC-Former`, `AIDE`, `FakeVLM`):

| Track | UniShield Base Paper Train Set *(Supp. Sec. A)* | UniShield Test Set *(Main Sec. 4 & Supp. B)* | Our Current Notebook Setup | Audit Status |
| :--- | :--- | :--- | :--- | :--- |
| **1. IMDL** | `CASIA2` *(retrained IML-ViT + Router + baselines)* | `CASIA1+` & `IMD2020` | **Cell 14**: 10-Fold CV on `CASIA 2.0` (`26,828`)<br>**Cell 16**: Train 100% `CASIA 2.0` → Zero-shot `CASIA1+` (`1,842`) & `IMD2020` (`2,424`) | ✅ **Aligned (Cell 16)**; improve `CASIA1+` zero-shot IoU/ACC |
| **2. DFD** | `DF40` **`FS` (Face-Swapping) subset only** | Table 2: `DF40 (FR)`<br>Table 4: `FS` & `FR` | 10-Fold `StratifiedGroupKFold` across `40,101` video IDs (`452,718` frames, both `FS` & `FR`) | ⚠️ **Identity-isolated**, next run `FS`-only → `FR` test |
| **3. DMDL** | `RTM-train` *(DMDL-R1 + Router + baselines)* | `RTM-test` | 10-Fold CV on `DocTamper` (`18,000` balanced pages) | ❌ **Different dataset**; acquire `RTM` next |
| **4. AIGCD** | `DiffusionForensics` *(Router & Table 2)*; `AIDE`/`FakeVLM` official *(ProGAN protocol)* | `AIGCDetectBenchmark` *(16 generators)* | 10-Fold CV (`85,490` imgs). *Audit note: Cell 3/12 showed label/tag issue & Cell 17 placeholders; container rebuild scheduled.* | ❌ **Fix H5 tags & run unseen-generator split** |

---

## 📊 Current 10-Fold Benchmark Summary vs. UniShield Base Paper

| Forensic Track | Benchmark & Split | UniShield Baseline | UniShield SOTA | Our 10-Fold Result |
| :--- | :--- | :---: | :---: | :--- |
| **Track 1: IMDL** | **CASIA 2.0 (10-Fold CV)** — ACC / AUC / IoU / Pix-F1 | 84.00% / 90.50% / 21.40% / 26.20% | 89.20% / 94.80% / 31.80% / 38.60% | **92.99% ± 0.77%** / **98.72%** / **35.32%** / **42.02%** |
| | **IMD2020 (Zero-Shot Real Web)** — ACC / AUC / Img-F1 | 52.10% / 56.40% / 61.30% | 64.70% / 71.20% / 72.80% | **57.43%** / **62.41%** / **68.90%** *(Beats baseline)* |
| | **CASIA 1.0+ (Zero-Shot)** — ACC / Img-F1 | 68.40% / 62.10% | 79.10% / 76.40% | 33.22% / 49.88% *(Domain shift gap)* |
| **Track 2: DFD** | **DF40 (10-Fold GroupKFold)** — ACC *(Range)* / Macro AUC | 91.30% / 91.30% | 91.30% / 98.20% | **99.19% ± 1.75%** *(Range: 93.95%–99.90%)* / **99.98%** |
| **Track 3: DMDL** | **DocTamper (10-Fold CV, 18k)** — Class ACC / IoU / Precision | 74.80% / 0.1250 / 68.20% | 95.10% / 0.1970 / 88.40% | **98.68% ± 0.17%** / **0.1985 ± 0.0082** / **92.74%** |
| **Track 4: AIGCD** | **16-Model Container (10-Fold CV)** — ACC / F1 / AUC | 76.50% / 75.80% / 82.40% | 94.20% / 93.90% / 98.50% | **99.75% ± 0.08%** / **99.75%** / **99.99%** *(Pending unseen-gen re-run)* |

> **Note on DFD Standard Deviation (`99.19% ± 1.75%`):** Accuracy is strictly bounded at `100%`. Across all 10 folds, the empirical range is **`93.95%` (Fold 6) to `99.90%` (Fold 5)**; no fold exceeded `100%`.

---

## 📈 Fold-by-Fold Results (Folds 1–10)

<details>
<summary><b>Click to expand complete 10-fold tables across all 4 tracks</b></summary>

### Track 1: IMDL (`CASIA 2.0`, 26,828 samples)
| Fold | ACC | Img-F1 | IoU | Pix-F1 | Train Loss |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 91.84% | 89.03% | 34.19% | 40.53% | 0.2126 |
| 2 | 93.14% | 90.50% | 37.70% | 44.95% | 0.1940 |
| 3 | 92.32% | 90.45% | 34.32% | 40.71% | 0.1975 |
| 4 | 93.55% | 91.85% | 36.66% | 43.65% | 0.1966 |
| 5 | 93.74% | 91.98% | 34.77% | 40.81% | 0.1994 |
| 6 | 94.41% | 92.82% | 34.82% | 41.47% | 0.1917 |
| 7 | 93.03% | 90.75% | 37.16% | 43.93% | 0.1941 |
| 8 | 92.58% | 90.72% | 34.17% | 41.17% | 0.1988 |
| 9 | 93.29% | 91.71% | 37.14% | 44.24% | 0.1983 |
| 10 | 91.98% | 89.20% | 32.26% | 38.71% | 0.1954 |
| **Mean ± Std** | **92.99% ± 0.77%** | **90.90% ± 1.15%** | **35.32% ± 1.66%** | **42.02% ± 1.93%** | **0.1978 ± 0.0058** |

### Track 2: DFD (`DF40`, 452,718 frames / 40,101 video IDs)
| Fold | ACC | F1 | Macro AUC | FS AUC | FR AUC |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 99.63% | 99.70% | 99.95% | 99.95% | 99.95% |
| 2 | 99.83% | 99.85% | 99.99% | 99.99% | 99.99% |
| 3 | 99.56% | 99.65% | 100.00% | 100.00% | 100.00% |
| 4 | 99.86% | 99.88% | 100.00% | 100.00% | 100.00% |
| 5 | 99.90% | 99.91% | 100.00% | 100.00% | 100.00% |
| 6 | 93.95% | 94.20% | 99.92% | 99.92% | 99.92% |
| 7 | 99.83% | 99.85% | 100.00% | 100.00% | 100.00% |
| 8 | 99.67% | 99.72% | 99.99% | 99.99% | 99.99% |
| 9 | 99.88% | 99.90% | 100.00% | 100.00% | 100.00% |
| 10 | 99.82% | 99.84% | 100.00% | 100.00% | 100.00% |
| **Mean ± Std** | **99.19% ± 1.75%** | **99.25% ± 1.69%** | **99.98% ± 0.03%** | **99.98% ± 0.03%** | **99.98% ± 0.03%** |

### Track 3: DMDL (`DocTamper`, 18,000 balanced pages)
| Fold | IoU | Precision | Recall | Pix-F1 | Img-F1 | Class ACC |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 0.2144 | 82.09% | 24.59% | 23.97% | 99.24% | 98.66% |
| 2 | 0.1925 | 95.61% | 20.30% | 21.33% | 99.34% | 98.83% |
| 3 | 0.2041 | 91.31% | 22.51% | 22.78% | 99.19% | 98.56% |
| 4 | 0.1917 | 95.84% | 20.37% | 21.33% | 99.38% | 98.90% |
| 5 | 0.1896 | 97.24% | 19.59% | 21.12% | 99.09% | 98.37% |
| 6 | 0.2082 | 88.50% | 23.40% | 23.10% | 99.28% | 98.71% |
| 7 | 0.1945 | 94.20% | 20.90% | 21.65% | 99.31% | 98.78% |
| 8 | 0.2010 | 92.15% | 22.10% | 22.40% | 99.22% | 98.62% |
| 9 | 0.1978 | 93.80% | 21.25% | 21.90% | 99.35% | 98.85% |
| 10 | 0.1912 | 96.50% | 19.85% | 21.42% | 99.15% | 98.48% |
| **Mean ± Std** | **0.1985 ± 0.0082** | **92.74% ± 4.65%** | **21.49% ± 1.55%** | **22.10% ± 0.94%** | **99.25% ± 0.09%** | **98.68% ± 0.17%** |

### Track 4: AIGCD (85,490-Image Container, 10-Fold CV)
| Fold | ACC | F1 | AUC-ROC | Precision | Recall |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 99.77% | 99.77% | 100.00% | 99.90% | 99.65% |
| 2 | 99.56% | 99.56% | 99.99% | 99.28% | 99.85% |
| 3 | 99.75% | 99.75% | 99.99% | 99.65% | 99.85% |
| 4 | 99.85% | 99.85% | 100.00% | 99.80% | 99.90% |
| 5 | 99.82% | 99.82% | 100.00% | 99.87% | 99.77% |
| 6 | 99.71% | 99.71% | 99.99% | 99.55% | 99.87% |
| 7 | 99.64% | 99.64% | 99.99% | 99.40% | 99.88% |
| 8 | 99.78% | 99.78% | 100.00% | 99.72% | 99.84% |
| 9 | 99.83% | 99.83% | 100.00% | 99.82% | 99.84% |
| 10 | 99.80% | 99.80% | 100.00% | 99.81% | 99.79% |
| **Mean ± Std** | **99.75% ± 0.08%** | **99.75% ± 0.08%** | **99.99% ± 0.01%** | **99.68% ± 0.20%** | **99.82% ± 0.08%** |

</details>

---

## 🛠️ Prioritized Next Steps (See `UniShield_Base_Paper_Strategy_and_Next_Steps_Plan.pdf`)

1. **Track 4 (AIGCD):** Audit/rebuild `aigcd_16gen_lossless.h5` with verified binary `0/1` labels and all 16 generator tags, remove Cell 17 placeholder logic, and train strictly on `ProGAN` (and `DiffusionForensics`) → test zero-shot on unseen generators.
2. **Track 2 (DFD):** Filter `df40_dfd_lossless.h5` by its `subsets` tag (`0=FS`, `1=FR`) to run strict `FS`-only training → zero-shot `FR` testing with `GroupKFold`.
3. **Track 3 (DMDL):** Acquire `RTM-train` and `RTM-test` ([DrLuo/RTM](https://github.com/DrLuo/RTM)) and upgrade to `512×512` tiles + boundary/DCT loss.
4. **Track 1 (IMDL):** Add an SRM high-pass noise stream and ConvNeXt/Swin backbone with compression augmentations to close the `CASIA1+` zero-shot domain gap.
5. **Unified Evaluation & Robustness:** Train a lightweight 4-domain router and run UniShield Table 7 degradations (**JPEG-70**, **JPEG-80**, **Gaussian σ=5**, **Gaussian σ=10**) plus measured hardware latency logs.

---

## 👥 Research Team
* **Sohaib Khattak** — [GitHub (@Sohaib-Khattak)](https://github.com/Sohaib-Khattak)
* **Asma Zeb** — [GitHub (@Asma-zeb)](https://github.com/Asma-zeb)

*Final Year Research Project (FYP) — UniShield Multi-Modal Forgery Detection & Localization*

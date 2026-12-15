# results

all experimental results, metrics, and insights from the brain-tumor-bench project.

> this file is updated as results are obtained. check the date stamps for the latest entries.

---

## table of contents

- [dataset verification](#dataset-verification)
- [data split counts](#data-split-counts)
- [provenance audit](#provenance-audit)
- [training results](#training-results)
- [evaluation results — internal test set](#evaluation-results--internal-test-set)
- [evaluation results — external dataset (figshare)](#evaluation-results--external-dataset-figshare)
- [explainability metrics](#explainability-metrics)
- [efficiency metrics](#efficiency-metrics)
- [statistical significance](#statistical-significance)
- [insights and observations](#insights-and-observations)

---

## dataset verification

**date:** 2026-09-10
**verified by:** `scripts/verify_data.py` ✅

### kaggle brain tumor mri

| split | glioma | meningioma | no tumor | pituitary | total |
|---|---|---|---|---|---|
| training | 1,400 | 1,400 | 1,400 | 1,400 | 5,600 |
| testing | 400 | 400 | 400 | 400 | 1,600 |
| **total** | **1,800** | **1,800** | **1,800** | **1,800** | **7,200** |

### figshare brain tumor mri

| class | images |
|---|---|
| glioma | 1,426 |
| meningioma | 708 |
| pituitary | 930 |
| **total** | **3,064** |

- source format: matlab .mat files (v7.3 / HDF5)
- patients: 233
- note: no "no tumor" class in this dataset
- **conversion:** .mat → png complete ✅ (via `scripts/prepare_figshare.py`)
- output: `data/figshare/processed/{glioma, meningioma, pituitary}/`

---

## data split counts

**date:** 2026-09-10
**created by:** `scripts/split_data.py` (seed=42, val_ratio=0.15, stratified) ✅
**split file:** `data/splits/train_val_split.json`

| subset | glioma | meningioma | no tumor | pituitary | total |
|---|---|---|---|---|---|
| train (85%) | 1,190 | 1,190 | 1,190 | 1,190 | 4,760 |
| val (15%) | 210 | 210 | 210 | 210 | 840 |
| test (held-out) | 400 | 400 | 400 | 400 | 1,600 |

---

## provenance audit

**date:** 2026-12-15 (re-run on upright figshare pngs + kaggle train/test)
**script:** `scripts/audit_overlap.py` ✅
**log:** `results/audit_log.json`

### kaggle training (5,600) vs. figshare (3,064, upright)

| check / threshold | pairs | same-class | cross-class | unique kaggle train | unique figshare |
|---|---|---|---|---|---|
| exact sha-256 | 0 | 0 | 0 | 0 (0.00%) | 0 (0.00%) |
| phash dist ≤ 0 | 1,344 | 1,338 | 6 | 1,332 (23.79%) | **1,321 (43.11%)** |
| phash dist ≤ 2 | 1,776 | 1,763 | 13 | 1,586 (28.32%) | **1,599 (52.19%)** |
| phash dist ≤ 4 | 2,437 | 2,392 | 45 | 1,616 (28.86%) | **1,707 (55.71%)** |
| phash dist ≤ 10 | 20,805 | 13,155 | 7,650 | 3,205 (57.23%) | 2,798 (91.32%) |

### kaggle training (5,600) vs. kaggle testing (1,600)

| check / threshold | pairs | same-class | cross-class | unique kaggle train | unique kaggle test |
|---|---|---|---|---|---|
| exact sha-256 | 0 | 0 | 0 | 0 (0.00%) | 0 (0.00%) |
| phash dist ≤ 0 | 698 | 697 | 1 | 485 (8.66%) | **370 (23.12%)** |
| phash dist ≤ 2 | 1,380 | 1,375 | 5 | 777 (13.88%) | **505 (31.56%)** |
| phash dist ≤ 4 | 2,027 | 2,009 | 18 | 1,154 (20.61%) | **714 (44.62%)** |
| phash dist ≤ 10 | 10,024 | 7,130 | 2,894 | 3,698 (66.04%) | 1,431 (89.44%) |

**notes:**
- the earlier `2026-09-11` audit logged 1,762 pairs at `dist ≤ 10` because `scripts/prepare_figshare.py` had exported sideways (`.T`-missing) figshare pngs; on upright images, 43.11% of figshare matches kaggle training at `phash = 0` (`55.71%` at `dist ≤ 4`).
- `dist ≤ 10` is overly permissive for centered brain mri scans (producing 7,650 cross-class pairs on upright figshare); strict thresholds (`dist ≤ 0` or `≤ 4`) and unique image counts are reported above.
- figshare results must be treated strictly as a **sensitivity check only**, never as independent generalisation evidence. internal kaggle train/test near-duplicate overlap (23.12% at `phash = 0`) is also documented as a dataset limitation.

---

## training results

**date:** 2026-09-13
**source:** kaggle GPU (T4) — all 12 runs complete ✅
**logs:** `results/kaggle_runs/{model}/seed_{seed}/log.json`
**checkpoints:** `results/kaggle_runs/{model}/seed_{seed}/best.pt`

### per-run training summary

| model | seed | best epoch | epochs run | best val macro f1 | best val acc |
|---|---|---|---|---|---|
| resnet-50 | 42 | 5 | 12 | 0.9941 | 0.9940 |
| resnet-50 | 1337 | 25 | 30 | 0.9988 | 0.9988 |
| resnet-50 | 2026 | 16 | 23 | 0.9976 | 0.9976 |
| efficientnet-b0 | 42 | 16 | 23 | 0.9988 | 0.9988 |
| efficientnet-b0 | 1337 | 16 | 23 | 0.9988 | 0.9988 |
| efficientnet-b0 | 2026 | 13 | 20 | 0.9988 | 0.9988 |
| vit-b/16 | 42 | 26 | 30 | 0.9905 | 0.9905 |
| vit-b/16 | 1337 | 26 | 30 | 0.9929 | 0.9929 |
| vit-b/16 | 2026 | 15 | 22 | 0.9941 | 0.9940 |
| hybrid cnn-vit | 42 | 23 | 30 | 0.9952 | 0.9952 |
| hybrid cnn-vit | 1337 | 16 | 23 | 0.9941 | 0.9940 |
| hybrid cnn-vit | 2026 | 4 | 11 | 0.9905 | 0.9905 |

### mean val f1 across seeds (val set — not final test set)

| model | mean val macro f1 | mean val acc |
|---|---|---|
| efficientnet-b0 | **0.9988** | **0.9988** |
| resnet-50 | 0.9968 | 0.9968 |
| hybrid cnn-vit | 0.9933 | 0.9933 |
| vit-b/16 | 0.9925 | 0.9925 |

> ⚠️ these are **validation set** metrics only. final rankings will use the held-out test set (1,600 images) — see evaluation results section below.

---

## evaluation results — internal test set

**date:** 2026-12-15 (verified on kaggle tesla t4 gpu; python 3.13.16, torch 2.11.0+cu130, `n_bins=15`)
**source:** kaggle T4 GPU inference on kaggle held-out test set (1,600 images, 400/class)
**detail logs:** `results/test_eval/{model}/seed_{seed}/eval.json`
**summary:** `results/test_eval/summary.json`

### aggregated results (mean ± std across 3 seeds)

| model | accuracy | macro f1 | macro precision | macro recall | auroc | ece |
|---|---|---|---|---|---|---|
| resnet-50 | 0.9531 ± 0.0027 | 0.9522 ± 0.0026 | 0.9571 ± 0.0021 | 0.9531 ± 0.0027 | **0.9857 ± 0.0024** | 0.0315 ± 0.0129 |
| **efficientnet-b0** | **0.9562 ± 0.0022** | **0.9554 ± 0.0023** | **0.9596 ± 0.0021** | **0.9562 ± 0.0022** | 0.9826 ± 0.0026 | 0.0278 ± 0.0058 |
| vit-b/16 | 0.9487 ± 0.0037 | 0.9476 ± 0.0038 | 0.9517 ± 0.0040 | 0.9488 ± 0.0037 | 0.9777 ± 0.0033 | **0.0128 ± 0.0013** |
| hybrid cnn-vit | 0.9483 ± 0.0028 | 0.9470 ± 0.0028 | 0.9522 ± 0.0030 | 0.9483 ± 0.0028 | 0.9800 ± 0.0030 | 0.0189 ± 0.0062 |

> **bold** = best in column. ece = expected calibration error (15 equal-width bins, lower is better).

### per-class f1 (kaggle test, mean ± std across 3 seeds)

| model | glioma | meningioma | no tumor | pituitary |
|---|---|---|---|---|
| resnet-50 | 0.9034 ± 0.0046 | 0.9337 ± 0.0091 | 0.9776 ± 0.0055 | 0.9942 ± 0.0025 |
| efficientnet-b0 | 0.9093 ± 0.0046 | 0.9400 ± 0.0037 | 0.9776 ± 0.0006 | 0.9946 ± 0.0011 |
| vit-b/16 | 0.8985 ± 0.0063 | 0.9380 ± 0.0027 | 0.9639 ± 0.0041 | 0.9900 ± 0.0027 |
| hybrid cnn-vit | 0.8953 ± 0.0034 | 0.9358 ± 0.0038 | 0.9670 ± 0.0020 | 0.9901 ± 0.0047 |

### per-run test results

| model | seed | accuracy | macro f1 | auroc | ece |
|---|---|---|---|---|---|
| resnet-50 | 42 | 0.9494 | 0.9486 | 0.9823 | 0.0140 |
| resnet-50 | 1337 | 0.9556 | 0.9546 | 0.9880 | 0.0446 |
| resnet-50 | 2026 | 0.9544 | 0.9535 | 0.9867 | 0.0360 |
| efficientnet-b0 | 42 | 0.9531 | 0.9521 | 0.9843 | 0.0326 |
| efficientnet-b0 | 1337 | 0.9575 | 0.9567 | 0.9847 | 0.0312 |
| efficientnet-b0 | 2026 | 0.9581 | 0.9573 | 0.9789 | 0.0196 |
| vit-b/16 | 42 | 0.9475 | 0.9463 | 0.9767 | 0.0110 |
| vit-b/16 | 1337 | 0.9537 | 0.9527 | 0.9822 | 0.0134 |
| vit-b/16 | 2026 | 0.9450 | 0.9438 | 0.9742 | 0.0139 |
| hybrid cnn-vit | 42 | 0.9506 | 0.9493 | 0.9836 | 0.0122 |
| hybrid cnn-vit | 1337 | 0.9500 | 0.9487 | 0.9763 | 0.0174 |
| hybrid cnn-vit | 2026 | 0.9444 | 0.9431 | 0.9801 | 0.0271 |

### key observations

- all four models exceed **94.4% accuracy and 94.3% macro f1** on the held-out test set.
- **efficientnet-b0** leads on accuracy (95.62%) and macro f1 (95.54%) — remarkable given it has the fewest parameters (4.01M).
- **resnet-50** leads on auroc (0.9857), suggesting the best class-separation confidence.
- **vit-b/16** has the lowest ece (0.0128) — best calibrated; confidence closely tracks accuracy.
- **glioma** is the lowest-f1 class across all models (0.895–0.909); **pituitary** is the highest-f1 class (0.990–0.995).
- val/test gap is ~4–5% across all models — expected (val is random in-distribution split without patient grouping, test is fixed held-out).
- low variance across seeds (std < 0.004) — training protocol is stable and reproducible.

---

## evaluation results — external dataset (figshare)

**date:** 2026-12-15 (re-evaluated on upright figshare pngs after `.T` fix)

> ⚠️ **sensitivity check only** — not independent generalisation evidence: 43.11% of unique figshare images (1,321/3,064) match kaggle training at `phash = 0` (`55.71%` at `dist ≤ 4`).
> model trained on 4 classes; figshare evaluated on 3 matching classes (glioma, meningioma, pituitary) by slicing logits `[0, 1, 3]`.

### aggregated figshare results (mean ± std across 3 seeds)

| model | accuracy | macro f1 | auroc | ece |
|---|---|---|---|---|
| resnet-50 | 0.9946 ± 0.0020 | 0.9937 ± 0.0020 | 0.9998 ± 0.0001 | 0.0255 ± 0.0006 |
| **efficientnet-b0** | **0.9965 ± 0.0004** | **0.9958 ± 0.0005** | 0.9999 ± 0.0001 | 0.0251 ± 0.0012 |
| vit-b/16 | 0.9954 ± 0.0003 | 0.9946 ± 0.0002 | **1.0000 ± 0.0000** | 0.0265 ± 0.0005 |
| hybrid cnn-vit | 0.9927 ± 0.0034 | 0.9916 ± 0.0037 | 0.9994 ± 0.0002 | **0.0231 ± 0.0012** |

### per-run figshare results (3-class: glioma / meningioma / pituitary)

| model | seed | accuracy | macro f1 | auroc | ece |
|---|---|---|---|---|---|
| resnet-50 | 42 | 0.9918 | 0.9910 | 0.9998 | 0.0249 |
| resnet-50 | 1337 | 0.9954 | 0.9946 | 0.9998 | 0.0263 |
| resnet-50 | 2026 | 0.9964 | 0.9956 | 0.9999 | 0.0254 |
| efficientnet-b0 | 42 | 0.9964 | 0.9957 | 0.9999 | 0.0234 |
| efficientnet-b0 | 1337 | 0.9971 | 0.9964 | 1.0000 | 0.0261 |
| efficientnet-b0 | 2026 | 0.9961 | 0.9953 | 1.0000 | 0.0257 |
| vit-b/16 | 42 | 0.9954 | 0.9946 | 1.0000 | 0.0260 |
| vit-b/16 | 1337 | 0.9958 | 0.9949 | 1.0000 | 0.0272 |
| vit-b/16 | 2026 | 0.9951 | 0.9944 | 1.0000 | 0.0263 |
| hybrid cnn-vit | 42 | 0.9954 | 0.9947 | 0.9997 | 0.0224 |
| hybrid cnn-vit | 1337 | 0.9948 | 0.9937 | 0.9992 | 0.0220 |
| hybrid cnn-vit | 2026 | 0.9879 | 0.9863 | 0.9994 | 0.0248 |

### figshare sensitivity observations

- once exported upright (`.T` fix applied), all four models achieve **99.27%–99.65%** accuracy on figshare — exceeding their held-out kaggle test accuracy (94.83%–95.62%) and directly reflecting the 43.11% exact `phash=0` (`55.71%` `dist ≤ 4`) overlap with kaggle training data.
- the earlier `2026-09-13` evaluation (~91.6%–96.7%) had unknowingly run on sideways-transposed pngs.
- results must not be cited as independent generalisation due to dataset overlap.

---

## explainability metrics

**date:** 2026-12-15 (re-run on kaggle T4 GPU with class-locked `perturbation_stability`)
**source:** `scripts/run_xai.py` — 10 images/class (40 total) per model, best seed each
**detail logs:** `results/xai/{model}/per_image_metrics.json`
**summary:** `results/xai/xai_summary.json`
**overlays:** `results/xai/{model}/overlays/{class}/`

| model | xai method | del-auc ↓ (mean ± std) | stab ↑ (mean ± std) | stab n_valid |
|---|---|---|---|---|
| resnet-50 | grad-cam (`layer4[-1].conv3`) | 0.4011 ± 0.2479 | 0.9847 ± 0.0168 | 40 / 40 |
| **efficientnet-b0** | grad-cam (`features[-1]`) | **0.3483 ± 0.2541** | 0.9369 ± 0.0352 | 40 / 40 |
| vit-b/16 | attention rollout (12 layers) | 0.3909 ± 0.2668 | **0.9998 ± 0.0002** | 40 / 40 |
| hybrid cnn-vit | grad-cam (cnn `layer4`) | 0.4277 ± 0.3843 | 0.8035 ± 0.2509 | 36 / 40 |

> del-auc: deletion faithfulness — lower is better (saliency correctly identifies most important pixels).
> stab: perturbation stability (σ=0.02, 5 trials, spearman corr, target class locked to unperturbed prediction) — higher is better.

### xai key observations

- **efficientnet-b0** has the lowest del-auc (0.3483) — its Grad-CAM maps are the most faithful under the deletion protocol; locking `class_idx` eliminated noise-induced class flips (e.g., `Te-gl_1.jpg`) and reduced stability std from `0.1671` to `0.0352`.
- **vit-b/16** has near-perfect stability (0.9998 ± 0.0002) — attention rollout maps are extremely consistent under noise, confirming that the attention mechanism attends to stable image regions (though attention rollout is class-agnostic).
- **resnet-50** is the most stable CNN (stab=0.9847 ± 0.0168) with low variance — reliable Grad-CAM.
- **hybrid cnn-vit** has the highest del-auc (0.4277) and lowest, most variable stab (0.8035 ± 0.2509, `n_valid=36/40` due to 4 constant/all-zero Grad-CAM maps) — Grad-CAM on the CNN branch alone does not fully reflect the transformer's decision process.
- high stab does not imply low del-auc: ViT has very stable maps (0.9998) but moderate del-auc (0.3909), suggesting attention rollout highlights consistent regions that are not always the most discriminative ones.

---

## efficiency metrics

**date:** 2026-09-13
**source:** `scripts/efficiency_and_significance.py` — cpu (python 3.14, pytorch 2.14.0+cpu)
**detail:** `results/efficiency.json`

| model | params (M) | flops (G) | inference time (ms/img, cpu) |
|---|---|---|---|
| resnet-50 | 23.52 | 4.109 | 44.8 ± 6.1 |
| **efficientnet-b0** | **4.01** | **0.400** | **17.9 ± 2.4** |
| vit-b/16 | 85.80 | 16.867 | 132.8 ± 4.4 |
| hybrid cnn-vit | 37.19 | 4.791 | 58.1 ± 3.6 |

> inference time: batch_size=1, 100 images, cpu only. gpu times would be substantially faster (especially for vit).
> **efficientnet-b0** is the pareto optimum — highest accuracy, fewest params, lowest flops, fastest inference.

---

## statistical significance

**date:** 2026-09-13
**source:** paired t-test on 3 test-set macro f1 values per model pair.
**detail:** `results/significance.json`

### paired t-test p-values for test macro f1 (n=3 seeds)

| model pair | f1 a (mean) | f1 b (mean) | diff | p-value | significant? |
|---|---|---|---|---|---|
| resnet-50 vs efficientnet-b0 | 0.9522 | 0.9554 | −0.0031 | **0.0296** | **✓ p<0.05** |
| resnet-50 vs vit-b/16 | 0.9522 | 0.9476 | +0.0046 | 0.2074 | n.s. |
| resnet-50 vs hybrid | 0.9522 | 0.9470 | +0.0052 | 0.2481 | n.s. |
| efficientnet-b0 vs vit-b/16 | 0.9554 | 0.9476 | +0.0078 | 0.1180 | n.s. |
| efficientnet-b0 vs hybrid | 0.9554 | 0.9470 | +0.0083 | 0.1286 | n.s. |
| vit-b/16 vs hybrid | 0.9476 | 0.9470 | +0.0006 | 0.8118 | n.s. |

> note: n=3 seeds gives low statistical power (df=2). only the efficientnet-b0 vs resnet-50 difference (p=0.030) is significant. all other pairs are not distinguishable with n=3 — differences are small (< 1% absolute) and consistent in direction but not statistically confirmed.

---

## insights and observations

> running log of insights discovered during the project.

### 2026-09-10
- **project initialized.** datasets verified. kaggle has 7,200 images (4 classes, balanced). figshare has 3,064 images (3 classes, imbalanced).
- **figshare has no "no tumor" class** — evaluation on figshare will use 3 classes only.
- **provenance concern noted** — kaggle lists figshare as a source. overlap audit is required before any cross-dataset claims.

### 2026-12-15
- **figshare transpose fix & re-evaluation.** adding `.T` to `scripts/prepare_figshare.py` raised upright figshare accuracy from ~91.6–96.7% to **99.27%–99.65%** across all four models and revealed **43.11%** (`1,321/3,064`) exact `phash=0` overlap (`55.71%` at `dist ≤ 4`) with kaggle training data.
- **internal kaggle train/test leakage.** multi-threshold `phash` audit identified **698** exact `phash=0` pairs covering **370/1,600 (23.12%)** unique test images (`44.62%` at `dist ≤ 4`).
- **class-locked xai.** fixing `class_idx` in `perturbation_stability` removed decision-boundary flip noise (efficientnet-b0 stability std dropped from `0.1671` to `0.0352`) and explicitly recorded `n_valid=36/40` for hybrid cnn-vit.
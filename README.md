# Cabin Age/Gender Baseline (Image-Only)

This project is the **image-only baseline** for in-cabin occupant age/gender estimation from NIR-style facial images. Temporal aggregation, tracking and automotive-SoC optimization are intentionally out of scope for now. The solution uses MobileNet backbone with two heads for age and gender estimation. For age estimation, we are binning age ranges to 10 bins and uses **Deep Label Distributed Learning** loss function. Please refer [DLDL v2 paper](https://ijcai.org/proceedings/2018/0099.pdf) and [webpage] (https://csgaobb.github.io/Projects/DLDL-v2.html) for more information. 

## Dataset size and source

We are using  **UTKFace dataset** dataset for training age/gender estimation training:

- HuggingFace: https://huggingface.co/datasets/nu-delta/utkface
- Full dataset: **23,705 images**, each 200×200 RGB, with labels:
  - `age`, `gender`, `ethnicity`, `date`, `file_name`
- The HF dataset has only a `train` split, so `scripts/prepare_utk.py` creates a deterministic stratified split:
  - **train: 21,334**
  - **valid: 2,371**
  - total: **23,705**

Local artifacts:

| Path | Size |
|---|---|
| `data/raw/` (3 parquet files) | ~1.0 GB |
| `data/utk_images/` (23,705 JPEGs) | ~246 MB |
| `data/utk_cache/` (currently 128×128 cache) | train ~349.5 MB, valid ~38.8 MB; rebuild needed for new `image_size: 224` config (~1.07 GB train, ~119 MB valid) |

## Current status

- Baseline model: **MobileNetV3-Small** with separate age/gender heads.
- Age output: **10 ordered bins**:
  - `child_0_12` (0–12)
  - `teen_13_17` (13–17)
  - `young_18_24` (18–24)
  - `adult_25_34` (25–34)
  - `adult_35_44` (35–44)
  - `adult_45_54` (45–54)
  - `senior_55_64` (55–64)
  - `senior_65_74` (65–74)
  - `senior_75_84` (75–84)
  - `senior_85plus` (85+)
- Age training target: **DLDL-style ordinal soft distributions** centered on bin centers with Gaussian uncertainty (`age_soft_sigma_years: 3.0`).
- Loss: **multiclass focal loss** (`focal_gamma=2.0`) for age (soft targets) and gender, **plus auxiliary expected-age regression** (`age_regression_weight: 0.05`, SmoothL1 on expected age from the DLDL distribution).
- Age regression is **alongside DLDL**, not a replacement: `loss = DLDL_focal + gender_focal + 0.05 * SmoothL1(expected_age, true_age)`.

- Evaluation: confidence-threshold sweep (`0.0, 0.5, 0.6, 0.7, 0.8, 0.9`) reporting coverage, abstention rate, accuracy and balanced accuracy.
- Compact cache: preprocessed uint8 grayscale arrays stored in `data/utk_cache/`, loaded with `mmap_mode="r"` for faster CPU loading and lower memory use.
- Face detection module: **not included yet**. UTKFace images are cropped faces; `src/inference.py` assumes cropped faces. A NIR face detector for raw DMS/OMS frames still needs to be added later.

## Internet dataset notes

Public NIR datasets found online generally do not ship per-subject age/gender labels in freely downloadable files:

| Dataset | Internet source | Labels available | Notes |
|---|---|---|---|
| UTKFace full (`nu-delta/utkface`) | HuggingFace `nu-delta/utkface` — https://huggingface.co/datasets/nu-delta/utkface | age, gender, ethnicity, date, file_name | **Used here**: 23,705 visible RGB faces converted to grayscale NIR-style input; stratified train/valid split |
| CBSR NIR Face Dataset | HuggingFace `EricJaebeom/CBSR-NIR-Face` / Kaggle `gpreda/cbsr-nir-face-dataset` | identity, glasses flag, eye coordinates | 3,940 NIR images; no age/gender labels |
| Tufts Face Database TD_NIR | Kaggle mirrors `wahabarabo/tufts-faces`, `td-nir-a`; Tufts portal http://tdface.ece.tufts.edu/ | aggregate gender/age reported; per-subject labels are not in the public image archives | 112–113 subjects; request/download agreement required for full metadata |
| Nexdata multi-race IR | Kaggle `nexdatafrank/multi-race-infrared-face-recognition-data`; HF `Nexdata-kr/4484-People-Multi-race-Infrared-Face-Recognition-Data` | full dataset advertises age/gender/nationality annotations, but free Kaggle/HF samples contain only a handful of images/sample files | Full dataset is commercial/licensed |

Because no free, fully downloadable NIR age/gender dataset was found, this baseline trains on UTKFace labels with synthetic NIR-style grayscale augmentation. Real NIR domain adaptation (using CBSR/Tufts images or a licensed Nexdata subset) is the next step.

## Project layout

```
cabin_age_gender/
├── configs/baseline.yaml
├── scripts/
│   ├── download_utk.sh          # downloads full 23,705-image UTKFace parquet files
│   ├── prepare_utk.py           # extracts images + stratified train/valid manifests
│   └── build_compact_cache.py   # builds compact uint8 grayscale cache
├── src/
│   ├── constants.py             # 5 age bins + DLDL soft target helper
│   ├── dataset.py               # manifest + compact cache dataset
│   ├── losses.py                # focal loss (soft and hard targets)
│   ├── metrics.py               # threshold sweep + confusion matrix + MAE
│   ├── model.py                 # MobileNetV3-Small multi-task model
│   ├── nir_transforms.py        # grayscale/NIR-style transforms
│   ├── train.py                 # training with DLDL + focal loss
│   ├── evaluate.py              # threshold sweep evaluation
│   └── inference.py             # cropped-image inference with abstention
├── data/
│   ├── raw/                     # full UTKFace parquet files
│   ├── utk_images/              # extracted JPEGs
│   ├── utk_manifest_train.csv
│   ├── utk_manifest_valid.csv
│   └── utk_cache/               # compact uint8 grayscale cache
├── outputs/baseline/            # checkpoints and training metrics (created by training)
└── results/                     # evaluation/inference JSON/CSV outputs
```

## Setup and commands

Run from the project root:

```bash
cd /home/usrname/cabin_age_gender

# 1. Download full UTKFace parquet files (~1 GB) if not already present
bash scripts/download_utk.sh

# 2. Extract images + stratified manifests (already done in this workspace)
python3 scripts/prepare_utk.py --seed 42 --valid-fraction 0.10

# 3. Rebuild compact uint8 grayscale cache for image_size: 224
#    Existing cache is 128x128; without rebuilding, dataset falls back to slower PIL loading.
python3 scripts/build_compact_cache.py --config configs/baseline.yaml

# 4. Free GPU memory before training
#    The TensorFold server currently occupies most of the GB10 GPU memory.
pkill -f tensorfold-dsv41
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv

# 5. Run complete training (GPU selected automatically when available)
python3 src/train.py --config configs/baseline.yaml

# CPU fallback if CUDA allocation still fails:
# CUDA_VISIBLE_DEVICES="" python3 src/train.py --config configs/baseline.yaml

# 6. Plot train/validation loss and accuracy curves
python3 scripts/plot_curves.py \
  --history results/training_history.csv \
  --summary results/training_summary.json \
  --out-dir results

# 7. Evaluate checkpoint with confidence-threshold sweep
python3 src/evaluate.py \
  --config configs/baseline.yaml \
  --checkpoint outputs/baseline/best.pt \
  --output results/baseline_val_metrics.json

# 8. Optional inference on cropped NIR images
python3 src/inference.py \
  --config configs/baseline.yaml \
  --checkpoint outputs/baseline/best.pt \
  --image-dir data/nir_images \
  --output results/nir_inference.csv \
  --confidence-threshold 0.5
```

### Training configuration highlights

`configs/baseline.yaml` currently uses:

- `image_size: 224`
- `batch_size: 64`
- `epochs: 25` (updated for the full-scale GPU run)
- `lr: 0.0001`
- `focal_gamma: 2.0`
- `age_soft_sigma_years: 3.0`
- `num_age_classes: 10`
- `age_regression_weight: 0.05`
- `confidence_thresholds: [0.0, 0.5, 0.6, 0.7, 0.8, 0.9]`
- `default_threshold: 0.5`
- `checkpoint_threshold: 0.0`
- Early stopping:
  - `enabled: true`
  - `monitor: age_expected_mae`
  - `mode: min`
  - `patience: 5`
  - `min_delta: 0.0001`
  - `restore_best_weights: true`

The valid split is stratified by age bin and gender. Target counts:

- train: 21,334
- valid: 2,371
- valid age-bin/gender distribution is approximately 10% per group.

Note: Existing `outputs/baseline/best.pt`, `last.pt`, and metrics files are from the earlier 5-bin, 5-epoch DLDL + focal-loss run. They are incompatible with the new 10-bin age head; running training with the updated config overwrites them with the 25-epoch, 10-bin DLDL + auxiliary expected-age regression run.

## Training curves and early stopping

During training, epoch-level history is written to:

- `results/training_history.csv` — compact CSV with train/val loss components, train/val accuracy, balanced accuracy, expected-age MAE, best metric and patience counter
- `results/baseline_train_history.json` — full epoch history including threshold-sweep metrics
- `results/training_summary.json` — early-stopping summary: monitor, patience, best epoch, best metric, epochs run, and whether early stopping triggered

Early stopping logic monitors validation `age_expected_mae` in `min` mode (lower is better). If it does not improve by at least `min_delta` for `patience` epochs, training stops and the best checkpoint is restored. Note: `age_expected_mae` is computed from the expected age distribution over all validation samples, independent of confidence thresholds.

After training, plot curves:

```bash
python3 scripts/plot_curves.py \
  --history results/training_history.csv \
  --summary results/training_summary.json \
  --out-dir results
```

Generated plots:

- `results/loss_curves.png` — train/validation total loss and component losses (DLDL age, age regression, gender)
- `results/accuracy_curves.png` — train/validation age/gender accuracy and validation balanced accuracy
- `results/combined_balanced_accuracy.png` — validation combined balanced accuracy and expected-age MAE

## Confidence threshold and abstention semantics

- **Threshold is a confidence threshold**, not an age threshold. For each prediction, confidence = max softmax probability.
- If confidence < threshold, prediction is abstained (`abstain`) and is excluded from retained accuracy/balanced accuracy; coverage = fraction retained, abstention_rate = 1 - coverage.
- Threshold is used only during evaluation/inference, not during training loss computation. Training uses all samples regardless of threshold.
- `default_threshold: 0.5`; threshold sweep evaluates `[0.0, 0.5, 0.6, 0.7, 0.8, 0.9]` and reports coverage, abstention_rate, accuracy, balanced_accuracy, per_class_recall.
- `age_expected_mae` is computed over all validation samples, not thresholded; early stopping uses this full-coverage MAE.

## Output metrics

`results/baseline_val_metrics.json` includes:

- threshold sweep for age and gender:
  - `threshold`, `coverage`, `abstention_rate`, `accuracy`, `balanced_accuracy`, `per_class_recall`
- default-threshold metrics (`default_threshold: 0.5`)
- `age_confusion_matrix`
- `age_expected_mae` (using expected age from bin-center probabilities)
- mean confidence for age/gender

## Next steps

1. Run complete training after freeing TensorFold GPU memory.
2. Add a NIR face detector module for raw frames (the current baseline expects cropped faces).
3. Build a small labelled real-NIR validation/adaptation subset from CBSR/Tufts or licensed Nexdata data.
4. Add temporal aggregation/tracking later.

# Event-Vision Baseline (DVSGesture + Voxel Grid + ResNet-18)

A minimal, reproducible baseline for event-camera learning:
- **Dataset:** [DVSGesture] loaded via **Tonic**
- **Representation:** time-binned **voxel grid** (time bins × polarity × H × W)
- **Model:** **ResNet-18** where the first conv is adapted to `in_channels = bins × polarity`
- **Training:** PyTorch (CPU/GPU), mixed precision on CUDA
- **Evaluation & Visuals:** classification report, confusion matrix, sample predictions, errors, training curves

Target users: anyone who wants a clean starting point for event-vision without wrestling with tooling.

---

## Repo Layout

```
evlab/
├─ src/
│  ├─ __init__.py
│  ├─ dataset.py              # DVSGesture → ToVoxelGrid
│  ├─ dataset_cached.py       # (optional) on-disk caching of voxelized samples
│  ├─ models.py               # ResNet-18 with dynamic conv1 in_channels
│  ├─ train.py                # training loop (AMP, checkpointing, CSV logging)
│  ├─ eval.py                 # per-class report + confusion matrix
│  ├─ sanity_check.py         # one-sample voxel sanity image
│  ├─ viz_voxel.py            # dumps per-time-bin PNGs for one sample
│  └─ make_visuals.py         # one-liner: curves + confusion + sample preds + errors
├─ runs/                      # outputs (checkpoints, metrics.csv, plots)
├─ data/                      # dataset cache (downloaded automatically by Tonic)
└─ cache/                     # (optional) DiskCachedDataset files
```

> The code uses the **Tonic** library for datasets/transforms and auto-downloads DVSGesture the first time you access it.

---

## Quick Start

### 0) Environment

Python 3.10 is assumed. Create an env and install deps:

**CPU-only**
```bash
conda create -n evcam python=3.10 -y
conda activate evcam
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install tonic==1.6.0 "numpy==1.26.4" matplotlib tqdm scikit-learn pyyaml
```

**GPU (CUDA 12.8 wheels)**
```bash
conda create -n evcam python=3.10 -y
conda activate evcam
# Installs PyTorch with bundled CUDA runtime (no local CUDA toolkit required)
pip install --upgrade --force-reinstall torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/cu128
pip install tonic==1.6.0 "numpy==1.26.4" matplotlib tqdm scikit-learn pyyaml
# Verify:
python -c "import torch; print('CUDA:', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
```

### 1) Sanity check (downloads data)

```bash
cd ~/evlab
python -m src.sanity_check
# Output: prints voxel shape and writes sanity_sample.png
```

### 2) Train

```bash
# Common knobs are passed as env vars:
# EV_DATA (dataset root), EV_BINS (time bins), EV_EPOCHS, EV_BATCH
EV_BINS=20 EV_EPOCHS=30 EV_BATCH=64 python -m src.train
```

Outputs go to `runs/dvsgesture/`:
- `best.pth` / `last.pth`
- `metrics.csv` (epoch, train_loss, val_acc)

### 3) Evaluate

```bash
# Make sure EV_BINS matches the checkpoint's channels (bins×polarity).
EV_BINS=20 python -m src.eval
# Prints classification report and writes runs/dvsgesture/confusion_matrix.png
```

### 4) Visualize everything (one command)

```bash
# Generates: train_loss.png, val_acc.png, confusion_matrix.png,
#            sample_preds.png, error_examples.png
python -m src.make_visuals

# Optional: be explicit about which checkpoint to visualize
EV_BINS=20 EV_CKPT=runs/dvsgesture/best.pth python -m src.make_visuals
```

---

## How it Works

### Data → Voxel Grid

`src/dataset.py`:
- Loads `tonic.datasets.DVSGesture(train|test)` (auto-downloads on first use).
- Wraps with `tonic.transforms.ToVoxelGrid(sensor_size=(H,W), n_time_bins=B)`.
- Each sample yields a tensor shaped `(T, P, H, W)` where P=2 polarities.

### Model

`src/models.py`:
- Standard `torchvision.models.resnet18` with `weights=None`.
- Replace `conv1` so `in_channels = T × P`.
- Replace `fc` so `out_features = 11` (DVSGesture classes).

### Shapes in the trainer

`train.py` and `eval.py` use `_to_bchw`:
- Inputs arrive as `(B, T, P, H, W)`.
- We reshape to `(B, C, H, W)` with `C = T × P` for a 2D CNN.

### Training details

- **Optimizer:** AdamW(lr=1e-3, weight_decay=1e-4)
- **Scheduler:** cosine annealing
- **Loss:** CE (optionally with label_smoothing=0.1)
- **Mixed precision** on CUDA: `torch.amp.autocast('cuda', ...)`
- **DataLoader:** `num_workers=4, pin_memory=True, persistent_workers=True` on GPU
- **Checkpoints:** `runs/dvsgesture/best.pth`, `last.pth`
- **Metrics:** `runs/dvsgesture/metrics.csv`

### Visualizations

- **Confusion matrix:** `python -m src.eval` or `python -m src.make_visuals`  
    → `runs/dvsgesture/confusion_matrix.png`
- **Training curves:** `python -m src.make_visuals`  
    → `train_loss.png`, `val_acc.png`
- **Sample predictions:** `python -m src.make_visuals`  
    → `sample_preds.png` (grid of test examples with pred/true/conf)
- **Errors only:** `python -m src.make_visuals`  
    → `error_examples.png`

You can open them on Ubuntu with:
```bash
xdg-open runs/dvsgesture/confusion_matrix.png
```

---

### Tonic vs NumPy 2.x
Use `pip install "numpy==1.26.4" tonic==1.6.0"`.

## Notes
- This repo purposefully stays simple: no complex temporal heads or 3D CNNs—great for first-principles and debugging.
- DVSGesture is downloaded by Tonic at first use; see the dataset page for license/terms.

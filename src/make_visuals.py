import os, csv, math, json
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.nn.functional import softmax

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix

from src.dataset import make_dvsgesture
from src.models import make_resnet18
from src.train import _to_bchw

# ---------- helpers ----------

def get_out_dir():
    ev_out = os.environ.get("EV_OUTDIR")
    if ev_out: return ev_out
    ck = os.environ.get("EV_CKPT")
    if ck: return os.path.dirname(ck)
    return "runs/dvsgesture"

def _extract_conv1_weight(state):
    """Find a conv1.weight tensor in a (possibly nested) state dict."""
    if isinstance(state, dict):
        # direct hit
        if "conv1.weight" in state and torch.is_tensor(state["conv1.weight"]):
            return state["conv1.weight"]
        # nested common keys
        for nest in ("model_state_dict", "state_dict", "model"):
            if nest in state and isinstance(state[nest], dict):
                w = _extract_conv1_weight(state[nest])
                if w is not None:
                    return w
        # heuristic search
        for k, v in state.items():
            if isinstance(v, torch.Tensor) and (k.endswith("conv1.weight") or "conv1.weight" in k):
                return v
    return None

def pick_ckpt_and_channels(device, out_dir):
    """Pick a checkpoint and read its conv1.in_channels safely."""
    forced = os.environ.get("EV_CKPT")
    cands = [forced] if forced else [
        os.path.join(out_dir, "best.pth"),
        os.path.join(out_dir, "last.pth"),
    ]
    cands = [c for c in cands if c and os.path.exists(c)]
    if not cands:
        raise FileNotFoundError(
            f"No checkpoint found. Tried: {os.path.join(out_dir,'best.pth')} and last.pth. "
            "Set EV_CKPT to a specific file."
        )
    ck = cands[0]
    sd = torch.load(ck, map_location=device)
    w = _extract_conv1_weight(sd)
    if w is None:
        raise KeyError("Could not find conv1.weight in checkpoint. Is this a valid state_dict?")
    in_c = int(w.shape[1])
    return ck, in_c

def to_img(vox):
    """Reduce (T,P,H,W) or (C,H,W) to 2D for display."""
    a = np.asarray(vox)
    if a.ndim == 4:   # (T,P,H,W)
        a = a.sum(axis=(0,1))
    elif a.ndim == 3: # (C,H,W)
        a = a.sum(axis=0)
    a = a - a.min()
    if a.max() > 0: a = a / a.max()
    return a

def load_model_and_data(device, use_amp, out_dir):
    ckpt, ckpt_c = pick_ckpt_and_channels(device, out_dir)
    req_bins = os.environ.get("EV_BINS")
    n_time_bins = int(req_bins) if req_bins is not None else ckpt_c

    test_ds = make_dvsgesture(root=os.environ.get("EV_DATA","./data"),
                              train=False, n_time_bins=n_time_bins)
    bs = int(os.environ.get("EV_BATCH","64"))
    dl = DataLoader(test_ds, batch_size=bs, shuffle=False,
                    num_workers=4 if device.type=='cuda' else 2,
                    pin_memory=(device.type=='cuda'), persistent_workers=(device.type=='cuda'))

    x0,_ = next(iter(dl))
    C = _to_bchw(x0).shape[1]
    if C != ckpt_c and req_bins is not None:
        print(f"[WARN] EV_BINS={n_time_bins} -> in_channels={C}, but checkpoint expects {ckpt_c}. "
              f"Consider matching EV_BINS to the checkpoint.")

    n_classes = getattr(test_ds, "num_classes", 11)
    model = make_resnet18(C, n_classes=n_classes).to(device)
    sd = torch.load(ckpt, map_location=device)
    model.load_state_dict(sd, strict=False)
    model.eval()

    classes = getattr(test_ds, "classes", [str(i) for i in range(n_classes)])
    return model, dl, classes, n_time_bins, ckpt

# ---------- visuals ----------

def plot_confusion_matrix(model, dl, classes, out_dir, device, use_amp):
    y_true, y_pred = [], []
    with torch.no_grad():
        for x,y in dl:
            x = _to_bchw(x.float()).to(device, non_blocking=True)
            with torch.amp.autocast('cuda', enabled=use_amp):
                logits = model(x)
            y_true.append(y.numpy())
            y_pred.append(logits.argmax(1).cpu().numpy())
    y_true = np.concatenate(y_true); y_pred = np.concatenate(y_pred)

    print(classification_report(y_true, y_pred, target_names=classes, digits=3))

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    fig, ax = plt.subplots(figsize=(8,6))
    im = ax.imshow(cm, interpolation='nearest')
    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes, rotation=45, ha='right')
    ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "confusion_matrix.png")
    plt.savefig(out, dpi=150); plt.close(fig)
    print("Saved:", out)

def plot_training_curves(out_dir):
    csv_path = os.path.join(out_dir, "metrics.csv")
    if not os.path.exists(csv_path):
        alt = "runs/dvsgesture/metrics.csv"
        if os.path.exists(alt): csv_path = alt
        else:
            print("[INFO] No metrics.csv found; skipping training curves.")
            return
    epochs, loss, acc = [], [], []
    with open(csv_path) as f:
        r = csv.DictReader(f)
        for row in r:
            epochs.append(int(row["epoch"]))
            loss.append(float(row["train_loss"]))
            acc.append(float(row["val_acc"]))
    if not epochs:
        print("[INFO] metrics.csv is empty; skipping curves.")
        return

    plt.figure()
    plt.plot(epochs, loss)
    plt.xlabel("Epoch"); plt.ylabel("Train loss"); plt.title("Training Loss")
    plt.tight_layout()
    out1 = os.path.join(out_dir, "train_loss.png")
    plt.savefig(out1, dpi=150); plt.close()
    print("Saved:", out1)

    plt.figure()
    plt.plot(epochs, acc)
    plt.xlabel("Epoch"); plt.ylabel("Val accuracy"); plt.title("Validation Accuracy")
    plt.tight_layout()
    out2 = os.path.join(out_dir, "val_acc.png")
    plt.savefig(out2, dpi=150); plt.close()
    print("Saved:", out2)

def plot_sample_preds(model, dl, classes, out_dir, device, use_amp, N=16):
    imgs, trues, preds, confs = [], [], [], []
    with torch.no_grad():
        for x,y in dl:
            for i in range(x.shape[0]):
                if len(imgs) >= N: break
                imgs.append(to_img(x[i]))
                trues.append(int(y[i]))
            x = _to_bchw(x.float()).to(device, non_blocking=True)
            with torch.amp.autocast('cuda', enabled=use_amp):
                logits = model(x)
                prob = softmax(logits, dim=1).cpu().numpy()
            for p in prob:
                if len(preds) >= N: break
                k = int(p.argmax())
                preds.append(k); confs.append(float(p[k]))
            if len(imgs) >= N: break

    cols = 4; rows = math.ceil(len(imgs)/cols)
    fig = plt.figure(figsize=(cols*3, rows*3))
    for i in range(len(imgs)):
        ax = plt.subplot(rows, cols, i+1)
        ax.imshow(imgs[i], interpolation='nearest')
        t = classes[trues[i]]; p = classes[preds[i]]
        good = "✓" if trues[i]==preds[i] else "✗"
        ax.set_title(f"{good} pred: {p}\ntrue: {t}\nconf: {confs[i]:.2f}", fontsize=9)
        ax.axis("off")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "sample_preds.png")
    plt.tight_layout(); plt.savefig(out, dpi=150); plt.close(fig)
    print("Saved:", out)

def plot_error_examples(model, dl, classes, out_dir, device, use_amp, N=16):
    wrong_imgs, wrong_true, wrong_pred, wrong_conf = [], [], [], []
    with torch.no_grad():
        for x,y in dl:
            x_cuda = _to_bchw(x.float()).to(device, non_blocking=True)
            with torch.amp.autocast('cuda', enabled=use_amp):
                logits = model(x_cuda)
            prob = softmax(logits, dim=1).cpu().numpy()
            pred = prob.argmax(1); conf = prob.max(1)
            for i in range(x.shape[0]):
                if pred[i] != y[i]:
                    wrong_imgs.append(to_img(x[i]))
                    wrong_true.append(int(y[i]))
                    wrong_pred.append(int(pred[i]))
                    wrong_conf.append(float(conf[i]))
                if len(wrong_imgs) >= N: break
            if len(wrong_imgs) >= N: break

    if not wrong_imgs:
        print("[INFO] No errors found in the first batches; skipping error_examples.png")
        return

    cols = 4; rows = math.ceil(len(wrong_imgs)/cols)
    fig = plt.figure(figsize=(cols*3, rows*3))
    for i in range(len(wrong_imgs)):
        ax = plt.subplot(rows, cols, i+1)
        ax.imshow(wrong_imgs[i], interpolation='nearest')
        ax.set_title(f"pred: {classes[wrong_pred[i]]}\ntrue: {classes[wrong_true[i]]}\nconf: {wrong_conf[i]:.2f}", fontsize=9)
        ax.axis("off")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "error_examples.png")
    plt.tight_layout(); plt.savefig(out, dpi=150); plt.close(fig)
    print("Saved:", out)

# ---------- main ----------

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    out_dir = get_out_dir()
    os.makedirs(out_dir, exist_ok=True)

    # Curves from metrics.csv (if present)
    plot_training_curves(out_dir)

    # Model + data (auto-matches checkpoint channels; EV_BINS can override)
    model, dl, classes, n_time_bins, ckpt = load_model_and_data(device, use_amp, out_dir)
    print(f"Using bins={n_time_bins}  |  checkpoint={ckpt}")
    # 1) Confusion matrix (+ per-class report to console)
    plot_confusion_matrix(model, dl, classes, out_dir, device, use_amp)
    # 2) Sample predictions grid
    N = int(os.environ.get("EV_VIS_N","16"))
    plot_sample_preds(model, dl, classes, out_dir, device, use_amp, N=N)
    # 3) Error-only grid
    plot_error_examples(model, dl, classes, out_dir, device, use_amp, N=N)

if __name__ == "__main__":
    main()

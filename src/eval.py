import os, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix

from src.dataset import make_dvsgesture
from src.models import make_resnet18
from src.train import _to_bchw

def pick_ckpt_and_channels(device):
    forced = os.environ.get("EV_CKPT")
    cands = [forced] if forced else [
        os.path.join("runs","dvsgesture","best.pth"),
        os.path.join("runs","dvsgesture","last.pth"),
    ]
    cands = [c for c in cands if c and os.path.exists(c)]
    if not cands:
        raise FileNotFoundError("No checkpoint found (best.pth/last.pth or EV_CKPT).")
    # Read conv1.in_channels from the first checkpoint that has it
    for ck in cands:
        sd = torch.load(ck, map_location=device)
        w = sd.get("conv1.weight", None)
        if w is None:
            w = sd["conv1.weight"]  # if saved as pure state_dict
        return ck, int(w.shape[1])
    # Fallback: return first (shouldn't happen)
    return cands[0], None

def main():
    root = os.environ.get("EV_DATA","./data")
    req_bins = os.environ.get("EV_BINS")  # optional user override
    bs = int(os.environ.get("EV_BATCH","64"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    # pick ckpt and get its input channels (time bins * polarity)
    ckpt, ckpt_c = pick_ckpt_and_channels(device)
    print(f"Loading checkpoint: {ckpt} (conv1.in_channels={ckpt_c})")

    # Build test set with either user-requested bins or the checkpoint's channels
    n_time_bins = int(req_bins) if req_bins is not None else ckpt_c

    test_ds = make_dvsgesture(root=root, train=False, n_time_bins=n_time_bins)
    dl = DataLoader(test_ds, batch_size=bs, shuffle=False, num_workers=4, pin_memory=True)

    # infer channels from data (handles polarity internally)
    x0,_ = next(iter(dl))
    x0 = _to_bchw(x0)
    C = x0.shape[1]
    n_classes = 11
    classes = getattr(test_ds, "classes", [str(i) for i in range(n_classes)])

    # If user forced EV_BINS and it doesn't match the ckpt, warn
    if req_bins is not None and C != ckpt_c:
        print(f"[WARN] EV_BINS={n_time_bins} -> in_channels={C}, "
              f"but checkpoint expects {ckpt_c}. Adjust EV_BINS or use EV_CKPT.")

    model = make_resnet18(C, n_classes).to(device)
    sd = torch.load(ckpt, map_location=device)
    model.load_state_dict(sd, strict=False)
    model.eval()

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

    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
    fig, ax = plt.subplots(figsize=(8,6))
    im = ax.imshow(cm, interpolation='nearest')
    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_xticks(range(n_classes)); ax.set_xticklabels(classes, rotation=45, ha='right')
    ax.set_yticks(range(n_classes)); ax.set_yticklabels(classes)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    os.makedirs("runs/dvsgesture", exist_ok=True)
    out = "runs/dvsgesture/confusion_matrix.png"
    plt.savefig(out, dpi=150)
    print(f"Saved: {out}")

if __name__ == "__main__":
    main()

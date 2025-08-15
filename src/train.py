import os, csv, json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import make_dvsgesture
from src.models import make_resnet18

def _to_bchw(x):
    # (B,T,P,H,W) -> (B,C,H,W); if already (B,C,H,W), keep
    if x.ndim == 5:
        B,T,P,H,W = x.shape
        return x.reshape(B, T*P, H, W)
    elif x.ndim == 4:
        return x
    else:
        raise RuntimeError(f"Unexpected batch shape: {tuple(x.shape)}")

def main():
    root = os.environ.get("EV_DATA", "./data")
    n_time_bins = int(os.environ.get("EV_BINS", "10"))
    epochs = int(os.environ.get("EV_EPOCHS", "20"))
    bs = int(os.environ.get("EV_BATCH", "64"))  # bump a bit on GPU

    # Speed knobs
    torch.backends.cudnn.benchmark = True
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")

    out_dir = "runs/dvsgesture"
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "metrics.csv")
    if not os.path.exists(log_path):
        import csv
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch","train_loss","val_acc"])

    train_ds = make_dvsgesture(root=root, train=True,  n_time_bins=n_time_bins)
    test_ds  = make_dvsgesture(root=root, train=False, n_time_bins=n_time_bins)

    # On GPU: pin_memory + more workers helps
    train_dl = DataLoader(train_ds, batch_size=bs, shuffle=True,
                          num_workers=4, pin_memory=True, persistent_workers=True)
    test_dl  = DataLoader(test_ds,  batch_size=bs, shuffle=False,
                          num_workers=4, pin_memory=True, persistent_workers=True)

    # infer channels
    x0,_ = next(iter(train_dl))
    x0 = _to_bchw(x0)
    in_channels = x0.shape[1]
    n_classes = 11

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = make_resnet18(in_channels, n_classes).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    lossf = nn.CrossEntropyLoss(label_smoothing=0.1)

    use_amp = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    best_acc = 0.0

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        pbar = tqdm(train_dl, ncols=100, desc=f"epoch {epoch+1}/{epochs}")
        for x,y in pbar:
            x = _to_bchw(x).float().to(device, non_blocking=True)
            y = y.long().to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=use_amp):
                out = model(x)
                loss = lossf(out, y)

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            running_loss += loss.item() * y.size(0)
            pbar.set_postfix(loss=f"{loss.item():.3f}")
        sched.step()
        train_loss = running_loss / len(train_ds)

        # validation
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for x,y in test_dl:
                x = _to_bchw(x).float().to(device, non_blocking=True)
                y = y.long().to(device, non_blocking=True)
                with torch.cuda.amp.autocast(enabled=use_amp):
                    pred = model(x).argmax(1)
                correct += (pred == y).sum().item()
                total += y.numel()
        val_acc = correct / total
        print(f"val acc: {val_acc:.3f}")

        # save checkpoints
        torch.save(model.state_dict(), os.path.join(out_dir, "last.pth"))
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), os.path.join(out_dir, "best.pth"))
            print(f"** new best: {best_acc:.3f} (saved to best.pth)")
            
            # Write parameters for the best model
            with open(os.path.join(out_dir, "params.json"), "w") as f:
                json.dump({
                    "n_time_bins": n_time_bins,
                    "in_channels": in_channels,
                    "n_classes": n_classes
                }, f, indent=2)

        # log row
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch+1, f"{train_loss:.6f}", f"{val_acc:.6f}"])

if __name__ == "__main__":
    main()

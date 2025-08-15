import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt

from src.dataset import make_dvsgesture

root = os.environ.get("EV_DATA", "./data")
ds = make_dvsgesture(root=root, train=True, n_time_bins=10)
vox, label = ds[0]  # usually (T, P, H, W) or already (C, H, W)

# ensure numpy array
vox = np.asarray(vox)

print("voxel grid shape:", vox.shape, "label:", label)

# Reduce to 2D for visualization
if vox.ndim == 4:   # (T, P, H, W)
    img = vox.sum(axis=(0, 1))
elif vox.ndim == 3: # (C, H, W)
    img = vox.sum(axis=0)
else:
    raise RuntimeError(f"Unexpected voxel ndim: {vox.ndim}")

plt.imshow(img, interpolation='nearest')
plt.title(f"Sum over time+polarity (label={label})")
plt.savefig("sanity_sample.png", dpi=150)
print("Saved sanity_sample.png")

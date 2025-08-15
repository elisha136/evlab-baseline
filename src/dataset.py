import tonic
from tonic import datasets, transforms

def make_dvsgesture(root: str = "./data", train: bool = True, n_time_bins: int = 10):
    """
    Returns a DVSGesture dataset that yields voxel grids per sample.
    Voxel grid shape is typically (T, P, H, W) where:
      T = n_time_bins, P = polarity channels (often 2), H,W = 128x128.
    """
    base = datasets.DVSGesture(save_to=root, train=train)  # read sensor_size (x, y, p)
    rep  = transforms.ToVoxelGrid(sensor_size=base.sensor_size, n_time_bins=n_time_bins)
    return datasets.DVSGesture(save_to=root, train=train, transform=rep)

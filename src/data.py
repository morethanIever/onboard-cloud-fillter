import glob, json
import numpy as np
import torch
from torch.utils.data import Dataset

BANDS_13 = list(range(13))
BANDS_4 = [1, 2, 3, 7]          # B02, B03, B04, B08
IGNORE = 255                    # label value skipped by loss and metrics
SCALE = 1e-4


def augment(img, lbl):
    """Same rotation/flip for image and label; one brightness gain for all bands."""
    k = int(torch.randint(4, (1,)))
    img = np.rot90(img, k, axes=(1, 2))
    lbl = np.rot90(lbl, k)
    if torch.rand(1) < 0.5:
        img, lbl = img[:, :, ::-1], lbl[:, ::-1]
    gain = float(torch.empty(1).uniform_(0.9, 1.1))
    return img * gain, lbl


class CloudDataset(Dataset):
    def __init__(self, root, split, stats_path="results/band_stats.json",
                 bands=None, augment=False):
        self.imgs = sorted(glob.glob(f"{root}/{split}/*_img.npy"))
        assert self.imgs, f"no patches in {root}/{split}"
        self.bands = BANDS_13 if bands is None else list(bands)
        st = json.load(open(stats_path))
        self.mean = np.array(st["mean"], np.float32)[self.bands, None, None]
        self.std = np.array(st["std"], np.float32)[self.bands, None, None]
        self.augment = augment

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        img = np.load(self.imgs[i])[self.bands].astype(np.float32) * SCALE
        lbl = np.load(self.imgs[i].replace("_img", "_lbl")).astype(np.int64)
        lbl[lbl > 3] = IGNORE
        if self.augment:
            img, lbl = augment(img, lbl)
        img = (img - self.mean) / self.std
        return (torch.from_numpy(np.ascontiguousarray(img)),
                torch.from_numpy(np.ascontiguousarray(lbl)))

    def pos(self, i):
        """Row position in the CloudSEN12+ table (from the file name)."""
        return int(self.imgs[i].split("/")[-1].split("_")[0])
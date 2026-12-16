# Day 02 — Loader, metrics and baselines

Dec 14, 2026

By tonight the training loader is finished (normalized, augmented, checked by eye), `eval.py` scores any mask against the labels, and `results/baselines.csv` holds the numbers every model must beat. **Checkpoint:** one full pass over the train loader with no NaNs, and a baselines table on the 200 test patches.

| Block | Time |
| --- | --- |
| Study | 40 min |
| Step 1 — Setup and band statistics | 45 min |
| Step 2 — Full data.py | 60 min |
| Step 3 — Sanity plots and speed | 30 min |
| Step 4 — eval.py | 45 min |
| Step 5 — Baselines | 75 min |
| Checks and lab log | 20 min |

## What Day 1 showed and what changes today

| Day 1 finding | Effect on today |
| --- | --- |
| Patches load as (13, 512, 512), not 509 | No padding and no padding mask. Skip that part of the original plan. |
| Split by `roi_id` hash: 8,490 / 535 / 975 high-quality patches | Keep it. Band statistics come from **train only**. |
| Cache: 800 / 200 / 200 patches, 50 per cloud-cover bin per split in val/test | Baselines run on the 200 test patches. |
| Computed class shares matched the metadata | Labels are trustworthy; one patch had `clear_percentage` = -1 in the metadata, so never use metadata percentages as labels. |
| B10 max \~544 (0.05 reflectance) | Same 1e-4 scale; normalization per band takes care of its small range. |
| The table also has a `tortilla:data_split` column | It is the dataset's own split. You used `roi_id` instead, which is fine; mention it in the write-up. Optional 2-minute check in Step 1. |

**Workflow today:** write `src/*.py` in VS Code on your laptop, push, then `!git pull` in Kaggle. Run experiments and plots in the notebook.

## Study (40 min)

**1. Normalization.** Each band has its own range (B10 tops out near 0.05, B11 near 0.4). Without scaling, the network treats large-range bands as more important. Z-score each band with its train mean and standard deviation:

```latex
x' = \frac{x - \mu_b}{\sigma_b}
```

Compute μ and σ on **train only**. Using val or test pixels leaks information about them into training, which makes your scores look better than they are. The same stats must be used later on the edge device, so save them to a file.

**2. Class imbalance.** Clear pixels usually dominate, and cloud shadow is rare. A model can score high pixel accuracy while ignoring shadow completely. Two remedies you will use on Day 3: class weights in the cross-entropy loss (rare classes count more) and Dice loss (it measures overlap per class, so small classes matter). Today you only measure the imbalance.

**3. Safe augmentations.** A satellite can see the ground from any rotation, so 90° rotations and flips create valid new samples. Apply the identical transform to the image and the label. A small brightness gain shared by all bands mimics changing sun angle. Avoid per-band colour shifts: cloud detection relies on the ratios between bands, and changing them creates physically impossible pixels.

**4. Metrics from one confusion matrix.** Count every pixel into a 4 × 4 table (rows = truth, columns = prediction). Everything comes from it:

- IoU per class = TP ÷ (TP + FP + FN); mIoU = their mean.
- Merge classes by summing rows and columns: "cloud" = thick + thin; "not usable" = thick + thin + shadow.
- Pixels with no valid label are left out of the table entirely.

**5. Why baselines first.** A number means nothing without a reference. If your model gets 0.70 mIoU and a free rule-based mask gets 0.68, the model adds little. Baselines also show where every method fails (thin cloud, snow, bright soil), which tells you what to look at on Day 5.

## Step 1 — Session setup and band statistics (45 min)

**1a. Start the session.** New Kaggle notebook (or a new version of Day 1's): GPU T4, Internet on, then **Add Input → Your Datasets →** your cache dataset. First cells:

```python
!pip install -q tacoreader==0.5.3 rasterio
```

> **\[한국어 설명\]** 세션이 새로 시작되면 설치된 패키지가 사라지므로 데이터 읽기용 라이브러리를 다시 설치합니다.

```python
import os, glob, json, numpy as np
os.environ["GIT_TERMINAL_PROMPT"] = "0"
%cd /kaggle/working
!test -d onboard-cloud-fillter || git clone https://github.com/morethanIever/onboard-cloud-fillter.git
%cd onboard-cloud-fillter
!git pull
os.makedirs("results", exist_ok=True)

print(glob.glob("/kaggle/input/*/**/train", recursive=True))
ROOT = "..."   # paste the folder that contains train/, val/, test/
for s in ["train", "val", "test"]:
    print(s, len(glob.glob(f"{ROOT}/{s}/*_img.npy")))
```

> **\[한국어 설명\]** 첫 줄은 Git이 비밀번호를 물으며 멈추지 않고 바로 오류를 내게 합니다. 저장소 폴더가 없을 때만 clone하고(`test -d ... ||`), 있으면 `git pull`로 최신 코드만 받습니다. 그다음 붙여 둔 캐시 데이터셋의 경로를 찾아 `ROOT`에 넣고, 그룹별 파일 수가 800 / 200 / 200인지 확인합니다.

**1b. Band mean and std from train only.** Sums are accumulated in float64 so 200 million pixels per band don't lose precision. Pixels where all 13 bands are 0 are no-data borders, so they are left out.

```python
from tqdm import tqdm

files = sorted(glob.glob(f"{ROOT}/train/*_img.npy"))
assert files, f"No train patches under {ROOT!r}: fix ROOT in 1a first"
s = np.zeros(13); ss = np.zeros(13); n = 0
for f in tqdm(files):
    x = np.load(f).reshape(13, -1).astype(np.float64) * 1e-4
    x = x[:, x.any(axis=0)]            # drop all-zero (no-data) pixels
    s += x.sum(1); ss += (x ** 2).sum(1); n += x.shape[1]
mean = s / n
std = np.sqrt(ss / n - mean ** 2)

stats = {"mean": mean.round(6).tolist(), "std": std.round(6).tolist(),
         "scale": 1e-4, "n_pixels": int(n), "n_patches": len(files)}
json.dump(stats, open("results/band_stats.json", "w"), indent=1)
for b in range(13):
    print(b, round(mean[b], 4), round(std[b], 4))
```

> **\[한국어 설명\]** train 패치만으로 밴드별 평균(μ)과 표준편차(σ)를 구합니다. 모든 픽셀을 한 번에 메모리에 올리면 너무 크기 때문에, 파일마다 합(`s`)과 제곱합(`ss`), 픽셀 수(`n`)만 더해 갑니다. 마지막에 평균 = 합 ÷ n, 분산 = 제곱합 ÷ n − 평균²으로 계산합니다. 13개 밴드가 모두 0인 픽셀은 촬영 영역 밖(no-data)이라 제외합니다. 결과는 `band_stats.json`에 저장해, 학습·평가·엣지 장치 모두 똑같은 값으로 정규화하게 합니다. `assert`는 파일을 하나도 못 찾으면(ROOT 오류) 바로 멈춥니다.

Expect means around 0.1–0.25 for most bands and much lower for B10. A std near 0 for any band means something is wrong.

```
0 0.2409 0.183
1 0.219 0.1903
2 0.2046 0.1819
3 0.2081 0.2048
4 0.2257 0.2004
5 0.2818 0.1879
6 0.3105 0.1879
7 0.2971 0.1814
8 0.3275 0.1873
9 0.1159 0.1145
10 0.0115 0.0251
11 0.2234 0.1374
12 0.1573 0.1166

```

> **\[결과 해석\]** 각 줄은 밴드 번호, 평균, 표준편차입니다. 대부분 밴드의 평균은 0.20\~0.33으로 예상 범위 안입니다. B10(10번)은 평균 0.0115로 매우 작은데, Day 1에서 본 것처럼 정상입니다. 표준편차(약 0.11\~0.20)가 큰 편인 것은 밝은 구름과 어두운 땅이 섞여 있기 때문입니다. 표준편차가 0에 가까운 밴드가 없으므로 계산은 성공입니다.

**1c. Class balance per split.** Label values above 3 (such as 99, no data) are counted separately.

```python
import pandas as pd

rows = []
for sp in ["train", "val", "test"]:
    c = np.zeros(5, np.int64)
    for f in glob.glob(f"{ROOT}/{sp}/*_lbl.npy"):
        y = np.load(f)
        c[:4] += np.bincount(y[y <= 3].ravel(), minlength=4)
        c[4] += int((y > 3).sum())
    rows.append([sp, *(100 * c / c.sum()).round(2)])
bal = pd.DataFrame(rows, columns=["split", "clear", "thick", "thin", "shadow", "no_data"])
bal.to_csv("results/class_balance.csv", index=False)
bal
```

> **\[한국어 설명\]** 그룹(train/val/test)별로 라벨 픽셀이 각 클래스에 몇 %씩인지 셉니다. `np.bincount`는 0, 1, 2, 3 값이 몇 번 나오는지 세는 함수입니다. 3보다 큰 값(예: 99 = 데이터 없음)은 따로 셉니다. 결과는 `class_balance.csv`에 저장합니다.

The three splits should look similar. Write the shadow percentage in the log; it is likely the smallest class.

```

split	clear	thick	thin	shadow	no_data
0	train	51.39	28.53	9.64	10.45	0.0
1	val	51.94	25.45	12.28	10.33	0.0
2	test	51.58	30.24	8.37	9.81	0.0

```

> **\[결과 해석\]** 세 그룹 모두 맑음 약 51%, 두꺼운 구름 25\~30%, 얇은 구름 8\~12%, 그림자 약 10%로 비슷합니다. 그룹 간 분포가 비슷하니 분할이 공정하다는 뜻입니다. 그림자가 예상보다 많은(약 10%) 이유는 구름 비율별로 고르게 뽑아서 흐린 패치가 많이 들어갔기 때문입니다. 가장 작은 클래스는 얇은 구름(test 8.4%)입니다. no\_data는 0%라 무시할 픽셀이 없습니다. 맑음이 절반을 넘으므로 Day 3에서 클래스 가중치가 필요합니다.

**1d. Optional: compare with the official split.** Reload the table (`ds = tacoreader.load("tacofoundation:cloudsen12-l1c")`), rebuild `hq` as on Day 1, then run `pd.crosstab(hq["split"], hq["tortilla:data_split"])`. This only informs the write-up; do not re-cache.

## Step 2 — The full data.py (60 min)

**2a. Commit the stats file.** `band_stats.json` is tiny and every later script needs it, including the edge benchmark. Download it from Kaggle's Output panel into `results/` on your laptop and commit it.

**2b. Replace `src/data.py`** (in VS Code) with this. Random choices use `torch` rather than `np.random`, so each DataLoader worker gets different augmentations.

```python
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
```

> **\[한국어 설명\]** 학습에 쓸 완성형 데이터셋 클래스입니다.
>
> - `augment`: 영상과 라벨을 똑같이 90° 단위로 회전(`rot90`)하고, 50% 확률로 좌우 반전합니다. 모든 밴드에 같은 밝기 배율(0.9\~1.1)을 곱해 태양 각도 변화를 흉내 냅니다. 밴드마다 다르게 바꾸지 않는 이유는 밴드 사이 비율이 구름 판별의 핵심이기 때문입니다.
> - `__init__`: 파일 목록, 사용할 밴드, `band_stats.json`의 평균·표준편차를 준비합니다.
> - `__getitem__`: 영상을 반사율로 바꾸고, 3보다 큰 라벨 값은 255(무시)로 바꾸고, 학습 때만 증강한 뒤 (값 − 평균) ÷ 표준편차로 정규화합니다.
> - `pos(i)`: 파일 이름에서 원래 표의 위치 번호를 꺼냅니다.
>
> 난수를 `np.random` 대신 `torch`로 뽑는 이유는, DataLoader가 여러 작업자(worker)를 쓸 때 NumPy 난수는 작업자마다 같은 값이 나올 수 있기 때문입니다.

**2c. Push and pull.** Commit ("Full CloudDataset with normalization and augmentation"), push, then in Kaggle:

Kaggle already has its own uncommitted copy of `results/band_stats.json`, and `git pull` refuses to overwrite it. Delete it first (the committed file is identical): `!rm results/band_stats.json`

```python
!git pull
import importlib, src.data as data; importlib.reload(data)
ds_tr = data.CloudDataset(ROOT, "train", augment=True)
x, y = ds_tr[0]
print(len(ds_tr), x.shape, x.dtype, y.shape, y.unique())
print("mean ~0, std ~1:", float(x.mean()), float(x.std()))
x4, _ = data.CloudDataset(ROOT, "train", bands=data.BANDS_4)[0]
print("4-band:", x4.shape)
```

> **\[한국어 설명\]** 최신 `data.py`를 받아 다시 불러온 뒤(`importlib.reload`), 패치 하나를 꺼내 크기·자료형·라벨 값을 출력합니다. 정규화가 됐다면 값의 평균이 0 근처여야 합니다. 마지막 두 줄은 4밴드 버전도 잘 동작하는지 확인합니다.

Expected: `torch.Size([13, 512, 512])`, `float32`, labels within {0, 1, 2, 3} (plus 255 only if no-data pixels exist), mean near 0 and std near 1 (one patch won't be exact).

```
 2 files changed, 84 insertions(+)
 create mode 100644 results/band_stats.json
800 torch.Size([13, 512, 512]) torch.float32 torch.Size([512, 512]) tensor([0, 1, 3])
mean ~0, std ~1: -0.009804319590330124 0.4127027094364166
4-band: torch.Size([4, 512, 512])
```

> **\[결과 해석\]** `band_stats.json`이 저장소에 잘 받아졌고, train 800개, 영상 (13, 512, 512) `float32`, 라벨 0·1·3으로 정상입니다. 평균 −0.0098은 0에 가까워 좋습니다. 표준편차 0.41은 1보다 작은데, 패치 한 장만 봤기 때문입니다. 평균·표준편차는 800장 전체 기준이라, 한 장(예: 대부분 맑은 장면)은 변화가 작아 1보다 작게 나올 수 있습니다. 4밴드도 (4, 512, 512)로 정상입니다.

## Step 3 — Sanity plots and loader speed (30 min)

**3a. Look at what the model will see.** Undo the normalization for display and overlay the label. Run it twice: the augmented images should differ between runs, and the label must still sit on the clouds after rotation.

```python
import torch
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

cmap = ListedColormap(["#2e7d32", "#ffffff", "#90caf9", "#424242"])
fig, axes = plt.subplots(2, 5, figsize=(20, 8))
for j, i in enumerate(torch.randint(len(ds_tr), (5,)).tolist()):
    x, y = ds_tr[i]
    raw = x.numpy() * ds_tr.std + ds_tr.mean          # back to reflectance
    rgb = np.clip(raw[[3, 2, 1]].transpose(1, 2, 0) * 3.0, 0, 1)
    axes[0, j].imshow(rgb); axes[0, j].set_title(f"pos {ds_tr.pos(i)}")
    yy = np.ma.masked_equal(y.numpy(), 255)
    axes[1, j].imshow(rgb); axes[1, j].imshow(yy, cmap=cmap, vmin=0, vmax=3, alpha=0.5)
for a in axes.ravel(): a.axis("off")
plt.savefig("results/day02_augmented.png", dpi=80, bbox_inches="tight")
```

> **\[한국어 설명\]** 모델이 실제로 보게 될 증강된 영상을 무작위로 5장 그립니다. 정규화된 값을 다시 표준편차를 곱하고 평균을 더해 반사율로 되돌린 뒤(`x * std + mean`) 컬러 사진으로 만듭니다. 위 줄은 영상, 아래 줄은 같은 영상 위에 라벨을 반투명하게 겹친 것입니다. 255(무시) 픽셀은 `masked_equal`로 가려서 표시하지 않습니다.
>
> **확인 포인트:** 회전·반전 뒤에도 라벨 색이 구름 위에 정확히 겹쳐야 합니다. 셀을 두 번 실행하면 회전 방향이 달라져야 증강이 작동하는 것입니다.

![Augmented train patches with labels](../../results/day02_augmented.png)

**3b. Cloud-fraction histogram.** Confirms the cache really holds clear, mixed and cloudy patches.

```python
frac = [1 - (np.load(f) == 0).mean() for f in glob.glob(f"{ROOT}/train/*_lbl.npy")]
plt.figure(figsize=(6, 3)); plt.hist(frac, bins=20)
plt.xlabel("share of non-clear pixels"); plt.ylabel("patches")
plt.savefig("results/day02_cloud_fraction.png", dpi=80, bbox_inches="tight")
```

> **\[한국어 설명\]** train 패치마다 "맑음이 아닌 픽셀"(구름 + 그림자)의 비율을 계산해 히스토그램으로 그립니다. 가로축 0은 완전히 맑은 패치, 1은 완전히 흐린 패치입니다. 막대가 0부터 1까지 고루 퍼져 있으면 다양한 패치가 들어 있다는 뜻입니다.

![Cloud-fraction histogram](../../results/day02_cloud_fraction.png)

**3c. Speed and one full pass.** Training on Day 3 will read the data 40 times, so a slow loader costs hours.

```python
import time, torch
from torch.utils.data import DataLoader

dl = DataLoader(ds_tr, batch_size=16, shuffle=True, num_workers=4)
t0 = time.time(); n = 0; bad = 0
for x, y in dl:
    n += x.shape[0]
    bad += int(torch.isnan(x).any() or torch.isinf(x).any())
sec = time.time() - t0
print(f"{n} patches in {sec:.1f}s = {n / sec:.1f} patches/s; batches with NaN/inf: {bad}")
```

> **\[한국어 설명\]** `DataLoader`로 train 전체를 16장씩 한 번 읽으며 걸린 시간을 잽니다. `num_workers=4`는 4개 작업자가 동시에 파일을 읽는다는 뜻입니다. 각 배치에 NaN(숫자가 아님)이나 inf(무한대)가 있는지도 셉니다. 이런 값이 하나라도 있으면 학습이 망가지기 때문입니다.

Target: no NaN batches and at least \~20 patches/s. If slower, try `num_workers=2` or `8` and keep the fastest.

```
800 patches in 26.7s = 30.0 patches/s; batches with NaN/inf: 0
```

> **\[결과 해석\]** 800장을 26.7초에 읽었으므로 초당 30장으로, 목표(초당 20장 이상)를 넘었습니다. NaN/inf 배치는 0개입니다. 한 번 학습(1 epoch)에 데이터를 읽는 시간이 약 27초이므로, 40 epoch를 돌려도 읽기 시간은 약 18분입니다. 데이터 읽기가 병목이 되지 않습니다.

## Step 4 — eval.py with a unit test (45 min)

**4a. Write `src/eval.py`** (VS Code). One class accumulates a confusion matrix over any number of patches, then derives every metric from it. The same code will score baselines today and models on Day 3.

```python
import numpy as np

NAMES = ["clear", "thick", "thin", "shadow"]
N = 4


class Evaluator:
    def __init__(self):
        self.cm = np.zeros((N, N), np.int64)      # rows = truth, cols = prediction

    def update(self, pred, true):
        pred = np.asarray(pred).ravel().astype(np.int64)
        true = np.asarray(true).ravel().astype(np.int64)
        ok = (true < N) & (pred >= 0) & (pred < N)    # skip ignore / no-data pixels
        self.cm += np.bincount(N * true[ok] + pred[ok], minlength=N * N).reshape(N, N)

    def iou(self):
        tp = np.diag(self.cm)
        return tp / np.maximum(self.cm.sum(0) + self.cm.sum(1) - tp, 1)

    def group_prf(self, group):
        """Precision, recall, F1 after merging the classes in `group` into one."""
        g = list(group)
        tp = self.cm[np.ix_(g, g)].sum()
        fp = self.cm[:, g].sum() - tp
        fn = self.cm[g, :].sum() - tp
        p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
        return p, r, 2 * p * r / max(p + r, 1e-12)

    def summary(self):
        iou = self.iou()
        out = {f"iou_{n}": round(float(v), 4) for n, v in zip(NAMES, iou)}
        out["miou"] = round(float(iou.mean()), 4)
        for name, g in [("cloud", [1, 2]), ("shadow", [3]), ("notusable", [1, 2, 3])]:
            p, r, f = self.group_prf(g)
            out[f"{name}_p"], out[f"{name}_r"], out[f"{name}_f1"] = (round(float(v), 4) for v in (p, r, f))
        return out
```

> **\[한국어 설명\]** 평가 도구입니다. 핵심은 4×4 혼동행렬(confusion matrix) `cm`이며, 행은 정답, 열은 예측입니다.
>
> - `update`: 정답이 0\~3인 픽셀만 골라, `4 × 정답 + 예측`을 계산해 `bincount`로 한 번에 셉니다. 각 픽셀을 표의 한 칸에 넣는 빠른 방법입니다.
> - `iou`: 클래스별 IoU = 맞힌 수 ÷ (맞힌 수 + 잘못 예측한 수 + 놓친 수)입니다. 대각선이 맞힌 수입니다.
> - `group_prf`: 여러 클래스를 하나로 합쳐 정밀도(precision), 재현율(recall), F1을 계산합니다. 예를 들어 "cloud" = 두꺼운 + 얇은 구름, "notusable" = 구름 + 그림자입니다.
> - `summary`: 모든 지표를 사전(dict)으로 정리해 돌려줍니다.

**4b. Unit test it** in Kaggle after `!git pull`. Two cases you can check by hand:

```python
import importlib, src.eval as ev; importlib.reload(ev)

y = np.array([[0, 0, 1, 2], [3, 3, 255, 0]])

e = ev.Evaluator(); e.update(y, y)              # perfect prediction
assert e.summary()["miou"] == 1.0, e.summary()

p = np.array([[0, 1, 1, 2], [3, 0, 2, 0]])      # 2 mistakes; the 255 pixel is ignored
e = ev.Evaluator(); e.update(p, y)
print(e.cm)
print(e.summary())
```

> **\[한국어 설명\]** 손으로 답을 계산할 수 있는 작은 예제로 `eval.py`를 검사합니다. 첫 번째는 예측이 정답과 똑같으므로 mIoU가 정확히 1.0이어야 합니다. 두 번째는 일부러 두 픽셀을 틀리게 만들었고, 255 픽셀은 무시되어야 합니다.

Check by hand: clear has 3 true pixels, 2 predicted correctly and 1 predicted as thick; one shadow pixel is predicted as clear. So IoU(clear) = 2 ÷ (2 + 1 + 1) = 0.5 and IoU(thin) = 1.0. If the printout disagrees, fix the code before going on.

```
[[2 1 0 0]
 [0 1 0 0]
 [0 0 1 0]
 [1 0 0 1]]
{'iou_clear': 0.5, 'iou_thick': 0.5, 'iou_thin': 1.0, 'iou_shadow': 0.5, 'miou': 0.625, 'cloud_p': 0.6667, 'cloud_r': 1.0, 'cloud_f1': 0.8, 'shadow_p': 1.0, 'shadow_r': 0.5, 'shadow_f1': 0.6667, 'notusable_p': 0.75, 'notusable_r': 0.75, 'notusable_f1': 0.75}
```

> **\[결과 해석\]** 혼동행렬 첫 행 `[2 1 0 0]`은 정답이 맑음인 3픽셀 중 2개는 맑음, 1개는 두꺼운 구름으로 예측했다는 뜻이고, 마지막 행 `[1 0 0 1]`은 그림자 2픽셀 중 1개를 맑음으로 예측했다는 뜻입니다. 255 픽셀은 표에 없습니다(총 7픽셀). IoU는 맑음 0.5, 얇은 구름 1.0으로 손 계산과 정확히 같으므로 `eval.py`는 올바릅니다. mIoU = (0.5 + 0.5 + 1.0 + 0.5) ÷ 4 = 0.625입니다.

**4c. Commit** `src/eval.py` with the message "Evaluator with confusion matrix and grouped metrics".

## Step 5 — Baselines (75 min)

All baselines are scored on the 200 cached **test** patches with the same `Evaluator`. For methods that only output cloud / not cloud, compare on `notusable_f1` and `cloud_f1`; their 4-class mIoU is not a fair number.

**5a. Brightness threshold** (no ML). Bright in the visible bands = cloud.

```python
import pandas as pd
import src.eval as ev

test_files = sorted(glob.glob(f"{ROOT}/test/*_img.npy"))
test_pos = [int(f.split("/")[-1].split("_")[0]) for f in test_files]

def load_test(i):
    img = np.load(test_files[i]).astype(np.float32) * 1e-4
    lbl = np.load(test_files[i].replace("_img", "_lbl"))
    return img, lbl

results = []
for t in [0.2, 0.3, 0.4]:
    e = ev.Evaluator()
    for i in range(len(test_files)):
        img, lbl = load_test(i)
        vis = img[[1, 2, 3]].mean(0)                  # mean of blue, green, red
        e.update(np.where(vis > t, 1, 0), lbl)       # 1 = thick cloud, 0 = clear
    results.append({"method": f"brightness>{t}", **e.summary()})
pd.DataFrame(results)[["method", "miou", "cloud_f1", "notusable_f1", "notusable_r"]]
```

> **\[한국어 설명\]** 머신러닝 없이 "밝으면 구름"이라는 단순 규칙을 시험합니다. 파랑·초록·빨강 반사율의 평균이 기준값(0.2, 0.3, 0.4)보다 크면 구름(1), 아니면 맑음(0)으로 예측하고 test 200장에 대해 점수를 냅니다. 이 규칙은 얇은 구름과 그림자를 예측하지 못하므로, 구름/비구름 지표(`cloud_f1`, `notusable_f1`)로만 비교합니다.

Pick the best threshold for the table, and note that choosing it on test is a small cheat that only a trivial baseline gets away with.

```

method	miou	cloud_f1	notusable_f1	notusable_r
0	brightness>0.2	0.2610	0.6219	0.5712	0.4580
1	brightness>0.3	0.2287	0.4718	0.4170	0.2790
2	brightness>0.4	0.1932	0.3218	0.2827	0.1719

```

> **\[결과 해석\]** 기준값이 0.2일 때 가장 좋습니다(`notusable_f1` 0.57). 그래도 `notusable_r` 0.46은 구름·그림자 픽셀의 절반 이상을 놓친다는 뜻입니다. 기준을 높이면(0.3, 0.4) 더 많이 놓쳐 점수가 떨어집니다. 얇은 구름은 어둡고 그림자는 밝지 않기 때문에 밝기만으로는 부족합니다. 머신러닝이 필요한 이유를 보여 주는 결과입니다.

**5b. Find the bundled masks.** CloudSEN12+ ships masks from existing methods in a separate `cloudsen12-extra` collection (QA60, Sen2Cor, s2cloudless, CloudScore+, the authors' UNetMobV2 models, SEnSeI). Their values are **not** converted to the 0–3 label scheme, and the card doesn't say how extra samples line up with L1C samples. So inspect before trusting anything:

```python
import tacoreader, rasterio as rio

ds = tacoreader.load("tacofoundation:cloudsen12-l1c")
extra = tacoreader.load("tacofoundation:cloudsen12-extra")
print(len(ds), len(extra))
print([c for c in extra.columns if not c.startswith(("stac", "rai"))])

# Do rows line up one-to-one with L1C?
if len(extra) == len(ds):
    for col in ["roi_id", "s2_id"]:
        if col in extra.columns:
            print(col, "match rate:", (extra[col].values == ds[col].values).mean())
```

> **\[한국어 설명\]** 기존 구름 탐지 방법들의 결과 마스크가 들어 있는 `cloudsen12-extra`를 불러옵니다. 두 표의 길이를 비교하고, 같은 위치의 `roi_id`와 `s2_id`가 얼마나 일치하는지(일치율) 계산합니다. 일치율이 1.0이면 두 표의 같은 줄이 같은 영상이라는 뜻입니다.

```

50247 50247
['internal:subfile', 'tortilla:id', 'tortilla:file_format', 'tortilla:data_split', 'tortilla:offset', 'tortilla:length', 'roi_id', 'old_roi_id', 'equi_id', 'equi_zone', 'label_type', 's2_id', 'real_proj_shape', 's2_mean_solar_azimuth_angle', 's2_mean_solar_zenith_angle', 'thick_percentage', 'thin_percentage', 'cloud_shadow_percentage', 'clear_percentage']
roi_id match rate: 1.0
s2_id match rate: 1.0
```

> **\[결과 해석\]** 두 표 모두 50,247줄이고 `roi_id`, `s2_id` 일치율이 모두 1.0입니다. 그래서 L1C의 위치 번호를 extra에도 그대로 쓰면 됩니다(`extra_pos` 함수는 필요 없음).

- Match rate 1.0 → use the same position in both tables (simplest case).
- Otherwise → match each test patch by its `roi_id` and `s2_id` values:

```python
def extra_pos(pos):
    r = ds.iloc[pos]
    hit = np.flatnonzero(((extra["roi_id"] == r["roi_id"]) & (extra["s2_id"] == r["s2_id"])).to_numpy())
    return int(hit[0]) if len(hit) else None
```

> **\[한국어 설명\]** 두 표의 줄 순서가 다를 때를 위한 함수입니다. `roi_id`와 `s2_id`가 모두 같은 줄을 extra에서 찾아 그 위치를 돌려줍니다. 위 결과에서 일치율이 1.0이었으므로 이번에는 쓰지 않습니다.

**5c. Look at one sample's layers and their values.**

```python
def layers(sample):
    return sample["tortilla:id"].tolist()

def read_layer(sample, name):
    with rio.open(sample.read(layers(sample).index(name))) as src:
        return src.read(1)

s = extra.read(test_pos[0])            # or extra_pos(test_pos[0])
print(layers(s))
for name in layers(s):
    if name.startswith("cloudmask"):
        m = read_layer(s, name)
        u = np.unique(m)
        print(f"{name:34s} {m.dtype} {m.shape} {len(u)} values: {u[:12]}")
```

> **\[한국어 설명\]** extra 샘플 하나에 어떤 레이어(파일)가 있는지 이름 목록을 출력하고, 이름이 `cloudmask`로 시작하는 마스크마다 자료형, 크기, 들어 있는 값의 종류를 보여 줍니다. 마스크마다 값의 의미가 다르므로, 0\~3으로 바꾸기 전에 실제 값을 먼저 확인하는 단계입니다.

If `layers(s)` fails, print `s` itself to see how the sample lists its files, and adapt `read_layer`.

```
['elevation', 'lc10', 'vv', 'vh', 'cloudmask_qa60', 'cloudmask_sen2cor', 'cloudmask_s2cloudless', 'cloudmask_cloudscore_cs_v1', 'cloudmask_cloudscore_cs_cdf_v1', 'cloudmask_unetmobv2_v1', 'cloudmask_unetmobv2_v2', 'cloudmask_sensei_v2']
cloudmask_qa60                     uint16 (512, 512) 1 values: [0]
cloudmask_sen2cor                  uint8 (512, 512) 6 values: [ 0  5  7  8  9 10]
cloudmask_s2cloudless              uint8 (512, 512) 100 values: [ 0  1  2  3  4  5  6  7  8  9 10 11]
cloudmask_cloudscore_cs_v1         uint16 (512, 512) 102 values: [   0  256  512 1024 1280 1792 2048 2560 2816 3584 4352 9472]
cloudmask_cloudscore_cs_cdf_v1     uint16 (512, 512) 76 values: [    0   592   944  1296  3808  4160  4512  6672  7024  7376  9888 10240]
cloudmask_unetmobv2_v1             uint8 (512, 512) 2 values: [0 2]
cloudmask_unetmobv2_v2             uint8 (512, 512) 2 values: [0 2]
cloudmask_sensei_v2                uint8 (512, 512) 3 values: [0 1 2]

```

> **\[결과 해석\]** 마스크마다 값의 형태가 다릅니다.
>
> - `qa60`: 값이 0 하나뿐입니다. 구름 정보가 비어 있다는 뜻입니다. 최근 Sentinel-2 처리 방식에서는 QA60 밴드가 채워지지 않는 경우가 많아, 이 방법은 사실상 비교할 수 없습니다.
> - `sen2cor`: 0, 5, 7, 8, 9, 10은 장면 분류(SCL) 코드와 맞습니다(8·9 구름, 10 권운). 변환표가 맞습니다.
> - `s2cloudless`: 값이 100가지이므로 0\~100 구름 확률입니다. 40 초과를 구름으로 처리합니다.
> - `cloudscore_cs_v1`: 0\~약 10,000의 "맑음 점수"(클수록 맑음)입니다.
> - `unetmobv2_v1`, `_v2`: 값이 0과 2로, 라벨과 같은 0\~3 체계입니다. 그대로 씁니다.
> - `sensei_v2`: 0, 1, 2 값이 있지만 의미가 확실하지 않아 이번 비교에서는 제외했습니다.

**5d. Map each mask to 0–3.** These maps follow each product's usual coding. **Check each against the values printed in 5c** and fix any that don't fit.

| Mask | Usual coding | Map to 0–3 |
| --- | --- | --- |
| `cloudmask_qa60` | Bit flags: 1024 opaque cloud, 2048 cirrus | 1024 → 1, 2048 → 2, else 0 |
| `cloudmask_sen2cor` | Scene classes: 3 shadow, 8–9 cloud, 10 cirrus | 8, 9 → 1; 10 → 2; 3 → 3; else 0 |
| `cloudmask_s2cloudless` | 0/1 cloud mask, or a 0–100 probability | 1 (or prob > 40) → 1, else 0 |
| `cloudmask_cloudscore_cs_v1` | Clear-sky score, high = clear | score < 0.6 (of its max) → 1, else 0 |
| `cloudmask_unetmobv2_v1` / `_v2` | Likely already 0–3 (same authors) | As is, if values are within 0–3 |

```python
def to4(name, m):
    m = m.astype(np.int64)
    if name == "cloudmask_qa60":
        return np.where(m & 1024, 1, np.where(m & 2048, 2, 0))
    if name == "cloudmask_sen2cor":
        return np.select([np.isin(m, [8, 9]), m == 10, m == 3], [1, 2, 3], 0)
    if name == "cloudmask_s2cloudless":
        return (m > (40 if m.max() > 1 else 0)).astype(np.int64)
    if name == "cloudmask_cloudscore_cs_v1":
        return (m < 0.6 * max(m.max(), 1)).astype(np.int64)
    if name.startswith("cloudmask_unetmobv2"):
        return np.where(m <= 3, m, 255)
    raise ValueError(name)
```

> **\[한국어 설명\]** 마스크마다 다른 값 체계를 라벨과 같은 0\~3(맑음, 두꺼운 구름, 얇은 구름, 그림자)으로 바꾸는 함수입니다. QA60은 비트 플래그(`m & 1024`로 1024 비트가 켜졌는지 확인), Sen2Cor는 분류 코드, s2cloudless는 확률 기준값, CloudScore+는 "맑음 점수"가 그 패치 최댓값의 60% 미만이면 구름으로 처리합니다. 이 마지막 기준은 패치마다 달라지는 근사치라는 점을 기억하세요. UNetMobV2는 이미 0\~3이라 그대로 두고, 3보다 큰 값만 255(무시)로 바꿉니다.

**5e. Score them on all 200 test patches.** Masks are cached to disk so a crash doesn't cost the downloads.

```python
NAMES_M = ["cloudmask_qa60", "cloudmask_sen2cor", "cloudmask_s2cloudless",
           "cloudmask_cloudscore_cs_v1", "cloudmask_unetmobv2_v1", "cloudmask_unetmobv2_v2"]
MDIR = "/kaggle/working/data/baseline_masks"; os.makedirs(MDIR, exist_ok=True)
evals = {n: ev.Evaluator() for n in NAMES_M}

for i, pos in enumerate(tqdm(test_pos)):
    lbl = np.load(test_files[i].replace("_img", "_lbl"))
    f = f"{MDIR}/{pos:06d}.npz"
    if not os.path.exists(f):
        s = extra.read(pos)                   # or extra_pos(pos)
        have = layers(s)
        np.savez_compressed(f, **{n: read_layer(s, n) for n in NAMES_M if n in have})
    masks = np.load(f)
    for n in masks.files:
        if masks[n].shape == lbl.shape:
            evals[n].update(to4(n, masks[n]), lbl)

for n, e in evals.items():
    results.append({"method": n.replace("cloudmask_", ""), **e.summary()})
base = pd.DataFrame(results)
base.to_csv("results/baselines.csv", index=False)
base[["method", "miou", "iou_thin", "iou_shadow", "cloud_f1", "notusable_f1", "notusable_r"]]
```

> **\[한국어 설명\]** test 200장마다 extra에서 6개 마스크를 받아 `.npz` 파일로 저장(다시 실행하면 저장본 사용)하고, 0\~3으로 바꾼 뒤 방법별 `Evaluator`에 누적합니다. 라벨과 크기가 다른 마스크는 건너뜁니다. 끝나면 밝기 기준 결과와 합쳐 `baselines.csv`에 저장하고 주요 지표를 표로 보여 줍니다.

If one patch fails to download, wrap the `extra.read` block in the same retry loop you used on Day 1. A mask with a different shape from the label is skipped; note it in the log.

```

100%|██████████| 200/200 [21:43<00:00,  6.52s/it]
method	miou	iou_thin	iou_shadow	cloud_f1	notusable_f1	notusable_r
0	brightness>0.2	0.2610	0.0000	0.0000	0.6219	0.5712	0.4580
1	brightness>0.3	0.2287	0.0000	0.0000	0.4718	0.4170	0.2790
2	brightness>0.4	0.1932	0.0000	0.0000	0.3218	0.2827	0.1719
3	qa60	0.1289	0.0000	0.0000	0.0000	0.0000	0.0000
4	sen2cor	0.3702	0.1759	0.1687	0.7311	0.6964	0.6149
5	s2cloudless	0.3177	0.0000	0.0000	0.7976	0.7446	0.6435
6	cloudscore_cs_v1	0.3525	0.0000	0.0000	0.7700	0.7894	0.6823
7	unetmobv2_v1	0.7233	0.5317	0.6412	0.9107	0.9254	0.9263
8	unetmobv2_v2	0.7306	0.5452	0.6570	0.9126	
```

> **\[결과 해석\]** 다운로드는 패치당 약 6.5초, 총 22분 걸렸습니다.
>
> - `qa60`은 모든 점수가 0입니다. 마스크가 비어 있기 때문이므로 표에서 "비교 불가"로 표시하세요.
> - 규칙 기반 방법은 `notusable_f1` 기준으로 Sen2Cor 0.70, s2cloudless 0.74, CloudScore+ 0.79 순서입니다. 밝기 규칙(0.57)보다는 훨씬 낫습니다.
> - UNetMobV2(v1·v2)는 `notusable_f1` 약 0.93, mIoU 0.72\~0.73으로 압도적입니다. 얇은 구름 IoU 약 0.54, 그림자 IoU 약 0.65까지 맞힙니다.
>
> **주의:** UNetMobV2는 이 데이터셋을 만든 연구팀이 CloudSEN12로 학습한 모델이라, test 위치를 학습 때 이미 봤을 수 있습니다. 그래서 공정한 경쟁 상대라기보다 "상한선 참고값"으로 보는 것이 좋습니다. 목표는 규칙 기반 최고값(0.79)을 확실히 넘고, 훨씬 작은 모델로 UNetMobV2에 최대한 가까워지는 것입니다.

**5f. Write the baseline paragraph** in the log: which method is strongest on `notusable_f1`, how much better UNetMobV2 is than the rule-based masks, and one failure you can see (plot a test patch where the best baseline is wrong). This becomes a paragraph of your write-up.

unetmobv2\_v2 is the strongest, with a notusable\_f1 of 0.9263. v1 is close behind at 0.9254. The best rule-based mask is cloudscore\_cs\_v1 at 0.7894, so v2 beats it by 0.9263 − 0.7894 = 0.1369. v2 also has the best mIoU at 0.7306. For the log, enter unetmobv2\_v2 with 0.9263 as the best baseline.

## End-of-day checks

- [ ] `results/band_stats.json` computed from train only and committed
- [ ] `results/class_balance.csv` saved; splits look similar
- [ ] `src/data.py` pushed; 13-band and 4-band samples load with mean \~0, std \~1
- [ ] Augmented plots saved; labels stay on the clouds after rotation
- [ ] One full train pass: no NaN batches; patches/s recorded
- [ ] `src/eval.py` pushed; hand-checked unit test passes
- [ ] `results/baselines.csv` with brightness + bundled masks on 200 test patches
- [ ] Baseline paragraph written
- [ ] Notebook version saved (Quick Save) so outputs survive

## Lab log

| Field | Entry |
| --- | --- |
| Hours worked |  |
| Shadow % of pixels (train) |  |
| Loader speed (patches/s, num\_workers) |  |
| Extra rows line up with L1C? (match rate or matched by id) |  |
| Mask maps that needed fixing |  |
| Best baseline and its notusable\_f1 |  |
| Brightness baseline best notusable\_f1 |  |
| Where baselines fail (scene type) |  |
| Problems and fixes |  |
| First task tomorrow |  |

## Self-test

- 1\. Why compute band statistics on train only, and why save them to a file?

  Using val/test pixels leaks information about them into training and inflates scores. The file guarantees training, evaluation and the edge device all normalize identically.
- 2\. Why rotate and flip but not change band ratios?

  Rotation and flips produce scenes a satellite could really see. Cloud detection depends on the ratios between bands, so changing them creates physically impossible pixels.
- 3\. A model has 95% pixel accuracy but shadow IoU of 0.05. What happened?

  Shadow is a small share of pixels, so ignoring it barely hurts accuracy. Per-class IoU exposes it; class weights and Dice loss counter it.
- 4\. Why compare cloud-only baselines on notusable F1 instead of 4-class mIoU?

  They never predict thin cloud or shadow, so those IoUs are 0 by construction. The merged "not usable" view is the decision the filter actually makes.
- 5\. What does notusable recall mean for the downlink filter?

  The share of cloudy or shadowed pixels the method catches. Low recall means cloudy tiles get sent, wasting bandwidth. Day 6 adds the tile-level view, where losing a useful tile is the bigger risk.

**Tomorrow (Day 3):** overfit one batch with U-Net + MobileNetV3-Small, then the first real training run (13 bands) with W&B logging.

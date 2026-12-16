# Day 01 — Environment and data access

Dec 8, 2026

By tonight you can load any CloudSEN12+ L1C patch with its label, you understand what the 13 bands are, and a cached subset sits on disk ready for training. **Checkpoint:** the loader returns a (13, 509, 509) image and a (509, 509) label with values in {0, 1, 2, 3}.

| Block | Time |
| --- | --- |
| Study | 45 min |
| Step 1 — Environment and repo | 45 min |
| Step 2 — Open and inspect the data | 90 min |
| Step 3 — Filter, split, cache | 90 min |
| Checks and lab log | 30 min |

## Study (45 min)

**1. Sentinel-2 bands.** The sensor (MSI) records 13 bands. In CloudSEN12+ L1C they are stored in this order, index 0–12. Memorize the four you will use for the 4-band model and the two that matter most for clouds.

| Index | Band | Centre (nm) | Res. (m) | Why it matters here |
| --- | --- | --- | --- | --- |
| 0 | B01 Coastal aerosol | 443 | 60 | Haze, aerosols |
| 1 | B02 Blue | 490 | 10 | 4-band model; clouds bright |
| 2 | B03 Green | 560 | 10 | 4-band model |
| 3 | B04 Red | 665 | 10 | 4-band model |
| 4–6 | B05–B07 Red edge | 705–783 | 20 | Vegetation |
| 7 | B08 NIR | 842 | 10 | 4-band model; separates water/shadow from land |
| 8 | B8A Narrow NIR | 865 | 20 | Vegetation, water |
| 9 | B09 Water vapour | 945 | 60 | Atmosphere |
| 10 | B10 Cirrus (SWIR) | 1375 | 60 | **Thin high cloud**: ground is nearly invisible here, cirrus is not |
| 11 | B11 SWIR | 1610 | 20 | **Snow vs. cloud**: snow is dark here, cloud stays bright |
| 12 | B12 SWIR | 2190 | 20 | Soil, moisture |

RGB for display = indices 3, 2, 1. The 4-band set = indices 1, 2, 3, 7.

**2. L1C vs. L2A.** L1C is top-of-atmosphere reflectance: what the sensor sees, before atmospheric correction. L2A is surface reflectance after a ground-processing chain. A satellite filtering images on board only has something close to L1C, so you train on L1C. Values are stored as integers; multiply by 0.0001 to get reflectance (0–1, clouds can exceed 1).

**3. Why clouds are hard.**

- Thin cloud is semi-transparent: the ground shows through, so visible bands alone barely change.
- Snow, ice, salt flats and bright desert look like cloud in RGB. SWIR (B11) separates them.
- Cloud shadow is dark and is easily confused with water or dark forest. NIR helps.
- Losing B10 and B11 in the 4-band model will mostly hurt thin cloud and snow. Expect this on Day 5.

**4. Semantic segmentation in one paragraph.** The model outputs one class per pixel: 0 clear, 1 thick cloud, 2 thin cloud, 3 cloud shadow. A U-Net encodes the image into coarse features, then decodes back to full resolution using skip connections that keep fine edges. You score it with IoU per class (overlap ÷ union of predicted and true pixels) and mIoU (the mean over classes).

**Read today (optional, 20 min):** the Background and Methods sections of the [CloudSEN12 paper](https://www.nature.com/articles/s41597-022-01878-2), focusing on how labels were made.

## Step 1 — Environment and repo skeleton (45 min)

1. **Kaggle notebook.** Create a new notebook, set Accelerator to GPU T4, and turn **Internet on** in the settings panel (needs a phone-verified account). Kaggle's `/kaggle/working` holds about 20 GB; plan the cache around that.
2. **Install packages** in the first cell. `tacoreader` is pinned to the version the dataset card's example uses.

```bash
pip install -q tacoreader==0.5.3 rasterio segmentation-models-pytorch timm albumentations onnx onnxruntime onnxsim wandb
```

> **\[한국어 설명\]** 이번 프로젝트에 필요한 라이브러리를 설치합니다. `tacoreader`는 CloudSEN12+ 데이터를 읽는 도구, `rasterio`는 위성 영상(GeoTIFF) 파일을 여는 도구, `segmentation-models-pytorch`와 `timm`은 U-Net 모델, `onnx`/`onnxruntime`은 나중에 모델을 경량화·배포할 때 씁니다. Kaggle 셀에서는 앞에 `!`를 붙여 `!pip install ...`로 실행해야 합니다. `tacoreader`는 데이터 카드 예제와 같은 0.5.3 버전으로 고정해 호환 문제를 피합니다.

3. **Verify the GPU and imports.**

```python
import torch, rasterio, tacoreader, segmentation_models_pytorch as smp
print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))
```

> **\[한국어 설명\]** 설치가 잘 됐는지, GPU를 쓸 수 있는지 확인합니다. `torch.cuda.is_available()`이 `True`이고 GPU 이름(예: Tesla T4)이 출력되면 정상입니다. `False`라면 Kaggle 설정에서 Accelerator를 GPU로 바꿔야 합니다.

4. **Create the repo** on GitHub (`onboard-cloud-filter`), clone it locally, and add the skeleton:

```bash
mkdir -p configs src notebooks results data
touch src/__init__.py src/data.py src/models.py src/train.py src/eval.py \
      src/export_onnx.py src/quantize.py src/benchmark_edge.py src/demo_scene.py
printf "data/\n*.npy\n*.onnx\n*.engine\nwandb/\n__pycache__/\n" > .gitignore
git add . && git commit -m "Repo skeleton"
```

> **\[한국어 설명\]** 저장소의 폴더 구조(뼈대)를 만드는 셸 명령입니다. `mkdir -p`는 폴더 생성, `touch`는 빈 파일 생성, `printf ... > .gitignore`는 Git에 올리지 않을 파일 목록(데이터, 모델 파일 등 큰 파일)을 적습니다. 마지막 줄은 첫 커밋입니다. Kaggle에서 실행하려면 셀 첫 줄에 `%%bash`를 붙여야 합니다.

5. **Seed helper** in `src/utils.py` (you will import it in every script):

```python
import random, numpy as np, torch

def set_seed(seed: int = 42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
```

> **\[한국어 설명\]** 난수 시드(seed)를 고정하는 함수입니다. Python, NumPy, PyTorch가 각각 자기 난수 생성기를 쓰므로 세 곳 모두 고정해야, 같은 코드를 다시 돌렸을 때 같은 결과가 나옵니다(재현성). 실험 결과를 비교하려면 필수입니다.

6. Create a free [Weights & Biases](https://wandb.ai) account and run `wandb login` once. You will start logging on Day 3.

## Step 2 — Open CloudSEN12+ and inspect one sample (90 min)

**2a. Load the metadata table.** This downloads only the index, not the images.

```python
import tacoreader

ds = tacoreader.load("tacofoundation:cloudsen12-l1c")
print(len(ds))
print(ds.columns.tolist())
print(ds["label_type"].value_counts())
print(ds["real_proj_shape"].value_counts())
```

> **\[한국어 설명\]** 데이터셋의 메타데이터 표만 불러옵니다(이미지는 아직 다운로드하지 않음). `len(ds)`는 전체 샘플 수, `ds.columns`는 표의 열 이름, `value_counts()`는 각 값이 몇 개인지 셉니다. `label_type`은 라벨 품질(high = 전문가 정밀 라벨, scribble = 일부만 표시, nolabel = 라벨 없음), `real_proj_shape`는 패치 크기 구분입니다.

Write in your log: total rows, the full column list, and the counts per `label_type` (high / scribble / nolabel) and per `real_proj_shape` (509 / 2000). Look for any column with "split" in its name; Step 3 depends on it.

```plain
50247
['internal:subfile', 'tortilla:id', 'tortilla:file_format', 'tortilla:data_split', 'tortilla:offset', 'tortilla:length', 'stac:crs', 'stac:geotransform', 'stac:raster_shape', 'stac:time_start', 'stac:time_end', 'stac:centroid', 'rai:ele', 'rai:cisi', 'rai:gdp', 'rai:hdi', 'rai:gmi', 'rai:pop', 'rai:admin0', 'rai:admin1', 'rai:admin2', 'roi_id', 'old_roi_id', 'equi_id', 'equi_zone', 'label_type', 's2_id', 'real_proj_shape', 's2_mean_solar_azimuth_angle', 's2_mean_solar_zenith_angle', 'thick_percentage', 'thin_percentage', 'cloud_shadow_percentage', 'clear_percentage']
label_type
nolabel     29400
high        10847
scribble    10000
Name: count, dtype: int64
real_proj_shape
509     49400
2000      847
Name: count, dtype: int64
```

> **\[결과 해석\]** 전체 50,247개 샘플이 있고, 그중 정밀 라벨(`high`)은 10,847개입니다. 나머지 29,400개는 라벨 없음, 10,000개는 scribble이라 학습에 쓰지 않습니다. 크기는 509 그룹이 49,400개, 2000 그룹이 847개입니다. 그래서 high이면서 509인 패치는 10,000개입니다(다음 단계 출력과 일치). 열 목록에 `tortilla:data_split`이 있는데, 이것이 데이터셋이 제공하는 공식 분할 정보입니다.

**2b. Read one high-quality 509 patch.** `ds.read(i)` returns a sample; `.read(0)` is the image file and `.read(1)` the label file, both opened with rasterio.

```python
import numpy as np, rasterio as rio

mask = (ds["label_type"] == "high") & (ds["real_proj_shape"] == 509)
positions = np.flatnonzero(mask.to_numpy())
print("high-quality 509 patches:", len(positions))

def read_pair(pos: int):
    s = ds.read(int(pos))
    with rio.open(s.read(0)) as src:
        img = src.read()          # (13, H, W), stored integers
    with rio.open(s.read(1)) as src:
        lbl = src.read(1)         # (H, W)
    return img, lbl

img, lbl = read_pair(positions[0])
print(img.shape, img.dtype, lbl.shape, lbl.dtype)
print("label values:", np.unique(lbl, return_counts=True))
for b in range(img.shape[0]):
    print(b, int(img[b].min()), int(img[b].max()), round(float(img[b].mean()), 1))
```

> **\[한국어 설명\]** 정밀 라벨이 있는 509 그룹 패치만 골라(`mask`), 그 위치 번호를 `positions`에 저장합니다. `read_pair` 함수는 한 샘플에서 영상(`read(0)`, 13개 밴드)과 라벨(`read(1)`)을 rasterio로 열어 NumPy 배열로 돌려줍니다. 이후 영상 크기·자료형, 라벨 값 종류, 밴드별 최솟값·최댓값·평균을 출력해 데이터가 정상인지 확인합니다.

Expected: image (13, 509, 509), label (509, 509), label values only from {0, 1, 2, 3}. The value 99 means no data and should not appear in high-quality patches. If it does, note it; it will be ignored in the loss.

```

high-quality 509 patches: 10000
(13, 512, 512) uint16 (512, 512) uint8
label values: (array([0, 2], dtype=uint8), array([179992,  82152]))
0 0 2304 1646.9
1 0 3096 1507.8
2 0 3148 1488.9
3 0 3508 1676.8
4 0 3400 1786.3
5 0 3500 1928.6
6 0 3732 2038.0
7 0 3716 1984.8
8 0 3612 2119.4
9 0 1588 1057.0
10 0 544 212.7
11 0 3868 2411.7
12 0 3244 2040.0
```

> **\[결과 해석\]** 사용할 패치는 10,000개입니다. 실제 배열 크기는 예상한 509×509가 아니라 **512×512**입니다("509"는 그룹 이름일 뿐). 그래서 Day 2부터는 패딩이 필요 없습니다. 영상은 `uint16` 정수로 저장되어 있고 10,000을 나누면 반사율이 됩니다. 이 패치의 라벨은 0(맑음)과 2(얇은 구름)만 있습니다. 밴드 10(B10, 권운 밴드)은 최댓값 544로 다른 밴드(약 2,300\~3,900)보다 훨씬 작은데, 이 파장에서는 수증기가 빛을 대부분 흡수하기 때문에 정상입니다.

**2c. Cross-check the label with the metadata.** The table stores the share of each class per patch. Your computed shares should match.

```python
row = ds.iloc[positions[0]]
mine = {c: round(100 * float((lbl == c).mean()), 1) for c in range(4)}
print("computed %:", mine)
print("metadata:", row[["clear_percentage", "thick_percentage", "thin_percentage", "cloud_shadow_percentage"]].to_dict())
```

> **\[한국어 설명\]** 라벨에서 직접 계산한 클래스 비율(%)과 메타데이터 표에 적힌 비율을 나란히 출력합니다. `(lbl == c).mean()`은 라벨이 클래스 c인 픽셀의 비율입니다. 두 값이 같다면 라벨 파일과 표가 올바르게 짝지어져 있다는 뜻입니다.

```
computed %: {0: 68.7, 1: 0.0, 2: 31.3, 3: 0.0}
metadata: {'clear_percentage': 68, 'thick_percentage': 0, 'thin_percentage': 32, 'cloud_shadow_percentage': 0}
```

> **\[결과 해석\]** 계산값(맑음 68.7%, 얇은 구름 31.3%)과 메타데이터(68%, 32%)가 반올림 차이 외에는 일치합니다. 라벨을 믿고 써도 된다는 확인입니다.

**2d. Look at it.** Never trust data you have not seen.

```python
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

rgb = np.clip(img[[3, 2, 1]].transpose(1, 2, 0) * 0.0001 * 3.0, 0, 1)  # x3 brightens for display
cmap = ListedColormap(["#2e7d32", "#ffffff", "#90caf9", "#424242"])  # clear, thick, thin, shadow

fig, ax = plt.subplots(1, 3, figsize=(15, 5))
ax[0].imshow(rgb); ax[0].set_title("RGB (B4, B3, B2)")
ax[1].imshow(lbl, cmap=cmap, vmin=0, vmax=3, interpolation="nearest"); ax[1].set_title("Label")
ax[2].imshow(img[10], cmap="gray"); ax[2].set_title("B10 cirrus")
for a in ax: a.axis("off")
plt.savefig("results/day01_sample.png", dpi=100, bbox_inches="tight")
```

> **\[한국어 설명\]** 패치를 눈으로 확인하는 그림을 그립니다. 왼쪽은 빨강·초록·파랑 밴드(B4, B3, B2)로 만든 컬러 사진이며, 위성 영상은 어둡기 때문에 3배 밝게 했습니다. 가운데는 라벨(초록 = 맑음, 흰색 = 두꺼운 구름, 하늘색 = 얇은 구름, 회색 = 구름 그림자), 오른쪽은 권운 밴드 B10입니다. 그림은 `results/`에 저장됩니다.

Repeat 2b–2d for 5 more random positions, including at least one mostly cloudy and one mostly clear patch (sort by `clear_percentage` to find them). Save each figure.

```
2972 (13, 512, 512) (512, 512) computed %: {0: 1.2, 1: 21.4, 2: 76.0, 3: 1.5}
  metadata: {'clear_percentage': -1, 'thick_percentage': 22, 'thin_percentage': 77, 'cloud_shadow_percentage': 2}
49287 (13, 512, 512) (512, 512) computed %: {0: 100.0, 1: 0.0, 2: 0.0, 3: 0.0}
  metadata: {'clear_percentage': 100, 'thick_percentage': 0, 'thin_percentage': 0, 'cloud_shadow_percentage': 0}
11795 (13, 512, 512) (512, 512) computed %: {0: 64.8, 1: 2.2, 2: 32.1, 3: 0.9}
  metadata: {'clear_percentage': 65, 'thick_percentage': 2, 'thin_percentage': 32, 'cloud_shadow_percentage': 1}
892 (13, 512, 512) (512, 512) computed %: {0: 100.0, 1: 0.0, 2: 0.0, 3: 0.0}
  metadata: {'clear_percentage': 100, 'thick_percentage': 0, 'thin_percentage': 0, 'cloud_shadow_percentage': 0}
25833 (13, 512, 512) (512, 512) computed %: {0: 17.7, 1: 65.8, 2: 13.1, 3: 3.5}
  metadata: {'clear_percentage': 17, 'thick_percentage': 67, 'thin_percentage': 13, 'cloud_shadow_percentage': 3}
```

> **\[결과 해석\]** 다섯 개 패치 모두 계산 비율과 메타데이터가 1\~2% 이내로 일치합니다. 가장 흐린 패치(2972)는 얇은 구름 76%, 가장 맑은 패치(49287, 892)는 100% 맑음, 나머지는 중간입니다. 즉 맑음부터 흐림까지 다양한 패치가 있습니다. 2972의 `clear_percentage`가 -1로 적혀 있는데, 메타데이터에 오류가 있을 수 있다는 뜻입니다. 그래서 정답으로는 항상 라벨 파일을 사용합니다.

**What to notice and write down**

- Is the max value of B10 on a different scale from the other bands? The card lists no scale factor for B10, so check its range.
  - B10 is low, with a maximum of 544 and a mean of 213, while the other bands reach about 2,300–3,900. That is 0.054 reflectance at most. This looks like the same scale: water vapour absorbs most light at 1375 nm
- Do thin-cloud areas look obvious in RGB, or only in B10?
- Are shadow labels placed next to clouds, offset in the direction away from the sun?

![Day 1 sample patch 11795](../../results/day01_sample_11795.png)

![Day 1 sample patch](../../results/day01_sample.png)

## Step 3 — Filter, split by location and cache a subset (90 min)

**3a. Decide the split.** If Step 2a showed a split column, use it and skip to 3b. If not, split by location: every patch from the same `roi_id` goes to the same split, so the test set contains places the model has never seen. A hash keeps it deterministic.

```python
import hashlib

def split_of(roi_id) -> str:
    h = int(hashlib.md5(str(roi_id).encode()).hexdigest(), 16) % 10
    return "train" if h < 8 else ("val" if h == 8 else "test")   # 80 / 10 / 10

hq = ds.iloc[positions].copy()
hq["pos"] = positions
hq["split"] = hq["roi_id"].map(split_of)
print(hq["split"].value_counts())
assert hq.groupby("roi_id")["split"].nunique().max() == 1   # no location leaks across splits
```

> **\[한국어 설명\]** 같은 위치(`roi_id`)의 패치가 모두 같은 그룹(train/val/test)에 들어가도록 나눕니다. `roi_id`를 MD5 해시로 숫자로 바꾼 뒤 10으로 나눈 나머지가 0\~7이면 train, 8이면 val, 9면 test입니다(80/10/10). 해시를 쓰면 언제 실행해도 결과가 같습니다. 마지막 `assert`는 한 위치가 두 그룹에 걸쳐 있지 않은지 검사합니다. 비슷한 장면이 train과 test에 동시에 들어가면 시험 점수가 실제보다 좋게 나오기 때문입니다(데이터 누수).

```
split
train    8490
test      975
val       535
Name: count, dtype: int64
```

> **\[결과 해석\]** train 8,490 / val 535 / test 975개로 나뉘었습니다. 비율은 약 85/5/10으로, 목표한 80/10/10과 조금 다릅니다. 패치가 위치 단위로 묶여서 움직이기 때문에 생기는 정상적인 차이입니다. 오류 없이 끝났으므로 위치 누수 검사도 통과했습니다.

**3b. Choose the cache size.** One patch is 13 × 509 × 509 × 2 bytes ≈ 6.7 MB. Start with **800 train / 200 val / 200 test ≈ 8 GB**, which fits Kaggle's working disk. Sample with a fixed seed and stratify by cloud cover so clear, mixed and cloudy patches are all present.

```python
import pandas as pd

hq["cover_bin"] = pd.cut(hq["clear_percentage"], [-1, 25, 50, 75, 101], labels=False)
N = {"train": 800, "val": 200, "test": 200}
subset = pd.concat([
    g.groupby("cover_bin", group_keys=False)
     .apply(lambda b: b.sample(min(len(b), N[s] // 4), random_state=42))
    for s, g in hq.groupby("split")
])
print(subset.groupby(["split", "cover_bin"]).size())
```

> **\[한국어 설명\]** 전체를 다 받으면 너무 크기 때문에 일부만 뽑습니다. `pd.cut`으로 맑음 비율(`clear_percentage`)을 4구간(0–25, 25–50, 50–75, 75–100%)으로 나누고, 각 그룹(train/val/test)에서 구간마다 같은 개수(목표 ÷ 4)를 무작위로 뽑습니다(층화 추출). 그래서 맑은 패치, 섞인 패치, 흐린 패치가 골고루 들어갑니다. `random_state=42`는 매번 같은 패치가 뽑히게 합니다.

```

split  cover_bin
test   0.0           50
       1.0           50
       2.0           50
       3.0           50
train  0.0          200
       1.0          200
       2.0          200
       3.0          200
val    0.0           50
       1.0           50
       2.0           50
       3.0           50
dtype: int64
```

> **\[결과 해석\]** train은 구간마다 200개(총 800), val과 test는 구간마다 50개(총 200)로 정확히 균형이 맞습니다. cover\_bin 0은 맑음 0–25%(대부분 구름), 3은 맑음 75–100%(대부분 맑음)입니다. 이때 보이는 FutureWarning은 pandas 버전 경고일 뿐, 결과에는 영향이 없습니다.

**3c. Download and cache in parallel.** Reading over the network is the slow part, so use threads. Images stay as integers (uint16) to save space; conversion to reflectance happens in the loader on Day 2.

```python
import os
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm

ROOT = "/kaggle/working/data/cache"

def cache_one(row):
    out = f"{ROOT}/{row.split}/{int(row.pos):06d}"
    if os.path.exists(out + "_lbl.npy"):
        return
    os.makedirs(os.path.dirname(out), exist_ok=True)
    img, lbl = read_pair(row.pos)
    np.save(out + "_img.npy", img.astype(np.uint16))
    np.save(out + "_lbl.npy", lbl.astype(np.uint8))

rows = list(subset.itertuples())
with ThreadPoolExecutor(max_workers=8) as ex:
    list(tqdm(ex.map(cache_one, rows), total=len(rows)))

subset.drop(columns="geometry", errors="ignore").to_csv("results/cache_index.csv", index=False)
```

> **\[한국어 설명\]** 뽑은 패치를 인터넷에서 받아 Kaggle 디스크에 `.npy` 파일로 저장합니다(캐시). 네트워크가 가장 느린 부분이라 `ThreadPoolExecutor`로 8개를 동시에 받습니다. 영상은 `uint16`, 라벨은 `uint8`로 저장해 용량을 줄입니다. 파일 이름은 표에서의 위치 번호(`pos`)입니다. 마지막 줄은 어떤 패치를 캐시했는지 `cache_index.csv`로 남깁니다.

The `if os.path.exists` line makes the job resumable: if the session dies, rerun the cell and it continues. Time how long 50 patches take and estimate the total before letting it run.

**If it stops with `RasterioIOError: Read failed`:** one network read from Hugging Face failed (often too many requests at once) and crashed the loop. Saved patches are kept. Replace the cell above with this version, which retries each patch 3 times, uses 4 threads, and skips a patch that keeps failing instead of crashing:

```python
import os, time
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm

os.environ["GDAL_HTTP_MAX_RETRY"] = "5"
os.environ["GDAL_HTTP_RETRY_DELAY"] = "2"
ROOT = "/kaggle/working/data/cache"
failed = []

def cache_one(row):
    out = f"{ROOT}/{row.split}/{int(row.pos):06d}"
    if os.path.exists(out + "_lbl.npy"):
        return
    os.makedirs(os.path.dirname(out), exist_ok=True)
    for attempt in range(3):
        try:
            img, lbl = read_pair(row.pos)
            np.save(out + "_img.npy", img.astype(np.uint16))
            np.save(out + "_lbl.npy", lbl.astype(np.uint8))
            return
        except Exception as e:
            err = e
            time.sleep(2 * (attempt + 1))
    failed.append((int(row.pos), str(err)[:100]))

rows = list(subset.itertuples())
with ThreadPoolExecutor(max_workers=4) as ex:
    list(tqdm(ex.map(cache_one, rows), total=len(rows)))
print("failed:", len(failed), failed[:5])

subset.drop(columns="geometry", errors="ignore").to_csv("results/cache_index.csv", index=False)
```

> **\[한국어 설명\]** 위 코드의 개선판입니다. 다운로드가 실패하면 최대 3번까지 다시 시도하고(2초, 4초, 6초 쉬고), 그래도 실패하면 멈추지 않고 `failed` 목록에 기록한 뒤 넘어갑니다. 동시 다운로드 수를 4개로 줄여 서버가 요청을 거절(HTTP 429)할 가능성을 낮춥니다. `GDAL_HTTP_*` 환경 변수는 rasterio 내부에서도 재시도하게 합니다. 이미 저장된 파일은 건너뛰므로 다시 실행해도 안전합니다.

If a few patches still fail, run the cell again. If many fail with HTTP 429 (rate-limited), set `max_workers=2`.

**3d. Make the cache reusable.** When it finishes, save the notebook version with the output, then create a Kaggle Dataset from `/kaggle/working/data/cache`. From Day 2 on, attach that dataset instead of re-downloading.

1. **Check the cache is complete.** Every patch in `subset` should have a label file on disk:

```python
import glob
for s in ["train", "val", "test"]:
    n = len(glob.glob(f"{ROOT}/{s}/*_lbl.npy"))
    print(s, n, "of", int((subset["split"] == s).sum()))
```

> **\[한국어 설명\]** 그룹마다 디스크에 저장된 라벨 파일 수와 원래 뽑은 수를 비교합니다. "800 of 800"처럼 같으면 캐시가 완성된 것입니다.

2. **Save a version without re-running.** Click Save Version, choose Quick Save, and in the advanced settings make sure the output is saved with the version. Save & Run All would download everything again.
3. **Create the dataset from the output.** Open the saved version, go to its Output tab and choose New Dataset. Give it a short name such as `cloudsen12-l1c-cache`; keep it private.
4. **Attach it on Day 2.** In the Day 2 notebook, click Add Input, open Your Datasets and add the cache dataset. It appears read-only under `/kaggle/input/`.
5. **Point ROOT at it.** Find the exact path rather than guessing it:

```python
import glob
print(glob.glob("/kaggle/input/*/**/train", recursive=True))
ROOT = "..."   # the folder that contains train/, val/ and test/
```

> **\[한국어 설명\]** Kaggle 데이터셋을 붙이면 `/kaggle/input/` 아래 어딘가에 나타나는데, 정확한 경로는 이름에 따라 다릅니다. `glob`으로 `train` 폴더를 찾아 경로를 출력하고, 출력된 경로에서 마지막 `/train`을 뺀 부분을 `ROOT`에 넣습니다. `ROOT`가 틀리면 파일을 0개 찾게 되고, Day 2의 통계가 `nan`이 됩니다.

6. **Confirm the loader sees it.** `len(CloudCache(ROOT, "train"))` should match the train count from step 1 (800 if nothing failed).

**3e. First loader, minimal version** (in `src/data.py`; Day 2 adds normalization, padding and augmentations):

```python
import glob, numpy as np, torch
from torch.utils.data import Dataset

class CloudCache(Dataset):
    def __init__(self, root, split, bands=None):
        self.imgs = sorted(glob.glob(f"{root}/{split}/*_img.npy"))
        self.bands = bands            # None = all 13; [1, 2, 3, 7] = 4-band
    def __len__(self):
        return len(self.imgs)
    def __getitem__(self, i):
        img = np.load(self.imgs[i]).astype(np.float32) * 1e-4
        lbl = np.load(self.imgs[i].replace("_img", "_lbl")).astype(np.int64)
        if self.bands is not None:
            img = img[self.bands]
        return torch.from_numpy(img), torch.from_numpy(lbl)

ds_train = CloudCache(ROOT, "train")
x, y = ds_train[0]
print(len(ds_train), x.shape, x.dtype, y.shape, y.unique())
```

> **\[한국어 설명\]** PyTorch가 데이터를 하나씩 꺼내 쓸 수 있게 해 주는 `Dataset` 클래스의 첫 버전입니다. `__init__`은 그룹 폴더의 영상 파일 목록을 만들고, `__len__`은 개수를, `__getitem__(i)`는 i번째 영상과 라벨을 돌려줍니다. 영상은 `float32`로 바꾼 뒤 0.0001을 곱해 반사율로 만듭니다. `bands=[1, 2, 3, 7]`을 주면 4개 밴드(파랑, 초록, 빨강, 근적외선)만 사용합니다.

```

800 torch.Size([13, 512, 512]) torch.float32 torch.Size([512, 512]) tensor([0, 1, 3])
```

> **\[결과 해석\]** train 패치 800개를 모두 찾았습니다. 영상 하나는 (13, 512, 512) 크기의 `float32` 텐서, 라벨은 (512, 512) 크기입니다. 이 패치의 라벨 값은 0(맑음), 1(두꺼운 구름), 3(그림자)이며 모두 0\~3 범위 안에 있습니다. Day 1의 체크포인트를 통과했습니다.

## End-of-day checks

- [ ] GPU visible and all imports work in the Kaggle notebook
- [ ] Repo skeleton pushed to GitHub
- [ ] Column list and label-type / patch-size counts recorded in the log
- [ ] One sample reads as (13, 509, 509) + (509, 509); labels only in {0, 1, 2, 3}
- [ ] Computed class shares match the metadata percentages within \~1 point
- [ ] 6 sample figures saved in `results/`
- [ ] Split done by `roi_id`; the leak assert passes
- [ ] Cache complete (or running and resumable) with `cache_index.csv` saved
- [ ] `CloudCache` returns float tensors of the right shape for 13 and 4 bands

## Lab log

| Field | Entry |
| --- | --- |
| Hours worked |  |
| Total rows / high-quality 509 patches |  |
| Split column found? (name or "none, used roi\_id hash") |  |
| Train / val / test patches cached |  |
| Seconds per patch download |  |
| B10 value range vs. other bands |  |
| Surprises in the figures |  |
| Problems and fixes |  |
| First task tomorrow |  |

## Self-test

Answer from memory before opening the toggles.

- 1\. Why train on L1C instead of L2A for an on-board filter?

  On board there is no atmospheric-correction chain, so the satellite sees something close to top-of-atmosphere reflectance. Training on L2A would test the model on inputs it never sees in orbit.
- 2\. Which band best reveals thin cirrus, and which separates snow from cloud?

  B10 (1375 nm) for cirrus, because water vapour absorbs the ground signal there. B11 (1610 nm) for snow vs. cloud: snow is dark in B11, cloud stays bright.
- 3\. Why split by roi\_id rather than randomly by patch?

  Patches from one location look alike. A random split puts near-copies in train and test, so the test score overstates how the model handles new places.
- 4\. Why keep the cache as uint16 instead of float32?

  It halves disk space (2 bytes vs. 4 per value) with no loss, since the stored values are integers. Scaling to reflectance is cheap to do at load time.
- 5\. What would mIoU hide that per-class IoU shows?

  A model can score a good mean while failing one class, such as cloud shadow or thin cloud. Per-class IoU shows which class is weak.

**Tomorrow (Day 2):** normalization stats from train only, 509→512 padding with a loss mask, augmentations, sanity plots, `eval.py` and baseline scores.

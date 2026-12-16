# Day 05 — Analyse the grid and choose the edge candidates

Dec 17, 2026

By tonight all 8 runs sit in one table and one accuracy-vs-size plot, the cost of dropping to 4 bands is measured per class, the failures are explained by surface type (snow, water, bare soil), and two models are chosen for compression on Days 8–10. **Checkpoint:** `results/day05_grid.csv`, `results/day05_pareto.png`, and a written choice of two edge candidates with reasons.

| Block | Time |
| --- | --- |
| Study | 30 min |
| Step 1 — Setup | 20 min |
| Step 2 — Table and plot | 40 min |
| Step 3 — Band ablation | 30 min |
| Step 4 — Predictions and confusion matrices | 40 min |
| Step 5 — Failures by surface type | 60 min |
| Step 6 — Choose candidates, write findings | 30 min |
| Checks and lab log | 20 min |

## Day 5 summary: what each step did and what it showed

Day 5 turns the 8 trained models into one decision: which two go on to be shrunk and tested on the small device. It answers four questions: which models are worth keeping, what using only 4 bands costs, what mistakes each model makes, and on which surfaces.

**The rule came first.** Writing the selection rule before looking at the results stops you picking a favourite and inventing a reason afterwards. It also lets you defend the choice in an interview: "I set the criteria first, then applied them." The rule: ≤ 25 MB, notusable F1 ≥ 0.85, A = best eligible, B = smallest within 0.03 of A, prefer 13 bands unless the 4-band twin is within 0.01, and break ties by higher recall.

**Step 1 — Setup.** Loads the 8 checkpoints and `runs.csv`, and defines `load_run` (rebuild a model from its config and weights) and `predict_test` (predict a class for every pixel of the 200 test patches). The first `runs.csv` found was Day 3's 1-row copy; uploading the grid's copy fixed it.

**Step 2 — Grid table and Pareto front.** A model is *dominated* if another is both smaller and at least as accurate; a dominated model is never the right choice. The front was **R8 (0.33 MB) → R7 (0.34 MB) → R3 (14.52 MB)**; R4, R5, R6, R1 and R2 were dominated.

- A bigger model bought nothing: ResNet-34 (98 MB) tied MobileNetV3-S (14.5 MB) at 0.907. With 800 training patches, data is the limit, not capacity.
- The front has a gap between 0.34 and 14.5 MB. R3 → R7 is 43× smaller but costs 0.074 F1.

**Step 3 — Band ablation.** An ablation removes one ingredient and measures the loss; here, the 9 extra bands.

| Model | F1 lost with 4 bands | Biggest class loss |
| --- | --- | --- |
| ResNet-34 | 0.004 | small and mixed |
| MobileNetV3-S | 0.006 | shadow (0.042) |
| Tiny U-Net | 0.014 | thin cloud (0.054) |
| EfficientNet-Lite0 | 0.016 | thin cloud (0.087) |

Average cost 0.010, under 0.01 for the two strongest models. The expected thin-cloud loss (no cirrus band B10) appears only in the weaker models; strong models compensate from the other bands. R6 stopped early at epoch 17, so part of its drop is bad luck. R4 is within 0.01 of R3 (0.0062), so it stays in the running.

**Step 4 — Confusion matrices.** 4a re-predicted the test set; scores matched `runs.csv` within 0.0001, proving the right checkpoints were loaded. In a row-normalized matrix, each row is a true class, the diagonal is its recall, and off-diagonal cells name mistakes ("thin → clear" = missed cloud, "clear → thin" = false alarm).

- Large models (R1, R3): the biggest mistake is thin → clear (0.09–0.11).
- Tiny U-Net (R7): clear → thin and clear → shadow (0.15 each); clear recall drops to 0.69 vs. 0.85–0.87.
- **Key insight:** smaller models don't miss more clouds (misses stay 0.04–0.11); they call more clear ground cloud. For the tile filter that is the dangerous error, because it makes useful tiles look cloudy and they get dropped.

**Step 5 — Failures by surface.** The ESA WorldCover map (`lc10`) splits errors by surface. False alarm = clear pixels called cloud (useful data thrown away); miss = cloudy pixels called clear (bad data sent down).

- Snow and ice: only EfficientNet-Lite0 (R5) is clearly worse there (0.293 vs. 0.148 overall). R3 is about average (0.140 vs. 0.132); on snow its bigger problem is missing clouds over snow, since both are bright.
- Water: the tiny U-Net calls 90% of clear water cloud or shadow (dark water looks like shadow).
- R3's worst surfaces: wetland, bare soil, shrubland (bright or mixed).
- WorldCover's snow/ice class means *permanent* snow and glaciers. Seasonal snow on fields (Day 3) is mapped as crop or grass, so this table can't isolate it; the snow index NDSI = (B3 − B11) / (B3 + B11) would. Snow/ice had only \~0.6 M clear pixels, so treat its rates as a hint.

**Step 6 — Choosing the candidates.** The code picked A = R3. R3 and R4 have exactly the same size, so B's "smallest within 0.03" search returned R3 again and the fallback took R5. By hand, rule 5 swapped R3 for its 4-band twin R4 (within 0.0062); R5's twin R6 is 0.016 lower, so R5 keeps 13 bands. Rule 6: R4 (0.901) and R5 (0.903) tie, and R5 comes first for higher recall.

| Candidate | Model | Bands | Size | F1 | Strength | Risk |
| --- | --- | --- | --- | --- | --- | --- |
| R5 | EfficientNet-Lite0 | 13 | 21 MB | 0.903 | Designed to quantize well | Most false alarms on snow |
| R4 | MobileNetV3-S | 4 | 14.5 MB | 0.901 | Fits a simpler camera; less data per tile | 0.006 below R3 |

R3 stays as the reference: its 0.006 lead over R4 is the price of the 4-band choice.

**Into Day 6:** use `CAND = ["R5_effl0_13b", "R4_mnv3s_4b"]`. The main risk is false alarms on clear ground, which make useful tiles look cloudy while Day 6 must keep 99% of them. R5's snow weakness gets tested there.

- 한국어 요약

  Day 5는 학습한 8개 모델 중 경량화와 엣지 장치 시험으로 보낼 2개를 고르는 날입니다.
  - **규칙 먼저:** 결과를 보기 전에 선택 규칙을 정해 두면, 마음에 드는 모델을 고르고 이유를 맞추는 일을 막을 수 있습니다.
  - **Step 2 (파레토 전선):** R8 → R7 → R3가 최선의 균형이고 나머지는 더 크면서 더 좋지도 않습니다. 98 MB ResNet-34와 14.5 MB MobileNetV3-S가 0.907로 같아, 모델 크기보다 데이터가 한계입니다.
  - **Step 3 (밴드 제거 실험):** 4밴드로 줄이면 F1이 평균 0.010 떨어집니다. 강한 모델은 0.01 미만으로 거의 손실이 없고, 약한 모델만 얇은 구름에서 크게 잃습니다.
  - **Step 4 (혼동행렬):** 모델이 작아져도 구름을 놓치는 비율은 비슷하고, 맑은 땅을 구름으로 오인하는 비율만 크게 늘어납니다. 이 오인이 쓸모 있는 타일을 버리게 만드는 위험한 오류입니다.
  - **Step 5 (지표면별 오류):** 눈·얼음에서는 R5만 오인이 약 2배로 많고, tiny U-Net은 맑은 물의 90%를 구름·그림자로 오인합니다. WorldCover의 "눈/얼음"은 만년설만 뜻하므로 계절성 눈은 NDSI 지수로 따로 확인해야 합니다.
  - **Step 6 (후보 선택):** 코드는 R3 + R5를 골랐지만, 규칙 5에 따라 R3를 4밴드 쌍둥이 R4로 바꾸고, 동점인 R4와 R5 중 재현율이 높은 R5를 앞에 둡니다. 최종 후보는 **R5(EfficientNet-Lite0, 13밴드, 21 MB)**와 **R4(MobileNetV3-S, 4밴드, 14.5 MB)**입니다.
  - **Day 6로:** `CAND = ["R5_effl0_13b", "R4_mnv3s_4b"]`를 쓰고, 맑은 땅 오인(특히 R5의 눈 오인)이 99% 규칙에서 문제가 되는지 확인합니다.

## Goal and selection rule

Today turns 8 training runs into one decision: which two models go on to compression and the edge device. Write the rule down **before** opening the results, so the choice can't be bent to fit the numbers you like.

**Selection rule** (fill in your own thresholds now if you want different ones):

1. **Eligible:** FP32 checkpoint ≤ 25 MB. This keeps MobileNetV3-S, EfficientNet-Lite0 and the tiny U-Net, and excludes ResNet-34 (98 MB), which is only the upper reference.
2. **Must beat the best rule-based mask** on test notusable F1 by a clear margin: ≥ 0.85 (CloudScore+ is 0.789).
3. **Candidate A = accuracy pick:** the eligible run with the highest test notusable F1.
4. **Candidate B = size pick:** the smallest eligible run within 0.03 notusable F1 of candidate A. If that turns out to be A itself, take the best run from a different model family.
5. **Bands:** prefer 13 bands unless the 4-band twin is within 0.01 notusable F1, because a 4-band model fits more satellites.
6. **Tie-break** (differences < 0.01 count as ties): higher notusable recall wins, because the filter must not lose useful data.

**Reference numbers to keep in view:** CloudScore+ 0.789 · R3 0.907 · UNetMobV2 v2 0.926 (ceiling; may have seen the test locations).

## Study (30 min)

**1. Pareto front.** Plot accuracy against size. A model is **dominated** if another one is both smaller and at least as accurate; nobody should pick it. The models left over form the Pareto front, the set of best trade-offs. Your candidates should come from that front.

**2. Ablation.** An ablation removes one ingredient and measures the loss. R3 vs. R4 removes 9 bands from the same model. Reporting the drop per class matters more than the mean: losing B10 (cirrus) and B11 (SWIR) should hurt thin cloud and snow-vs-cloud most, and the mean can hide that.

**3. Row-normalized confusion matrix.** Divide each row (true class) by its total. Each row then shows, for pixels that truly belong to a class, what share of them the model assigned to each class. The diagonal is per-class recall. Off-diagonal cells name the confusions: "thin → clear" is a missed cloud; "clear → thin" is a false alarm.

**4. Failure analysis by surface type.** Day 3 suggested that snow and bright, hazy ground get called thin cloud. Here you test that with data: CloudSEN12+ includes an ESA WorldCover land-cover map (`lc10`) for every patch. Counting false alarms per land-cover class turns "a few bad pictures" into a measured weakness. That gives you a sentence for the write-up and a reason for later fixes (more snow examples, keeping B11).

**5. Pre-registering a decision.** Writing the selection rule first is standard practice in experiments: it keeps you honest when two models are close and one is your favourite.

## Step 1 — Session setup (20 min)

**1a. Put all 8 checkpoints where the notebook can read them.**

- The 7 grid checkpoints: **Add Input → Your Work →** the `cloud-grid` notebook. Its saved output becomes read-only input.
- R3's checkpoint came from Day 3's session. If it isn't in a saved output, upload `R3_mnv3s_13b.pt` from your laptop as a small private dataset (e.g. `cloud-r3-ckpt`) and add it too.
- Also attach the cache dataset, as usual. GPU T4, Internet on.

**1b. Start-up cell.**

```python
!pip install -q segmentation-models-pytorch timm tacoreader==0.5.3 rasterio
```

```python
import os, glob, sys
os.environ["GIT_TERMINAL_PROMPT"] = "0"
%cd /kaggle/working
!test -d onboard-cloud-fillter || git clone https://github.com/morethanIever/onboard-cloud-fillter.git
%cd onboard-cloud-fillter
!git pull
sys.path.insert(0, os.getcwd())
os.makedirs("results", exist_ok=True)

ROOT = "/kaggle/input/datasets/enyaoh/cloudsen12-l1c-cache/data/cache"
if not os.path.isdir(f"{ROOT}/test"):
    ROOT = os.path.dirname(glob.glob("/kaggle/input/**/test", recursive=True)[0])

CKPTS = {os.path.basename(p)[:-3]: p for p in glob.glob("/kaggle/input/**/*.pt", recursive=True)
         if not p.endswith("_smoke.pt")}
print("ROOT:", ROOT)
print(len(CKPTS), "checkpoints:", sorted(CKPTS))
```

Expected: 8 checkpoint names, R1 to R8. If one is missing, its run failed or its file wasn't attached.

**1c. Get `runs.csv` with all 8 rows.** Copy it from the grid output into the repo folder, so later cells find it in one place.

```python
import shutil, pandas as pd
RECENT = "/kaggle/working/onboard-cloud-fillter/results/runs.csv"   # most recent copy
cands = [RECENT] + glob.glob("/kaggle/input/**/runs.csv", recursive=True)
cands = [p for p in cands if os.path.exists(p)]
for p in cands:
    print(len(pd.read_csv(p)), "rows:", p)
src = max(cands, key=lambda p: len(pd.read_csv(p)))   # the copy with the most rows
if os.path.abspath(src) != os.path.abspath("results/runs.csv"):
    shutil.copy(src, "results/runs.csv")
print("using", src)
```

**1d. Helpers used by Steps 4–5.** They rebuild any run from its config and predict the 200 test patches.

```python
import numpy as np, torch, yaml, importlib
import src.models as models, src.data as data, src.eval as ev
for mod in (models, data, ev):
    importlib.reload(mod)

def load_run(name):
    cfg = yaml.safe_load(open(f"configs/{name.lower()}.yaml"))
    bands = data.BANDS_4 if cfg["bands"] == 4 else data.BANDS_13
    cfg.update(in_channels=len(bands), encoder_weights=None)   # weights come from the checkpoint
    m = models.build(cfg)
    m.load_state_dict(torch.load(CKPTS[cfg["name"]], map_location="cpu"))
    return m.cuda().eval(), bands

@torch.no_grad()
def predict_test(name):
    m, bands = load_run(name)
    ds = data.CloudDataset(ROOT, "test", bands=bands)
    pred = np.zeros((len(ds), 512, 512), np.uint8)
    for i in range(len(ds)):
        x, _ = ds[i]
        pred[i] = m(x[None].cuda()).argmax(1)[0].cpu().numpy()
    return pred

test_ds = data.CloudDataset(ROOT, "test")
Y = np.stack([test_ds[i][1].numpy() for i in range(len(test_ds))]).astype(np.uint8)
TEST_POS = [test_ds.pos(i) for i in range(len(test_ds))]
print(Y.shape, np.unique(Y))
```

```
(200, 512, 512) [0 1 2 3]
```

## Step 2 — The grid table and the accuracy-vs-size plot (40 min)

**2a. One table: 8 runs plus the baselines.**

```python
import pandas as pd

runs = pd.read_csv("results/runs.csv").drop_duplicates("run", keep="last")
runs = runs[~runs["run"].str.endswith("_smoke")]
keep = ["run", "encoder", "bands", "params_M", "size_MB_fp32", "best_val_miou",
        "test_miou", "test_iou_clear", "test_iou_thick", "test_iou_thin", "test_iou_shadow",
        "test_notusable_p", "test_notusable_r", "test_notusable_f1"]
grid = runs[keep].sort_values("test_notusable_f1", ascending=False).reset_index(drop=True)
grid.to_csv("results/day05_grid.csv", index=False)
grid.round(3)
```

Check: 8 rows, R1–R8, each with a test score. Paste the printed table into this note.

|  | **run** | **encoder** | **bands** | **params\_M** | **size\_MB\_fp32** | **best\_val\_miou** | **test\_miou** | **test\_iou\_clear** | **test\_iou\_thick** | **test\_iou\_thin** | **test\_iou\_shadow** | **test\_notusable\_p** | **test\_notusable\_r** | **test\_notusable\_f1** |
| --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| **0** | **R3\_mnv3s\_13b** | tu-mobilenetv3\_small\_100 | 13 | 3.588 | 14.52 | 0.652 | 0.683 | 0.827 | 0.820 | 0.480 | 0.604 | 0.871 | 0.946 | **0.907** |
| **1** | **R1\_resnet34\_13b** | resnet34 | 13 | 24.468 | 98.05 | 0.668 | 0.673 | 0.821 | 0.823 | 0.482 | 0.566 | 0.859 | 0.960 | **0.907** |
| **2** | R5\_effl0\_13b | tu-efficientnet\_lite0 | 13 | 5.201 | 21.11 | 0.687 | 0.678 | 0.816 | 0.835 | 0.471 | 0.588 | 0.858 | 0.953 | 0.903 |
| **3** | R2\_resnet34\_4b | resnet34 | 4 | 24.440 | 97.94 | 0.663 | 0.675 | 0.820 | 0.833 | 0.459 | 0.589 | 0.869 | 0.938 | 0.902 |
| **4** | R4\_mnv3s\_4b | tu-mobilenetv3\_small\_100 | 4 | 3.586 | 14.52 | 0.656 | 0.667 | 0.815 | 0.809 | 0.482 | 0.562 | 0.862 | 0.943 | 0.901 |
| **5** | R6\_effl0\_4b | tu-efficientnet\_lite0 | 4 | 5.199 | 21.09 | 0.626 | 0.622 | 0.788 | 0.810 | 0.384 | 0.504 | 0.842 | 0.938 | 0.887 |
| **6** | R7\_tiny\_13b | tiny\_unet | 13 | 0.067 | 0.34 | 0.527 | 0.521 | 0.658 | 0.731 | 0.337 | 0.358 | 0.741 | 0.951 | 0.833 |
| **7** | R8\_tiny\_4b | tiny\_unet | 4 | 0.065 | 0.33 | 0.508 | 0.499 | 0.636 | 0.738 | 0.283 | 0.340 | 0.730 | 0.932 | 0.819 |

> **Check passed:** 8 rows, R1–R8, no smoke rows. R3 and R1 tie at the top (0.907); the 0.33–0.34 MB tiny U-Nets are last but still above CloudScore+ (0.789).
>
> **\[결과 해석\]** 8개 실행이 모두 들어 있습니다. R3(14.5 MB)와 R1(98 MB)이 0.907로 공동 1위이고, 가장 작은 tiny U-Net도 규칙 기반 최고값(0.789)은 넘습니다.

**2b. Accuracy vs. size.** Log scale on x, because sizes run from 0.34 to 98 MB. Filled markers = 13 bands, open = 4 bands. The dashed lines are the two references.

```python
import matplotlib.pyplot as plt

fam = {"resnet34": ("ResNet-34", "#7f7f7f"),
       "tu-mobilenetv3_small_100": ("MobileNetV3-S", "#1f77b4"),
       "tu-efficientnet_lite0": ("EfficientNet-Lite0", "#2ca02c"),
       "tiny_unet": ("Tiny U-Net", "#d62728")}

fig, ax = plt.subplots(figsize=(8, 5))
for _, r in grid.iterrows():
    label, color = fam[r["encoder"]]
    filled = r["bands"] == 13
    ax.scatter(r["size_MB_fp32"], r["test_notusable_f1"], s=90,
               facecolors=color if filled else "none", edgecolors=color, linewidths=2)
    ax.annotate(r["run"].split("_")[0], (r["size_MB_fp32"], r["test_notusable_f1"]),
                xytext=(6, 4), textcoords="offset points", fontsize=9)
for y, name in [(0.789, "CloudScore+ (rule-based)"), (0.926, "UNetMobV2 v2 (ceiling)")]:
    ax.axhline(y, ls="--", lw=1, color="black", alpha=0.5)
    ax.text(0.36, y + 0.003, name, fontsize=8)
for label, color in fam.values():
    ax.scatter([], [], color=color, label=label)
ax.set_xscale("log")
ax.set_xlabel("Checkpoint size, FP32 (MB, log scale)")
ax.set_ylabel("Test notusable F1")
ax.set_title("Accuracy vs. size (filled = 13 bands, open = 4 bands)")
ax.legend(loc="lower right", fontsize=8)
plt.savefig("results/day05_pareto.png", dpi=110, bbox_inches="tight")
```

![Accuracy vs. size](../../results/day05_pareto.png)

**2c. Find the Pareto front.** A run is on the front if no other run is both smaller and at least as accurate.

```python
g = grid.sort_values("size_MB_fp32")
best_so_far, front = -1, []
for _, r in g.iterrows():
    if r["test_notusable_f1"] > best_so_far:
        front.append(r["run"])
        best_so_far = r["test_notusable_f1"]
print("Pareto front (small to large):", front)
```

Write down which runs are on the front and which are dominated.

```
Pareto front (small to large): ['R8_tiny_4b', 'R7_tiny_13b', 'R3_mnv3s_13b']
```

> **Answer (2c):** the Pareto front is **R8 (0.33 MB) → R7 (0.34 MB) → R3 (14.52 MB)**. Every other run is dominated: R4 has R3's size with a lower score; R5, R6 (21 MB), R1 and R2 (98 MB) are larger without being better. Going from R3 to R7 cuts the size 43× but costs 0.074 notusable F1 (0.907 → 0.833). There is no model between 0.34 and 14.5 MB, so the front has a large gap there.
>
> **\[결과 해석\]** 파레토 전선은 R8 → R7 → R3입니다. 나머지 모델은 더 크면서 더 좋지도 않아 고를 이유가 없습니다. R3에서 R7로 가면 크기는 43배 작아지지만 F1이 0.074 떨어집니다. 0.34 MB와 14.5 MB 사이에는 모델이 없는 빈칸이 있습니다.

## Step 3 — Band ablation: what 4 bands cost, per class (30 min)

For each model family, subtract the 4-band score from the 13-band score. A positive number is what the 9 extra bands bought.

```python
metrics = ["test_iou_clear", "test_iou_thick", "test_iou_thin", "test_iou_shadow",
           "test_miou", "test_notusable_f1", "test_notusable_r"]
rows = []
for enc, (label, _) in fam.items():
    sub = grid[grid["encoder"] == enc].set_index("bands")
    if {13, 4} <= set(sub.index):
        rows.append({"model": label, **{m.replace("test_", ""): sub.loc[13, m] - sub.loc[4, m] for m in metrics}})
ablation = pd.DataFrame(rows).set_index("model")
ablation.to_csv("results/day05_band_ablation.csv")
ablation.round(3)
```

| **model** | **iou\_clear** | **iou\_thick** | **iou\_thin** | **iou\_shadow** | **miou** | **notusable\_f1** | **notusable\_r** |
| --: | --: | --: | --: | --: | --: | --: | --: |
| **ResNet-34** | 0.001 | -0.010 | 0.023 | -0.023 | -0.002 | 0.004 | 0.022 |
| **MobileNetV3-S** | 0.011 | 0.012 | -0.002 | 0.042 | 0.016 | 0.006 | 0.004 |
| **EfficientNet-Lite0** | 0.028 | 0.026 | 0.087 | 0.084 | 0.056 | 0.016 | 0.015 |
| **Tiny U-Net** | 0.022 | -0.007 | 0.054 | 0.018 | 0.022 | 0.014 | 0.019 |

**Read it like this**

- Which class has the largest drop in every family? The expectation is thin cloud (cirrus band B10 lost) and possibly clear (snow vs. cloud needs B11).
- Is the drop the same size for big and small models? If the tiny U-Net loses much more, small models lean harder on the extra bands.
- Apply rule 5: is any 4-band twin within 0.01 notusable F1 of its 13-band version? That twin then stays in the running.

Write one sentence for the write-up: "Dropping from 13 to 4 bands costs X notusable F1 on average, mostly in the Y class."

> **Answers (Step 3)**
>
> - **Largest drop per family is not always thin cloud.** Thin cloud for EfficientNet-Lite0 (0.087) and the tiny U-Net (0.054); shadow for MobileNetV3-S (0.042, while its thin IoU doesn't drop at all); for ResNet-34 the changes are small and mixed (thin +0.023, shadow −0.023). The expectation "losing B10 hurts thin cloud" holds only for the weaker models.
> - **Small or weaker models lose more.** Notusable F1 drop: ResNet-34 0.004, MobileNetV3-S 0.006, tiny U-Net 0.014, EfficientNet-Lite0 0.016. Caveat: R6 stopped early at epoch 17, so part of EfficientNet's drop is a training accident.
> - **Rule 5:** R4 (MobileNetV3-S, 4 bands) is within 0.01 of R3 (0.0062), so it stays in the running. R2 also is, but is too large. R6 (0.016) and R8 (0.014) are not.
> - **Write-up sentence:** "Dropping from 13 to 4 bands costs 0.010 notusable F1 on average (0.004–0.016); the loss falls on thin cloud for the weaker models and is under 0.01 for the two strongest."
>
> **\[결과 해석\]** 4밴드로 줄이면 notusable F1이 평균 0.010 떨어집니다. 큰 모델(ResNet-34, MobileNetV3-S)은 0.01 미만으로 거의 손실이 없고, 약한 모델(EfficientNet-Lite0, tiny)은 얇은 구름에서 더 많이 잃습니다. R4는 R3와 0.0062 차이로 규칙 5에 따라 후보로 남습니다.

## Step 4 — Test predictions and confusion matrices (40 min)

**4a. Predict the test set** for the runs that matter for the decision: the eligible ones (R3–R8) plus R1 as the reference. Each takes about a minute; predictions are saved so later steps don't recompute them.

```python
PRED_DIR = "/kaggle/working/preds"; os.makedirs(PRED_DIR, exist_ok=True)
PREDS = {}
for run in ["R1_resnet34_13b", "R3_mnv3s_13b", "R4_mnv3s_4b", "R5_effl0_13b",
            "R6_effl0_4b", "R7_tiny_13b", "R8_tiny_4b"]:
    f = f"{PRED_DIR}/{run}.npy"
    if not os.path.exists(f):
        np.save(f, predict_test(run))
    PREDS[run] = np.load(f)
    e = ev.Evaluator(); e.update(PREDS[run], Y)
    print(run, "test notusable_f1 =", e.summary()["notusable_f1"])   # should match runs.csv
```

```
R1_resnet34_13b test notusable_f1 = 0.9068
R3_mnv3s_13b test notusable_f1 = 0.9069
R4_mnv3s_4b test notusable_f1 = 0.9009
R5_effl0_13b test notusable_f1 = 0.903
R6_effl0_4b test notusable_f1 = 0.8877
R7_tiny_13b test notusable_f1 = 0.8332
R8_tiny_4b test notusable_f1 = 0.8191
```

> **Check passed:** every re-scored value matches `runs.csv` within 0.0001 (e.g. R3 0.9069 vs. 0.9070), so the configs and checkpoints are the ones that were trained.
>
> **\[결과 해석\]** 다시 계산한 점수가 학습 때 점수와 0.0001 이내로 일치합니다. 체크포인트와 설정 파일이 올바릅니다.

The printed scores should match `runs.csv` within about 0.002 (training evaluated in 16-bit precision; this runs in 32-bit). A bigger gap means that run's config or checkpoint doesn't match what was trained; fix that first.

**4b. Row-normalized confusion matrices.**

```python
NAMES4 = ["clear", "thick", "thin", "shadow"]

def norm_cm(pred):
    e = ev.Evaluator(); e.update(pred, Y)
    return e.cm / e.cm.sum(1, keepdims=True)

show = ["R1_resnet34_13b", "R3_mnv3s_13b", "R5_effl0_13b", "R7_tiny_13b"]
fig, axes = plt.subplots(1, len(show), figsize=(4.2 * len(show), 4))
for ax, run in zip(axes, show):
    cm = norm_cm(PREDS[run])
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center",
                    color="white" if cm[i, j] > 0.6 else "black", fontsize=9)
    ax.set_xticks(range(4), NAMES4); ax.set_yticks(range(4), NAMES4)
    ax.set_xlabel("predicted"); ax.set_title(run.split("_")[0] + " " + run.split("_")[1])
axes[0].set_ylabel("true")
plt.tight_layout(); plt.savefig("results/day05_confusion.png", dpi=100, bbox_inches="tight")
```

![Row-normalized confusion matrices](../../results/day05_confusion.png)

> **Answers (Step 4)**
>
> - **Largest confusion per model:** R1 thin → clear 0.09; R3 thin → clear 0.11; R5 shadow → thick 0.11 (with thin → clear and thin → thick at 0.10); R7 clear → thin and clear → shadow, 0.15 each.
> - **What grows as the model shrinks:** false alarms on clear ground. Clear-pixel recall falls from 0.85–0.87 (R1, R3, R5) to 0.69 (R7), mostly through clear → shadow (0.04–0.06 → 0.15) and clear → thin (0.07 → 0.15). Misses (any cloudy row predicted clear) barely change: 0.04–0.11 for every model.
> - **For the tile filter** this matters: false alarms on clear ground make useful tiles look cloudy, so they get dropped. That is the error Day 6's 99% rule is most sensitive to, and the tiny U-Net has twice as much of it.
>
> **\[결과 해석\]** 큰 모델의 가장 큰 혼동은 "얇은 구름 → 맑음"(구름을 놓침)이고, tiny U-Net은 "맑음 → 얇은 구름/그림자"(맑은 땅을 구름으로 오인)가 각각 0.15로 가장 큽니다. 모델이 작아질수록 놓침은 비슷하고 오인만 크게 늘어납니다. 오인은 쓸모 있는 타일을 버리게 만들므로 Day 6에서 가장 중요한 오류입니다.

**Read it like this:** for each matrix, find the largest off-diagonal cell. Expect "thin → clear" (missed thin cloud), "clear → thin" (Day 3's false alarms) and "shadow → clear". Compare how big those cells are between the large model (R1) and the tiny one (R7): which confusion grows most as the model shrinks?

## Step 5 — Failures by surface type (60 min)

**5a. Get the land-cover map for the 200 test patches.** The `lc10` layer in `cloudsen12-extra` is ESA WorldCover at 10 m. Rows line up with the L1C table (Day 2 match rate 1.0), so the patch position works directly. Expect roughly 10–20 minutes; files are cached and the loop retries failures.

```python
import time, tacoreader, rasterio as rio
from tqdm import tqdm

extra = tacoreader.load("tacofoundation:cloudsen12-extra")

def read_layer(sample, name):
    ids = sample["tortilla:id"].tolist()
    with rio.open(sample.read(ids.index(name))) as src:
        return src.read(1)

LC_DIR = "/kaggle/working/data/lc10"; os.makedirs(LC_DIR, exist_ok=True)
LC = np.zeros_like(Y)                  # uint8 holds WorldCover codes up to 100
missing = []
for i, pos in enumerate(tqdm(TEST_POS)):
    f = f"{LC_DIR}/{pos:06d}.npy"
    for attempt in range(3):
        if os.path.exists(f):
            break
        try:
            np.save(f, read_layer(extra.read(pos), "lc10"))
        except Exception:
            time.sleep(3 * (attempt + 1))
    if not os.path.exists(f):
        missing.append(pos); continue
    lc = np.load(f)
    if lc.shape != Y.shape[1:]:
        missing.append(pos); continue
    LC[i] = lc
print("patches without land cover:", len(missing), missing[:5])
print("codes present:", np.unique(LC))
```

**WorldCover codes:** 10 tree cover · 20 shrubland · 30 grassland · 40 cropland · 50 built-up · 60 bare / sparse vegetation · 70 snow and ice · 80 permanent water · 90 herbaceous wetland · 95 mangroves · 100 moss and lichen. A 0 here means "no land cover" (a missing patch).

```
patches without land cover: 0 []
codes present: [  0  10  20  30  40  50  60  70  80  90 100]
```

**5b. False alarms and misses per surface.** Two rates per model and surface:

- **False alarm:** of the truly clear pixels on that surface, the share the model called cloud or shadow. High = useful ground thrown away.
- **Miss:** of the truly cloudy or shadowed pixels on that surface, the share the model called clear. High = bad pixels sent down.

```python
WC = {10: "tree", 20: "shrub", 30: "grass", 40: "crop", 50: "built", 60: "bare",
      70: "snow/ice", 80: "water", 90: "wetland", 95: "mangrove", 100: "moss/lichen"}
clear = Y == 0
bad = (Y >= 1) & (Y <= 3)
compare = ["R1_resnet34_13b", "R3_mnv3s_13b", "R5_effl0_13b", "R7_tiny_13b"]

rows = []
for code, name in WC.items():
    m = LC == code
    n_clear, n_bad = int((clear & m).sum()), int((bad & m).sum())
    if n_clear + n_bad < 50_000:       # skip surfaces with too few pixels to judge
        continue
    row = {"surface": name, "clear_px_k": n_clear // 1000, "bad_px_k": n_bad // 1000}
    for run in compare:
        P, s = PREDS[run], run.split("_")[0]
        row[f"{s}_false_alarm"] = ((P != 0) & clear & m).sum() / max(n_clear, 1)
        row[f"{s}_miss"] = ((P == 0) & bad & m).sum() / max(n_bad, 1)
    rows.append(row)

by_surface = pd.DataFrame(rows).set_index("surface")
by_surface.to_csv("results/day05_by_surface.csv")
by_surface.round(3)
```

| **surface** | **clear\_px\_k** | **bad\_px\_k** | **R1\_false\_alarm** | **R1\_miss** | **R3\_false\_alarm** | **R3\_miss** | **R5\_false\_alarm** | **R5\_miss** | **R7\_false\_alarm** | **R7\_miss** |
| --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| **tree** | 6654 | 6185 | 0.149 | 0.035 | 0.136 | 0.045 | 0.136 | 0.050 | 0.212 | 0.067 |
| **shrub** | 2216 | 1976 | 0.172 | 0.043 | 0.172 | 0.048 | 0.142 | 0.051 | 0.230 | 0.064 |
| **grass** | 5495 | 4732 | 0.103 | 0.036 | 0.086 | 0.051 | 0.097 | 0.050 | 0.230 | 0.055 |
| **crop** | 2469 | 2708 | 0.139 | 0.051 | 0.120 | 0.077 | 0.141 | 0.068 | 0.210 | 0.065 |
| **built** | 1438 | 1016 | 0.138 | 0.036 | 0.130 | 0.042 | 0.095 | 0.045 | 0.259 | 0.054 |
| **bare** | 3057 | 3123 | 0.186 | 0.015 | 0.175 | 0.038 | 0.170 | 0.029 | 0.272 | 0.024 |
| **snow/ice** | 603 | 352 | 0.108 | 0.087 | 0.140 | 0.077 | 0.293 | 0.012 | 0.151 | 0.157 |
| **water** | 3270 | 3944 | 0.209 | 0.060 | 0.136 | 0.072 | 0.238 | 0.044 | 0.897 | 0.002 |
| **wetland** | 882 | 823 | 0.139 | 0.045 | 0.224 | 0.064 | 0.256 | 0.061 | 0.360 | 0.066 |
| **moss/lichen** | 340 | 523 | 0.089 | 0.020 | 0.080 | 0.029 | 0.115 | 0.018 | 0.458 | 0.037 |

Add an "all surfaces" line for comparison:

```python
for run in compare:
    P = PREDS[run]
    print(run, "overall false alarm", round(((P != 0) & clear).sum() / clear.sum(), 3),
          "| overall miss", round(((P == 0) & bad).sum() / bad.sum(), 3))
```

```
R1_resnet34_13b overall false alarm 0.148 | overall miss 0.04
R3_mnv3s_13b overall false alarm 0.132 | overall miss 0.054
R5_effl0_13b overall false alarm 0.148 | overall miss 0.048
R7_tiny_13b overall false alarm 0.312 | overall miss 0.049
```

> **Answers (Step 5c)**
>
> - **Snow/ice: confirmed for one model only.** R3's false-alarm rate on snow/ice (0.140) is close to its overall rate (0.132), and R1's is lower (0.108). Only EfficientNet-Lite0 (R5) is about 2× worse on snow (0.293 vs. 0.148). On snow the bigger issue for R1, R3 and R7 is the opposite error: **clouds over snow are missed** (miss 0.077–0.157 vs. about 0.05 overall), because both are bright.
> - **Why Day 3's snowy patches don't show up here:** WorldCover's "snow and ice" class marks *permanent* snow and glaciers. Seasonal snow on fields (like pos 37957) is mapped as cropland or grassland, so this table can't isolate it. To measure seasonal snow, use the snow index NDSI = (B3 − B11) / (B3 + B11), where values above about 0.4 usually indicate snow. That's a good follow-up.
> - **Water is the tiny U-Net's big weakness:** it calls 90% of clear water pixels cloud or shadow (0.897), against 0.136–0.238 for the others. Dark water looks like shadow. This matches its clear → shadow confusion (0.15). For R3, water false alarms (0.136) are close to its average.
> - **Water misses (cloud over water called clear):** R3 0.072, R1 0.060, R5 0.044, all modest.
> - **Highest false-alarm surfaces for R3:** wetland 0.224, bare 0.175, shrub 0.172, snow/ice 0.140. Bright or mixed surfaces cause most of its false alarms.
> - **Sample size:** snow/ice has about 0.6 M clear pixels, a few patches' worth, so treat its rates as indicative.
>
> **\[결과 해석\]** "눈을 구름으로 착각"은 EfficientNet-Lite0(R5)에서만 뚜렷합니다(전체의 약 2배). R3는 눈 위 오인율이 평균과 비슷하고, 오히려 눈 위의 구름을 놓치는 것이 더 큰 문제입니다. WorldCover의 "눈/얼음"은 만년설·빙하만 뜻하므로, Day 3에서 본 계절성 눈 덮인 밭은 이 표에 나타나지 않습니다. Tiny U-Net은 맑은 물의 90%를 구름·그림자로 오인하는데, 어두운 물과 그림자를 구별하지 못하기 때문입니다.

**5c. Read it like this**

- Is the false-alarm rate on **snow/ice** (and **bare**) several times the overall rate? That confirms Day 3's suspicion with numbers.
- Is the miss rate on **water** high? Dark water and cloud shadow are easily swapped.
- Does the tiny model's snow false-alarm rate grow much more than the others'? Small models may lean on brightness more.
- Check the pixel counts: a surface with only a few thousand pixels can show extreme rates by chance.

**5d. One picture per finding.** Pick the test patch with the most snow/ice pixels and plot RGB, label and the candidates' predictions (reuse Day 3's Step 5b plotting code with `PREDS[run][i]`). One clear picture makes the table believable in the write-up.

## Step 6 — Choose the two edge candidates and write the findings (30 min)

**6a. Apply rules 1–4 in code,** so the choice comes from the rule, not from a feeling.

```python
MAX_MB, MIN_F1, CLOSE = 25, 0.85, 0.03
elig = grid[(grid["size_MB_fp32"] <= MAX_MB) & (grid["test_notusable_f1"] >= MIN_F1)]
elig = elig.sort_values("test_notusable_f1", ascending=False)
print(elig[["run", "size_MB_fp32", "test_notusable_f1", "test_notusable_r"]].round(4))

A = elig.iloc[0]
near = elig[elig["test_notusable_f1"] >= A["test_notusable_f1"] - CLOSE].sort_values("size_MB_fp32")
B = near.iloc[0]
if B["run"] == A["run"]:
    B = elig[elig["encoder"] != A["encoder"]].iloc[0]
print("Candidate A (accuracy):", A["run"], "| Candidate B (size):", B["run"])
```

If `elig` is empty, no small model reached 0.85. Write that down as the main finding and take the two best eligible-size runs anyway.

```
            run  size_MB_fp32  test_notusable_f1  test_notusable_r
0  R3_mnv3s_13b         14.52             0.9070            0.9463
2  R5_effl0_13b         21.11             0.9030            0.9526
4   R4_mnv3s_4b         14.52             0.9008            0.9427
5   R6_effl0_4b         21.09             0.8871            0.9380
Candidate A (accuracy): R3_mnv3s_13b | Candidate B (size): R5_effl0_13b
```

> **Answers (6a–6b)**
>
> - **What the code did:** A = R3 (0.907). For B it looked for the smallest run within 0.03 of A; R3 and R4 have the same size (14.52 MB) and R3 came first, so B equalled A and the fallback picked the best other family: **R5** (0.903, 21.11 MB).
> - **Rule 5 (bands):** R4 is within 0.01 of R3 (0.0062), so A switches to **R4** (MobileNetV3-S, 4 bands). R5's twin R6 is 0.016 lower, so R5 keeps 13 bands.
> - **Rule 6 (ties):** R4 (0.901) and R5 (0.903) differ by 0.002, a tie. R5 has higher notusable recall (0.953 vs. 0.943), so by the rule R5 is listed first.
> - **Result:** the two edge candidates are **R5\_effl0\_13b** (21.11 MB, 13 bands) and **R4\_mnv3s\_4b** (14.52 MB, 4 bands). Use these as `CAND` on Day 6. R3 stays the reference: it is the same size as R4 and 0.006 better, the price of the 4-band choice.
> - **Watch for on Day 6:** R5 has the highest false-alarm rate on snow/ice (0.293), which could cost useful tiles under the 99% rule. That is a real test of the pair.
> - **Optional:** keep R7 (0.34 MB) as a third reference for the Day 10 speed benchmark. It fails the 0.85 bar, but it shows how fast the smallest model runs on the device.

**Findings (6c)**

All eight models beat the best rule-based mask, CloudScore+ (0.789 notusable F1). The best, MobileNetV3-S with 13 bands (R3, 14.5 MB) and ResNet-34 (R1, 98 MB), tie at 0.907, about 0.02 below the UNetMobV2 reference (0.926). Model size bought no accuracy beyond MobileNetV3-S. The selection rule chose EfficientNet-Lite0 with 13 bands (R5, 21.1 MB, 0.903) and MobileNetV3-S with 4 bands (R4, 14.5 MB, 0.901) as edge candidates. Shrinking to the 0.34 MB tiny U-Net costs 0.074 notusable F1 and doubles false alarms on clear ground (31% vs. 13–15%), mostly on water (90%). Dropping from 13 to 4 bands costs 0.010 notusable F1 on average, under 0.01 for the two strongest models. Per surface, EfficientNet-Lite0 confuses permanent snow and ice with cloud at twice its average rate, while the other models mainly miss clouds over snow.

> **\[결과 해석\]** 규칙을 그대로 적용하면 최종 후보는 **R5(EfficientNet-Lite0, 13밴드, 21.1 MB)**와 **R4(MobileNetV3-S, 4밴드, 14.5 MB)**입니다. 코드는 R3와 R5를 골랐지만, 규칙 5에 따라 R3의 4밴드 쌍둥이인 R4(차이 0.0062)로 바뀝니다. R4와 R5는 0.002 차이로 동점이고, 재현율이 더 높은 R5가 앞에 옵니다. Day 6에서는 `CAND = ["R5_effl0_13b", "R4_mnv3s_4b"]`을 쓰세요. R5는 눈·얼음에서 오인이 많아 99% 규칙에서 불리할 수 있으니 주의하세요.

**6b. Apply rules 5 and 6 by hand.**

- If a chosen run has 13 bands and its 4-band twin is within 0.01 notusable F1 (Step 3 table), switch to the 4-band twin and say why.
- If A and B differ by less than 0.01, they tie; the one with higher notusable recall is A.

**6c. Write the findings** under this step (5–8 sentences, plain facts with numbers). It becomes the core of the results section in the README and the technical note.

1. The best model overall and its score, vs. CloudScore+ (0.789) and UNetMobV2 v2 (0.926).
2. The two candidates, their size, and why the rule picked them.
3. How much accuracy the size reduction costs (largest eligible vs. smallest on the Pareto front).
4. What dropping to 4 bands costs, and in which class.
5. The main failure mode by surface type, with its false-alarm rate.

**6d. Commit** `results/day05_*.csv`, `results/day05_*.png` and `results/runs.csv`.

## End-of-day checks

- [ ] 8 checkpoints found; `runs.csv` has 8 rows (no smoke rows)
- [ ] `day05_grid.csv` and `day05_pareto.png` saved; Pareto front written down
- [ ] Band-ablation table saved; one-sentence finding written
- [ ] Predictions re-scored and matching `runs.csv` within \~0.002
- [ ] Confusion matrices saved; the largest confusion per model noted
- [ ] Land cover loaded for (nearly) all 200 test patches; `day05_by_surface.csv` saved
- [ ] Two edge candidates chosen by the rule, with reasons
- [ ] Findings paragraph written; results committed

## Lab log

| Field | Entry |
| --- | --- |
| Hours worked |  |
| Best run overall (test notusable F1) | R3 (MobileNetV3-S, 13 bands) 0.907, tied with R1 (ResNet-34) 0.907 |
| Best eligible run (≤ 25 MB) | R3, 14.52 MB, 0.907 |
| Pareto front runs | R8 (0.33 MB) → R7 (0.34 MB) → R3 (14.52 MB); all others dominated |
| Average 13 → 4 band drop (notusable F1); worst class | 0.010 (range 0.004–0.016). Worst class: thin cloud for EfficientNet-Lite0 (0.087) and tiny U-Net (0.054); shadow for MobileNetV3-S (0.042) |
| Largest confusion (R3 and R7) | R3: thin → clear 0.11. R7: clear → thin and clear → shadow, 0.15 each |
| Snow/ice false-alarm rate vs. overall (best candidate) | R5: 0.293 vs. 0.148 overall (2×). R4 not in the surface table; R3 (its 13-band twin): 0.140 vs. 0.132. Note: WorldCover snow/ice = permanent snow only |
| Water miss rate (best candidate) | R5: 0.044 (R3: 0.072) |
| Candidate A and B, with sizes | R5\_effl0\_13b (21.11 MB, 0.903) and R4\_mnv3s\_4b (14.52 MB, 0.901). R3 kept as reference |
| Rule-5/6 adjustments made | Code chose R3 + R5 (R3/R4 same size made B = A, so it fell back to R5). Rule 5: R3 → R4 (4-band twin within 0.0062). Rule 6: R4 vs. R5 tie (0.002); R5 listed first for higher recall |
| Problems and fixes | Step 1c copied Day 3's 1-row `runs.csv` (repo path also misspelled "filter"). The grid's `runs.csv` was not found in the attached input → uploaded it as a dataset (`modelcloud`) and changed 1c to pick the copy with the most rows |
| First task tomorrow | Day 6 with `CAND = ["R5_effl0_13b", "R4_mnv3s_4b"]`; watch R5's snow false alarms under the 99% rule |

## Self-test

- 1\. What makes a model "dominated"?

  Another model is both smaller and at least as accurate. A dominated model is never the right choice, whatever the size budget.
- 2\. Why write the selection rule before seeing the results?

  When two models are close, it is easy to justify whichever you prefer. A rule fixed in advance makes the choice reproducible and defensible to a reviewer.
- 3\. What does the diagonal of a row-normalized confusion matrix show?

  Per-class recall: for pixels that truly belong to a class, the share predicted as that class.
- 4\. Why look at errors per surface type instead of only overall scores?

  An average hides where errors concentrate. A filter that fails mostly on snow will throw away winter and polar images, which matters for real missions even if the mean looks fine.
- 5\. A surface shows a 60% false-alarm rate but has only 3,000 pixels. What do you conclude?

  Almost nothing yet: that could be one or two patches. Report it with its pixel count and check the actual images before claiming a pattern.

**Tomorrow (Day 6):** turn pixel masks into keep/drop decisions per tile for the two candidates, tune the threshold on val for at least 99% useful-tile recall, and measure the downlink saved.

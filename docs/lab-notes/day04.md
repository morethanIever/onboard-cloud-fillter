# Day 04 — The experiment grid

Dec 16, 2026

By tonight the smallest model in the plan (a custom tiny U-Net, M3) exists, every remaining run of the grid (R1, R2, R4–R8) has passed a 1-epoch smoke test, and all 7 are training in one background Kaggle run. **Checkpoint:** the background run is running, and `results/runs.csv` gains 7 rows when it finishes.

| Block | Time |
| --- | --- |
| Study | 30 min |
| Step 1 — Tiny U-Net | 60 min |
| Step 2 — Configs and smoke flag | 30 min |
| Step 3 — Smoke tests | 30 min |
| Step 4 — Launch the background run | 20 min |
| Step 5 — Collect results (when the run ends, \~2–3 h later) | 30 min |
| Checks and lab log | 20 min |

## What Day 3 showed and today's grid

| Day 3 finding | Effect on today |
| --- | --- |
| R3 (MobileNetV3-S, 13 bands): test mIoU 0.683, notusable F1 0.907 | The reference point for every other run |
| \~25 s per epoch, 40 epochs ≈ 17 min | All 7 remaining runs fit in one background run of a few hours |
| Best val at epoch 39 of 40; still improving | Keep the same 40-epoch recipe for every run so they stay comparable; longer training is a later, separate experiment |
| Thin cloud is the weak class (IoU 0.480) | Watch `test_iou_thin` across the grid, especially 13 vs. 4 bands |
| Over-predicts cloud (precision 0.871, recall 0.946) | Compare precision too, not only F1 |

**The grid.** R3 is done; today trains the other 7 with the identical recipe.

| Run | Model | Encoder | Bands | Question it answers |
| --- | --- | --- | --- | --- |
| R1 | M0 | ResNet-34 | 13 | How good is a large model? (upper bound) |
| R2 | M0 | ResNet-34 | 4 | Upper bound with 4 bands |
| R3 | M1 | MobileNetV3-S | 13 | Done (Day 3) |
| R4 | M1 | MobileNetV3-S | 4 | Cost of dropping to 4 bands |
| R5 | M2 | EfficientNet-Lite0 | 13 | A quantization-friendly alternative |
| R6 | M2 | EfficientNet-Lite0 | 4 | Same, 4 bands |
| R7 | M3 | Tiny U-Net (custom) | 13 | How small can it go? |
| R8 | M3 | Tiny U-Net (custom) | 4 | Smallest model, fewest bands |

## Study (30 min)

**1. Controlled experiments.** Each pair of runs changes exactly one thing. R3 vs. R4 changes only the bands; R3 vs. R1 changes only the encoder. Everything else (data, seed, epochs, learning rate, loss) stays fixed, so a difference in score can be blamed on that one change. Resist tuning one model's learning rate today: it would break the comparison.

**2. What each model family tests.**

- **ResNet-34 (24.3M params):** a standard, heavy encoder. It shows how much accuracy a large model buys. It is not meant for the satellite.
- **EfficientNet-Lite0 (5.2M):** a version of EfficientNet designed for mobile accelerators, with ReLU6 instead of Swish and no squeeze-and-excitation. Those changes make it friendlier to INT8 quantization (Day 9).
- **Tiny U-Net (well under 1M):** written by you, from scratch, with no pretrained weights. It tests whether a model small enough for the weakest hardware still beats the rule-based masks.

**3. Parameters, operations and speed are different things.** Parameter count sets the file size and memory. Speed depends on operations per pixel and on how well the hardware runs them. A model with few parameters but full-resolution feature maps can still be slow. Today you record parameters and size; Day 10 measures real speed on the edge device.

**4. How big is the noise?** Val and test have 200 patches each. In R3's log, val mIoU moved up and down by 0.01–0.03 between neighbouring epochs late in training. Treat differences smaller than about 0.01–0.02 mIoU between two runs as a tie unless you repeat them with other seeds.

**5. Training from scratch.** The tiny U-Net has no ImageNet weights, so it starts from random filters. Expect it to learn more slowly in the first epochs. Its result shows how much the pretrained encoders were helping.

## Step 1 — Write the tiny U-Net (M3) and check it (60 min)

**Design.** 4 levels with 16, 32, 64 and 128 channels. Every convolution after the stem is depthwise-separable (3×3 per channel, then 1×1). Only ReLU and BatchNorm are used, so it should quantize cleanly. The decoder uses bilinear upsampling, which exports to ONNX without trouble.

**1a. Add to `src/models.py`** (VS Code), above `build`:

```python
import torch
from torch import nn


class DSConv(nn.Module):
    """Depthwise 3x3 + pointwise 1x1, each followed by BatchNorm + ReLU."""
    def __init__(self, cin, cout):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(cin, cin, 3, padding=1, groups=cin, bias=False),
            nn.BatchNorm2d(cin), nn.ReLU(inplace=True),
            nn.Conv2d(cin, cout, 1, bias=False),
            nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


def stage(cin, cout):
    return nn.Sequential(DSConv(cin, cout), DSConv(cout, cout))


class TinyUNet(nn.Module):
    def __init__(self, in_channels, classes=4, widths=(16, 32, 64, 128)):
        super().__init__()
        w = list(widths)
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, w[0], 3, padding=1, bias=False),
            nn.BatchNorm2d(w[0]), nn.ReLU(inplace=True))
        self.enc = nn.ModuleList([stage(w[0], w[0])] +
                                 [stage(w[i - 1], w[i]) for i in range(1, len(w))])
        self.pool = nn.MaxPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec = nn.ModuleList([stage(w[i] + w[i - 1], w[i - 1])
                                  for i in range(len(w) - 1, 0, -1)])
        self.head = nn.Conv2d(w[0], classes, 1)

    def forward(self, x):
        x = self.stem(x)
        skips = []
        for i, enc in enumerate(self.enc):
            if i > 0:
                x = self.pool(x)          # 512 -> 256 -> 128 -> 64
            x = enc(x)
            skips.append(x)
        x = skips.pop()                   # deepest features, 128 ch at 64x64
        for dec in self.dec:
            x = self.up(x)
            x = dec(torch.cat([x, skips.pop()], dim=1))
        return self.head(x)
```

**1b. Teach `build` the new architecture.** Add this branch inside `build`, before the `raise`:

```python
    if cfg["arch"] == "tiny_unet":
        return TinyUNet(cfg["in_channels"], classes=4,
                        widths=tuple(cfg.get("widths", [16, 32, 64, 128])))
```

**1c. Check it** in Kaggle after `!git pull`:

```python
import importlib, torch
import src.models as models; importlib.reload(models)

for c in [13, 4]:
    m = models.build({"arch": "tiny_unet", "in_channels": c}).eval()
    with torch.no_grad():
        out = m(torch.randn(1, c, 512, 512))
    n = models.count_params(m)
    print(f"in={c:2d} out={tuple(out.shape)} params={n:,} (~{n * 4 / 1e6:.2f} MB FP32)")
```

Expected: output `(1, 4, 512, 512)` and roughly 65,000–70,000 parameters (about 0.27 MB), over 50× smaller than MobileNetV3-S. That is smaller than the plan's \~0.5M estimate, which is fine: the point is to find the floor. If R7 turns out far too weak, a wider version (`widths: [24, 48, 96, 192]`) is a one-line config change.

```
in=13 out=(1, 4, 512, 512) params=66,628 (~0.27 MB FP32)
in= 4 out=(1, 4, 512, 512) params=65,332 (~0.26 MB FP32)
```

> **\[결과 해석\]** 출력 크기 (1, 4, 512, 512)로 정상이고, 파라미터는 13밴드 66,628개, 4밴드 65,332개(약 0.27 MB)입니다. MobileNetV3-S(3.59M)보다 약 54배 작습니다. 밴드 수가 바뀌어도 첫 합성곱(stem)만 달라지므로 차이는 1,296개(= 9밴드 × 16채널 × 3×3)뿐입니다.

**1d. Overfit one batch** with the tiny model, reusing Day 3's Step 2 cell with `{"arch": "tiny_unet", "in_channels": 13}` and `lr=3e-3`. It starts from random weights, so it may need more steps; pass if loss falls below \~0.2 within 600 steps.

```
0 1.572
50 0.3314
100 0.0976
150 0.0449
200 0.0261
250 0.0447
300 0.0188
350 0.0117
400 0.0089
450 0.04
500 0.0124
550 0.0124
600 0.0057
pixel accuracy on the batch: 0.9979343414306641
```

> **\[결과 해석\]** 사전학습 없이 무작위에서 시작했는데도 100단계에 이미 손실 0.098로 통과 기준(0.2)을 넘었고, 600단계에서 손실 0.0057, 픽셀 정확도 99.8%입니다. 중간에 손실이 잠깐 올랐다 내려가는 것(250, 450단계)은 학습률 3e-3이 높아서 생기는 흔들림으로, 문제가 아닙니다. 작은 모델도 학습 능력은 충분합니다.

## Step 2 — Generate the configs and add a smoke-test flag (30 min)

**2a. `configs/make_grid.py`.** Writes the 7 configs from R3's file, changing only the model and the bands. Generating them avoids copy-paste mistakes, and every run keeps R3's learning rate, epochs and seed.

```python
import copy
import yaml

base = yaml.safe_load(open("configs/r3_mnv3s_13b.yaml"))

MNV3, EFFL0 = "tu-mobilenetv3_small_100", "tu-efficientnet_lite0"
TINY = dict(arch="tiny_unet", encoder="tiny_unet", encoder_weights=None)
grid = {
    "R1_resnet34_13b": dict(arch="unet", encoder="resnet34", bands=13),
    "R2_resnet34_4b":  dict(arch="unet", encoder="resnet34", bands=4),
    "R4_mnv3s_4b":     dict(arch="unet", encoder=MNV3, bands=4),
    "R5_effl0_13b":    dict(arch="unet", encoder=EFFL0, bands=13),
    "R6_effl0_4b":     dict(arch="unet", encoder=EFFL0, bands=4),
    "R7_tiny_13b":     dict(TINY, bands=13),
    "R8_tiny_4b":      dict(TINY, bands=4),
}

for name, change in grid.items():
    cfg = copy.deepcopy(base)
    cfg.update(change)
    cfg["name"] = name
    path = f"configs/{name.lower()}.yaml"
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    print("wrote", path)
```

Run it from the repo folder on your laptop (`python configs/make_grid.py`; `pip install pyyaml` if needed) and open one file to check it.

**2b. Add `--smoke` and `--epochs` to `src/train.py`.** A smoke run trains 1 epoch with W&B off and writes no row to `runs.csv`, so test runs never pollute the results.

In the `if __name__ == "__main__":` block, add two arguments after `--root`, and apply them after `cfg` is loaded:

```python
    p.add_argument("--epochs", type=int)
    p.add_argument("--smoke", action="store_true",
                   help="1 epoch, no W&B, no runs.csv row")
    a = p.parse_args()
    cfg = yaml.safe_load(open(a.config))
    if a.root:
        cfg["root"] = a.root
    if a.epochs:
        cfg["epochs"] = a.epochs
    if a.smoke:
        cfg.update(epochs=1, wandb=False, smoke=True, name=cfg["name"] + "_smoke")
    main(cfg)
```

In `main`, make the `runs.csv` write conditional. Replace the line `pd.DataFrame([row]).to_csv(...)` with:

```python
    if not cfg.get("smoke"):
        pd.DataFrame([row]).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
```

Commit `configs/` and `src/` with the message "Grid configs, tiny U-Net, smoke flag", then push. Also make sure Day 3's `results/runs.csv` (with the R3 row) is committed, because the background run starts from a fresh clone.

## Step 3 — Smoke-test every config for 1 epoch (30 min)

A crash 2 hours into a background run wastes the whole run. One epoch per config catches wrong encoder names, shape errors and memory problems in about 10 minutes.

```python
!git pull
RUNS = ["r4_mnv3s_4b", "r7_tiny_13b", "r8_tiny_4b", "r5_effl0_13b",
        "r6_effl0_4b", "r1_resnet34_13b", "r2_resnet34_4b"]

failed = []
for r in RUNS:
    !python -m src.train --config configs/{r}.yaml --root {ROOT} --smoke
    if _exit_code != 0:
        failed.append(r)
print("FAILED:", failed or "none")
```

- ```
  model.safetensors: downloading bytes: ███████████████████▋  | 9.19MB,  406kB/s  
  model.safetensors: downloading bytes: ██████████████████████| 9.76MB,  931kB/s  
  model.safetensors: reconstructing file: 100%|██████| 10.2MB / 10.2MB,  980kB/s  
  Unexpected keys (classifier.bias, classifier.weight, conv_head.bias, conv_head.weight) found while loading pretrained weights. This may be expected if model is being adapted.
  class weights: [0.307 0.552 1.634 1.507]
  /kaggle/working/onboard-cloud-fillter/src/train.py:91: UserWarning: Detected call of `lr_scheduler.step()` before `optimizer.step()`. In PyTorch 1.1.0 and later, you should call them in the opposite order: `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this will result in PyTorch skipping the first value of the learning rate schedule. See more details at https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate
    scaler.step(opt); scaler.update(); sched.step()
  {"epoch": 1, "train_loss": 1.8007, "lr": 0.001, "sec": 55.0221, "val_iou_clear": 0.034, "val_iou_thick": 0.2778, "val_iou_thin": 0.0018, "val_iou_shadow": 0.1671, "val_miou": 0.1202, "val_cloud_p": 0.4168, "val_cloud_r": 0.9692, "val_cloud_f1": 0.583, "val_shadow_p": 0.2889, "val_shadow_r": 0.2837, "val_shadow_f1": 0.2863, "val_notusable_p": 0.4875, "val_notusable_r": 0.9928, "val_notusable_f1": 0.6539}
  {'run': 'R4_mnv3s_4b_smoke', 'encoder': 'tu-mobilenetv3_small_100', 'bands': 4, 'params_M': 3.586, 'size_MB_fp32': 14.52, 'best_val_miou': 0.1202, 'epochs_run': 1, 'test_iou_clear': 0.0334, 'test_iou_thick': 0.3308, 'test_iou_thin': 0.0142, 'test_iou_shadow': 0.1756, 'test_miou': 0.1385, 'test_cloud_p': 0.4196, 'test_cloud_r': 0.9527, 'test_cloud_f1': 0.5826, 'test_shadow_p': 0.2981, 'test_shadow_r': 0.2994, 'test_shadow_f1': 0.2987, 'test_notusable_p': 0.489, 'test_notusable_r': 0.9849, 'test_notusable_f1': 0.6536}
  class weights: [0.307 0.552 1.634 1.507]
  {"epoch": 1, "train_loss": 2.1235, "lr": 0.001, "sec": 38.5729, "val_iou_clear": 0.0059, "val_iou_thick": 0.4528, "val_iou_thin": 0.1796, "val_iou_shadow": 0.1617, "val_miou": 0.2, "val_cloud_p": 0.459, "val_cloud_r": 0.9066, "val_cloud_f1": 0.6094, "val_shadow_p": 0.1965, "val_shadow_r": 0.4769, "val_shadow_f1": 0.2783, "val_notusable_p": 0.4817, "val_notusable_r": 0.9983, "val_notusable_f1": 0.6498}
  {'run': 'R7_tiny_13b_smoke', 'encoder': 'tiny_unet', 'bands': 13, 'params_M': 0.067, 'size_MB_fp32': 0.34, 'best_val_miou': 0.2, 'epochs_run': 1, 'test_iou_clear': 0.0052, 'test_iou_thick': 0.513, 'test_iou_thin': 0.126, 'test_iou_shadow': 0.1783, 'test_miou': 0.2056, 'test_cloud_p': 0.4734, 'test_cloud_r': 0.9118, 'test_cloud_f1': 0.6232, 'test_shadow_p': 0.21, 'test_shadow_r': 0.541, 'test_shadow_f1': 0.3026, 'test_notusable_p': 0.485, 'test_notusable_r': 0.9981, 'test_notusable_f1': 0.6528}
  class weights: [0.307 0.552 1.634 1.507]
  {"epoch": 1, "train_loss": 2.1047, "lr": 0.001, "sec": 34.2244, "val_iou_clear": 0.0769, "val_iou_thick": 0.3797, "val_iou_thin": 0.1257, "val_iou_shadow": 0.1634, "val_miou": 0.1864, "val_cloud_p": 0.5231, "val_cloud_r": 0.7513, "val_cloud_f1": 0.6168, "val_shadow_p": 0.1765, "val_shadow_r": 0.6869, "val_shadow_f1": 0.2809, "val_notusable_p": 0.4934, "val_notusable_r": 0.969, "val_notusable_f1": 0.6539}
  {'run': 'R8_tiny_4b_smoke', 'encoder': 'tiny_unet', 'bands': 4, 'params_M': 0.065, 'size_MB_fp32': 0.34, 'best_val_miou': 0.1864, 'epochs_run': 1, 'test_iou_clear': 0.0779, 'test_iou_thick': 0.4632, 'test_iou_thin': 0.1333, 'test_iou_shadow': 0.1604, 'test_miou': 0.2087, 'test_cloud_p': 0.552, 'test_cloud_r': 0.748, 'test_cloud_f1': 0.6352, 'test_shadow_p': 0.1701, 'test_shadow_r': 0.7383, 'test_shadow_f1': 0.2764, 'test_notusable_p': 0.4996, 'test_notusable_r': 0.9791, 'test_notusable_f1': 0.6616}
  /usr/local/lib/python3.13/dist-packages/segmentation_models_pytorch/encoders/__init__.py:86: UserWarning: For 'tu-' (timm universal) encoders, `encoder_weights` should be set to True to download pretrained weights or None for random initialization. The pretrained variant is defined in the encoder name i.e 'tu-<model_name>.<pretrained_tag>'. Got encoder_weights='imagenet'.
    warnings.warn(
  Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
  
  model.safetensors: downloading bytes: █████████████▉        | 11.9MB,  113kB/s  
  model.safetensors: downloading bytes: ██████████████████████| 17.9MB, 1.71MB/s  
  model.safetensors: reconstructing file: 100%|██████| 18.8MB / 18.8MB, 1.80MB/s  
  Unexpected keys (bn2.num_batches_tracked, bn2.bias, bn2.running_mean, bn2.running_var, bn2.weight, classifier.bias, classifier.weight, conv_head.weight) found while loading pretrained weights. This may be expected if model is being adapted.
  class weights: [0.307 0.552 1.634 1.507]
  {"epoch": 1, "train_loss": 1.8409, "lr": 0.001, "sec": 35.0633, "val_iou_clear": 0.5737, "val_iou_thick": 0.6051, "val_iou_thin": 0.399, "val_iou_shadow": 0.2759, "val_miou": 0.4634, "val_cloud_p": 0.7338, "val_cloud_r": 0.8055, "val_cloud_f1": 0.768, "val_shadow_p": 0.3104, "val_shadow_r": 0.7129, "val_shadow_f1": 0.4325, "val_notusable_p": 0.6885, "val_notusable_r": 0.9332, "val_notusable_f1": 0.7924}
  {'run': 'R5_effl0_13b_smoke', 'encoder': 'tu-efficientnet_lite0', 'bands': 13, 'params_M': 5.201, 'size_MB_fp32': 21.11, 'best_val_miou': 0.4634, 'epochs_run': 1, 'test_iou_clear': 0.61, 'test_iou_thick': 0.6518, 'test_iou_thin': 0.379, 'test_iou_shadow': 0.2769, 'test_miou': 0.4795, 'test_cloud_p': 0.7821, 'test_cloud_r': 0.7942, 'test_cloud_f1': 0.7881, 'test_shadow_p': 0.3002, 'test_shadow_r': 0.7812, 'test_shadow_f1': 0.4338, 'test_notusable_p': 0.7115, 'test_notusable_r': 0.9512, 'test_notusable_f1': 0.8141}
  /usr/local/lib/python3.13/dist-packages/segmentation_models_pytorch/encoders/__init__.py:86: UserWarning: For 'tu-' (timm universal) encoders, `encoder_weights` should be set to True to download pretrained weights or None for random initialization. The pretrained variant is defined in the encoder name i.e 'tu-<model_name>.<pretrained_tag>'. Got encoder_weights='imagenet'.
    warnings.warn(
  Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
  Unexpected keys (bn2.num_batches_tracked, bn2.bias, bn2.running_mean, bn2.running_var, bn2.weight, classifier.bias, classifier.weight, conv_head.weight) found while loading pretrained weights. This may be expected if model is being adapted.
  class weights: [0.307 0.552 1.634 1.507]
  {"epoch": 1, "train_loss": 1.8263, "lr": 0.001, "sec": 29.7568, "val_iou_clear": 0.6268, "val_iou_thick": 0.6758, "val_iou_thin": 0.232, "val_iou_shadow": 0.2569, "val_miou": 0.4479, "val_cloud_p": 0.7959, "val_cloud_r": 0.7305, "val_cloud_f1": 0.7618, "val_shadow_p": 0.3046, "val_shadow_r": 0.6211, "val_shadow_f1": 0.4088, "val_notusable_p": 0.7333, "val_notusable_r": 0.8498, "val_notusable_f1": 0.7872}
  {'run': 'R6_effl0_4b_smoke', 'encoder': 'tu-efficientnet_lite0', 'bands': 4, 'params_M': 5.199, 'size_MB_fp32': 21.1, 'best_val_miou': 0.4479, 'epochs_run': 1, 'test_iou_clear': 0.6333, 'test_iou_thick': 0.7205, 'test_iou_thin': 0.2199, 'test_iou_shadow': 0.2644, 'test_miou': 0.4595, 'test_cloud_p': 0.8128, 'test_cloud_r': 0.7743, 'test_cloud_f1': 0.7931, 'test_shadow_p': 0.3053, 'test_shadow_r': 0.6636, 'test_shadow_f1': 0.4182, 'test_notusable_p': 0.7361, 'test_notusable_r': 0.8832, 'test_notusable_f1': 0.803}
  Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
  config.json: 100%|██████████████████████████████| 156/156 [00:00<00:00, 658kB/s]
  
  model.safetensors: downloading bytes: ███████████████▏      | 60.4MB, 2.79MB/s  
  model.safetensors: downloading bytes: ██████████████████████| 80.6MB, 7.68MB/s  
  model.safetensors: reconstructing file: 100%|██████| 87.3MB / 87.3MB, 8.31MB/s  
  class weights: [0.307 0.552 1.634 1.507]
  {"epoch": 1, "train_loss": 1.7585, "lr": 0.001, "sec": 35.3879, "val_iou_clear": 0.5433, "val_iou_thick": 0.5405, "val_iou_thin": 0.2869, "val_iou_shadow": 0.1932, "val_miou": 0.391, "val_cloud_p": 0.8362, "val_cloud_r": 0.6114, "val_cloud_f1": 0.7063, "val_shadow_p": 0.2268, "val_shadow_r": 0.566, "val_shadow_f1": 0.3239, "val_notusable_p": 0.6771, "val_notusable_r": 0.7518, "val_notusable_f1": 0.7125}
  {'run': 'R1_resnet34_13b_smoke', 'encoder': 'resnet34', 'bands': 13, 'params_M': 24.468, 'size_MB_fp32': 98.05, 'best_val_miou': 0.391, 'epochs_run': 1, 'test_iou_clear': 0.564, 'test_iou_thick': 0.5978, 'test_iou_thin': 0.3051, 'test_iou_shadow': 0.1958, 'test_miou': 0.4157, 'test_cloud_p': 0.8781, 'test_cloud_r': 0.6493, 'test_cloud_f1': 0.7466, 'test_shadow_p': 0.2275, 'test_shadow_r': 0.5847, 'test_shadow_f1': 0.3275, 'test_notusable_p': 0.6967, 'test_notusable_r': 0.7735, 'test_notusable_f1': 0.7331}
  class weights: [0.307 0.552 1.634 1.507]
  {"epoch": 1, "train_loss": 1.778, "lr": 0.001, "sec": 30.5043, "val_iou_clear": 0.3333, "val_iou_thick": 0.4737, "val_iou_thin": 0.0651, "val_iou_shadow": 0.1767, "val_miou": 0.2622, "val_cloud_p": 0.6306, "val_cloud_r": 0.802, "val_cloud_f1": 0.706, "val_shadow_p": 0.1995, "val_shadow_r": 0.6073, "val_shadow_f1": 0.3003, "val_notusable_p": 0.5743, "val_notusable_r": 0.9493, "val_notusable_f1": 0.7157}
  {'run': 'R2_resnet34_4b_smoke', 'encoder': 'resnet34', 'bands': 4, 'params_M': 24.44, 'size_MB_fp32': 97.94, 'best_val_miou': 0.2622, 'epochs_run': 1, 'test_iou_clear': 0.327, 'test_iou_thick': 0.5502, 'test_iou_thin': 0.0865, 'test_iou_shadow': 0.168, 'test_miou': 0.2829, 'test_cloud_p': 0.6622, 'test_cloud_r': 0.8057, 'test_cloud_f1': 0.7269, 'test_shadow_p': 0.1852, 'test_shadow_r': 0.6435, 'test_shadow_f1': 0.2877, 'test_notusable_p': 0.5781, 'test_notusable_r': 0.9677, 'test_notusable_f1': 0.7238}
  FAILED: none
  ```

**Smoke-test results (all 7 passed)**

| Run | Model | Bands | Params (M) | Size FP32 (MB) | Epoch-1 time (s) | Weights downloaded in epoch 1? | Val mIoU after 1 epoch |
| --- | --- | --- | --- | --- | --- | --- | --- |
| R4 | MobileNetV3-S | 4 | 3.586 | 14.52 | 55.0 | Yes (10 MB, slow) | 0.120 |
| R7 | Tiny U-Net | 13 | 0.067 | 0.34 | 38.6 | No (no pretraining) | 0.200 |
| R8 | Tiny U-Net | 4 | 0.065 | 0.34 | 34.2 | No | 0.186 |
| R5 | EfficientNet-Lite0 | 13 | 5.201 | 21.11 | 35.1 | Yes (19 MB) | 0.463 |
| R6 | EfficientNet-Lite0 | 4 | 5.199 | 21.10 | 29.8 | No (cached) | 0.448 |
| R1 | ResNet-34 | 13 | 24.468 | 98.05 | 35.4 | Yes (87 MB) | 0.391 |
| R2 | ResNet-34 | 4 | 24.440 | 97.94 | 30.5 | No (cached) | 0.262 |

**What it shows**

1. **Every config is ready.** No crashes, no out-of-memory, so batch size 16 works for all models and the recipe stays identical.
2. **Time estimate.** Epoch 1 includes setup and, for some runs, a weight download, so steady epochs are faster (R3 went from 74 s to \~25 s). Expect about 25–35 s per epoch, roughly 17–23 minutes per run, so **about 2–2.5 hours for the whole grid**. The background run starts from a fresh machine, so it downloads the weights again.
3. **The tiny U-Net is not faster on the GPU.** With 54× fewer parameters than MobileNetV3-S, its epochs (34–39 s, no download) were no quicker than EfficientNet-Lite0's (29.8 s). Its first stage processes the full 512×512 image, and its depthwise convolutions are limited by memory traffic on a GPU. This is Study point 3 in action. Real speed on the edge device is measured on Day 10.
4. **Sizes span 290×**, from 0.34 MB (tiny) to 98 MB (ResNet-34). For a satellite, the tiny and MobileNet models are the realistic candidates.
5. **Ignore the 1-epoch scores for ranking.** Training has barely started (still in warm-up). One hint only: the pretrained EfficientNet-Lite0 starts far ahead (0.45–0.46 val mIoU), while the 4-band MobileNet starts lowest (0.12). R3 started at 0.24 and finished at 0.65.

**Warnings in the log (all harmless)**

| Warning | Meaning | Action |
| --- | --- | --- |
| `Unexpected keys (classifier..., conv_head...)` | The ImageNet model's classification head is not used by the U-Net encoder | None |
| `lr_scheduler.step() before optimizer.step()` | With mixed precision, the gradient scaler skips the first step(s) if gradients overflow, so the scheduler steps once without an optimizer step | None; it shifts the schedule by one batch |
| `For 'tu-' encoders, encoder_weights should be set to True` | Newer library versions prefer `True` for timm encoders; `imagenet` still worked here (weights downloaded and loaded) | None now; if a future version stops loading weights, change it to `true` in the configs |
| `unauthenticated requests to the HF Hub` | Weights download without a Hugging Face token, at lower speed limits | Optional: add an `HF_TOKEN` secret |

> **\[결과 해석\]** 7개 설정 모두 1 epoch 시험을 통과해 백그라운드 학습을 시작할 준비가 됐습니다.
>
> - **시간:** epoch 1에는 준비 시간과 가중치 다운로드가 포함되어 있어서, 실제 epoch은 25\~35초 정도일 것입니다. 전체 7개 실행은 약 2\~2.5시간으로 예상됩니다.
> - **작은 모델 ≠ 빠른 모델:** Tiny U-Net은 파라미터가 54배 적지만 GPU에서는 더 빠르지 않았습니다. 첫 단계가 512×512 전체 해상도에서 계산되고, depthwise 합성곱은 GPU에서 메모리 접근이 병목이기 때문입니다. 실제 엣지 장치 속도는 Day 10에서 측정합니다.
> - **크기:** 0.34 MB(tiny)부터 98 MB(ResNet-34)까지 약 290배 차이입니다.
> - **1 epoch 점수는 순위 비교에 쓰면 안 됩니다.** 아직 warm-up 구간입니다. 다만 사전학습된 EfficientNet-Lite0가 가장 빨리 배우기 시작했다는 점은 눈여겨볼 만합니다.
> - **경고 메시지:** 네 가지 모두 무해합니다(위 표 참고). 사전학습 가중치는 제대로 다운로드되고 적용됐습니다.

`_exit_code` is set by IPython after every `!` command; non-zero means the script crashed.

For each run, write in the log the `sec` of its single epoch (it includes one-time setup, so the real per-epoch time is a little lower). Multiply by 40 to estimate the full run. Delete the smoke checkpoints afterwards: `!rm -f /kaggle/working/checkpoints/*_smoke.pt`.

**If one fails:**

- Unknown encoder name: check the spelling in Day 3's Step 1c output, fix `make_grid.py`, regenerate, commit.
- CUDA out of memory (most likely for ResNet-34): set `batch_size: 8` in that run's config only, and note this in the log, since it changes the recipe.
- `KeyError` in `train.py`: a config is missing a field; compare it with R3's file.

## Step 4 — Launch the grid as one background run (20 min)

An interactive session stops when it sits idle. A **saved version** (Save & Run All) runs the whole notebook on Kaggle's servers even after you close the tab, for up to 12 hours. It does use your weekly GPU quota, so check how many hours you have left (top right of the Kaggle page) before starting.

**4a. Make a separate notebook** called `cloud-grid`. Settings: GPU T4, Internet on. Add Input: your cache dataset. Add-ons → Secrets: switch on `WANDB_API_KEY` for this notebook. It needs only these cells, because a saved version runs top to bottom with nobody watching.

```python
!pip install -q segmentation-models-pytorch timm wandb
```

```python
import os, glob
os.environ["GIT_TERMINAL_PROMPT"] = "0"
%cd /kaggle/working
!git clone https://github.com/morethanIever/onboard-cloud-fillter.git
%cd onboard-cloud-fillter

ROOT = "/kaggle/input/datasets/enyaoh/cloudsen12-l1c-cache/data/cache"
if not os.path.isdir(f"{ROOT}/train"):           # fallback if the path differs
    ROOT = os.path.dirname(glob.glob("/kaggle/input/**/train", recursive=True)[0])
print("ROOT =", ROOT, "| train patches:", len(glob.glob(f"{ROOT}/train/*_img.npy")))
```

```python
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["WANDB_API_KEY"] = UserSecretsClient().get_secret("WANDB_API_KEY")
except Exception as e:
    print("No W&B key, logging disabled:", e)
    os.environ["WANDB_MODE"] = "disabled"
```

```python
import time
RUNS = ["r4_mnv3s_4b", "r7_tiny_13b", "r8_tiny_4b", "r5_effl0_13b",
        "r6_effl0_4b", "r1_resnet34_13b", "r2_resnet34_4b"]

for r in RUNS:
    t0 = time.time()
    !python -m src.train --config configs/{r}.yaml --root {ROOT}
    print(f"===== {r}: exit {_exit_code}, {(time.time() - t0) / 60:.1f} min", flush=True)

!cat results/runs.csv
```

**Why this order:** the cheap, most interesting runs (4-band MobileNet, tiny U-Net) come first, and the slow ResNet-34 runs last. If time or quota runs out, you lose only the least important results.

**4b. Run a quick check, then launch.** Run the first three cells interactively to confirm the clone and the ROOT line work. Then click **Save Version → Save & Run All (Commit) → Save**.

**4c. Estimate the time.** Add up the smoke-test epoch times × 40. As a rough guide, MobileNet runs took \~17 min on Day 3; ResNet-34 will be slower. Expect the whole grid to take a few hours. Write your estimate in the log, then check it against the real time.

**4d. While it runs.** Open the version's page and watch the log, or the W&B dashboard, where each run appears as its own curve. Good uses of the waiting time: read the Day 3 references, or start a README draft (Phase 7 structure).

## Step 5 — Collect the results when it finishes (30 min)

**5a. Get the files.** Open the finished version → **Output**. Download `onboard-cloud-fillter/results/runs.csv` and the 7 checkpoints from `checkpoints/`. Put `runs.csv` into your laptop repo's `results/` and commit it. Keep the checkpoints outside git (they are needed again on Day 8).

**5b. Check every run finished.** In the version's log, each `=====` line should say `exit 0`. A non-zero exit means that run has no row in `runs.csv`; the log just above that line shows the error.

**5c. First look at the grid.** Day 5 is the full analysis; today just confirm the numbers are sensible.

```python
import pandas as pd
runs = pd.read_csv("results/runs.csv").drop_duplicates("run", keep="last")
cols = ["run", "bands", "params_M", "size_MB_fp32", "best_val_miou",
        "test_miou", "test_iou_thin", "test_notusable_f1", "test_notusable_p", "test_notusable_r"]
runs[cols].sort_values("test_notusable_f1", ascending=False)
```

Sanity checks:

- Every run should beat CloudScore+ (notusable F1 0.789). A run below it probably did not train properly; look at its loss curve.
- 4-band runs should be somewhat worse than their 13-band twin, most likely on thin cloud.
- ResNet-34 should be among the best but not by a wide margin. If it is far ahead, model size matters a lot for this task.

`drop_duplicates` keeps only the latest row per run, in case a run was repeated.

### Grid results (all 8 runs)

Test set, sorted by notusable F1. CloudScore+ = 0.789, UNetMobV2 v2 = 0.926 for reference.

| Run | Model | Bands | Size (MB) | Epochs run | Test mIoU | Thin IoU | Shadow IoU | Notusable P | Notusable R | Notusable F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R3 | MobileNetV3-S | 13 | 14.52 | 40 | 0.683 | 0.480 | 0.604 | 0.871 | 0.946 | **0.907** |
| R1 | ResNet-34 | 13 | 98.05 | 40 | 0.673 | 0.482 | 0.566 | 0.859 | 0.960 | 0.907 |
| R5 | EfficientNet-Lite0 | 13 | 21.11 | 33 | 0.678 | 0.471 | 0.589 | 0.858 | 0.953 | 0.903 |
| R2 | ResNet-34 | 4 | 97.94 | 40 | 0.675 | 0.459 | 0.589 | 0.869 | 0.938 | 0.902 |
| R4 | MobileNetV3-S | 4 | 14.52 | 37 | 0.667 | 0.482 | 0.562 | 0.863 | 0.943 | 0.901 |
| R6 | EfficientNet-Lite0 | 4 | 21.09 | 17 | 0.622 | 0.384 | 0.504 | 0.842 | 0.938 | 0.887 |
| R7 | Tiny U-Net | 13 | 0.34 | 40 | 0.521 | 0.337 | 0.358 | 0.741 | 0.951 | 0.833 |
| R8 | Tiny U-Net | 4 | 0.33 | 38 | 0.499 | 0.283 | 0.340 | 0.730 | 0.932 | 0.819 |

**13 → 4 bands: what the 9 extra bands bought** (13-band minus 4-band)

| Model | Notusable F1 | mIoU | Thin IoU | Shadow IoU |
| --- | --- | --- | --- | --- |
| ResNet-34 | +0.004 | −0.002 | +0.023 | −0.023 |
| MobileNetV3-S | +0.006 | +0.016 | −0.002 | +0.042 |
| Tiny U-Net | +0.014 | +0.022 | +0.054 | +0.018 |
| EfficientNet-Lite0 | +0.016 | +0.056 | +0.087 | +0.084 |

**What it shows**

1. **Every model beats the best rule-based mask.** Even the 0.33 MB tiny U-Net (0.819–0.833) is well above CloudScore+ (0.789).
2. **A bigger model buys nothing here.** ResNet-34 (98 MB) and MobileNetV3-S (14.5 MB) tie at 0.907, and R3 has the best mIoU (0.683). Seven times the size gives no gain, so this task is limited by data (800 training patches) and labels, not by model capacity.
3. **The Pareto front is R8 → R7 → R3.** R1, R2, R5 and R6 are larger without being better (dominated). R4 has the same size as R3 and is 0.006 lower, a tie within noise.
4. **4 bands cost little for the larger models.** MobileNetV3-S and ResNet-34 lose under 0.01 notusable F1, and MobileNet's thin-cloud IoU doesn't drop at all. The smaller or worse-trained models lose more (tiny U-Net and EfficientNet-Lite0: 0.014–0.016, thin IoU down 0.05–0.09). So the cirrus and SWIR bands matter mainly when the model is weak.
5. **R6 is probably an unlucky run, not a weak design.** It stopped early at epoch 17, which means its best val score came at epoch 9. One noisy val epoch followed by 8 without improvement ended it. Its 4-band drop is therefore partly a training accident; treat its numbers with caution.
6. **The tiny U-Net over-predicts cloud heavily.** Its recall is high (0.951) but precision only 0.741, so about a quarter of what it calls cloud is clear ground. Thin cloud (0.337) and shadow (0.358) are its weak classes. For the tile filter, low precision means dropping useful tiles, which Day 6's 99% rule will punish.
7. **Val ranking ≠ test ranking.** R5 had the best val mIoU (0.687) but is third on test. With 200 patches per set, differences under about 0.01–0.02 are noise.

**What this means for Day 5's selection rule:** the tiny U-Nets fail the 0.85 bar, so both candidates come from MobileNetV3-S and EfficientNet-Lite0. R4 is within 0.01 of R3, so rule 5 (prefer 4 bands when within 0.01) applies. R3 and R4 also share the same size, so check how the rule's size pick behaves before trusting the code's output.

> **\[결과 해석\]** 8개 모델이 모두 규칙 기반 최고인 CloudScore+(0.789)를 넘었습니다.
>
> - **모델 크기는 성능을 올리지 않았습니다.** ResNet-34(98 MB)와 MobileNetV3-S(14.5 MB)가 0.907로 같고, mIoU는 R3가 가장 높습니다. 데이터(학습 패치 800장)와 라벨이 한계이지, 모델 용량이 문제가 아닙니다.
> - **파레토 전선은 R8 → R7 → R3**입니다. 나머지는 더 크면서 더 좋지도 않습니다.
> - **4밴드의 비용은 큰 모델에서는 작습니다**(0.01 미만). 작거나 학습이 덜 된 모델은 얇은 구름에서 더 많이 잃습니다.
> - **R6는 운이 나빴 실행일 가능성이 큽니다.** epoch 17에 조기 종료되었고, 최고 val 점수는 epoch 9였습니다.
> - **Tiny U-Net은 구름을 크게 과다 예측합니다**(재현율 0.951, 정밀도 0.741). 타일 필터에서는 쓸모 있는 타일을 버리는 위험으로 이어집니다.
> - **val 순위와 test 순위는 다릅니다.** 200장 기준으로 0.01\~0.02 이하의 차이는 잡음입니다.

## End-of-day checks

- [ ] `TinyUNet` added; builds for 13 and 4 bands with output (1, 4, 512, 512)
- [ ] Tiny U-Net passes its one-batch overfit test
- [ ] 7 configs generated, checked and committed; R3's `runs.csv` row committed
- [ ] `--smoke` and `--epochs` work; smoke runs write no `runs.csv` row
- [ ] All 7 smoke tests passed; smoke checkpoints deleted
- [ ] `cloud-grid` saved version launched
- [ ] When finished: 7 "exit 0" lines, 8 rows in `runs.csv`, checkpoints downloaded

## Lab log

| Field | Entry |
| --- | --- |
| Hours worked |  |
| Tiny U-Net params (13 / 4 bands) | 66,628 / 65,332 (about 0.27 MB FP32; 0.34 MB checkpoint) |
| Tiny U-Net overfit: steps, final loss | Passed: loss 0.098 at step 100; 0.0057 at step 600, pixel accuracy 0.998 |
| Smoke epoch time per run (s) | R4 55.0 (incl. slow download), R7 38.6, R8 34.2, R5 35.1 (incl. download), R6 29.8, R1 35.4 (incl. download), R2 30.5. Sum 258.6 s. |
| Estimated vs. actual grid time | Estimated about 2–2.5 h (25–35 s/epoch × 40 × 7). Actual: (fill in when the run ends) |
| Runs that failed and why | Smoke tests: none, after the fix below. Full grid: none; all 7 finished. Early stops: R4 at 37, R5 at 33, R6 at 17 (best val at epoch 9), R8 at 38. |
| Recipe changes (e.g. batch size for ResNet-34) | None. Batch size 16 fits every model, including ResNet-34. |
| Best run by test notusable\_f1 | R3 (MobileNetV3-S, 13 bands): 0.907, tied with R1 (ResNet-34, 0.907) at 1/7 of the size. |
| 13 vs. 4 bands: biggest drop seen | EfficientNet-Lite0: −0.016 notusable F1, −0.056 mIoU, thin IoU −0.087 (R6 stopped early, so partly a training accident). MobileNetV3-S and ResNet-34 lose under 0.01. |
| Problems and fixes | All smoke runs first failed with "the following arguments are required: smoke": the `--smoke` argument had lost its two dashes → restored `--smoke` in `train.py`. |
| First task tomorrow | Day 5: apply the selection rule. Tiny U-Nets fail the 0.85 bar, so candidates come from R3, R4, R5 and R6. |

## Self-test

- 1\. Why must all runs share the same learning rate, epochs and seed?

  Each comparison should change one thing. If R4 also had a different learning rate, a lower score could come from the rate rather than from losing 9 bands.
- 2\. Two runs differ by 0.008 test mIoU. Is one better?

  Not reliably. With 200 patches, run-to-run noise is around 0.01–0.02. Call it a tie unless repeated seeds show the same gap.
- 3\. Why is a model with 50× fewer parameters not automatically 50× faster?

  Speed depends on the operations per pixel and on memory traffic, not just stored weights. The tiny U-Net still runs every layer at full 512×512 resolution in its first stage.
- 4\. Why smoke-test before a long background run?

  A background run can't be watched or fixed halfway. A 1-epoch test catches crashes in minutes instead of losing hours of GPU quota.
- 5\. Why put the ResNet-34 runs last?

  They are the slowest and least important for the goal (they are not satellite candidates). If time runs out, the edge candidates are already done.

**Tomorrow (Day 5):** analyse the full grid: accuracy vs. size, the cost of 4 bands per class, failure examples per model, and choose the two edge candidates for compression.

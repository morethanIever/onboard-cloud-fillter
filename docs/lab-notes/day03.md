# Day 03 — First model: overfit one batch, then train R3

Dec 15, 2026

By tonight the training pipeline is proven and the first real model exists: a U-Net with a MobileNetV3-Small encoder on all 13 bands (run **R3**), with its best checkpoint saved and its test scores in `results/runs.csv`. **Checkpoint:** R3's test `notusable_f1` sits in the same table as the Day 2 baselines.

| Block | Time |
| --- | --- |
| Study | 40 min |
| Step 1 — models.py and forward check | 30 min |
| Step 2 — Overfit one batch | 30 min |
| Step 3 — train.py and config | 60 min |
| Step 4 — Run R3 (training runs \~30 min) | 50 min |
| Step 5 — Analyse | 40 min |
| Checks and lab log | 20 min |

## What Day 2 showed and today's targets

| Day 2 finding | Effect on today |
| --- | --- |
| Train pixels: clear 51.4%, thick 28.5%, thin 9.6%, shadow 10.5% | Class weights in the loss, read from `results/class_balance.csv` |
| Loader: 30 patches/s, no NaN | One epoch of data takes \~27 s; the GPU, not the loader, sets the speed |
| `eval.py` passes the hand-checked test | Reused unchanged for validation and test |
| Best rule-based mask: CloudScore+, notusable\_f1 0.79 | **Must beat** |
| UNetMobV2 v2: notusable\_f1 \~0.93, mIoU 0.73 | **Reference ceiling**; may have seen these test locations |
| QA60 masks are empty | Shown as "not comparable" in the table |

**Today's target for R3:** test `notusable_f1` clearly above 0.79, and every class IoU above 0. Getting near 0.93 on Day 3 is a bonus, not the bar.

## Study (40 min)

**1. U-Net.** An encoder shrinks the 512×512 image step by step into small, deep feature maps (what is in the scene). A decoder grows them back to 512×512 (where it is). Skip connections copy encoder features of each size straight into the decoder, so sharp cloud edges survive. The last layer outputs 4 numbers per pixel (logits), one per class; the predicted class is the largest one (argmax).

**2. MobileNetV3-Small as the encoder.** It is built from depthwise-separable convolutions: one cheap filter per channel, then a 1×1 convolution to mix channels. That costs roughly 8–9× fewer operations than a normal 3×3 convolution. It was designed for phones, which makes it a natural fit for an on-board computer with a tight power budget.

**3. Transfer learning with 13 channels.** ImageNet weights expect 3 RGB channels. The library rebuilds the first convolution for 13 channels by reusing the pretrained filters, and everything after it keeps its pretrained weights. Pretrained edges and textures still help, even though the input is not RGB.

**4. Loss = weighted cross-entropy + Dice.** Cross-entropy scores each pixel; class weights make a mistake on rare thin cloud or shadow cost more than one on clear. Dice measures overlap per class, so a small class counts as much as a large one. Pixels labelled 255 are ignored by both.

**5. AdamW, warm-up and cosine schedule.** AdamW adapts the step size per weight; weight decay keeps weights small to reduce overfitting. The learning rate rises linearly during the first epoch (warm-up, so random new layers don't wreck pretrained ones), then falls along a cosine curve to near 0, so the last epochs make fine adjustments.

**6. Mixed precision (AMP).** The forward pass runs in 16-bit floats, roughly halving memory and speeding up a T4. A gradient scaler prevents tiny gradients from rounding to zero. The loss itself is computed in 32-bit for stability.

**7. Overfit one batch first.** A correct model can memorize 4 images almost perfectly. If it can't, the bug is in the pipeline (labels, loss, shapes), not in the data size. This 5-minute test saves hours of failed training.

**8. Early stopping and the best checkpoint.** After every epoch the model is scored on val. The weights are saved only when val mIoU improves. Training stops if it hasn't improved for 8 epochs. Test is scored once, at the end, with the best checkpoint.

### Study in depth (optional, open one at a time)

- 1\. U-Net in depth

  The encoder halves the image size at each stage: 512 → 256 → 128 → 64 → 32 → 16 pixels, while the number of channels grows (e.g. 16 → … → 576). A 16×16 map "sees" a large area of the original image, so it captures context ("this is a cloud field") but has lost exact edges. The decoder upsamples step by step (16 → 32 → … → 512). At each step it concatenates the encoder feature map of the same size (the skip connection), then applies convolutions. Coarse "what" from below is combined with fine "where" from the skip. Without skips, outputs come out blurry and miss thin cloud edges and small shadows. The final 1×1 convolution turns the decoder's channels into 4 logits per pixel; softmax turns logits into class probabilities. Read: Ronneberger et al., U-Net (2015) sections 1–2 and Figure 1; Long et al., Fully Convolutional Networks (2015) for where the idea came from.
- 2\. MobileNetV3 and depthwise-separable convolution

  A normal 3×3 convolution from C\_in to C\_out channels on an H×W map costs about 9 · C\_in · C\_out · H · W multiplications. A depthwise-separable one splits this into a 3×3 filter per channel (9 · C\_in · H · W) and a 1×1 mixing convolution (C\_in · C\_out · H · W). The cost ratio is 1/C\_out + 1/9, so with 64+ output channels it is about 8–9× cheaper. MobileNetV3 adds inverted residual blocks (expand channels, depthwise filter, project back down), squeeze-and-excitation (a tiny branch that reweights channels), and hard-swish activations, and its layout was found by automated architecture search for phone CPUs. Note for later: hard-swish and squeeze-and-excitation can be less friendly to INT8 quantization than plain ReLU, which matters on Day 9. Read: Howard et al., MobileNets (2017) section 3.1 for the cost formula; Howard et al., Searching for MobileNetV3 (2019) sections 5.1–5.3.
- 3\. Transfer learning with 13 input bands

  Early layers of an ImageNet network learn general detectors (edges, blobs, textures); deeper layers learn object-specific features. General detectors transfer well to satellite images even though the content differs. Only the first convolution depends on the number of input channels. For 13 channels, the library builds a new first layer by repeating the pretrained RGB filters across the 13 inputs and rescaling them, so the layer starts from sensible filters instead of random noise. The network then learns during training how to use bands like SWIR and cirrus that have no RGB equivalent. You can test the benefit yourself later by training once with `encoder_weights: null`. Read: Yosinski et al., How transferable are features in deep neural networks? (2014).
- 4\. Cross-entropy, class weights and Dice

  Cross-entropy per pixel is −log(p\_true), where p\_true is the predicted probability of the correct class. It is 0 when the model is certain and right, and grows fast when it is confidently wrong. With class weights, each pixel's loss is multiplied by the weight of its true class, then averaged.

  ```latex
  \text{Dice}_c = \frac{2\sum_i p_{i,c}\, g_{i,c}}{\sum_i p_{i,c} + \sum_i g_{i,c}}, \qquad L_{\text{Dice}} = 1 - \frac{1}{C}\sum_c \text{Dice}_c
  ```

  Here p is the predicted probability and g is 1 where the pixel truly belongs to class c. Dice is computed per class, then averaged, so a class covering 10% of pixels matters as much as one covering 50%. It is a smooth version of the F1 score, so it optimizes almost exactly what you report. Cross-entropy gives stable gradients early in training; Dice keeps rare classes from being ignored. Read: Milletari et al., V-Net (2016) section 3 for the Dice loss; Sudre et al., Generalised Dice Overlap (2017) for imbalanced classes.
- 5\. AdamW, warm-up and the cosine schedule

  Adam keeps a running average of each weight's gradient and of its squared gradient, and divides the first by the square root of the second, so each weight gets its own step size. Plain Adam mixes weight decay into the gradient, which interacts badly with that per-weight scaling; AdamW applies decay directly to the weights instead, which regularizes more reliably.

  The learning rate used at step s (with s\_w warm-up steps out of S total) is:

  ```latex
  \eta(s) = \begin{cases} \eta_0 \, \frac{s+1}{s_w} & s < s_w \\ \eta_0 \cdot \tfrac{1}{2}\left(1 + \cos\left(\pi \frac{s - s_w}{S - s_w}\right)\right) & \text{otherwise} \end{cases}
  ```

  Warm-up protects the pretrained encoder while the new first layer and decoder are still random. The cosine decay spends many steps at a fairly high rate (fast progress), then slows smoothly to near 0 (fine-tuning) with no step changes to choose. Read: Loshchilov & Hutter, Decoupled Weight Decay Regularization (2017); Loshchilov & Hutter, SGDR (2016) for cosine schedules; Goyal et al., Accurate, Large Minibatch SGD (2017) section 2.2 for warm-up.
- 6\. Mixed precision

  16-bit floats (FP16) take half the memory of 32-bit and run on the T4's tensor cores, often 2–3× faster for convolutions. Their weakness is range: values below about 6·10⁻⁸ become 0 and above 65,504 overflow. Small gradients would vanish, so the gradient scaler multiplies the loss by a large factor before backpropagation and divides the gradients back before the update; if an overflow is detected, it skips that step and lowers the factor. Weights are kept in FP32. `torch.autocast` picks FP16 only for operations where it is safe. Read: Micikevicius et al., Mixed Precision Training (2017) sections 3.1–3.3; the PyTorch AMP documentation.
- 7\. Overfitting one batch and other debugging habits

  With 4 images and millions of parameters, a correct pipeline memorizes the batch. Failure therefore points at a bug, not at too little data. Related checks from the same playbook: verify the loss at step 0 (for 4 balanced classes, about ln 4 = 1.39), visualize exactly what goes into the network (you did this on Day 2), and add complexity one piece at a time. Read: Andrej Karpathy, A Recipe for Training Neural Networks (2019), the whole post. It is short and maps directly onto Days 2–5.
- 8\. Early stopping, checkpoints and the role of each split

  Training loss almost always keeps falling. Validation score rises, flattens, then may fall as the model memorizes training patches. Keeping the checkpoint with the best validation score picks the epoch with the best generalization; patience (8 epochs) avoids stopping on a random dip. Every choice made by looking at validation (epoch, threshold, model) fits the model a little to the validation set, which is why test is scored once at the end. Read: Goodfellow, Bengio & Courville, Deep Learning, section 7.8 (Early Stopping).

**References**

- [Ronneberger et al., U-Net (2015)](https://arxiv.org/abs/1505.04597)
- [Long et al., Fully Convolutional Networks for Semantic Segmentation (2015)](https://arxiv.org/abs/1411.4038)
- [Howard et al., MobileNets (2017)](https://arxiv.org/abs/1704.04861)
- [Howard et al., Searching for MobileNetV3 (2019)](https://arxiv.org/abs/1905.02244)
- [Yosinski et al., How transferable are features in deep neural networks? (2014)](https://arxiv.org/abs/1411.1792)
- [Milletari et al., V-Net, with the Dice loss (2016)](https://arxiv.org/abs/1606.04797)
- [Sudre et al., Generalised Dice Overlap (2017)](https://arxiv.org/abs/1707.03237)
- [Loshchilov & Hutter, Decoupled Weight Decay Regularization / AdamW (2017)](https://arxiv.org/abs/1711.05101)
- [Loshchilov & Hutter, SGDR: cosine schedules (2016)](https://arxiv.org/abs/1608.03983)
- [Goyal et al., Accurate, Large Minibatch SGD: warm-up (2017)](https://arxiv.org/abs/1706.02677)
- [Micikevicius et al., Mixed Precision Training (2017)](https://arxiv.org/abs/1710.03740)
- [Karpathy, A Recipe for Training Neural Networks (2019)](http://karpathy.github.io/2019/04/25/recipe/)
- [Goodfellow, Bengio & Courville, Deep Learning (free online book)](https://www.deeplearningbook.org/)
- [Dive into Deep Learning (free online book with code)](https://d2l.ai/)

Suggested order if time is short: Karpathy's recipe, then U-Net sections 1–2, then MobileNets section 3.1. The rest can wait until the day it becomes relevant.

## Step 1 — models.py and a forward-pass check (30 min)

**1a. Session start** (cache dataset attached, GPU T4, Internet on):

```python
!pip install -q segmentation-models-pytorch timm wandb
```

> **\[한국어 설명\]** 새 세션마다 필요한 패키지를 설치합니다. `segmentation-models-pytorch`는 U-Net 같은 분할 모델을, `timm`은 MobileNetV3 등 사전학습된 인코더를, `wandb`는 학습 기록(그래프)을 제공합니다.

```python
import os, glob
os.environ["GIT_TERMINAL_PROMPT"] = "0"
%cd /kaggle/working
!test -d onboard-cloud-fillter || git clone https://github.com/morethanIever/onboard-cloud-fillter.git
%cd onboard-cloud-fillter
!git pull
print(glob.glob("/kaggle/input/*/**/train", recursive=True))
ROOT = "..."   # folder that contains train/, val/, test/
```

> **\[한국어 설명\]** 저장소를 받아(없을 때만 clone) 그 폴더로 이동한 뒤, 캐시 데이터셋 경로를 찾습니다. `ROOT`에는 출력된 경로에서 마지막 `/train`을 **뺀** 부분을 넣어야 합니다. 그렇지 않으면 `train/train`을 찾게 되어 "no patches" 오류가 납니다(오늘 실제로 겪은 문제).

**1b. Write `src/models.py`** (VS Code). One function builds every model in the plan from a config, so later runs only change the config.

```python
import segmentation_models_pytorch as smp


def build(cfg):
    if cfg["arch"] == "unet":
        return smp.Unet(
            encoder_name=cfg["encoder"],
            encoder_weights=cfg.get("encoder_weights", "imagenet"),
            in_channels=cfg["in_channels"],
            classes=4,
        )
    raise ValueError(f"unknown arch {cfg['arch']}")


def count_params(model):
    return sum(p.numel() for p in model.parameters())
```

> **\[한국어 설명\]** 설정(cfg)을 받아 모델을 만드는 함수입니다. `smp.Unet`에 인코더 이름, 사전학습 가중치(ImageNet), 입력 채널 수(13 또는 4), 출력 클래스 수(4)를 넘깁니다. 모델 종류를 바꿀 때 코드 대신 설정 파일만 바꾸면 되도록 한 곳에 모았습니다. `count_params`는 학습 가능한 숫자(파라미터)의 총 개수를 셉니다. 모델 크기를 비교하는 기준입니다.

Also check that `src/utils.py` contains `set_seed` from Day 1; if the file is empty, paste it in now. Commit both, push, then `!git pull` in Kaggle.

**1c. Forward-pass check.** Builds each planned encoder with 13 and 4 input bands and confirms the output shape. This also downloads the ImageNet weights once.

```python
import torch, importlib
import src.models as models; importlib.reload(models)

for enc in ["tu-mobilenetv3_small_100", "tu-efficientnet_lite0", "resnet34"]:
    for c in [13, 4]:
        m = models.build({"arch": "unet", "encoder": enc, "in_channels": c}).eval()
        with torch.no_grad():
            out = m(torch.randn(1, c, 512, 512))
        print(f"{enc:28s} in={c:2d} out={tuple(out.shape)} params={models.count_params(m)/1e6:.2f}M")
```

> **\[한국어 설명\]** 계획한 세 인코더(MobileNetV3-Small, EfficientNet-Lite0, ResNet-34)를 13밴드와 4밴드로 각각 만들고, 무작위 입력 한 장을 넣어 출력 크기가 (1, 4, 512, 512)인지 확인합니다. 즉 픽셀마다 4개 클래스 점수가 나오는지 보는 것입니다. 학습은 하지 않으므로 `torch.no_grad()`로 계산만 합니다.
>
> **\[결과 해석\]** 로그에 적은 파라미터 수는 MobileNetV3-S 3.59M, EfficientNet-Lite0 5.20M, ResNet-34 24.27M입니다. MobileNetV3-S가 ResNet-34보다 약 6.8배 작아서 위성 탑재용 후보로 적합합니다.

Expected: every output is `(1, 4, 512, 512)`. Write the parameter counts in the log; MobileNetV3-Small should be the smallest and ResNet-34 the largest by far. If an encoder name fails, the error lists the valid names; pick the closest and note it.

## Step 2 — Overfit one batch (30 min)

Train on 4 fixed patches, no augmentation, plain cross-entropy, for 300 steps. A working pipeline drives the loss close to 0.

```python
import importlib, torch
import src.models as models, src.data as data, src.eval as ev
importlib.reload(models); importlib.reload(data)

torch.manual_seed(0)
ds = data.CloudDataset(ROOT, "train")
xb = torch.stack([ds[i][0] for i in range(4)]).cuda()
yb = torch.stack([ds[i][1] for i in range(4)]).cuda()

model = models.build({"arch": "unet", "encoder": "tu-mobilenetv3_small_100", "in_channels": 13}).cuda()
ce = torch.nn.CrossEntropyLoss(ignore_index=255)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

model.train()
for step in range(301):
    loss = ce(model(xb), yb)
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 50 == 0:
        print(step, round(loss.item(), 4))

model.eval()
with torch.no_grad():
    pred = model(xb).argmax(1)
valid = yb != 255
print("pixel accuracy on the batch:", float((pred == yb)[valid].float().mean()))
```

> **\[한국어 설명\]** 학습 코드가 제대로 동작하는지 확인하는 "한 배치 외우기" 시험입니다. train 패치 4장을 고정하고, 증강 없이 cross-entropy만으로 300번 학습합니다. 매 50단계마다 손실을 출력하고, 마지막에 그 4장에 대한 픽셀 정확도를 계산합니다(255 픽셀 제외). 코드가 맞다면 모델은 4장을 거의 완벽하게 외워야 합니다.

**Pass:** loss falls steadily to below \~0.1 and pixel accuracy is above \~0.95.

```
0 1.3296
50 0.0798
100 0.0333
150 0.0184
200 0.0145
250 0.0118
300 0.0082
pixel accuracy on the batch: 0.9970884323120117
```

> **\[결과 해석\]** 시작 손실 1.33은 4개 클래스를 무작위로 찍을 때의 값(ln 4 ≈ 1.39)과 거의 같습니다. 즉 처음에는 아무것도 모르는 상태입니다. 300단계 후 손실 0.0082, 픽셀 정확도 99.7%로 통과 기준(손실 < 0.1, 정확도 > 0.95)을 크게 넘었습니다. 라벨, 손실, 모델 연결에 버그가 없다는 뜻이므로 본 학습을 시작해도 됩니다.

**If it fails:**

- Loss stays near 1.39 (= ln 4, random guessing): the model isn't learning; check that `opt` holds `model.parameters()` and that labels are in 0–3.
- Loss is `nan`: inputs contain NaN or the learning rate is too high; try `lr=3e-4`.
- Low accuracy after `model.eval()` but low loss in training: BatchNorm statistics differ between modes with only 4 images. Run the last block with `model.train()` instead; if accuracy is then high, the pipeline is fine.

## Step 3 — train.py and the R3 config (60 min)

**3a. `configs/r3_mnv3s_13b.yaml`.** Every run is one small file, so a result can always be traced to its settings.

```yaml
name: R3_mnv3s_13b
arch: unet
encoder: tu-mobilenetv3_small_100
encoder_weights: imagenet
bands: 13               # 13 or 4
root: /kaggle/input/CHANGE_ME   # overridden by --root
ckpt_dir: /kaggle/working/checkpoints
batch_size: 16
epochs: 40
lr: 0.001
weight_decay: 0.0001
patience: 8
seed: 42
wandb: true
```

> **\[한국어 설명\]** 실험 하나의 모든 설정을 담은 파일입니다. 실행 이름, 모델 구조와 인코더, 밴드 수, 데이터·체크포인트 경로, 배치 크기 16, 최대 40 epoch, 학습률 0.001, 가중치 감쇠, 조기 종료 인내 8, 시드, W&B 사용 여부가 들어 있습니다. 실험마다 파일을 따로 두면 결과가 어떤 설정에서 나왔는지 항상 추적할 수 있습니다.

**3b. `src/train.py`.** Read it top to bottom once before running; every part maps to a Study item.

```python
# 학습 스크립트: 설정(YAML)을 읽어 모델을 학습하고, val 기준 최고 체크포인트로 test를 채점해 runs.csv에 저장합니다.
import argparse, json, math, os, time
import pandas as pd
import torch, yaml
from torch import nn
from torch.utils.data import DataLoader
import segmentation_models_pytorch as smp

from src.data import CloudDataset, BANDS_4, BANDS_13, IGNORE
from src.eval import Evaluator
from src.models import build, count_params
from src.utils import set_seed


# 클래스 가중치: train 픽셀 비율의 역수(평균 1로 맞춤). 드문 클래스(얇은 구름, 그림자)를 틀리면 손실이 더 커집니다.
def class_weights(path="results/class_balance.csv"):
    """Inverse pixel frequency on train, scaled so the mean weight is 1."""
    row = pd.read_csv(path).set_index("split").loc["train"]
    freq = row[["clear", "thick", "thin", "shadow"]].to_numpy(float) / 100
    w = 1.0 / freq
    return torch.tensor(w / w.mean(), dtype=torch.float32)


@torch.no_grad()
def evaluate(model, loader, device):
    # val/test 평가: 가장 큰 logit(argmax)을 예측으로 삼고, 베이스라인과 같은 Evaluator로 채점합니다.
    model.eval()
    ev = Evaluator()
    for x, y in loader:
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            logits = model(x.to(device, non_blocking=True))
        ev.update(logits.argmax(1).cpu().numpy(), y.numpy())
    return ev.summary()


def main(cfg):
    # 시드 고정, GPU 선택, 13밴드/4밴드 선택
    set_seed(cfg.get("seed", 42))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bands = BANDS_4 if cfg["bands"] == 4 else BANDS_13
    cfg["in_channels"] = len(bands)

    # 데이터: train만 증강합니다. drop_last=True는 크기가 모자란 마지막 배치를 버립니다.
    tr = CloudDataset(cfg["root"], "train", bands=bands, augment=True)
    va = CloudDataset(cfg["root"], "val", bands=bands)
    te = CloudDataset(cfg["root"], "test", bands=bands)
    kw = dict(batch_size=cfg["batch_size"], num_workers=4, pin_memory=True)
    dl_tr = DataLoader(tr, shuffle=True, drop_last=True, **kw)
    dl_va, dl_te = DataLoader(va, **kw), DataLoader(te, **kw)

    # 모델과 손실: 가중 cross-entropy + Dice. 255(무시) 픽셀은 두 손실 모두에서 빠집니다.
    model = build(cfg).to(device)
    n_params = count_params(model)
    weights = class_weights()
    print("class weights:", weights.numpy().round(3))
    ce = nn.CrossEntropyLoss(weight=weights.to(device), ignore_index=IGNORE)
    dice = smp.losses.DiceLoss(mode="multiclass", ignore_index=IGNORE)

    # AdamW + 학습률 스케줄: 첫 epoch 동안 선형 warm-up, 이후 cosine 곡선으로 0 근처까지 감소
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps, warm = cfg["epochs"] * len(dl_tr), len(dl_tr)
    def lr_factor(s):
        if s < warm:
            return (s + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (s - warm) / max(steps - warm, 1)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    # 혼합 정밀도(AMP)용 gradient scaler: 작은 기울기가 FP16에서 0으로 사라지는 것을 막습니다.
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")

    # 체크포인트 저장 경로, W&B 기록 시작(설정에서 켰을 때만)
    os.makedirs(cfg["ckpt_dir"], exist_ok=True)
    ckpt = f"{cfg['ckpt_dir']}/{cfg['name']}.pt"
    wb = None
    if cfg.get("wandb"):
        import wandb
        wb = wandb.init(project="onboard-cloud-filter", name=cfg["name"], config=cfg)

    # 학습 루프: best = 지금까지 최고 val mIoU, bad = 개선 없이 지난 epoch 수
    best, bad = -1.0, 0
    for epoch in range(cfg["epochs"]):
        model.train(); t0 = time.time(); total = 0.0
        for x, y in dl_tr:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                logits = model(x)
            logits = logits.float()                      # loss in 32-bit
            # 순전파는 FP16(autocast), 손실은 32비트로 계산. 역전파 후 가중치·스케일러·학습률을 배치마다 갱신합니다.
            loss = ce(logits, y) + dice(logits, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            total += loss.item()

        # epoch마다 val을 평가하고, 결과를 JSON 한 줄로 출력하며 W&B에 기록합니다.
        val = evaluate(model, dl_va, device)
        log = {"epoch": epoch + 1, "train_loss": total / len(dl_tr),
               "lr": sched.get_last_lr()[0], "sec": time.time() - t0,
               **{f"val_{k}": v for k, v in val.items()}}
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in log.items()}))
        if wb:
            wb.log(log)

        # val mIoU가 좋아졌을 때만 저장. patience번 연속으로 개선이 없으면 조기 종료합니다.
        if val["miou"] > best:
            best, bad = val["miou"], 0
            torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= cfg["patience"]:
                print(f"early stop at epoch {epoch + 1}")
                break

    # 최고 체크포인트를 불러와 test를 딱 한 번 평가하고, runs.csv에 한 줄을 추가합니다.
    model.load_state_dict(torch.load(ckpt, map_location=device))
    test = evaluate(model, dl_te, device)
    row = {"run": cfg["name"], "encoder": cfg["encoder"], "bands": cfg["bands"],
           "params_M": round(n_params / 1e6, 3),
           "size_MB_fp32": round(os.path.getsize(ckpt) / 1e6, 2),
           "best_val_miou": round(best, 4), "epochs_run": epoch + 1,
           **{f"test_{k}": v for k, v in test.items()}}
    print(row)
    out = "results/runs.csv"
    pd.DataFrame([row]).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
    if wb:
        wb.summary.update(row); wb.finish()


# 명령줄 실행: --config로 YAML을 읽고, --root를 주면 설정의 데이터 경로를 덮어씁니다.
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--root")
    a = p.parse_args()
    cfg = yaml.safe_load(open(a.config))
    if a.root:
        cfg["root"] = a.root
    main(cfg)
```

> **\[한국어 설명\]** 코드 안의 한국어 주석과 함께 보면 됩니다. 전체 흐름은 다음과 같습니다.
>
> 1. 설정 읽기, 시드 고정, 밴드 선택
> 2. train(증강 O) / val / test 데이터 준비
> 3. 모델과 손실(가중 cross-entropy + Dice) 준비
> 4. AdamW와 학습률 스케줄(첫 epoch warm-up, 이후 cosine 감소) 준비
> 5. epoch마다 학습 → val 평가 → val mIoU가 최고일 때만 저장, 8 epoch 연속 개선 없으면 종료
> 6. 최고 체크포인트로 test를 한 번만 평가하고 `runs.csv`에 한 줄 추가

**What each part does**

- `class_weights`: with Day 2's balance the weights come out at about 0.31 (clear), 0.55 (thick), 1.63 (thin), 1.51 (shadow). A thin-cloud mistake costs \~5× a clear one.
- `evaluate`: argmax of the logits, scored with the same `Evaluator` as the baselines, so the numbers are directly comparable.
- The scheduler steps once per batch, not per epoch, so warm-up covers exactly the first epoch.
- Only the best val checkpoint is kept. Test runs once, after training, and the result is appended as one row of `results/runs.csv`.

Commit `configs/` and `src/train.py`, push, then `!git pull` in Kaggle.

## Step 4 — Run R3 with W&B logging (50 min, mostly waiting)

**4a. Files the script needs.** `train.py` reads `results/band_stats.json` and `results/class_balance.csv`. The stats file is committed; check the balance file too:

```python
!ls results/
```

> **\[한국어 설명\]** 학습 스크립트가 읽는 파일 두 개(`band_stats.json`, `class_balance.csv`)가 `results/` 폴더에 있는지 확인합니다. 새 세션에서는 Git에 커밋된 파일만 남아 있으므로, 없으면 다시 만들거나 커밋해야 합니다.

If `class_balance.csv` is missing (new session), either rerun Day 2's Step 1c cell or commit the file from your laptop. Commit it either way so later sessions have it.

**4b. W&B login without typing a key.** In Kaggle: **Add-ons → Secrets**, add `WANDB_API_KEY` (from wandb.ai → User settings → API keys). Then:

```python
from kaggle_secrets import UserSecretsClient
os.environ["WANDB_API_KEY"] = UserSecretsClient().get_secret("WANDB_API_KEY")
```

> **\[한국어 설명\]** Kaggle Secrets에 저장한 W&B API 키를 불러와 환경 변수에 넣습니다. 키를 코드에 직접 쓰지 않으므로 노트북을 공개해도 키가 노출되지 않습니다. `!python`으로 실행하는 학습 스크립트도 이 환경 변수를 물려받습니다.

To skip W&B today, set `wandb: false` in the config; the printed logs and `runs.csv` are enough.

**4c. Start the run.** `{ROOT}` is replaced by the Python variable.

```python
!python -m src.train --config configs/r3_mnv3s_13b.yaml --root {ROOT}
```

> **\[한국어 설명\]** 학습 스크립트를 실행합니다. `-m src.train`은 저장소 폴더 기준으로 `src/train.py`를 모듈로 실행하라는 뜻이라, 반드시 저장소 폴더 안에서 실행해야 합니다(그렇지 않으면 "No module named 'src'" 오류). `{ROOT}`는 노트북의 Python 변수 값으로 바뀌어 전달됩니다.

One JSON line prints per epoch. On a T4, expect roughly 30–60 s per epoch, so up to \~40 min for 40 epochs (less if early stopping triggers). Keep the Kaggle tab open: an idle interactive session can be shut down. For longer runs later, use **Save Version → Save & Run All**, which runs in the background.

**4d. While it trains, watch three things** (W&B charts or the printed lines):

| Signal | Healthy | Problem |
| --- | --- | --- |
| `train_loss` | Falls fast in the first epochs, then slowly | Flat from the start, or `nan` |
| `val_miou` | Rises, then levels off | Stuck near 0.13 (predicts one class everywhere) |
| `lr` | Rises during epoch 1, then decreases | Constant (scheduler not stepping) |

If the loss becomes `nan`, stop the cell, set `lr: 0.0003` and rerun.

**4e. Save the outputs.** When it finishes, download `results/runs.csv` and the checkpoint from the Output panel (or Quick Save the notebook version). The checkpoint is needed again on Day 8 for ONNX export. Commit `runs.csv` from your laptop.

**R3 training run (results)**

| Epoch | train\_loss | val\_miou | val\_iou\_thin | val\_notusable\_f1 | val\_notusable\_r |
| --- | --- | --- | --- | --- | --- |
| 1 | 1.695 | 0.237 | 0.187 | 0.414 | 0.295 |
| 5 | 1.114 | 0.506 | 0.310 | 0.818 | 0.920 |
| 10 | 1.045 | 0.535 | 0.376 | 0.804 | 0.754 |
| 20 | 0.801 | 0.619 | 0.494 | 0.873 | 0.939 |
| 30 | 0.655 | 0.632 | 0.474 | 0.874 | 0.944 |
| 39 (best) | 0.589 | 0.652 | 0.493 | 0.887 | 0.920 |
| 40 | 0.582 | 0.651 | 0.501 | 0.887 | 0.922 |

Test with the epoch-39 checkpoint: mIoU 0.6828, notusable F1 0.907, checkpoint 14.52 MB.

> **\[결과 해석\]** 학습은 건강하게 진행됐습니다.
>
> - **손실:** 1.69에서 0.58로 꾸준히 내려갔고 NaN은 없었습니다.
> - **학습률:** 최대 0.001에서 점점 줄어 마지막에 0에 가까워졌습니다. 스케줄이 계획대로 작동했습니다.
> - **val mIoU:** 초반 10 epoch은 0.44\~0.58 사이로 뜨쓰날렸는데, 학습률이 높고 val이 200장뿐이라 생기는 정상적인 흔들림입니다. 학습률이 줄어든 후반에는 0.64\~0.65에서 안정됐습니다.
> - **최고점:** epoch 39(0.6523)로 마지막 직전입니다. 조기 종료가 일어나지 않았고 끝까지 조금씩 좋아졌으므로, 과적합보다는 **아직 배울 여지가 있는 상태입니다. 더 많은 데이터나 더 긴 학습으로 개선될 여지가 있습니다.**
> - **얇은 구름:** IoU가 학습 내내 0.5 근처에서 멈췄습니다. 다른 클래스는 계속 좋아졌으므로, **얇은 구름이 이 모델의 한계**입니다.
> - **테스트가 val보다 높음:** test mIoU(0.683)가 val(0.652)보다 높은 것은 **두 세트의 장면 구성이 다르기 때문**일 가능성이 큽니다(test 캐시가 구름 비율별로 균형 있게 뽑힌 점 등). 테스트 점수가 더 높다고 문제가 있는 것은 아닙니다.
> - **예측 성향:** test 정밀도 0.871, 재현율 0.946으로, 구름을 놓치기보다 **과다 예측**하는 성향이 숫자로 확인됩니다.

## Step 5 — Read the results (40 min)

**5a. One table: R3 next to the baselines.** `baselines.csv` was made in Day 2's session; if it is gone, commit it from that session's output first.

```python
import pandas as pd

base = pd.read_csv("results/baselines.csv")
runs = pd.read_csv("results/runs.csv")
r = runs.rename(columns=lambda c: c.replace("test_", ""))
r["method"] = runs["run"]
cols = ["method", "miou", "iou_thin", "iou_shadow", "cloud_f1", "notusable_f1", "notusable_r"]
table = pd.concat([base[cols], r[cols]]).sort_values("notusable_f1", ascending=False)
table.to_csv("results/day03_comparison.csv", index=False)
table
```

> **\[한국어 설명\]** Day 2의 베이스라인 결과(`baselines.csv`)와 R3의 test 결과(`runs.csv`)를 같은 열 이름으로 맞춰 한 표로 합치고, `notusable_f1`이 높은 순서로 정렬해 저장합니다.

Write down where R3 lands: above CloudScore+ (0.79)? How far below UNetMobV2 (\~0.93)? Which class has the lowest IoU?

```
	method	miou	iou_thin	iou_shadow	cloud_f1	notusable_f1	notusable_r
8	unetmobv2_v2	0.7306	0.5452	0.6570	0.9126	0.9263	0.9297
7	unetmobv2_v1	0.7233	0.5317	0.6412	0.9107	0.9254	0.9263
0	R3_mnv3s_13b	0.6828	0.4802	0.6040	0.8920	0.9070	0.9463
6	cloudscore_cs_v1	0.3525	0.0000	0.0000	0.7700	0.7894	0.6823
5	s2cloudless	0.3177	0.0000	0.0000	0.7976	0.7446	0.6435
4	sen2cor	0.3702	0.1759	0.1687	0.7311	0.6964	0.6149
0	brightness>0.2	0.2610	0.0000	0.0000	0.6219	0.5712	0.4580
1	brightness>0.3	0.2287	0.0000	0.0000	0.4718	0.4170	0.2790
2	brightness>0.4	0.1932	0.0000	0.0000	0.3218	0.2827	0.1719
3	qa60	0.1289	0.0000	0.0000	0.0000	0.0000	0.0000

```

> **\[결과 해석\]** R3는 `notusable_f1` 0.907로 3위입니다.
>
> - 규칙 기반 최고인 CloudScore+(0.789)보다 0.118 높아 오늘의 목표를 넘었습니다. 얇은 구름 IoU 0.480, 그림자 IoU 0.604로 규칙 기반 방법(대부분 0)보다 훨씬 잘 맞힙니다.
> - 상한선 참고값인 UNetMobV2 v2(0.926)와는 0.019 차이입니다. 첫 실행, 패치 800장만 쓴 학습으로는 매우 가까운 결과입니다.
> - `notusable_r`은 0.946으로 UNetMobV2(0.930)보다도 **높습니다**. 반면 F1과 재현율로 계산한 정밀도는 약 0.87입니다. 즉 R3는 구름을 놓치는 일은 적지만, 맑은 곳을 구름이라고 하는 경우가 많습니다(과다 예측).
> - 가장 약한 클래스는 얇은 구름(0.480)입니다. mIoU 0.683에서 계산하면 맑음과 두꺼운 구름의 IoU 평균은 약 0.82입니다.

**5b. Look at the worst test patches.** Scores hide where the model fails; pictures show it. This ranks test patches by pixel accuracy and plots the 4 worst.

```python
import numpy as np, torch, matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import src.models as models, src.data as data

model = models.build({"arch": "unet", "encoder": "tu-mobilenetv3_small_100",
                      "in_channels": 13, "encoder_weights": None}).cuda().eval()
model.load_state_dict(torch.load("/kaggle/working/checkpoints/R3_mnv3s_13b.pt"))
te = data.CloudDataset(ROOT, "test")

acc = []
with torch.no_grad():
    for i in range(len(te)):
        x, y = te[i]
        p = model(x[None].cuda()).argmax(1)[0].cpu().numpy()
        v = y.numpy() != 255
        acc.append((float((p == y.numpy())[v].mean()), i))
acc.sort()
print("mean pixel accuracy:", np.mean([a for a, _ in acc]).round(4))

cmap = ListedColormap(["#2e7d32", "#ffffff", "#90caf9", "#424242"])
fig, ax = plt.subplots(4, 3, figsize=(12, 16))
for row, (a, i) in enumerate(acc[:4]):
    x, y = te[i]
    with torch.no_grad():
        p = model(x[None].cuda()).argmax(1)[0].cpu().numpy()
    raw = x.numpy() * te.std + te.mean
    ax[row, 0].imshow(np.clip(raw[[3, 2, 1]].transpose(1, 2, 0) * 3, 0, 1))
    ax[row, 0].set_title(f"pos {te.pos(i)}  acc {a:.2f}")
    ax[row, 1].imshow(np.ma.masked_equal(y.numpy(), 255), cmap=cmap, vmin=0, vmax=3); ax[row, 1].set_title("label")
    ax[row, 2].imshow(p, cmap=cmap, vmin=0, vmax=3); ax[row, 2].set_title("R3 prediction")
for a in ax.ravel(): a.axis("off")
plt.savefig("results/day03_worst.png", dpi=70, bbox_inches="tight")
```

> **\[한국어 설명\]** 저장된 R3 체크포인트를 불러와 test 200장을 하나씩 예측하고, 장마다 픽셀 정확도를 계산해 낮은 순으로 정렬합니다. 가장 나쁜 4장을 원본 컬러 사진, 정답 라벨, R3 예측으로 나란히 그립니다. 점수표만으로는 어디서 틀리는지 알 수 없어서 그림으로 확인하는 단계입니다.

For each of the 4, note the likely cause: thin cloud missed, shadow confused with water or dark ground, snow or bright soil called cloud, or a label that looks wrong. These notes feed Day 5's failure analysis.

![R3: four worst test patches](../../results/day03_worst.png)

> **\[결과 해석\]** 가장 나쁜 4장의 정확도는 0.20\~0.32입니다.
>
> - **pos 4839:** 거의 하얗게 포화된 두꺼운 구름 장면입니다. R3는 대부분을 얇은 구름(하늘색)으로 예측했습니다. 두꺼운 구름과 얇은 구름을 혼동한 경우입니다. 구름이 맞다는 판단 자체는 옳아서 "사용 불가" 결정에는 영향이 적습니다.
> - **pos 37957:** 눈 덮인 땅과 밭이 보이는 맑은 장면(라벨 전체가 맑음)인데, R3는 대부분을 얇은 구름으로 예측했습니다. **눈을 구름으로 착각**한 대표적인 실패입니다.
> - **pos 5475:** 위쪽 어두운 부분은 라벨상 그림자인데 R3는 맑음으로 예측했고, 흰 두꺼운 구름의 상당 부분을 얇은 구름으로 예측했습니다. 그림자를 놓친 경우입니다(위쪽 영역은 밭처럼도 보여 라벨이 애매할 수 있음).
> - **pos 40452:** 강줄기와 밝은 지표가 있는 뿌연 맑은 장면인데, R3는 대부분을 얇은 구름으로 예측했습니다. 밝거나 뿌연 지표(눈, 얼음, 연무로 추정)를 얇은 구름으로 착각했습니다.
>
> **공통점:** **맑은 장면을 얇은 구름으로 잘못 예측**하는 경우가 가장 많습니다. 위 표의 **과다 예측**(정밀도 약 0.87)과 같은 현상입니다. 이 패치들은 Day 6에서 "쓸모 있는 타일인데 버려지는" 위험으로 이어질 수 있으니 꼭 기억하세요.

**5c. Write the R3 paragraph** in the log: test mIoU, notusable\_f1 vs. the two references, the weakest class, the epoch with the best val mIoU, and whether early stopping triggered.

## End-of-day checks

- [ ] `src/models.py`, `src/train.py`, `configs/r3_mnv3s_13b.yaml` committed
- [ ] All three encoders build for 13 and 4 bands; parameter counts logged
- [ ] One-batch overfit passed (loss < \~0.1, accuracy > \~0.95)
- [ ] R3 trained to the end or early stop; no `nan`
- [ ] `results/runs.csv` has the R3 row; checkpoint downloaded
- [ ] `results/day03_comparison.csv` places R3 among the baselines
- [ ] Worst-4 plot saved, one cause noted for each
- [ ] `class_balance.csv` and `baselines.csv` committed

## Lab log

| Field | Entry |
| --- | --- |
| Hours worked |  |
| Params: MobileNetV3-S / EfficientNet-Lite0 / ResNet-34 (13 bands) | 3.59M / 5.20M / 24.27M&#32; |
| Overfit test: final loss, pixel accuracy | 0.0082 / \~0.997 |
| R3 seconds per epoch | About 25 s (24.6–25.5 s). Epoch 1 took 73.6 s because of one-time warm-up (weight download, GPU kernel setup). 40 epochs ≈ 17 min. |
| R3 best val mIoU, at epoch | 0.6523 at epoch 39 of 40. No early stop; val mIoU was still creeping up at the end. |
| R3 test mIoU / notusable\_f1 / notusable\_r | 0.6828 / 0.9070 / 0.9463 (notusable precision 0.8709). Beats CloudScore+ (0.7894) by 0.118; 0.019 below UNetMobV2 v2 (0.9263). |
| R3 weakest class and its IoU | Thin cloud, IoU 0.4802. Others: clear 0.8266, thick 0.8205, shadow 0.6040. |
| R3 checkpoint size (MB, FP32) | 14.52 MB (3.588M params). |
| Causes seen in the worst patches | Mostly clear ground called thin cloud: snow-covered fields (pos 37957) and a bright, hazy river scene (pos 40452). Thick cloud called thin in a saturated all-white patch (pos 4839). Shadow missed and called clear (pos 5475; that label may be doubtful). Pattern: thin cloud is over-predicted, matching notusable precision of about 0.87 vs. recall 0.946. |
| Problems and fixes | ROOT ended in /train, so the loader looked in train/train → removed /train. New session wiped the repo → cloned again. "No module named 'src'" → `%cd` into the repo and add it to `sys.path`. Overfit cell missed imports from the 1c cell → cell made self-contained. |
| First task tomorrow | Commit `runs.csv`, then start the Day 4 grid. At \~25 s/epoch each MobileNet run takes \~17 min, so all runs fit in one day. Keep the snow and haze false positives in mind for Day 5. |

## Self-test

- 1\. Why overfit one batch before a full run?

  A correct pipeline can memorize 4 images. If it can't, the bug is in the code (labels, loss, shapes), and a 40-minute run would have been wasted.
- 2\. Why combine cross-entropy with Dice?

  Cross-entropy works per pixel and is dominated by large classes even with weights. Dice scores overlap per class, so small classes like thin cloud and shadow carry equal weight.
- 3\. Why warm up the learning rate?

  The first conv layer and the decoder start random. A full learning rate at step 1 would send large, noisy updates into the pretrained encoder and erase what it learned.
- 4\. Val mIoU stops improving at epoch 15 but train loss keeps falling. What is happening, and what does the script do?

  The model is starting to memorize train patches (overfitting). The script keeps the epoch-15 checkpoint and stops after 8 epochs without improvement.
- 5\. Why is test scored only once, at the end?

  Every decision made by looking at a score tunes the model to that data. Val absorbs those decisions; test stays untouched so its number is an honest estimate for new places.

**Tomorrow (Day 4):** launch the remaining runs of the grid (R1, R2, R4–R8), mostly as background Kaggle versions, and write the custom tiny U-Net (M3).

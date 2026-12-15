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
    out = "results/runs_kaggle.csv"
    if not cfg.get("smoke"):
        pd.DataFrame([row]).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
    if wb:
        wb.summary.update(row); wb.finish()


# 명령줄 실행: --config로 YAML을 읽고, --root를 주면 설정의 데이터 경로를 덮어씁니다.
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--root")
    p.add_argument("--epochs", type=int)
    p.add_argument("--smoke", action="store_true",
                   help="1 epoch, no W&B, no runs.csv row")    a = p.parse_args()
    cfg = yaml.safe_load(open(a.config))
    if a.root:
        cfg["root"] = a.root
    if a.epochs:
        cfg["epochs"] = a.epochs
    if a.smoke:
        cfg.update(epochs=1, wandb=False, smoke=True, name=cfg["name"] + "_smoke")
    main(cfg)
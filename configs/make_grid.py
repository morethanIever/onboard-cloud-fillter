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
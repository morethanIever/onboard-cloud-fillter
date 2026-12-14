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
"""
Train the camera/LiDAR dual encoder.

    python -m src.training.train --config configs/default.yaml
    python -m src.training.train --set train.num_epochs=5 data.dataroot=/content/data/nuscenes

Validation uses a *scene-level* split (see src/data/splits.py), so no frame from a
validation drive is ever seen during training. The best checkpoint is chosen by
validation Recall@5 and saved with the config and split it was trained on.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.config import add_config_args, load_config
from src.data.nuscenes_loader import NuScenesPairs
from src.data.splits import nuscenes_scene_split
from src.models.dual_encoder import DualEncoder
from src.training.contrastive_loss import info_nce_loss, recall_at_k


class _NullWriter:
    """Stands in for SummaryWriter when TensorBoard can't be imported."""

    def add_scalar(self, *args, **kwargs) -> None:
        pass

    def close(self) -> None:
        pass


def make_writer(log_dir: str):
    """TensorBoard is optional: a broken install (e.g. Colab's TensorFlow) must not stop training."""
    try:
        from torch.utils.tensorboard import SummaryWriter

        return SummaryWriter(log_dir=log_dir)
    except Exception as exc:  # ImportError, or SystemError from a broken TensorFlow
        print(f"TensorBoard unavailable ({type(exc).__name__}); continuing without it. "
              f"Metrics are still printed and saved to the reports folder.")
        return _NullWriter()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_datasets(cfg: dict):
    from nuscenes.nuscenes import NuScenes

    d = cfg["data"]
    nusc = NuScenes(version=d["version"], dataroot=d["dataroot"], verbose=False)
    split = nuscenes_scene_split(
        nusc, d["version"], val_ratio=d["val_ratio"], seed=d["seed"],
        use_official=d["split"] == "official",
    )
    common = dict(
        dataroot=d["dataroot"], version=d["version"], camera_channel=d["camera_channel"],
        image_size=d["image_size"], num_lidar_points=d["num_lidar_points"], nusc=nusc,
    )
    train_ds = NuScenesPairs(split_tokens=split["train"], deterministic=False, **common)
    val_ds = NuScenesPairs(split_tokens=split["val"], deterministic=True, **common)
    return train_ds, val_ds, split


@torch.no_grad()
def evaluate(model, loader, device) -> dict:
    model.eval()
    img, lid, losses = [], [], []
    for batch in loader:
        out = model(batch["image"].to(device), batch["lidar"].to(device))
        losses.append(info_nce_loss(out["image_emb"], out["lidar_emb"], out["logit_scale"])["loss"].item())
        img.append(out["image_emb"])
        lid.append(out["lidar_emb"])
    image_emb, lidar_emb = torch.cat(img), torch.cat(lid)
    return {
        "val_loss": float(np.mean(losses)),
        **recall_at_k(image_emb, lidar_emb, k_values=(1, 5, 10)),
        "num_val": image_emb.size(0),
    }


def train(cfg: dict) -> dict:
    set_seed(cfg["data"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t, paths = cfg["train"], cfg["paths"]

    train_ds, val_ds, split = build_datasets(cfg)
    print(f"Device: {device} | train frames: {len(train_ds)} | val frames: {len(val_ds)}")
    print(f"Held-out scenes: {split['val_scenes']}")

    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=t["batch_size"], shuffle=True,
                              num_workers=t["num_workers"], pin_memory=pin, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=t["batch_size"], shuffle=False,
                            num_workers=t["num_workers"], pin_memory=pin)

    model = DualEncoder(**cfg["model"]).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"Trainable parameters: {sum(p.numel() for p in params):,}")
    optimizer = torch.optim.AdamW(params, lr=t["lr"], weight_decay=t["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t["num_epochs"])

    ckpt_dir = Path(paths["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    writer = make_writer(paths["log_dir"])

    best = {**evaluate(model, val_loader, device), "epoch": 0}
    print(f"Epoch  0 (untrained) | R@1={best['recall@1']:.3f} R@5={best['recall@5']:.3f} "
          f"(chance R@5={best['chance@5']:.3f})")
    step = 0
    for epoch in range(1, t["num_epochs"] + 1):
        model.train()
        losses = []
        for batch in train_loader:
            out = model(batch["image"].to(device), batch["lidar"].to(device))
            loss = info_nce_loss(out["image_emb"], out["lidar_emb"], out["logit_scale"])["loss"]
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=t["grad_clip"])
            optimizer.step()
            losses.append(loss.item())
            writer.add_scalar("train/loss", loss.item(), step)
            step += 1
        scheduler.step()

        val = evaluate(model, val_loader, device)
        for k, v in val.items():
            writer.add_scalar(f"val/{k}", v, epoch)
        print(f"Epoch {epoch:2d} | train_loss={np.mean(losses):.4f} val_loss={val['val_loss']:.4f} "
              f"R@1={val['recall@1']:.3f} R@5={val['recall@5']:.3f} R@10={val['recall@10']:.3f}")

        if val["recall@5"] > best["recall@5"]:
            best = {**val, "epoch": epoch}
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "metrics": val,
                "config": cfg,
                "val_scenes": split["val_scenes"],
            }, ckpt_dir / "best.pt")

    writer.close()
    report = Path(paths["reports"]) / "train_metrics.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps({**best, "val_scenes": split["val_scenes"]}, indent=2))
    print(f"Best: {best}\nSaved metrics to {report}")
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(parser)
    args = parser.parse_args()
    train(load_config(args.config, args.overrides))


if __name__ == "__main__":
    main()

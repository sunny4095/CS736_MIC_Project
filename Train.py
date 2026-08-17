"""
train.py  –  Pix2Pix GAN for Retinal Blood Vessel Segmentation
----------------------------------------------------------------
Usage:
    python train.py
    python train.py --epochs 200 --batch_size 4 --lr 2e-4 --data_dir retinal_dataset_processed
"""

import argparse
import os
import time

import torch
from torch import optim
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from dataset import RetinalDataset
from models import (
    ConditionalDiscriminator,
    UnetGenerator,
    GeneratorLoss,
    DiscriminatorLoss,
    initialize_weights,
    Logger,
)


# ─────────────────────────── CLI ────────────────────────────
def get_args():
    p = argparse.ArgumentParser(description="Pix2Pix – Retinal Vessel Segmentation")
    p.add_argument("--data_dir",    type=str,   default="retinal_dataset_processed")
    p.add_argument("--save_dir",    type=str,   default="checkpoints")
    p.add_argument("--log_dir",     type=str,   default="runs")
    p.add_argument("--epochs",      type=int,   default=200)
    p.add_argument("--batch_size",  type=int,   default=2)
    p.add_argument("--lr",          type=float, default=2e-4)
    p.add_argument("--beta1",       type=float, default=0.5)
    p.add_argument("--beta2",       type=float, default=0.999)
    p.add_argument("--image_size",  type=int,   default=512)
    p.add_argument("--val_split",   type=float, default=0.1,
                   help="Fraction of data used for validation")
    p.add_argument("--save_every",  type=int,   default=25,
                   help="Save a checkpoint every N epochs")
    p.add_argument("--resume",      type=str,   default=None,
                   help="Path to a checkpoint directory to resume from")
    p.add_argument("--num_workers", type=int,   default=2)
    return p.parse_args()


# ────────────────────────── helpers ─────────────────────────
def save_checkpoint(save_dir, epoch, gen, disc, opt_g, opt_d, best=False):
    os.makedirs(save_dir, exist_ok=True)
    tag = "best" if best else f"epoch_{epoch:04d}"
    path = os.path.join(save_dir, f"checkpoint_{tag}.pt")
    torch.save(
        {
            "epoch": epoch,
            "generator_state_dict":     gen.state_dict(),
            "discriminator_state_dict": disc.state_dict(),
            "opt_g_state_dict":         opt_g.state_dict(),
            "opt_d_state_dict":         opt_d.state_dict(),
        },
        path,
    )
    print(f"  [✓] Checkpoint saved → {path}")
    return path


def load_checkpoint(path, gen, disc, opt_g, opt_d, device):
    ckpt = torch.load(path, map_location=device)
    gen.load_state_dict(ckpt["generator_state_dict"])
    disc.load_state_dict(ckpt["discriminator_state_dict"])
    opt_g.load_state_dict(ckpt["opt_g_state_dict"])
    opt_d.load_state_dict(ckpt["opt_d_state_dict"])
    start_epoch = ckpt["epoch"] + 1
    print(f"  [✓] Resumed from epoch {ckpt['epoch']}")
    return start_epoch


# ─────────────────────────── main ───────────────────────────
def main():
    args = get_args()

    # ── device ──────────────────────────────────────────────
    device = torch.device(
        "cuda" if torch.cuda.is_available() else
        "mps"  if torch.backends.mps.is_available() else
        "cpu"
    )
    print(f"\n{'='*55}")
    print(f"  Pix2Pix  |  Retinal Vessel Segmentation")
    print(f"  Device   : {device}")
    print(f"  Epochs   : {args.epochs}")
    print(f"  Batch    : {args.batch_size}")
    print(f"  LR       : {args.lr}")
    print(f"{'='*55}\n")

    # ── dataset & loaders ───────────────────────────────────
    full_dataset = RetinalDataset(
        root=args.data_dir,
        image_size=args.image_size,
        augment=True,
    )
    n_val   = max(1, int(len(full_dataset) * args.val_split))
    n_train = len(full_dataset) - n_val
    train_ds, val_ds = random_split(
        full_dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(42)
    )
    # Turn off augmentation for validation split
    val_ds.dataset.augment = False

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda")
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda")
    )
    print(f"  Train samples : {n_train}  |  Val samples : {n_val}")

    # ── models ──────────────────────────────────────────────
    gen  = UnetGenerator().to(device)
    disc = ConditionalDiscriminator().to(device)
    gen.apply(initialize_weights)
    disc.apply(initialize_weights)

    # ── losses & optimizers ─────────────────────────────────
    criterion_g = GeneratorLoss(alpha=100).to(device)
    criterion_d = DiscriminatorLoss().to(device)

    opt_g = optim.Adam(gen.parameters(),  lr=args.lr, betas=(args.beta1, args.beta2))
    opt_d = optim.Adam(disc.parameters(), lr=args.lr, betas=(args.beta1, args.beta2))

    # Cosine annealing schedulers
    scheduler_g = optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.epochs, eta_min=1e-6)
    scheduler_d = optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=args.epochs, eta_min=1e-6)

    # ── logger ──────────────────────────────────────────────
    logger = Logger(exp_name=args.log_dir, filename="pix2pix_retinal")

    # ── optional resume ─────────────────────────────────────
    start_epoch = 1
    if args.resume:
        # find latest checkpoint
        ckpts = sorted(f for f in os.listdir(args.resume) if f.endswith(".pt") and "best" not in f)
        if ckpts:
            latest = os.path.join(args.resume, ckpts[-1])
            start_epoch = load_checkpoint(latest, gen, disc, opt_g, opt_d, device)

    # ── training loop ───────────────────────────────────────
    best_val_g = float("inf")

    for epoch in range(start_epoch, args.epochs + 1):
        gen.train();  disc.train()

        # ── train ──────────────────────────────────────────
        train_g_loss = 0.0
        train_d_loss = 0.0

        pbar = tqdm(
            train_loader,
            desc=f"Epoch {epoch:>4}/{args.epochs} [train]",
            unit="batch",
            leave=True,
            dynamic_ncols=True,
        )

        for img, mask, _ in pbar:
            img  = img.to(device)
            mask = mask.to(device)

            # ─ Generator ─
            fake = gen(img)

            fake_pred = disc(fake, img)
            g_loss    = criterion_g(fake, mask, fake_pred)

            opt_g.zero_grad()
            g_loss.backward()
            opt_g.step()

            # ─ Discriminator ─
            fake_detached = fake.detach()
            fake_pred_d   = disc(fake_detached, img)
            real_pred_d   = disc(mask,          img)
            d_loss        = criterion_d(fake_pred_d, real_pred_d)

            opt_d.zero_grad()
            d_loss.backward()
            opt_d.step()

            train_g_loss += g_loss.item()
            train_d_loss += d_loss.item()

            pbar.set_postfix(
                G=f"{g_loss.item():.4f}",
                D=f"{d_loss.item():.4f}",
            )

        avg_train_g = train_g_loss / len(train_loader)
        avg_train_d = train_d_loss / len(train_loader)

        # ── validation ─────────────────────────────────────
        gen.eval();  disc.eval()
        val_g_loss = 0.0
        val_d_loss = 0.0

        with torch.no_grad():
            vbar = tqdm(
                val_loader,
                desc=f"Epoch {epoch:>4}/{args.epochs} [val  ]",
                unit="batch",
                leave=False,
                dynamic_ncols=True,
            )
            for img, mask, _ in vbar:
                img  = img.to(device)
                mask = mask.to(device)

                fake      = gen(img)
                fake_pred = disc(fake, img)
                real_pred = disc(mask, img)

                g_loss = criterion_g(fake, mask, fake_pred)
                d_loss = criterion_d(fake_pred, real_pred)

                val_g_loss += g_loss.item()
                val_d_loss += d_loss.item()
                vbar.set_postfix(G=f"{g_loss.item():.4f}", D=f"{d_loss.item():.4f}")

        avg_val_g = val_g_loss / len(val_loader)
        avg_val_d = val_d_loss / len(val_loader)

        # ── schedulers ─────────────────────────────────────
        scheduler_g.step()
        scheduler_d.step()

        # ── logging ────────────────────────────────────────
        logger.add_scalar("train/g_loss", avg_train_g, epoch)
        logger.add_scalar("train/d_loss", avg_train_d, epoch)
        logger.add_scalar("val/g_loss",   avg_val_g,   epoch)
        logger.add_scalar("val/d_loss",   avg_val_d,   epoch)

        print(
            f"  Epoch {epoch:>4}/{args.epochs} │ "
            f"Train G: {avg_train_g:.4f}  D: {avg_train_d:.4f} │ "
            f"Val G: {avg_val_g:.4f}  D: {avg_val_d:.4f}"
        )

        # ── save best ──────────────────────────────────────
        if avg_val_g < best_val_g:
            best_val_g = avg_val_g
            save_checkpoint(args.save_dir, epoch, gen, disc, opt_g, opt_d, best=True)

        # ── periodic checkpoint ────────────────────────────
        if epoch % args.save_every == 0:
            save_checkpoint(args.save_dir, epoch, gen, disc, opt_g, opt_d)

    # ── final save ──────────────────────────────────────────
    save_checkpoint(args.save_dir, args.epochs, gen, disc, opt_g, opt_d)
    logger.save_weights(gen.state_dict(),  model_name="generator_final")
    logger.save_weights(disc.state_dict(), model_name="discriminator_final")
    logger.close()

    print(f"\n{'='*55}")
    print(f"  Training complete!  Best Val G-loss: {best_val_g:.4f}")
    print(f"  Checkpoints → {args.save_dir}/")
    print(f"  Logs        → {args.log_dir}/")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    main()
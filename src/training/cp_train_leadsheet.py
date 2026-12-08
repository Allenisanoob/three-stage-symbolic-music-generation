"""
cp_train_leadsheet.py
階段一「模型零」(專職作曲家 / Lead Sheet Generator) 訓練腳本：
- 專門針對 [Bar] -> [Chord] -> [Melody] 序列進行自迴歸訓練
- 學習和弦進行 (Chord Progression) 與旋律線條 (Melody Contour)
- 權重自動儲存至 HW2_redo/checkpoints_leadsheet/
- 採用 RTX 5060 自動混合精度 (AMP FP16) 加速
"""

import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

import time
import json
import math
import random
import pathlib
import argparse
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from cp_dataset import CPMusicDataset, cp_collate_fn
from cp_model import CPMusicTransformer

try:
    from transformers import get_cosine_schedule_with_warmup
except ImportError:
    raise ImportError("未檢測到 transformers 套件！請先執行: pip install transformers")

def parse_args():
    parser = argparse.ArgumentParser(description="Train Lead Sheet Generator (Model 0).")
    
    parser.add_argument("--data_path", type=str, default="", help="Path to cp_sequences_leadsheet.npz")
    parser.add_argument("--vocab_path", type=str, default="", help="Path to cp_vocab.json")
    parser.add_argument("--checkpoint_dir", type=str, default="", help="Directory to save checkpoints. Default: HW2_redo/checkpoints_leadsheet")
    
    parser.add_argument("--val_ratio", type=float, default=0.1, help="Validation set ratio (0.1 = 9:1 split)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for train/val split")

    parser.add_argument("--d_model", type=int, default=512, help="Transformer hidden embedding dimension")
    parser.add_argument("--n_layer", type=int, default=8, help="Number of Transformer decoder layers")
    parser.add_argument("--n_head", type=int, default=8, help="Number of Attention heads")
    parser.add_argument("--max_seq_len", type=int, default=1024, help="Context window sequence length")
    parser.add_argument("--stride", type=int, default=512, help="Sliding window stride for dataset")
    parser.add_argument("--dropout", type=float, default=0.2, help="Dropout probability")
    parser.add_argument("--label_smoothing", type=float, default=0.1, help="Label smoothing epsilon")

    parser.add_argument("--epochs", type=int, default=30, help="Total number of training epochs")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size per GPU")
    parser.add_argument("--grad_accum_steps", type=int, default=2, help="Gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=5e-4, help="Peak learning rate")
    parser.add_argument("--weight_decay", type=float, default=0.05, help="Weight decay / L2 Regularization")
    parser.add_argument("--warmup_ratio", type=float, default=0.05, help="Warmup steps ratio")
    parser.add_argument("--save_every", type=int, default=2, help="Save periodic checkpoint every N epochs")
    parser.add_argument("--use_amp", action="store_true", default=True, help="Use Automatic Mixed Precision (FP16)")
    parser.add_argument("--no_resume", action="store_true", help="Start training from scratch without resuming")

    return parser.parse_args()

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def evaluate(model, dataloader, device):
    model.eval()
    total_val_loss = 0.0
    val_sub_losses = {dim: 0.0 for dim in model.dim_names}
    num_batches = 0

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs["loss"]
                sub_losses = outputs["sub_losses"]

            total_val_loss += loss.item()
            for dim, sub_loss in sub_losses.items():
                val_sub_losses[dim] += sub_loss.item()
            num_batches += 1

    avg_val_loss = total_val_loss / max(1, num_batches)
    avg_sub_losses = {dim: val_sub_losses[dim] / max(1, num_batches) for dim in model.dim_names}
    return avg_val_loss, avg_sub_losses

def main():
    args = parse_args()
    set_seed(args.seed)

    print("=" * 65)
    print(" [階段一：模型零 (專職作曲家 / Lead Sheet Generator) 訓練開始]")
    print("=" * 65)

    data_path = pathlib.Path(args.data_path) if args.data_path else SCRIPT_DIR / "data_leadsheet" / "cp_sequences_leadsheet.npz"
    vocab_path = pathlib.Path(args.vocab_path) if args.vocab_path else SCRIPT_DIR / "data_leadsheet" / "cp_vocab.json"
    ckpt_dir = pathlib.Path(args.checkpoint_dir) if args.checkpoint_dir else SCRIPT_DIR / "checkpoints_leadsheet"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if not data_path.exists():
        raise FileNotFoundError(f"找不到資料集檔案: {data_path}，請先執行 cp_tokenization_leadsheet.py！")
    if not vocab_path.exists():
        raise FileNotFoundError(f"找不到詞彙表檔案: {vocab_path}！")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用硬體裝置: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab = json.load(f)
    vocab_sizes = {dim: len(tokens) for dim, tokens in vocab.items()}

    # 建立 Dataset 與 DataLoader
    train_dataset = CPMusicDataset(
        data_path=str(data_path),
        vocab_path=str(vocab_path),
        split="train",
        val_ratio=args.val_ratio,
        seed=args.seed,
        max_seq_len=args.max_seq_len,
        stride=args.stride
    )
    val_dataset = CPMusicDataset(
        data_path=str(data_path),
        vocab_path=str(vocab_path),
        split="val",
        val_ratio=args.val_ratio,
        seed=args.seed,
        max_seq_len=args.max_seq_len,
        stride=args.stride
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=cp_collate_fn,
        num_workers=0,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=cp_collate_fn,
        num_workers=0,
        pin_memory=True
    )

    print(f"Train Chunks: {len(train_dataset)} | Val Chunks: {len(val_dataset)}")
    print(f"有效 Batch Size: {args.batch_size * args.grad_accum_steps}")

    # 初始化模型
    model = CPMusicTransformer(
        vocab_sizes=vocab_sizes,
        d_model=args.d_model,
        n_layer=args.n_layer,
        n_head=args.n_head,
        max_seq_len=args.max_seq_len,
        dropout=args.dropout,
        label_smoothing=args.label_smoothing
    )
    model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型架構: CPMusicTransformer (Layers: {args.n_layer}, Heads: {args.n_head}, Hidden: {args.d_model})")
    print(f"模型總參數量: {total_params / 1e6:.2f} M")

    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if any(nd in name for nd in ["bias", "LayerNorm.weight", "embed_layer_norm"]):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    optimizer_grouped_parameters = [
        {"params": decay_params, "weight_decay": args.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]

    optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=args.lr, betas=(0.9, 0.95))

    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum_steps)
    total_training_steps = steps_per_epoch * args.epochs
    warmup_steps = int(total_training_steps * args.warmup_ratio)

    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_training_steps
    )

    scaler = torch.amp.GradScaler('cuda', enabled=args.use_amp and (device.type == 'cuda'))

    start_epoch = 1
    best_val_loss = float("inf")
    global_step = 0

    log_csv = ckpt_dir / "training_log.csv"
    if not log_csv.exists():
        with open(log_csv, "w", encoding="utf-8") as f:
            f.write("epoch,train_loss,val_loss,lr,time_seconds\n")

    print("\n" + "=" * 65)
    print(" [開始訓練模型零 (Lead Sheet Generator)]")
    print("=" * 65)

    for epoch in range(start_epoch, args.epochs + 1):
        epoch_start_time = time.time()
        model.train()
        total_train_loss = 0.0
        train_batches = 0
        optimizer.zero_grad()

        pbar = tqdm(train_loader, desc=f"Epoch {epoch:02d}/{args.epochs:02d} [Train]", leave=False)
        for step, batch in enumerate(pbar):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with torch.amp.autocast('cuda', enabled=args.use_amp and (device.type == 'cuda')):
                outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs["loss"]
                loss = loss / args.grad_accum_steps

            scaler.scale(loss).backward()
            total_train_loss += loss.item() * args.grad_accum_steps
            train_batches += 1

            if (step + 1) % args.grad_accum_steps == 0 or (step + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()
                global_step += 1

            cur_lr = scheduler.get_last_lr()[0]
            pbar.set_postfix({"loss": f"{total_train_loss / max(1, train_batches):.4f}", "lr": f"{cur_lr:.2e}"})

        avg_train_loss = total_train_loss / max(1, train_batches)
        avg_val_loss, val_sub = evaluate(model, val_loader, device)
        epoch_time = time.time() - epoch_start_time

        print(f"Epoch {epoch:02d}/{args.epochs:02d} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Time: {epoch_time:.1f}s")
        print(f"  --> Sub-losses: Track: {val_sub['Track_Type']:.3f} | Pos: {val_sub['Position']:.3f} | Pitch: {val_sub['Pitch']:.3f} | Dur: {val_sub['Duration']:.3f} | Vel: {val_sub['Velocity']:.3f} | Chord: {val_sub['Chord']:.3f}")

        with open(log_csv, "a", encoding="utf-8") as f:
            f.write(f"{epoch},{avg_train_loss:.4f},{avg_val_loss:.4f},{cur_lr:.6e},{epoch_time:.2f}\n")

        checkpoint_state = {
            "epoch": epoch,
            "global_step": global_step,
            "best_val_loss": best_val_loss,
            "train_loss": avg_train_loss,
            "val_loss": avg_val_loss,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "vocab_sizes": vocab_sizes,
            "vocab": vocab,
            "config": {
                "d_model": args.d_model,
                "n_layer": args.n_layer,
                "n_head": args.n_head,
                "max_seq_len": args.max_seq_len,
                "dropout": args.dropout,
                "label_smoothing": args.label_smoothing
            }
        }

        # 儲存最新存檔
        torch.save(checkpoint_state, ckpt_dir / "latest_checkpoint.pt")

        # 儲存最佳存檔
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            checkpoint_state["best_val_loss"] = best_val_loss
            torch.save(checkpoint_state, ckpt_dir / "best_checkpoint.pt")
            print(f"  * 發現更低 Val Loss: {best_val_loss:.4f}！已更新 best_checkpoint.pt")

        # 定期存檔
        if epoch % args.save_every == 0 or epoch == args.epochs:
            periodic_path = ckpt_dir / f"checkpoint_epoch_{epoch:03d}.pt"
            torch.save(checkpoint_state, periodic_path)

    print("\n" + "=" * 65)
    print(f" [訓練完成] 最佳 Val Loss: {best_val_loss:.4f}")
    print(f" 權重存檔位於: {ckpt_dir}")
    print("=" * 65)

if __name__ == "__main__":
    main()

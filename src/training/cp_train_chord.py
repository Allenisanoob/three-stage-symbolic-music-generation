"""
cp_train_chord.py
三階段架構 - 階段一「和弦小模型 (Chord Generator)」訓練腳本：
- 專門針對 [Type, Position, Duration, Chord] 序列進行自迴歸訓練
- 採用微縮 GPT-2 架構 (n_layer=4, n_embd=128, n_head=4)
- 大 Batch Size (預設 64)，配合 Early Stopping 杜絕 Overfitting
- 儲存最佳模型至 HW2_redo/checkpoints_chord/best_checkpoint.pt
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
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from cp_dataset_chord import CPChordDataset, cp_chord_collate_fn
from cp_model_chord import CPChordTransformer

try:
    from transformers import get_cosine_schedule_with_warmup
except ImportError:
    raise ImportError("未檢測到 transformers 套件！請先執行: pip install transformers")

def parse_args():
    parser = argparse.ArgumentParser(description="Train Miniaturized GPT-2 Chord Generator (Stage 1).")
    
    parser.add_argument("--data_path", type=str, default="", help="Path to cp_sequences_chord.npz")
    parser.add_argument("--vocab_path", type=str, default="", help="Path to cp_vocab_chord.json")
    parser.add_argument("--checkpoint_dir", type=str, default="", help="Directory to save checkpoints. Default: HW2_redo/checkpoints_chord")
    
    parser.add_argument("--val_ratio", type=float, default=0.1, help="Validation ratio (0.1 = 9:1 split)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")

    # 微縮 GPT-2 模型架構 (規格: 4層, 128維, 4頭)
    parser.add_argument("--d_model", type=int, default=128, help="Embedding dimension (預設: 128)")
    parser.add_argument("--n_layer", type=int, default=4, help="Transformer layers (預設: 4)")
    parser.add_argument("--n_head", type=int, default=4, help="Attention heads (預設: 4)")
    parser.add_argument("--max_seq_len", type=int, default=512, help="Context window length (預設: 512)")
    parser.add_argument("--dropout", type=float, default=0.1, help="Dropout probability (預設: 0.1)")
    parser.add_argument("--label_smoothing", type=float, default=0.1, help="Label smoothing (預設: 0.1)")

    # 訓練與 Early Stopping 配置
    parser.add_argument("--epochs", type=int, default=40, help="Max training epochs (預設: 40)")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size (預設: 64)")
    parser.add_argument("--lr", type=float, default=1e-3, help="Peak learning rate (預設: 1e-3)")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="Weight decay L2 regularization")
    parser.add_argument("--warmup_ratio", type=float, default=0.05, help="Warmup ratio")
    parser.add_argument("--patience", type=int, default=6, help="Early stopping patience (epochs)")
    parser.add_argument("--use_amp", action="store_true", default=True, help="Use Automatic Mixed Precision (FP16)")
    parser.add_argument("--resume", type=str, default="", help="Checkpoint to resume from (e.g. checkpoints_chord/best_checkpoint.pt)")
    parser.add_argument("--no_early_stopping", action="store_true", help="Disable early stopping, train until full epochs")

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

            out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = out["loss"]

            if not torch.isnan(loss):
                total_val_loss += loss.item()
                for dim, sl in out["sub_losses"].items():
                    val_sub_losses[dim] += sl
                num_batches += 1

    avg_loss = total_val_loss / max(1, num_batches)
    avg_sub_losses = {dim: val_sub_losses[dim] / max(1, num_batches) for dim in model.dim_names}
    return avg_loss, avg_sub_losses

def main():
    args = parse_args()
    set_seed(args.seed)

    # 1. 路徑確認
    data_path = pathlib.Path(args.data_path) if args.data_path else SCRIPT_DIR / "data_chord" / "cp_sequences_chord.npz"
    vocab_path = pathlib.Path(args.vocab_path) if args.vocab_path else SCRIPT_DIR / "data_chord" / "cp_vocab_chord.json"
    ckpt_dir = pathlib.Path(args.checkpoint_dir) if args.checkpoint_dir else SCRIPT_DIR / "checkpoints_chord"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if not data_path.exists():
        raise FileNotFoundError(f"找不到資料集檔案: {data_path}，請先執行 python cp_tokenization_chord.py 進行資料前處理！")
    if not vocab_path.exists():
        raise FileNotFoundError(f"找不到詞彙表檔案: {vocab_path}")

    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab = json.load(f)
    vocab_sizes = {dim: len(vocab[dim]) for dim in ["Type", "Position", "Duration", "Chord"]}

    # 2. 裝置設定
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 70)
    print(" [三階段架構 - 階段一：和弦小模型 (Chord Generator) 訓練]")
    print(f" 運算裝置: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print(f" 資料路徑: {data_path}")
    print(f" 模型規格: n_layer={args.n_layer}, n_embd={args.d_model}, n_head={args.n_head}, max_seq_len={args.max_seq_len}")
    print(f" 訓練規模: Batch Size={args.batch_size}, Max Epochs={args.epochs}, Early Stopping Patience={args.patience}")
    print(f" 詞彙量: {vocab_sizes}")
    print("=" * 70)

    # 3. 資料載入與分割
    dataset = CPChordDataset(data_path, max_seq_len=args.max_seq_len)
    val_size = int(len(dataset) * args.val_ratio)
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size], generator=torch.Generator().manual_seed(args.seed))

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=cp_chord_collate_fn,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=cp_chord_collate_fn,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    print(f" 資料集分割: 訓練集 {len(train_ds):,} 條序列 | 驗證集 {len(val_ds):,} 條序列")

    # 4. 初始化微縮 GPT-2 模型
    model = CPChordTransformer(
        vocab_sizes=vocab_sizes,
        d_model=args.d_model,
        n_layer=args.n_layer,
        n_head=args.n_head,
        max_seq_len=args.max_seq_len,
        dropout=args.dropout,
        label_smoothing=args.label_smoothing
    ).to(device)

    start_epoch = 1
    best_val_loss = float("inf")

    if args.resume:
        resume_path = pathlib.Path(args.resume)
        if not resume_path.is_absolute():
            resume_path = PROJECT_ROOT / args.resume if (PROJECT_ROOT / args.resume).exists() else SCRIPT_DIR / args.resume
        print(f" 正在載入 Checkpoint 恢復訓練: {resume_path}")
        ckpt = torch.load(resume_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        start_epoch = ckpt.get("epoch", 0) + 1
        best_val_loss = ckpt.get("val_loss", float("inf"))
        print(f" 成功載入！將從 Epoch {start_epoch} 繼續訓練至 Epoch {args.epochs}")

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f" 模型可訓練參數量: {total_params:,} (~{total_params / 1e6:.2f}M 參數，極致微型！)")

    # 5. 優化器與調度器
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.999)
    )

    remaining_epochs = max(1, args.epochs - start_epoch + 1)
    total_train_steps = len(train_loader) * remaining_epochs
    warmup_steps = int(total_train_steps * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_train_steps
    )
    scaler = torch.amp.GradScaler('cuda', enabled=(args.use_amp and torch.cuda.is_available()))

    # 6. 訓練迴圈
    patience_counter = 0

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        start_time = time.time()

        pbar = tqdm(train_loader, desc=f"Epoch {epoch:02d}/{args.epochs:02d}")
        for batch in pbar:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()

            with torch.amp.autocast('cuda', enabled=(args.use_amp and torch.cuda.is_available())):
                out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = out["loss"]

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            scale_after = scaler.get_scale()
            if scale_before <= scale_after:
                scheduler.step()

            epoch_loss += loss.item()
            pbar.set_postfix({"train_loss": f"{loss.item():.4f}", "lr": f"{scheduler.get_last_lr()[0]:.2e}"})

        train_loss = epoch_loss / len(train_loader)
        val_loss, sub_losses = evaluate(model, val_loader, device)
        elapsed = time.time() - start_time

        sub_loss_str = " | ".join([f"{k}: {v:.2f}" for k, v in sub_losses.items()])
        print(f"\n--> Epoch {epoch:02d}/{args.epochs:02d} | 耗時: {elapsed:.1f}s | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        print(f"    屬性分項 Loss: [{sub_loss_str}]")

        # 判斷是否儲存 Checkpoint
        if not args.no_early_stopping:
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                best_ckpt_path = ckpt_dir / "best_checkpoint.pt"
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_loss,
                    "vocab_sizes": vocab_sizes,
                    "model_config": {
                        "d_model": args.d_model,
                        "n_layer": args.n_layer,
                        "n_head": args.n_head,
                        "max_seq_len": args.max_seq_len
                    }
                }, best_ckpt_path)
                print(f"    ★ 發現新的最佳 Val Loss: {val_loss:.4f}！已儲存 Checkpoint 至: {best_ckpt_path.name}")
            else:
                patience_counter += 1
                print(f"    - Val Loss 未改善 (Best: {best_val_loss:.4f}, Patience: {patience_counter}/{args.patience})")
                if patience_counter >= args.patience:
                    print(f"\n[Early Stopping 觸發] 驗證損失已連續 {args.patience} 個週期未下降，停止訓練以防過擬合！")
                    break
        else:
            # no_early_stopping 模式: 持續更新最新模型，且在最後一個 epoch 特別儲存
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                print(f"    ★ 目前最低 Val Loss: {val_loss:.4f}")

    if args.no_early_stopping or epoch == args.epochs:
        final_ckpt_path = ckpt_dir / "best_checkpoint.pt"
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": val_loss,
            "vocab_sizes": vocab_sizes,
            "model_config": {
                "d_model": args.d_model,
                "n_layer": args.n_layer,
                "n_head": args.n_head,
                "max_seq_len": args.max_seq_len
            }
        }, final_ckpt_path)
        # 同時儲存一份帶有 epoch 標記的備份
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "val_loss": val_loss,
            "vocab_sizes": vocab_sizes,
            "model_config": {
                "d_model": args.d_model,
                "n_layer": args.n_layer,
                "n_head": args.n_head,
                "max_seq_len": args.max_seq_len
            }
        }, ckpt_dir / f"checkpoint_epoch{epoch}.pt")
        print(f"\n[完成] 根據要求直接選用第 {epoch} 個 epoch 的結果儲存為: {final_ckpt_path.name}")

    print("\n" + "=" * 70)
    print(f" 和弦小模型訓練完成！最佳驗證損失: {best_val_loss:.4f}")
    print(f" Checkpoint 存放於: {ckpt_dir / 'best_checkpoint.pt'}")
    print("=" * 70)

if __name__ == "__main__":
    main()

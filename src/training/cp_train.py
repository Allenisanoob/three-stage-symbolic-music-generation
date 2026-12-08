"""
cp_train.py
Training Script for CPMusicTransformer with Enhanced Regularization (Dropout 0.2, Weight Decay 0.05, Label Smoothing 0.1).

Features:
- Full CUDA acceleration with Automatic Mixed Precision (AMP FP16) on RTX 5060
- Song-level Train/Val Split (9:1) with dual loss tracking (Train Loss & Val Loss)
- Strong Regularization against Overfitting:
    * Dropout: 0.2 across Embeddings, Residuals, and Attention
    * L2 Weight Decay: 0.05 in AdamW
    * Label Smoothing: 0.1 in Multi-task Cross-Entropy
- Resilient Checkpointing:
    * Saves to HW2_redo/checkpoints_reg/ by default (preserving baseline run in checkpoints/)
    * latest_checkpoint.pt (Saved every epoch & on Ctrl+C)
    * best_checkpoint.pt (Saved when val_loss achieves new minimum)
    * checkpoint_epoch_XXX.pt (Periodic history backups)
    * Automatic seamless resume from latest backup
"""

import os
import sys
import json
import time
import glob
import math
import pathlib
import argparse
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
    parser = argparse.ArgumentParser(description="Train CPMusicTransformer with Enhanced Regularization.")
    
    # 路徑相關設定 (預設儲存於 HW2_redo/checkpoints_reg，保留先前的 baseline)
    parser.add_argument("--data_path", type=str, default="", help="Path to cp_sequences.npz")
    parser.add_argument("--vocab_path", type=str, default="", help="Path to cp_vocab.json")
    parser.add_argument("--checkpoint_dir", type=str, default="", help="Directory to save checkpoints. Default: HW2_redo/checkpoints_reg")
    
    # 資料集切分
    parser.add_argument("--val_ratio", type=float, default=0.1, help="Validation set ratio (0.1 = 9:1 split)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for train/val split")

    # 模型架構超參數 (正則化升級：Dropout 0.2, Label Smoothing 0.1)
    parser.add_argument("--d_model", type=int, default=512, help="Transformer hidden embedding dimension")
    parser.add_argument("--n_layer", type=int, default=8, help="Number of Transformer decoder layers")
    parser.add_argument("--n_head", type=int, default=8, help="Number of Attention heads")
    parser.add_argument("--max_seq_len", type=int, default=1024, help="Context window sequence length")
    parser.add_argument("--stride", type=int, default=512, help="Sliding window stride for dataset")
    parser.add_argument("--dropout", type=float, default=0.2, help="Dropout probability (upgraded to 0.2)")
    parser.add_argument("--label_smoothing", type=float, default=0.1, help="Label smoothing epsilon (default: 0.1)")

    # 訓練超參數 (正則化升級：Weight Decay 0.05)
    parser.add_argument("--epochs", type=int, default=30, help="Total number of training epochs")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size per GPU")
    parser.add_argument("--grad_accum_steps", type=int, default=2, help="Gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=5e-4, help="Peak learning rate")
    parser.add_argument("--weight_decay", type=float, default=0.05, help="Weight decay / L2 Regularization (upgraded to 0.05)")
    parser.add_argument("--warmup_ratio", type=float, default=0.05, help="Warmup steps ratio")
    parser.add_argument("--save_every", type=int, default=2, help="Save periodic checkpoint every N epochs")
    parser.add_argument("--use_amp", action="store_true", default=True, help="Use Automatic Mixed Precision (FP16)")
    parser.add_argument("--no_resume", action="store_true", help="Start training from scratch without resuming")

    return parser.parse_args()

def find_latest_checkpoint(checkpoint_dir):
    """自動掃描 checkpoint 目錄尋找最新存檔"""
    if not os.path.exists(checkpoint_dir):
        return None
    
    latest_named = os.path.join(checkpoint_dir, "latest_checkpoint.pt")
    if os.path.exists(latest_named):
        return latest_named

    pt_files = glob.glob(os.path.join(checkpoint_dir, "checkpoint_epoch_*.pt"))
    if not pt_files:
        return None

    def get_epoch_num(path):
        base = os.path.basename(path)
        try:
            return int(base.replace("checkpoint_epoch_", "").replace(".pt", ""))
        except ValueError:
            return -1

    pt_files.sort(key=get_epoch_num)
    return pt_files[-1] if pt_files else None

def evaluate(model, val_loader, device, use_amp=True):
    """在驗證集上計算平均 Multi-task Loss"""
    model.eval()
    total_val_loss = 0.0
    dim_losses_acc = {dim: 0.0 for dim in model.dim_names}

    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            with torch.amp.autocast('cuda', enabled=(use_amp and device.type == "cuda")):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                loss = outputs["loss"]

            total_val_loss += loss.item()
            for dim, sub_l in outputs["sub_losses"].items():
                dim_losses_acc[dim] += sub_l.item()

    n = max(1, len(val_loader))
    avg_total = total_val_loss / n
    avg_dims = {dim: dim_losses_acc[dim] / n for dim in model.dim_names}
    return avg_total, avg_dims

def main():
    args = parse_args()

    # 1. 硬體與環境檢查
    print("=" * 60)
    print(" [1/5] 硬體與環境檢查 (CPMusicTransformer - Regularized)")
    print("=" * 60)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        gpu_count = torch.cuda.device_count()
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"CUDA 狀態: 可用 (Device: {device}, 數量: {gpu_count})")
        print(f"顯卡型號: {gpu_name}")
        print(f"顯示記憶體 (VRAM): {vram_gb:.2f} GB")
        print(f"混合精度 (AMP FP16): {'啟用' if args.use_amp else '停用'}")
    else:
        print("警告: 未檢測到可用的 CUDA GPU，將使用 CPU 進行訓練！")

    # 2. 自動鎖定檔案與輸出目錄 (預設輸出至 HW2_redo/checkpoints_reg)
    data_path = pathlib.Path(args.data_path) if args.data_path else SCRIPT_DIR / "data" / "cp_sequences.npz"
    vocab_path = pathlib.Path(args.vocab_path) if args.vocab_path else SCRIPT_DIR / "data" / "cp_vocab.json"
    checkpoint_dir = pathlib.Path(args.checkpoint_dir) if args.checkpoint_dir else SCRIPT_DIR / "checkpoints_reg"

    if not data_path.exists():
        alt_data = PROJECT_ROOT / "HW2_redo" / "data" / "cp_sequences.npz"
        alt_vocab = PROJECT_ROOT / "HW2_redo" / "data" / "cp_vocab.json"
        if alt_data.exists():
            data_path = alt_data
            vocab_path = alt_vocab

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_csv_path = checkpoint_dir / "training_log.csv"

    print(f"\n資料序列檔: {data_path}")
    print(f"詞彙表檔案: {vocab_path}")
    print(f"模型存檔目錄 (強化正則化版本): {checkpoint_dir}")
    print(f"正則化參數: Dropout={args.dropout}, Weight Decay={args.weight_decay}, Label Smoothing={args.label_smoothing}")

    # 3. 載入資料集 (9:1 歌曲級切分)
    print("\n" + "=" * 60)
    print(" [2/5] 載入 CP 音樂資料集 (Train/Val 9:1 分割)")
    print("=" * 60)
    train_dataset = CPMusicDataset(
        data_path=str(data_path),
        vocab_path=str(vocab_path),
        max_seq_len=args.max_seq_len,
        stride=args.stride,
        split="train",
        val_ratio=args.val_ratio,
        seed=args.seed
    )

    val_dataset = CPMusicDataset(
        data_path=str(data_path),
        vocab_path=str(vocab_path),
        max_seq_len=args.max_seq_len,
        stride=args.stride,
        split="val",
        val_ratio=args.val_ratio,
        seed=args.seed
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        collate_fn=lambda b: cp_collate_fn(b, max_seq_len=args.max_seq_len)
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        collate_fn=lambda b: cp_collate_fn(b, max_seq_len=args.max_seq_len)
    )

    vocab_sizes = train_dataset.vocab_sizes
    print(f"Train Chunks: {len(train_dataset)} | Val Chunks: {len(val_dataset)}")
    print(f"有效 Batch Size: {args.batch_size * args.grad_accum_steps} (實體 {args.batch_size} × 累積 {args.grad_accum_steps})")

    # 4. 初始化 CPMusicTransformer 模型 (注入加強正則化參數)
    print("\n" + "=" * 60)
    print(" [3/5] 初始化 CPMusicTransformer (從頭隨機初始化)")
    print("=" * 60)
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

    # 5. 優化器、排程器與 AMP Scaler (注入更高 L2 Weight Decay)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95)
    )

    total_steps = (len(train_loader) // args.grad_accum_steps) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )

    scaler = torch.amp.GradScaler('cuda', enabled=(args.use_amp and device.type == "cuda"))

    # 6. 自動搜尋備份 (Resume)
    start_epoch = 1
    global_step = 0
    best_val_loss = float("inf")

    if not args.no_resume:
        latest_ckpt = find_latest_checkpoint(checkpoint_dir)
        if latest_ckpt and os.path.exists(latest_ckpt):
            print("\n" + "=" * 60)
            print(f" [4/5] 偵測到已有備份存檔，準備接續訓練！")
            print(f" 讀取存檔: {latest_ckpt}")
            print("=" * 60)
            try:
                try:
                    checkpoint = torch.load(latest_ckpt, map_location=device, weights_only=False)
                except TypeError:
                    checkpoint = torch.load(latest_ckpt, map_location=device)

                model.load_state_dict(checkpoint["model_state_dict"])
                optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
                scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
                if "scaler_state_dict" in checkpoint and scaler.is_enabled():
                    scaler.load_state_dict(checkpoint["scaler_state_dict"])
                
                start_epoch = checkpoint["epoch"] + 1
                global_step = checkpoint.get("global_step", 0)
                best_val_loss = checkpoint.get("best_val_loss", float("inf"))
                print(f"成功恢復！將從 Epoch {start_epoch} 開始繼續訓練 (歷史最佳 Val Loss: {best_val_loss:.4f})")
            except Exception as e:
                print(f"[警告] 讀取存檔失敗: {e}，將從頭開始訓練。")
                start_epoch = 1
        else:
            print("\n" + "=" * 60)
            print(" [4/5] 未找到歷史存檔，將從頭開始訓練 (Epoch 1)")
            print("=" * 60)

    # 準備紀錄檔 header
    if not log_csv_path.exists():
        with open(log_csv_path, "w", encoding="utf-8") as f:
            f.write("epoch,train_loss,val_loss,lr,time_seconds\n")

    # 7. 開始正式訓練迴圈
    print("\n" + "=" * 60)
    print(f" [5/5] 開始訓練 (Epoch {start_epoch} -> {args.epochs})")
    print("=" * 60)

    def save_checkpoint(epoch, train_loss, val_loss, tag="latest"):
        save_dict = {
            "epoch": epoch,
            "global_step": global_step,
            "best_val_loss": best_val_loss,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict() if scaler.is_enabled() else {},
            "vocab_sizes": vocab_sizes,
            "vocab": train_dataset.vocab,
            "config": {
                "d_model": args.d_model,
                "n_layer": args.n_layer,
                "n_head": args.n_head,
                "max_seq_len": args.max_seq_len,
                "dropout": args.dropout,
                "label_smoothing": args.label_smoothing
            }
        }
        save_path = checkpoint_dir / f"{tag}_checkpoint.pt" if tag in ["latest", "best"] else checkpoint_dir / f"checkpoint_epoch_{epoch:03d}.pt"
        torch.save(save_dict, save_path)
        return save_path

    try:
        for epoch in range(start_epoch, args.epochs + 1):
            model.train()
            total_train_loss = 0.0
            epoch_start_time = time.time()
            optimizer.zero_grad(set_to_none=True)

            pbar = tqdm(train_loader, desc=f"Epoch {epoch:02d}/{args.epochs:02d} [Train]", dynamic_ncols=True)
            for step, batch in enumerate(pbar):
                input_ids = batch["input_ids"].to(device, non_blocking=True)
                attention_mask = batch["attention_mask"].to(device, non_blocking=True)
                labels = batch["labels"].to(device, non_blocking=True)

                with torch.amp.autocast('cuda', enabled=(args.use_amp and device.type == "cuda")):
                    outputs = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels
                    )
                    loss = outputs["loss"] / args.grad_accum_steps

                scaler.scale(loss).backward()
                total_train_loss += loss.item() * args.grad_accum_steps

                if (step + 1) % args.grad_accum_steps == 0 or (step + 1) == len(train_loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()
                    global_step += 1

                current_lr = scheduler.get_last_lr()[0]
                pbar.set_postfix({
                    "loss": f"{loss.item() * args.grad_accum_steps:.4f}",
                    "lr": f"{current_lr:.2e}"
                })

            avg_train_loss = total_train_loss / len(train_loader)

            # 驗證集評估
            print("  正在計算驗證集損失 (Evaluating Validation Set)...")
            avg_val_loss, val_dims = evaluate(model, val_loader, device, use_amp=args.use_amp)
            epoch_time = time.time() - epoch_start_time

            print(f"--> Epoch {epoch:02d} 完成 | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | 耗時: {epoch_time:.1f}s")
            print(f"    Val 子維度 Loss -> "
                  f"Track: {val_dims['Track_Type']:.3f} | "
                  f"Pos: {val_dims['Position']:.3f} | "
                  f"Pitch: {val_dims['Pitch']:.3f} | "
                  f"Dur: {val_dims['Duration']:.3f} | "
                  f"Vel: {val_dims['Velocity']:.3f} | "
                  f"Chord: {val_dims['Chord']:.3f}")

            # 記錄至 CSV
            with open(log_csv_path, "a", encoding="utf-8") as f:
                f.write(f"{epoch},{avg_train_loss:.4f},{avg_val_loss:.4f},{current_lr:.6e},{epoch_time:.2f}\n")

            # 更新最新的 latest_checkpoint.pt
            save_checkpoint(epoch, avg_train_loss, avg_val_loss, tag="latest")

            # 依據 Val Loss 是否創下新低保存 best_checkpoint.pt
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                best_path = save_checkpoint(epoch, avg_train_loss, avg_val_loss, tag="best")
                print(f"    [★] 創下最佳 Val Loss ({best_val_loss:.4f})，已存至 {best_path.name}")

            # 定期保存備份
            if epoch % args.save_every == 0 or epoch == args.epochs:
                periodic_path = save_checkpoint(epoch, avg_train_loss, avg_val_loss, tag=f"epoch_{epoch:03d}")
                print(f"    [Checkpoint] 定期備份已保存: {periodic_path.name}")

    except KeyboardInterrupt:
        print("\n" + "!" * 60)
        print("偵測到手動中斷信號 (Ctrl+C)！正在緊急保存目前的進度狀態至 HW2_redo/checkpoints_reg...")
        print("!" * 60)
        save_checkpoint(epoch, avg_train_loss if 'avg_train_loss' in locals() else 0.0,
                        avg_val_loss if 'avg_val_loss' in locals() else 0.0, tag="latest")
        print("最新進度已安全存入 latest_checkpoint.pt。下次重新啟動指令將自動接續！")
        return

    print("\n" + "=" * 60)
    print(" [5/5] 恭喜！強化正則化訓練流程已全部順利完成！")
    print(f" 最佳模型權重保存在: {checkpoint_dir / 'best_checkpoint.pt'}")
    print(f" 訓練日誌已保存在: {log_csv_path}")
    print("=" * 60)

if __name__ == "__main__":
    main()

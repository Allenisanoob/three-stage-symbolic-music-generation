"""
cp_generate.py
Unified Generation Engine for Compound Word (CP) Music Transformer:
- Basic Task A: Unconditional Generation (20 pieces x 32 bars) + MusDr Metrics (H1, H4, GS)
- Basic Task B: Prompt Continuation (3 prompts x 3 configs x 32 bars = 9 pieces)
- Bonus Task: Melody-to-Accompaniment Generation (10 prompts x 16 bars) + Forced Forcing + CA/OA Metrics
"""

import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

import csv
import glob
import json
import math
import bisect
import pathlib
import argparse
import numpy as np
import pretty_midi
import torch
import torch.nn.functional as F

from cp_model import CPMusicTransformer, GPT2Config
from side_utils_mod import (
    get_bars_crop,
    get_pitch_histogram,
    compute_histogram_entropy,
    get_onset_xor_distance
)

def compute_piece_pitch_entropy(piece_ev_seq, window_size, bar_ev_id, pitch_evs):
    if len(piece_ev_seq) > 0 and piece_ev_seq[-1] == bar_ev_id:
        piece_ev_seq = piece_ev_seq[:-1]
    n_bars = piece_ev_seq.count(bar_ev_id)
    if window_size > n_bars:
        window_size = n_bars
    pitch_ents = []
    for st_bar in range(0, n_bars - window_size + 1):
        seg_ev_seq = get_bars_crop(piece_ev_seq, st_bar, st_bar + window_size - 1, bar_ev_id)
        pitch_hist = get_pitch_histogram(seg_ev_seq, pitch_evs=pitch_evs)
        if pitch_hist is None:
            continue
        pitch_ents.append(compute_histogram_entropy(pitch_hist))
    return float(np.mean(pitch_ents)) if pitch_ents else np.nan

def compute_piece_groove_similarity(piece_ev_seq, bar_ev_id, pos_evs, pitch_evs, max_pairs=1000):
    import itertools, random
    if len(piece_ev_seq) > 0 and piece_ev_seq[-1] == bar_ev_id:
        piece_ev_seq = piece_ev_seq[:-1]
    n_bars = piece_ev_seq.count(bar_ev_id)
    bar_seqs = [get_bars_crop(piece_ev_seq, b, b, bar_ev_id) for b in range(n_bars)]
    pairs = list(itertools.combinations(range(n_bars), 2))
    if len(pairs) > max_pairs:
        pairs = random.sample(pairs, max_pairs)
    grv_sims = []
    for p in pairs:
        dist = get_onset_xor_distance(bar_seqs[p[0]], bar_seqs[p[1]], bar_ev_id, pos_evs, pitch_evs=pitch_evs)
        grv_sims.append(1.0 - dist)
    return float(np.mean(grv_sims)) if grv_sims else np.nan

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

# =========================================================================
# 1. Checkpoint & Model Loading
# =========================================================================

def resolve_checkpoint(ckpt_arg, default_dir="checkpoints_reg"):
    # 1. 直接路徑檢查
    p = pathlib.Path(ckpt_arg)
    if p.exists() and p.is_file():
        return p

    p_script = SCRIPT_DIR / ckpt_arg
    if p_script.exists() and p_script.is_file():
        return p_script

    # 2. 處理包含目錄前綴的格式 (例如 checkpoints/best, checkpoints/epoch_020)
    if "/" in ckpt_arg or "\\" in ckpt_arg:
        norm = ckpt_arg.replace("\\", "/")
        parts = norm.split("/")
        folder = parts[0]
        name = parts[-1]
        ckpt_dir = SCRIPT_DIR / folder
        if name in ["best", "latest"]:
            cand = ckpt_dir / f"{name}_checkpoint.pt"
        elif name.startswith("epoch_"):
            cand = ckpt_dir / f"checkpoint_{name}.pt"
        elif name.isdigit():
            cand = ckpt_dir / f"checkpoint_epoch_{int(name):03d}.pt"
        else:
            if not name.endswith(".pt"):
                name += ".pt"
            cand = ckpt_dir / name
        if cand.exists():
            return cand

    # 3. 一般目錄解析
    ckpt_dir = SCRIPT_DIR / default_dir
    if not ckpt_dir.exists():
        ckpt_dir = SCRIPT_DIR / "checkpoints"

    target_name = ckpt_arg
    if target_name in ["best", "latest"]:
        target_file = ckpt_dir / f"{target_name}_checkpoint.pt"
    elif target_name.startswith("epoch_"):
        target_file = ckpt_dir / f"checkpoint_{target_name}.pt"
    elif target_name.isdigit():
        target_file = ckpt_dir / f"checkpoint_epoch_{int(target_name):03d}.pt"
    else:
        if not target_name.endswith(".pt"):
            target_name += ".pt"
        target_file = ckpt_dir / target_name

    if target_file.exists():
        return target_file

    available = [f.name for f in ckpt_dir.glob("*.pt")]
    raise FileNotFoundError(f"找不到指定的 Checkpoint: {ckpt_arg}\n目錄 {ckpt_dir} 內現有的 Checkpoints:\n  " + "\n  ".join(available))

def load_model_and_vocab(ckpt_path, device):
    print(f"正在載入模型 Checkpoint: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)

    vocab = checkpoint.get("vocab")
    if vocab is None:
        vocab_path = SCRIPT_DIR / "data" / "cp_vocab.json"
        with open(vocab_path, "r", encoding="utf-8") as f:
            vocab = json.load(f)

    vocab_sizes = checkpoint.get("vocab_sizes")
    if vocab_sizes is None:
        vocab_sizes = {dim: len(v) for dim, v in vocab.items()}

    cfg = checkpoint.get("config", {})
    if hasattr(cfg, "to_dict"):
        cfg = cfg.to_dict()
    elif not isinstance(cfg, dict):
        cfg = {}

    d_model = cfg.get("d_model", 512)
    n_layer = cfg.get("n_layer", 8)
    n_head = cfg.get("n_head", 8)
    max_seq_len = cfg.get("max_seq_len", 1024)
    dropout = cfg.get("dropout", 0.2)
    label_smoothing = cfg.get("label_smoothing", 0.1)

    model = CPMusicTransformer(
        vocab_sizes=vocab_sizes,
        d_model=d_model,
        n_layer=n_layer,
        n_head=n_head,
        max_seq_len=max_seq_len,
        dropout=dropout,
        label_smoothing=label_smoothing
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    epoch = checkpoint.get("epoch", "未知")
    val_loss = checkpoint.get("val_loss", checkpoint.get("best_val_loss", "N/A"))
    print(f"--> 模型載入完成！(訓練週期 Epoch: {epoch}, 驗證損失 Val Loss: {val_loss})")

    # 建立反向字典
    idx2tok = {
        dim: {idx: tok for tok, idx in vocab[dim].items()}
        for dim in vocab
    }

    return model, vocab, idx2tok

# =========================================================================
# 2. Timing & Parsing Helpers
# =========================================================================

def get_beat_info(beat_orders):
    beat_info = []
    bar_idx = -1
    downbeat_indices = [i for i, order in enumerate(beat_orders) if order == 1.0]
    beats_per_bar = downbeat_indices[1] - downbeat_indices[0] if len(downbeat_indices) >= 2 else 4
    first_downbeat_idx = downbeat_indices[0] if downbeat_indices else -1

    if first_downbeat_idx > 0:
        bar_idx = 0
        for i in range(first_downbeat_idx):
            beat_in_bar = (beats_per_bar - (first_downbeat_idx - i)) % beats_per_bar
            beat_info.append((bar_idx, beat_in_bar))
    elif first_downbeat_idx == -1:
        first_downbeat_idx = 0

    beat_in_bar = 0
    for i in range(max(0, first_downbeat_idx), len(beat_orders)):
        if beat_orders[i] == 1.0 or bar_idx == -1:
            bar_idx += 1
            beat_in_bar = 0
        beat_info.append((bar_idx, beat_in_bar))
        beat_in_bar += 1

    return beat_info

def time_to_grid(time_sec, beat_times, beat_info, pos_per_beat=16):
    b_idx = max(0, bisect.bisect_right(beat_times, time_sec) - 1)
    b_idx = min(b_idx, len(beat_times) - 1)
    bar_idx, beat_in_bar = beat_info[b_idx]

    b_start = beat_times[b_idx]
    b_end = beat_times[b_idx+1] if b_idx + 1 < len(beat_times) else b_start + (beat_times[-1] - beat_times[-2] if len(beat_times) > 1 else 0.5)

    progress = max(0, min(0.999, (time_sec - b_start) / max(0.001, b_end - b_start)))
    pos = beat_in_bar * pos_per_beat + int(progress * pos_per_beat)
    return bar_idx, pos, max(0.001, b_end - b_start)

def load_beat_file(beat_path):
    beat_times, beat_orders = [], []
    with open(beat_path, "r", encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if not p: continue
            beat_times.append(round(float(p[0]), 6))
            beat_orders.append(float(p[2]) if len(p) > 2 else 0.0)
    return beat_times, beat_orders

# =========================================================================
# 3. Compound Word -> MIDI Reconstruction
# =========================================================================

def cp_to_midi(cp_tokens, vocab, idx2tok, beat_times=None, beat_orders=None, 
               default_tempo=120, pos_per_beat=16):
    """
    將 CP Token 序列還原為 pretty_midi.PrettyMIDI 物件
    - 嚴格建立 MELODY, PIANO, BRIDGE 獨立軌道
    - 若提供 beat_times/beat_orders 則精確貼合原始小節時間，否則以 4/4 拍 tempo 計算
    """
    midi = pretty_midi.PrettyMIDI(initial_tempo=default_tempo)

    melody_inst = pretty_midi.Instrument(program=0, name="MELODY")
    piano_inst = pretty_midi.Instrument(program=0, name="PIANO")
    bridge_inst = pretty_midi.Instrument(program=0, name="BRIDGE")

    instruments = {
        "Melody": melody_inst,
        "Piano": piano_inst,
        "Bridge": bridge_inst
    }

    # 時間映射處理
    has_beat_grid = (beat_times is not None and len(beat_times) >= 2 and beat_orders is not None)
    if has_beat_grid:
        beat_info = get_beat_info(beat_orders)
        # 建立 (bar, beat_in_bar) -> beat_idx 的對照
        bar_beat_map = {}
        for b_idx, (b_bar, b_in_bar) in enumerate(beat_info):
            bar_beat_map.setdefault((b_bar, b_in_bar), b_idx)
        max_grid_bar = max(b[0] for b in beat_info) if beat_info else 0
        avg_beat_len = (beat_times[-1] - beat_times[0]) / max(1, len(beat_times) - 1)
    else:
        avg_beat_len = 60.0 / default_tempo

    current_bar_idx = -1

    for step in cp_tokens:
        track_idx = int(step[0])
        pos_idx = int(step[1])
        pitch_idx = int(step[2])
        dur_idx = int(step[3])
        vel_idx = int(step[4])

        track_name = idx2tok["Track_Type"].get(track_idx, "<IGN>")

        if track_name == "Bar":
            current_bar_idx += 1
            continue

        if track_name in ["Melody", "Piano", "Bridge"]:
            if current_bar_idx < 0:
                current_bar_idx = 0

            # 解碼數值
            pos_tok = idx2tok["Position"].get(pos_idx, "Pos_0")
            pitch_tok = idx2tok["Pitch"].get(pitch_idx, "Pitch_60")
            dur_tok = idx2tok["Duration"].get(dur_idx, "Dur_4")
            vel_tok = idx2tok["Velocity"].get(vel_idx, "Vel_64")

            try:
                pos = int(pos_tok.split("_")[1])
            except Exception:
                pos = 0

            try:
                pitch = int(pitch_tok.split("_")[1])
            except Exception:
                pitch = 60

            try:
                dur = int(dur_tok.split("_")[1])
            except Exception:
                dur = 4

            try:
                vel = int(vel_tok.split("_")[1])
            except Exception:
                vel = 64

            # 計算時間 (秒)
            if has_beat_grid and current_bar_idx <= max_grid_bar:
                beat_in_bar = pos // pos_per_beat
                pos_in_beat = pos % pos_per_beat
                b_idx = bar_beat_map.get((current_bar_idx, beat_in_bar))

                if b_idx is not None and b_idx < len(beat_times):
                    b_start = beat_times[b_idx]
                    b_len = (beat_times[b_idx + 1] - b_start) if b_idx + 1 < len(beat_times) else avg_beat_len
                    start_sec = b_start + (pos_in_beat / float(pos_per_beat)) * b_len
                    end_sec = start_sec + (dur / float(pos_per_beat)) * b_len
                else:
                    bar_start_sec = current_bar_idx * (4.0 * avg_beat_len)
                    start_sec = bar_start_sec + (pos / float(pos_per_beat)) * avg_beat_len
                    end_sec = start_sec + (dur / float(pos_per_beat)) * avg_beat_len
            else:
                bar_start_sec = current_bar_idx * (4.0 * avg_beat_len)
                start_sec = bar_start_sec + (pos / float(pos_per_beat)) * avg_beat_len
                end_sec = start_sec + (dur / float(pos_per_beat)) * avg_beat_len

            end_sec = max(start_sec + 0.04, end_sec)
            note = pretty_midi.Note(velocity=min(127, max(1, vel)),
                                    pitch=min(108, max(21, pitch)),
                                    start=start_sec,
                                    end=end_sec)
            instruments[track_name].notes.append(note)

    # 加入非空軌道 (確保至少包含 MELODY 與 PIANO 以通過 eval_bonus 檢驗)
    for name in ["Melody", "Piano", "Bridge"]:
        inst = instruments[name]
        if len(inst.notes) > 0 or name in ["Melody", "Piano"]:
            midi.instruments.append(inst)

    return midi

# =========================================================================
# 4. Sampling & Filtering Helpers
# =========================================================================

def sample_multinomial(logits_vec, temperature=1.0, top_k=30, top_p=0.9):
    if temperature <= 0.0:
        return int(torch.argmax(logits_vec).item())
    l = logits_vec.clone() / temperature
    if top_k > 0:
        v, _ = torch.topk(l, min(top_k, l.size(-1)))
        l[l < v[-1]] = -float("Inf")
    if top_p < 1.0:
        sorted_l, sorted_indices = torch.sort(l, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_l, dim=-1), dim=-1)
        sorted_indices_to_remove = cumulative_probs > top_p
        sorted_indices_to_remove[1:] = sorted_indices_to_remove[:-1].clone()
        sorted_indices_to_remove[0] = False
        l[sorted_indices[sorted_indices_to_remove]] = -float("Inf")
    probs = F.softmax(l, dim=-1)
    if torch.isnan(probs).any() or probs.sum() == 0:
        return int(torch.argmax(logits_vec).item())
    return int(torch.multinomial(probs, num_samples=1).item())

# =========================================================================
# 5. Basic Task A: Unconditional Generation
# =========================================================================

def generate_unconditional_piece(model, vocab, idx2tok, device, target_bars=32, 
                                 max_tokens=2048, temperature=0.90, top_k=30, top_p=0.90):
    """
    生成 1 首 32 小節無條件音樂序列
    """
    bos_id = vocab["Track_Type"]["<BOS>"]
    bar_id = vocab["Track_Type"]["Bar"]
    eos_id = vocab["Track_Type"]["<EOS>"]

    # 起始 Sequence: [<BOS>], [Bar]
    seq = [
        [bos_id, 0, 0, 0, 0, 0],
        [bar_id, 0, 0, 0, 0, 0]
    ]
    bar_count = 1

    last_pos_in_bar = 0

    with torch.no_grad():
        for step in range(max_tokens):
            input_tensor = torch.tensor([seq[-1024:]], dtype=torch.long, device=device)
            out = model(input_tensor)
            logits_dict = {dim: out["logits"][dim][0, -1, :].clone() for dim in model.dim_names}

            # 1. 採樣 Track_Type (禁止 <IGN>, <BOS>)
            t_logits = logits_dict["Track_Type"]
            t_logits[0] = -float("Inf") # <IGN>
            t_logits[bos_id] = -float("Inf") # <BOS>

            track_idx = sample_multinomial(t_logits, temperature, top_k, top_p)
            track_name = idx2tok["Track_Type"].get(track_idx, "<IGN>")

            if track_name == "<EOS>":
                break

            if track_name == "Bar":
                bar_count += 1
                seq.append([bar_id, 0, 0, 0, 0, 0])
                last_pos_in_bar = 0
                if bar_count >= target_bars:
                    break
                continue

            elif track_name == "Chord":
                p_l = logits_dict["Position"]
                p_l[0] = -float("Inf")
                pos_idx = sample_multinomial(p_l, temperature, top_k, top_p)

                c_l = logits_dict["Chord"]
                c_l[0] = -float("Inf")
                chord_idx = sample_multinomial(c_l, temperature, top_k, top_p)

                seq.append([track_idx, pos_idx, 0, 0, 0, chord_idx])

            else: # Melody, Piano, Bridge
                p_l = logits_dict["Position"]
                p_l[0] = -float("Inf")
                # 確保音符時間單調遞增 (避免倒退)
                if last_pos_in_bar > 0 and last_pos_in_bar < len(p_l):
                    p_l[:last_pos_in_bar] = -float("Inf")
                pos_idx = sample_multinomial(p_l, temperature, top_k, top_p)
                last_pos_in_bar = pos_idx

                pitch_l = logits_dict["Pitch"]
                pitch_l[0] = -float("Inf")
                pitch_idx = sample_multinomial(pitch_l, temperature, top_k, top_p)

                dur_l = logits_dict["Duration"]
                dur_l[0] = -float("Inf")
                dur_idx = sample_multinomial(dur_l, temperature, top_k, top_p)

                vel_l = logits_dict["Velocity"]
                vel_l[0] = -float("Inf")
                vel_idx = sample_multinomial(vel_l, temperature, top_k, top_p)

                seq.append([track_idx, pos_idx, pitch_idx, dur_idx, vel_idx, 0])

    return np.array(seq, dtype=np.int16)

def run_task_a(model, vocab, idx2tok, device, output_dir, num_pieces=20, target_bars=32,
               temperature=0.90, top_k=30, top_p=0.90, subdir="task_a"):
    print("=" * 65)
    print(f" [Basic Task A: 無條件音樂生成 (Unconditional Generation)]")
    print(f" 生成數量: {num_pieces} 首 | 每首目標小節: {target_bars} Bars")
    print(f" 採樣設定: Temp={temperature}, Top-K={top_k}, Top-P={top_p}")
    print(f" 輸出目錄: {output_dir / subdir}")
    print("=" * 65)

    task_a_dir = output_dir / subdir
    task_a_dir.mkdir(parents=True, exist_ok=True)

    all_cp_pieces = {}
    remi_sequences = {}

    bar_ev_id = 1
    remi_tok2idx = {"<PAD>": 0, "Bar": 1}
    for p in range(128):
        remi_tok2idx[f"Pos_{p}"] = len(remi_tok2idx)
    for p in range(21, 109):
        remi_tok2idx[f"Pitch_{p}"] = len(remi_tok2idx)

    pitch_evs = [remi_tok2idx[k] for k in remi_tok2idx if k.startswith("Pitch_")]
    pos_evs = [remi_tok2idx[k] for k in remi_tok2idx if k.startswith("Pos_")]
    pos_evs.sort(key=lambda x: [k for k, v in remi_tok2idx.items() if v == x][0])

    h1_list, h4_list, gs_list = [], [], []

    rows_a = []
    for i in range(1, num_pieces + 1):
        song_name = f"piece_{i:03d}"
        seq = generate_unconditional_piece(
            model, vocab, idx2tok, device,
            target_bars=target_bars,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p
        )
        all_cp_pieces[song_name] = seq.tolist()

        # 匯出 MIDI
        midi_obj = cp_to_midi(seq, vocab, idx2tok, default_tempo=120)
        midi_path = task_a_dir / f"{song_name}.mid"
        midi_obj.write(str(midi_path))

        # 轉成 1D REMI sequence 以利計算 MusDr 指標
        remi_seq = []
        for step in seq:
            t_name = idx2tok["Track_Type"].get(int(step[0]))
            if t_name == "Bar":
                remi_seq.append(remi_tok2idx["Bar"])
            elif t_name in ["Melody", "Piano", "Bridge"]:
                p_tok = idx2tok["Position"].get(int(step[1]), "Pos_0")
                pitch_tok = idx2tok["Pitch"].get(int(step[2]), "Pitch_60")
                if p_tok in remi_tok2idx:
                    remi_seq.append(remi_tok2idx[p_tok])
                if pitch_tok in remi_tok2idx:
                    remi_seq.append(remi_tok2idx[pitch_tok])

        remi_sequences[song_name] = remi_seq

        # 即時計算 MusDr 指標
        h1 = compute_piece_pitch_entropy(remi_seq, 1, bar_ev_id, pitch_evs)
        h4 = compute_piece_pitch_entropy(remi_seq, 4, bar_ev_id, pitch_evs)
        gs = compute_piece_groove_similarity(remi_seq, bar_ev_id, pos_evs, pitch_evs)

        if not np.isnan(h1): h1_list.append(h1)
        if not np.isnan(h4): h4_list.append(h4)
        if not np.isnan(gs): gs_list.append(gs)

        rows_a.append({
            "song_name": song_name,
            "H1 (Pitch Entropy 1-Bar)": h1,
            "H4 (Pitch Entropy 4-Bar)": h4,
            "GS (Groove Similarity)": gs
        })

        print(f" [{i:02d}/{num_pieces}] {song_name}.mid 生成完成 (Tokens: {len(seq):>4} 步) | H1: {h1:.3f} | H4: {h4:.3f} | GS: {gs:.3f}")

    # 儲存序列檔案
    with open(task_a_dir / "unconditional_sequences.json", "w", encoding="utf-8") as f:
        json.dump(remi_sequences, f)
    with open(task_a_dir / "remi_tok2idx.json", "w", encoding="utf-8") as f:
        json.dump(remi_tok2idx, f)
    with open(task_a_dir / "cp_sequences.json", "w", encoding="utf-8") as f:
        json.dump(all_cp_pieces, f)

    # 輸出 CSV 指標檔
    csv_path = task_a_dir / "unconditional_metrics.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["song_name", "H1 (Pitch Entropy 1-Bar)", "H4 (Pitch Entropy 4-Bar)", "GS (Groove Similarity)"])
        writer.writeheader()
        for r in rows_a:
            writer.writerow(r)

    print("\n" + "-" * 65)
    print(" [Task A 評測指標總結 (MusDr Metrics Summary)]")
    print(f"  - 平均 H1 (Pitch Entropy 1-Bar): {np.mean(h1_list):.4f}")
    print(f"  - 平均 H4 (Pitch Entropy 4-Bar): {np.mean(h4_list):.4f}")
    print(f"  - 平均 GS (Groove Similarity)  : {np.mean(gs_list):.4f}")
    print(f" 檔案已儲存至: {task_a_dir}")
    print("-" * 65)

# =========================================================================
# 6. Basic Task B: Prompt Continuation
# =========================================================================

def load_prompt_b_tokens(prompt_folder, vocab, max_bars=8, pos_per_beat=16):
    """
    解析 basic-b 8 小節 Prompt 並轉換為 CP Token 序列
    """
    song_name = prompt_folder.name
    midi_path = prompt_folder / f"{song_name}.mid"
    beat_path = prompt_folder / "beat_midi.txt"
    chord_path = prompt_folder / "chord_midi.txt"

    beat_times, beat_orders = load_beat_file(beat_path)
    beat_info = get_beat_info(beat_orders)

    midi_data = pretty_midi.PrettyMIDI(str(midi_path))

    # 解析和弦
    bars_chord = {}
    with open(chord_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 3: continue
            c_start, c_end, raw_chord = float(parts[0]), float(parts[1]), parts[2]
            bar, pos, _ = time_to_grid(c_start, beat_times, beat_info, pos_per_beat)
            if bar < max_bars:
                bars_chord.setdefault(bar, []).append({"pos": pos, "chord": raw_chord})

    # 解析音符
    bars_notes = {}
    for track_idx, inst in enumerate(midi_data.instruments):
        name = inst.name.strip().upper()
        if "MELODY" in name:
            track_type = "Melody"
        elif "PIANO" in name:
            track_type = "Piano"
        else:
            track_type = "Bridge"

        for note in inst.notes:
            bar, pos, b_len = time_to_grid(note.start, beat_times, beat_info, pos_per_beat)
            if bar < max_bars:
                dur = max(1, min(256, int(((note.end - note.start) / b_len) * pos_per_beat)))
                vel = max(1, note.velocity // 4 * 4 + 1)
                pitch = max(21, min(108, note.pitch))
                bars_notes.setdefault(bar, []).append({
                    "pos": pos,
                    "track": track_type,
                    "pitch": pitch,
                    "vel": vel,
                    "dur": dur
                })

    cp_seq = [[vocab["Track_Type"]["<BOS>"], 0, 0, 0, 0, 0]]

    for b in range(max_bars):
        cp_seq.append([vocab["Track_Type"]["Bar"], 0, 0, 0, 0, 0])

        # Chords
        b_chords = bars_chord.get(b, [])
        if b_chords:
            b_chords.sort(key=lambda x: x["pos"])
            prev_c = None
            for c in b_chords:
                if c["chord"] != prev_c:
                    c_label = c["chord"] if c["chord"] in vocab["Chord"] else "N"
                    cp_seq.append([
                        vocab["Track_Type"]["Chord"],
                        vocab["Position"].get(f"Pos_{c['pos']}", 0),
                        0, 0, 0,
                        vocab["Chord"].get(c_label, vocab["Chord"]["N"])
                    ])
                    prev_c = c["chord"]
        else:
            cp_seq.append([
                vocab["Track_Type"]["Chord"],
                vocab["Position"]["Pos_0"],
                0, 0, 0,
                vocab["Chord"]["N"]
            ])

        # Notes: Melody -> Piano -> Bridge
        b_notes = bars_notes.get(b, [])
        for target_track in ["Melody", "Piano", "Bridge"]:
            t_notes = [n for n in b_notes if n["track"] == target_track]
            t_notes.sort(key=lambda x: (x["pos"], x["pitch"]))
            for n in t_notes:
                cp_seq.append([
                    vocab["Track_Type"][target_track],
                    vocab["Position"].get(f"Pos_{n['pos']}", 0),
                    vocab["Pitch"].get(f"Pitch_{n['pitch']}", 0),
                    vocab["Duration"].get(f"Dur_{n['dur']}", 0),
                    vocab["Velocity"].get(f"Vel_{n['vel']}", 0),
                    0
                ])

    return np.array(cp_seq, dtype=np.int16), beat_times, beat_orders

def continue_piece_b(model, prompt_tokens, vocab, idx2tok, device, target_total_bars=32,
                     max_tokens=2500, temperature=0.95, top_k=35, top_p=0.90):
    """
    從 8 小節 prompt 接續生成至 32 小節
    """
    seq = prompt_tokens.tolist()
    bar_id = vocab["Track_Type"]["Bar"]
    bos_id = vocab["Track_Type"]["<BOS>"]

    current_bars = sum(1 for step in seq if step[0] == bar_id)
    last_pos_in_bar = 0

    with torch.no_grad():
        for step in range(max_tokens):
            input_tensor = torch.tensor([seq[-1024:]], dtype=torch.long, device=device)
            out = model(input_tensor)
            logits_dict = {dim: out["logits"][dim][0, -1, :].clone() for dim in model.dim_names}

            t_logits = logits_dict["Track_Type"]
            t_logits[0] = -float("Inf")
            t_logits[bos_id] = -float("Inf")

            track_idx = sample_multinomial(t_logits, temperature, top_k, top_p)
            track_name = idx2tok["Track_Type"].get(track_idx, "<IGN>")

            if track_name == "<EOS>":
                break

            if track_name == "Bar":
                current_bars += 1
                seq.append([bar_id, 0, 0, 0, 0, 0])
                last_pos_in_bar = 0
                if current_bars >= target_total_bars:
                    break
                continue

            elif track_name == "Chord":
                p_l = logits_dict["Position"]
                p_l[0] = -float("Inf")
                pos_idx = sample_multinomial(p_l, temperature, top_k, top_p)

                c_l = logits_dict["Chord"]
                c_l[0] = -float("Inf")
                chord_idx = sample_multinomial(c_l, temperature, top_k, top_p)

                seq.append([track_idx, pos_idx, 0, 0, 0, chord_idx])

            else:
                p_l = logits_dict["Position"]
                p_l[0] = -float("Inf")
                if last_pos_in_bar > 0 and last_pos_in_bar < len(p_l):
                    p_l[:last_pos_in_bar] = -float("Inf")
                pos_idx = sample_multinomial(p_l, temperature, top_k, top_p)
                last_pos_in_bar = pos_idx

                pitch_l = logits_dict["Pitch"]
                pitch_l[0] = -float("Inf")
                pitch_idx = sample_multinomial(pitch_l, temperature, top_k, top_p)

                dur_l = logits_dict["Duration"]
                dur_l[0] = -float("Inf")
                dur_idx = sample_multinomial(dur_l, temperature, top_k, top_p)

                vel_l = logits_dict["Velocity"]
                vel_l[0] = -float("Inf")
                vel_idx = sample_multinomial(vel_l, temperature, top_k, top_p)

                seq.append([track_idx, pos_idx, pitch_idx, dur_idx, vel_idx, 0])

    return np.array(seq, dtype=np.int16)

def run_task_b(model, vocab, idx2tok, device, output_dir, prompt_dir=None, target_bars=32):
    print("=" * 65)
    print(" [Basic Task B: 提示續寫 (Prompt Continuation)]")
    print(" 3 首 Prompt (8 Bars) x 3 種推論配置 = 9 首完整樂曲 (32 Bars)")
    print("=" * 65)

    if prompt_dir is None:
        prompt_dir = PROJECT_ROOT / "POP909" / "prompts" / "basic-b"
        if not prompt_dir.exists():
            prompt_dir = SCRIPT_DIR.parent / "POP909" / "prompts" / "basic-b"

    task_b_dir = output_dir / "task_b"
    task_b_dir.mkdir(parents=True, exist_ok=True)

    configs = {
        "cfg1": {"temp": 0.85, "top_k": 25, "top_p": 0.85, "desc": "保守穩定 (Conservative)"},
        "cfg2": {"temp": 0.95, "top_k": 35, "top_p": 0.90, "desc": "標準平衡 (Balanced)"},
        "cfg3": {"temp": 1.05, "top_k": 50, "top_p": 0.95, "desc": "創意豐富 (Creative)"}
    }

    prompt_folders = sorted([d for d in prompt_dir.iterdir() if d.is_dir()])
    print(f"找到 {len(prompt_folders)} 個 Prompt: {[d.name for d in prompt_folders]}")

    for pf in prompt_folders:
        song_id = pf.name
        prompt_tokens, beat_times, beat_orders = load_prompt_b_tokens(pf, vocab, max_bars=8)
        print(f"\n--> 載入 Prompt {song_id} (前 8 小節，共 {len(prompt_tokens)} CP Tokens)")

        for cfg_name, cfg in configs.items():
            print(f"    正在生成 {song_id}_{cfg_name} [{cfg['desc']}]...")
            continued_seq = continue_piece_b(
                model, prompt_tokens, vocab, idx2tok, device,
                target_total_bars=target_bars,
                temperature=cfg["temp"],
                top_k=cfg["top_k"],
                top_p=cfg["top_p"]
            )

            # 匯出 MIDI (前 8 小節使用 Prompt 網格，後續小節延續)
            midi_obj = cp_to_midi(continued_seq, vocab, idx2tok, beat_times=beat_times, beat_orders=beat_orders)
            out_path = task_b_dir / f"{song_id}_{cfg_name}.mid"
            midi_obj.write(str(out_path))

            bars_gen = sum(1 for step in continued_seq if step[0] == vocab["Track_Type"]["Bar"])
            print(f"    [OK] {out_path.name} (總小節數: {bars_gen}, 總 Token: {len(continued_seq)})")

    print(f"\nTask B 全部 9 首續寫樂曲已儲存至: {task_b_dir}")

# =========================================================================
# 7. Bonus Task: Accompaniment Generation (Forced Forcing)
# =========================================================================

def load_bonus_prompt(prompt_folder, vocab, max_bars=16, pos_per_beat=16):
    """
    載入 Bonus Prompt:
    - 旋律: melody.mid (MELODY 軌)
    - 和弦: chord_midi.txt
    - 節拍: beat_midi.txt
    回傳每一小節的 ground truth 和弦與旋律音符
    """
    melody_path = prompt_folder / "melody.mid"
    beat_path = prompt_folder / "beat_midi.txt"
    chord_path = prompt_folder / "chord_midi.txt"

    beat_times, beat_orders = load_beat_file(beat_path)
    beat_info = get_beat_info(beat_orders)

    # 1. 依小節分組和弦
    bars_chord = {}
    with open(chord_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 3: continue
            c_start, c_end, raw_chord = float(parts[0]), float(parts[1]), parts[2]
            bar, pos, _ = time_to_grid(c_start, beat_times, beat_info, pos_per_beat)
            if bar < max_bars:
                bars_chord.setdefault(bar, []).append({"pos": pos, "chord": raw_chord})

    # 2. 依小節分組旋律音符
    bars_melody = {}
    melody_midi = pretty_midi.PrettyMIDI(str(melody_path))
    for inst in melody_midi.instruments:
        for note in inst.notes:
            bar, pos, b_len = time_to_grid(note.start, beat_times, beat_info, pos_per_beat)
            if bar < max_bars:
                dur = max(1, min(256, int(((note.end - note.start) / b_len) * pos_per_beat)))
                vel = max(1, note.velocity // 4 * 4 + 1)
                pitch = max(21, min(108, note.pitch))
                bars_melody.setdefault(bar, []).append({
                    "pos": pos,
                    "pitch": pitch,
                    "vel": vel,
                    "dur": dur
                })

    return bars_chord, bars_melody, beat_times, beat_orders

def generate_bonus_accompaniment(model, prompt_folder, vocab, idx2tok, device,
                                 max_bars=16, temperature=0.90, top_k=30, top_p=0.90):
    """
    利用小節交錯 (Bar-by-Bar Interleaving) 與強迫提示 (Forced Forcing) 生成鋼琴伴奏
    針對每一小節 b:
      1. 填入 [Bar]
      2. 填入該小節 [Chord(s)]
      3. 填入該小節 [MELODY Notes]
      4. 模型接著預測，限定採樣 Piano / Bridge 軌事件，直到模型預測出 [Bar] 或達到音符上限
    """
    bars_chord, bars_melody, beat_times, beat_orders = load_bonus_prompt(prompt_folder, vocab, max_bars)

    seq = [[vocab["Track_Type"]["<BOS>"], 0, 0, 0, 0, 0]]

    bar_id = vocab["Track_Type"]["Bar"]
    chord_id = vocab["Track_Type"]["Chord"]
    piano_id = vocab["Track_Type"]["Piano"]
    bridge_id = vocab["Track_Type"]["Bridge"]
    melody_id = vocab["Track_Type"]["Melody"]

    for b in range(max_bars):
        # 1. 填入小節標記
        seq.append([bar_id, 0, 0, 0, 0, 0])

        # 2. 填入該小節和弦
        b_chords = bars_chord.get(b, [])
        if b_chords:
            b_chords.sort(key=lambda x: x["pos"])
            prev_c = None
            for c in b_chords:
                if c["chord"] != prev_c:
                    c_label = c["chord"] if c["chord"] in vocab["Chord"] else "N"
                    seq.append([
                        chord_id,
                        vocab["Position"].get(f"Pos_{c['pos']}", 0),
                        0, 0, 0,
                        vocab["Chord"].get(c_label, vocab["Chord"]["N"])
                    ])
                    prev_c = c["chord"]
        else:
            seq.append([
                chord_id,
                vocab["Position"]["Pos_0"],
                0, 0, 0,
                vocab["Chord"]["N"]
            ])

        # 3. 填入該小節所有 MELODY 音符
        b_melody = bars_melody.get(b, [])
        b_melody.sort(key=lambda x: (x["pos"], x["pitch"]))
        for m in b_melody:
            seq.append([
                melody_id,
                vocab["Position"].get(f"Pos_{m['pos']}", 0),
                vocab["Pitch"].get(f"Pitch_{m['pitch']}", 0),
                vocab["Duration"].get(f"Dur_{m['dur']}", 0),
                vocab["Velocity"].get(f"Vel_{m['vel']}", 0),
                0
            ])

        # 4. 伴奏自迴歸生成階段：
        #    此時上下文已包含前 b-1 小節全部歷史 + 第 b 小節的和弦與旋律！
        #    限制模型僅能生成 Piano / Bridge 音符，或者發出 Bar 訊號結束該小節伴奏。
        notes_in_bar = 0
        max_notes_per_bar = 32
        last_pos_in_bar = 0

        with torch.no_grad():
            for _ in range(max_notes_per_bar):
                input_tensor = torch.tensor([seq[-1024:]], dtype=torch.long, device=device)
                out = model(input_tensor)
                logits_dict = {dim: out["logits"][dim][0, -1, :].clone() for dim in model.dim_names}

                t_logits = logits_dict["Track_Type"]
                # 遮蔽不合法軌道：Melody 已由 Prompt 填入，Chord 已填入，禁止 <IGN>, <BOS>, <EOS>
                mask = torch.ones_like(t_logits, dtype=torch.bool)
                mask[bar_id] = False
                mask[piano_id] = False
                mask[bridge_id] = False
                t_logits[mask] = -float("Inf")

                track_idx = sample_multinomial(t_logits, temperature, top_k, top_p)

                # 若模型發出 Bar，代表本小節伴奏生成完畢
                if track_idx == bar_id:
                    break

                # 採樣 Piano / Bridge 音符屬性
                p_l = logits_dict["Position"]
                p_l[0] = -float("Inf")
                if last_pos_in_bar > 0 and last_pos_in_bar < len(p_l):
                    p_l[:last_pos_in_bar] = -float("Inf")
                pos_idx = sample_multinomial(p_l, temperature, top_k, top_p)
                last_pos_in_bar = pos_idx

                pitch_l = logits_dict["Pitch"]
                pitch_l[0] = -float("Inf")
                pitch_idx = sample_multinomial(pitch_l, temperature, top_k, top_p)

                dur_l = logits_dict["Duration"]
                dur_l[0] = -float("Inf")
                dur_idx = sample_multinomial(dur_l, temperature, top_k, top_p)

                vel_l = logits_dict["Velocity"]
                vel_l[0] = -float("Inf")
                vel_idx = sample_multinomial(vel_l, temperature, top_k, top_p)

                seq.append([track_idx, pos_idx, pitch_idx, dur_idx, vel_idx, 0])
                notes_in_bar += 1

    return np.array(seq, dtype=np.int16), beat_times, beat_orders

def run_bonus(model, vocab, idx2tok, device, output_dir, prompt_dir=None,
              max_bars=16, temperature=0.90, top_k=30, top_p=0.90):
    print("=" * 65)
    print(" [Bonus Task: 旋律條件伴奏生成 (Melody Accompaniment Generation)]")
    print(" 10 首 Melody Prompt (16 Bars) -> Bar-by-Bar Forced-Forcing Piano 伴奏")
    print("=" * 65)

    if prompt_dir is None:
        prompt_dir = PROJECT_ROOT / "POP909" / "prompts" / "bonus"
        if not prompt_dir.exists():
            prompt_dir = SCRIPT_DIR.parent / "POP909" / "prompts" / "bonus"

    bonus_dir = output_dir / "bonus"
    bonus_dir.mkdir(parents=True, exist_ok=True)

    prompt_folders = sorted([d for d in prompt_dir.iterdir() if d.is_dir()])
    print(f"找到 {len(prompt_folders)} 個 Bonus Prompt: {[d.name for d in prompt_folders]}")

    for pf in prompt_folders:
        song_id = pf.name
        print(f"\n--> 正在為 {song_id} 生成 16 小節鋼琴伴奏...")
        seq, beat_times, beat_orders = generate_bonus_accompaniment(
            model, pf, vocab, idx2tok, device,
            max_bars=max_bars,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p
        )

        midi_obj = cp_to_midi(seq, vocab, idx2tok, beat_times=beat_times, beat_orders=beat_orders)
        out_path = bonus_dir / f"{song_id}.mid"
        midi_obj.write(str(out_path))

        piano_notes = [n for inst in midi_obj.instruments if inst.name == "PIANO" for n in inst.notes]
        melody_notes = [n for inst in midi_obj.instruments if inst.name == "MELODY" for n in inst.notes]
        print(f"    [OK] {out_path.name} 儲存完成 (旋律音符: {len(melody_notes)}, 生成伴奏音符: {len(piano_notes)})")

    print(f"\nBonus 全部 10 首伴奏樂曲已儲存至: {bonus_dir}")

    # 執行評測
    try:
        from eval_bonus_mod import evaluate_song, METRIC_COLS, SkipSong
        print("\n" + "-" * 65)
        print(" [正在執行 Bonus 伴奏評測 (Evaluation against GT Piano)...]")
        print("-" * 65)

        class DummyArgs:
            def __init__(self, p_dir, g_dir):
                self.prompt_dir = str(p_dir)
                self.gen_midi_dir = str(g_dir)

        dummy_args = DummyArgs(prompt_dir, bonus_dir)
        bonus_rows = []

        for pf in prompt_folders:
            song_id = pf.name
            try:
                res = evaluate_song(song_id, dummy_args)
                bonus_rows.append({"song_name": song_id, **res})
                print(f"  {song_id}: CA={res['CA']:.4f} (CA-ceiling={res['CA-ceiling']:.4f}) | DP={res['DP (Pitch-class OA)']:.4f} | DV={res['DV (Velocity OA)']:.4f}")
            except Exception as e:
                print(f"  評測 {song_id} 發生異常: {e}")

        if bonus_rows:
            csv_bonus_path = bonus_dir / "conditional_metrics.csv"
            fieldnames = ["song_name", "n_bars"] + METRIC_COLS
            with open(csv_bonus_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for r in bonus_rows:
                    writer.writerow(r)

            total_bars = sum(r["n_bars"] for r in bonus_rows)
            print("\n" + "=" * 65)
            print(f" === Bonus 伴奏評測平均總結 (Pooled over {len(bonus_rows)} songs, {total_bars} bars) ===")
            for col in METRIC_COLS:
                pooled = sum(r[col] * r["n_bars"] for r in bonus_rows) / total_bars
                print(f"  - 平均 {col:<26}: {pooled:.4f}")
            print(f" 評測結果已儲存至: {csv_bonus_path}")
            print("=" * 65)
    except Exception as e:
        print(f"評測模組調用失敗: {e}")

# =========================================================================
# 8. Main CLI
# =========================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Unified CP Transformer Generation Engine")
    parser.add_argument("--task", type=str, default="all", choices=["all", "task_a", "task_b", "bonus"],
                        help="欲執行的任務 (預設: all)")
    parser.add_argument("--checkpoint", type=str, default="best",
                        help="模型存檔路徑或標籤 (best, latest, epoch數字，預設: best)")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints_reg",
                        help="Checkpoint 所在目錄 (預設: checkpoints_reg)")
    parser.add_argument("--output_dir", type=str, default="",
                        help="輸出根目錄 (預設: HW2/HW2_redo/output)")
    parser.add_argument("--device", type=str, default="",
                        help="運算裝置 (預設自動偵測 cuda/cpu)")

    # Task A 參數
    parser.add_argument("--subdir", type=str, default="", help="自訂輸出子目錄名稱 (預設: task_a)")
    parser.add_argument("--num_task_a", type=int, default=20, help="Task A 生成首數 (預設: 20)")
    parser.add_argument("--task_a_bars", type=int, default=32, help="Task A 每首小節數 (預設: 32)")
    parser.add_argument("--temp_a", type=float, default=0.90, help="Task A 採樣溫度 (預設: 0.90)")
    parser.add_argument("--top_k_a", type=int, default=30, help="Task A Top-K (預設: 30)")
    parser.add_argument("--top_p_a", type=float, default=0.90, help="Task A Top-P (預設: 0.90)")

    # Task B 參數
    parser.add_argument("--task_b_bars", type=int, default=32, help="Task B 總小節數 (預設: 32)")

    # Bonus 參數
    parser.add_argument("--bonus_bars", type=int, default=16, help="Bonus 生成小節數 (預設: 16)")
    parser.add_argument("--temp_bonus", type=float, default=0.90, help="Bonus 採樣溫度 (預設: 0.90)")
    parser.add_argument("--top_k_bonus", type=int, default=30, help="Bonus Top-K (預設: 30)")
    parser.add_argument("--top_p_bonus", type=float, default=0.90, help="Bonus Top-P (預設: 0.90)")

    return parser.parse_args()

def main():
    args = parse_args()

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用裝置: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    ckpt_path = resolve_checkpoint(args.checkpoint, default_dir=args.checkpoint_dir)
    model, vocab, idx2tok = load_model_and_vocab(ckpt_path, device)

    output_dir = pathlib.Path(args.output_dir) if args.output_dir else SCRIPT_DIR / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.task in ["all", "task_a"]:
        run_task_a(
            model, vocab, idx2tok, device, output_dir,
            num_pieces=args.num_task_a,
            target_bars=args.task_a_bars,
            temperature=args.temp_a,
            top_k=args.top_k_a,
            top_p=args.top_p_a,
            subdir=args.subdir if args.subdir else "task_a"
        )

    if args.task in ["all", "task_b"]:
        run_task_b(
            model, vocab, idx2tok, device, output_dir,
            target_bars=args.task_b_bars
        )

    if args.task in ["all", "bonus"]:
        run_bonus(
            model, vocab, idx2tok, device, output_dir,
            max_bars=args.bonus_bars,
            temperature=args.temp_bonus,
            top_k=args.top_k_bonus,
            top_p=args.top_p_bonus
        )

    print("\n" + "=" * 65)
    print(" 全部指定任務生成完成！所有音訊檔案已存放在:", output_dir)
    print("=" * 65)

if __name__ == "__main__":
    main()

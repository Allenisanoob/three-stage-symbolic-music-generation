"""
cp_tokenization_chord.py
三階段架構 - 階段一「和弦小模型 (Stage 1: Form/Chord Generator)」專用資料前處理：
- 專門解析 POP909 的 beat_midi.txt 與 chord_midi.txt
- 建構極簡 4 維 Compound Word (CP) 序列：[Type, Position, Duration, Chord]
- 序列長度極短 (每小節僅 2~3 tokens)，能讓微縮 GPT-2 綜觀整首曲目的完整和聲進行架構
- 產出檔案儲存至 HW2_redo/data_chord/
"""

import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

import json
import bisect
import pathlib
import argparse
import numpy as np
from tqdm import tqdm

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

ROOT_TO_INT = {
    'C': 0, 'B#': 0,
    'C#': 1, 'Db': 1,
    'D': 2,
    'D#': 3, 'Eb': 3,
    'E': 4, 'Fb': 4,
    'F': 5, 'E#': 5,
    'F#': 6, 'Gb': 6,
    'G': 7,
    'G#': 8, 'Ab': 8,
    'A': 9,
    'A#': 10, 'Bb': 10,
    'B': 11, 'Cb': 11
}

INT_TO_ROOT = ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B']

def transpose_chord_label(chord_str, shift):
    if chord_str in ["N", "<IGN>", "<PAD>", "", None]:
        return "N" if chord_str == "N" else chord_str

    parts = chord_str.split(':')
    root = parts[0]
    quality = parts[1] if len(parts) > 1 else ""

    if root not in ROOT_TO_INT:
        return chord_str

    new_root_int = (ROOT_TO_INT[root] + shift) % 12
    new_root = INT_TO_ROOT[new_root_int]

    return f"{new_root}:{quality}" if quality else new_root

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
    beat_len = max(0.001, b_end - b_start)
    return bar_idx, pos, beat_len

def process_single_song_chord(song_folder, vocab, shift=0, pos_per_beat=16):
    """
    僅解析 chord_midi.txt 與 beat_midi.txt，組裝 [Type, Position, Duration, Chord]
    """
    beat_path = song_folder / "beat_midi.txt"
    chord_path = song_folder / "chord_midi.txt"

    if not beat_path.exists() or not chord_path.exists():
        return None

    # 1. 讀取節拍
    beat_times, beat_orders = [], []
    with open(beat_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if not parts: continue
            beat_times.append(round(float(parts[0]), 6))
            beat_orders.append(float(parts[2]) if len(parts) > 2 else 0.0)

    if not beat_times:
        return None

    beat_info = get_beat_info(beat_orders)

    # 2. 讀取和弦
    raw_chord_events = []
    with open(chord_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 3: continue
            c_start, c_end, raw_chord = float(parts[0]), float(parts[1]), parts[2]
            bar, pos, beat_len = time_to_grid(c_start, beat_times, beat_info, pos_per_beat)
            
            # 計算 Duration (以 1/16 拍網格為單位，最大 128)
            dur_steps = min(128, max(1, int(round((c_end - c_start) / beat_len * pos_per_beat))))
            shifted_chord = transpose_chord_label(raw_chord, shift) if shift != 0 else raw_chord
            
            raw_chord_events.append({
                "bar": bar,
                "pos": min(127, max(0, pos)),
                "dur": dur_steps,
                "chord": shifted_chord
            })

    if not raw_chord_events:
        return None

    # 3. 按小節整理
    max_bar = max(e["bar"] for e in raw_chord_events)
    bars_chord = {}
    for e in raw_chord_events:
        bars_chord.setdefault(e["bar"], []).append(e)

    # 4. 組裝 CP Token 序列: [Type, Position, Duration, Chord]
    cp_seq = []
    # <BOS>
    cp_seq.append([vocab["Type"]["<BOS>"], 0, 0, 0])

    for b in range(max_bar + 1):
        # [Bar]
        cp_seq.append([vocab["Type"]["Bar"], 0, 0, 0])

        b_chords = bars_chord.get(b, [])
        if b_chords:
            b_chords.sort(key=lambda x: x["pos"])
            prev_chord = None
            for c in b_chords:
                if c["chord"] != prev_chord:
                    c_label = c["chord"] if c["chord"] in vocab["Chord"] else "N"
                    chord_id = vocab["Chord"].get(c_label, vocab["Chord"].get("N", 0))
                    pos_id = vocab["Position"].get(f"Pos_{c['pos']}", 1)
                    dur_id = vocab["Duration"].get(f"Dur_{c['dur']}", 1)

                    cp_seq.append([
                        vocab["Type"]["Chord"],
                        pos_id,
                        dur_id,
                        chord_id
                    ])
                    prev_chord = c["chord"]
        else:
            # 空小節填入無和弦 N
            n_chord_id = vocab["Chord"].get("N", 0)
            cp_seq.append([
                vocab["Type"]["Chord"],
                vocab["Position"].get("Pos_0", 1),
                vocab["Duration"].get("Dur_64", 64),
                n_chord_id
            ])

    # <EOS>
    cp_seq.append([vocab["Type"]["<EOS>"], 0, 0, 0])
    return np.array(cp_seq, dtype=np.int16)

def build_chord_vocab():
    """
    建立專屬和弦小模型的 CP 詞彙表 (4 維)：
    - Type: <IGN>, <BOS>, <EOS>, Bar, Chord
    - Position: <IGN>, Pos_0 ~ Pos_127
    - Duration: <IGN>, Dur_1 ~ Dur_128
    - Chord: 沿用現有完備的 326 個和弦標籤，確保下游 Stage 2 & 3 完全相容！
    """
    vocab = {
        "Type": {
            "<IGN>": 0,
            "<BOS>": 1,
            "<EOS>": 2,
            "Bar": 3,
            "Chord": 4
        },
        "Position": {"<IGN>": 0},
        "Duration": {"<IGN>": 0},
        "Chord": {"<IGN>": 0}
    }

    for p in range(128):
        vocab["Position"][f"Pos_{p}"] = len(vocab["Position"])

    for d in range(1, 129):
        vocab["Duration"][f"Dur_{d}"] = len(vocab["Duration"])

    # 沿用原 cp_vocab.json 中的 Chord，保持全移調相容性
    existing_vocab_file = SCRIPT_DIR / "data" / "cp_vocab.json"
    if existing_vocab_file.exists():
        with open(existing_vocab_file, "r", encoding="utf-8") as f:
            old_vocab = json.load(f)
        vocab["Chord"] = old_vocab["Chord"]
        print(f"--> 成功自 {existing_vocab_file} 沿用 {len(vocab['Chord'])} 個標準和弦標籤")
    else:
        vocab["Chord"]["N"] = 1

    return vocab

def parse_args():
    parser = argparse.ArgumentParser(description="Process POP909 into Form/Chord CP sequences [Type, Position, Duration, Chord].")
    parser.add_argument("--dataset_path", type=str, default="", help="Path to POP909 training directory")
    parser.add_argument("--output_dir", type=str, default="", help="Output directory for chord data")
    parser.add_argument("--pitch_shifts", type=str, default="-2,-1,0,1,2", help="Pitch shift semitones")
    return parser.parse_args()

def main():
    args = parse_args()

    dataset_path = pathlib.Path(args.dataset_path) if args.dataset_path else PROJECT_ROOT / "POP909" / "training"
    if not dataset_path.exists():
        dataset_path = SCRIPT_DIR.parent / "POP909" / "training"

    output_dir = pathlib.Path(args.output_dir) if args.output_dir else SCRIPT_DIR / "data_chord"
    output_dir.mkdir(parents=True, exist_ok=True)

    vocab = build_chord_vocab()
    vocab_file = output_dir / "cp_vocab_chord.json"
    with open(vocab_file, "w", encoding="utf-8") as f:
        json.dump(vocab, f, indent=2)
    print(f"--> 已儲存和弦小模型詞彙表至: {vocab_file}")
    print(f"    - Type 詞彙量: {len(vocab['Type'])}")
    print(f"    - Position 詞彙量: {len(vocab['Position'])}")
    print(f"    - Duration 詞彙量: {len(vocab['Duration'])}")
    print(f"    - Chord 詞彙量: {len(vocab['Chord'])}")

    shifts = [int(s.strip()) for s in args.pitch_shifts.split(",") if s.strip()]
    song_folders = sorted([d for d in dataset_path.iterdir() if d.is_dir()])

    print("=" * 65)
    print(" [三階段架構 - 階段一：和弦小模型 (Chord Generator) 資料前處理]")
    print(f" 資料集來源: {dataset_path} (共 {len(song_folders)} 首)")
    print(f" 移調擴增: {shifts} (將擴增為 {len(song_folders) * len(shifts)} 首序列)")
    print(f" 輸出資料夾: {output_dir}")
    print("=" * 65)

    all_sequences = []
    total_bars = 0
    total_chords = 0

    for song_folder in tqdm(song_folders, desc="萃取和弦進程序列"):
        for shift in shifts:
            seq = process_single_song_chord(song_folder, vocab, shift=shift)
            if seq is not None and len(seq) > 4:
                all_sequences.append(seq)
                b_cnt = sum(1 for s in seq if s[0] == vocab["Type"]["Bar"])
                c_cnt = sum(1 for s in seq if s[0] == vocab["Type"]["Chord"])
                total_bars += b_cnt
                total_chords += c_cnt

    print("\n資料前處理統計總結:")
    print(f"  - 總萃取序列數: {len(all_sequences):,} 條")
    print(f"  - 總小節數: {total_bars:,} 小節")
    print(f"  - 總和弦事件: {total_chords:,} 個")
    print(f"  - 平均每首小節數: {total_bars / max(1, len(all_sequences)):.2f} 小節")
    print(f"  - 平均每小節和弦數: {total_chords / max(1, total_bars):.2f} 個/小節")
    
    total_tokens = sum(len(s) for s in all_sequences)
    print(f"  - 總 CP Tokens: {total_tokens:,}")
    print(f"  - 平均序列長度: {total_tokens / max(1, len(all_sequences)):.2f} Tokens (極致緊湊！)")

    out_npz = output_dir / "cp_sequences_chord.npz"
    np.savez_compressed(out_npz, *all_sequences)
    print(f"\n[OK] 和弦序列已成功打包壓縮儲存至: {out_npz}")

if __name__ == "__main__":
    main()


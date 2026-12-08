"""
cp_tokenization.py
Compound Word (CP Word) Tokenization with Bar-by-Bar Interleaving and Pitch Shifting Augmentation.

Features:
- Multi-dimensional Compound Word:
    CP_Token = [Track_Type, Position, Pitch, Duration, Velocity, Chord]
- Strict Bar-by-Bar event order:
    [Bar] -> [Chord(s)] -> [MELODY Notes] -> [PIANO Notes] -> [BRIDGE Notes]
- Pitch Shifting Data Augmentation (-1 to +1 semitones by default):
    * Synchronously transposes all note pitches (with clamping to 21~108 range)
    * Synchronously transposes chord roots (e.g. C:maj -> C#:maj or B:maj)
    * Auto-collects all original and transposed chords into the vocabulary
"""

import os
import json
import bisect
import pathlib
import argparse
import pretty_midi
import numpy as np

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

# 音高與和弦對照表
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

# 移調後優先使用的根音標準命名 (優先使用升記號與標準降記號)
INT_TO_ROOT = ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B']

def transpose_chord_label(chord_str, shift):
    """
    將和弦標籤依照指定的半音數 (shift) 進行移調
    例如 shift=+1: B:maj -> C:maj, C:maj -> C#:maj
    例如 shift=-1: C:maj -> B:maj, Eb:min -> D:min
    """
    if chord_str in ["N", "<IGN>", "<PAD>", "", None]:
        return "N" if chord_str == "N" else chord_str

    parts = chord_str.split(':')
    root = parts[0]
    quality = parts[1] if len(parts) > 1 else ""

    if root not in ROOT_TO_INT:
        return chord_str  # 無法解析根音時保持原樣

    new_root_int = (ROOT_TO_INT[root] + shift) % 12
    new_root = INT_TO_ROOT[new_root_int]

    return f"{new_root}:{quality}" if quality else new_root

def parse_args():
    parser = argparse.ArgumentParser(description="Process POP909 dataset into Compound Word (CP) Token sequences with Pitch Shifting.")
    parser.add_argument("--dataset_path", type=str, default="", 
                        help="Path to POP909 training directory. Default: HW2/POP909/training")
    parser.add_argument("--output_dir", type=str, default="", 
                        help="Output directory. Default: HW2/HW2_redo/data")
    parser.add_argument("--pos_per_beat", type=int, default=16, 
                        help="Number of positions per beat (default: 16)")
    parser.add_argument("--max_beats_per_bar", type=int, default=8, 
                        help="Maximum beats per bar supported (default: 8)")
    parser.add_argument("--pitch_shifts", type=str, default="-1,0,1", 
                        help="Comma-separated semitone shifts for data augmentation (default: '-1,0,1')")
    return parser.parse_args()

# =========================================================================
# 1. 詞彙表 (Vocabulary) 設計與建立
# =========================================================================

def build_vocabularies(chord_labels, pos_per_beat=16, max_beats_per_bar=8):
    """
    為 CP Token 的 6 個維度建立各自獨立的 Tok2Idx 與 Idx2Tok 字典。
    Index 0 統一保留給 <IGN> (Ignore/Padding)。
    """
    max_positions = max_beats_per_bar * pos_per_beat

    # 1. Track_Type (8 種)
    track_types = ["<IGN>", "<BOS>", "<EOS>", "Bar", "Chord", "Melody", "Piano", "Bridge"]
    
    # 2. Position (129 種: <IGN> + 0..127)
    positions = ["<IGN>"] + [f"Pos_{i}" for i in range(max_positions)]
    
    # 3. Pitch (89 種: <IGN> + 21..108 標準鋼琴鍵)
    pitches = ["<IGN>"] + [f"Pitch_{i}" for i in range(21, 109)]
    
    # 4. Duration (257 種: <IGN> + 1..256 ticks)
    durations = ["<IGN>"] + [f"Dur_{i}" for i in range(1, max_positions * 2 + 1)]
    
    # 5. Velocity (33 種: <IGN> + 32 階力度)
    velocities = ["<IGN>"] + [f"Vel_{i}" for i in range(1, 128, 4)]
    
    # 6. Chord: <IGN>, N, 以及所有原版與移調後可能出現的和弦標籤
    sorted_chords = sorted(list(chord_labels))
    chords = ["<IGN>", "N"] + [c for c in sorted_chords if c != "N"]

    vocab = {
        "Track_Type": {tok: idx for idx, tok in enumerate(track_types)},
        "Position": {tok: idx for idx, tok in enumerate(positions)},
        "Pitch": {tok: idx for idx, tok in enumerate(pitches)},
        "Duration": {tok: idx for idx, tok in enumerate(durations)},
        "Velocity": {tok: idx for idx, tok in enumerate(velocities)},
        "Chord": {tok: idx for idx, tok in enumerate(chords)},
    }
    return vocab

# =========================================================================
# 2. 時間網格與節拍轉換
# =========================================================================

def get_beat_info(beat_orders):
    beat_info = []
    bar_idx = -1
    downbeat_indices = [i for i, order in enumerate(beat_orders) if order == 1.0]

    if len(downbeat_indices) >= 2:
        beats_per_bar = downbeat_indices[1] - downbeat_indices[0]
    else:
        beats_per_bar = 4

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

def identify_track_type(inst, idx):
    name = inst.name.strip().upper()
    if "MELODY" in name:
        return "Melody"
    elif "PIANO" in name:
        return "Piano"
    elif "BRIDGE" in name:
        return "Bridge"
    
    if idx == 0:
        return "Melody"
    elif idx == 1:
        return "Bridge"
    else:
        return "Piano"

# =========================================================================
# 3. POP909 單首歌曲解析為 Compound Word 序列 (支援移調 shift)
# =========================================================================

def process_single_song_shifted(song_folder, vocab, shift=0, pos_per_beat=16, max_positions=128):
    """
    處理單首歌曲並施加 shift 半音的移調擴增：
    - 音高 Pitch + shift, 且邊界安全截斷至 [21, 108]
    - 和弦標籤同步移調 transpose_chord_label(chord, shift)
    """
    song_name = song_folder.name
    midi_path = song_folder / f"{song_name}.mid"
    beat_path = song_folder / "beat_midi.txt"
    chord_path = song_folder / "chord_midi.txt"

    if not midi_path.exists() or not beat_path.exists() or not chord_path.exists():
        return None

    midi_data = pretty_midi.PrettyMIDI(str(midi_path))

    # 1. 解析節拍資訊
    beat_times, beat_orders = [], []
    with open(beat_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if not parts: continue
            beat_times.append(round(float(parts[0]), 6))
            beat_orders.append(float(parts[2]) if len(parts) > 2 else 0.0)

    beat_info = get_beat_info(beat_orders)

    # 2. 解析和弦事件並同步移調
    chord_events = []
    with open(chord_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 3: continue
            c_start, c_end, raw_chord = float(parts[0]), float(parts[1]), parts[2]
            bar, pos, _ = time_to_grid(c_start, beat_times, beat_info, pos_per_beat)

            # 和弦移調防呆處理
            shifted_chord = transpose_chord_label(raw_chord, shift) if shift != 0 else raw_chord
            chord_events.append({
                "bar": bar,
                "pos": pos,
                "chord": shifted_chord
            })

    # 3. 分軌解析音符事件並同步移調 (MELODY, PIANO, BRIDGE)
    note_events = []
    for track_idx, inst in enumerate(midi_data.instruments):
        track_type = identify_track_type(inst, track_idx)
        for note in inst.notes:
            bar, pos, b_len = time_to_grid(note.start, beat_times, beat_info, pos_per_beat)
            dur = max(1, min(max_positions * 2, int(((note.end - note.start) / b_len) * pos_per_beat)))
            vel = max(1, note.velocity // 4 * 4 + 1)

            # 音高移調與 21~108 鋼琴物理鍵位防呆安全截斷
            raw_shifted_pitch = note.pitch + shift
            pitch = max(21, min(108, raw_shifted_pitch))

            note_events.append({
                "bar": bar,
                "pos": pos,
                "track": track_type,
                "pitch": pitch,
                "vel": vel,
                "dur": dur
            })

    # 4. 按小節分組
    bars_chord = {}
    for c in chord_events:
        bars_chord.setdefault(c["bar"], []).append(c)

    bars_notes = {}
    for n in note_events:
        bars_notes.setdefault(n["bar"], []).append(n)

    all_bars = sorted(list(set(list(bars_chord.keys()) + list(bars_notes.keys()))))
    if not all_bars:
        return None

    first_note_bar = None
    for b in all_bars:
        if b in bars_notes and len(bars_notes[b]) > 0:
            first_note_bar = b
            break

    if first_note_bar is None:
        return None

    max_bar = all_bars[-1]

    # 5. 按照小節交錯 (Bar-by-Bar Interleaving) 順序打包：
    #    [Bar] -> [Chord(s)] -> [Melody] -> [Piano] -> [Bridge]
    cp_sequence = []

    # <BOS>
    cp_sequence.append([vocab["Track_Type"]["<BOS>"], 0, 0, 0, 0, 0])

    for b in range(first_note_bar, max_bar + 1):
        # [Step 1] [Bar]
        cp_sequence.append([vocab["Track_Type"]["Bar"], 0, 0, 0, 0, 0])

        # [Step 2] [Chord]
        b_chords = bars_chord.get(b, [])
        if b_chords:
            b_chords.sort(key=lambda x: x["pos"])
            prev_c = None
            for c in b_chords:
                if c["chord"] != prev_c:
                    c_label = c["chord"] if c["chord"] in vocab["Chord"] else "N"
                    cp_sequence.append([
                        vocab["Track_Type"]["Chord"],
                        vocab["Position"].get(f"Pos_{c['pos']}", 0),
                        0,  # Pitch <IGN>
                        0,  # Dur <IGN>
                        0,  # Vel <IGN>
                        vocab["Chord"].get(c_label, vocab["Chord"]["N"])
                    ])
                    prev_c = c["chord"]
        else:
            cp_sequence.append([
                vocab["Track_Type"]["Chord"],
                vocab["Position"]["Pos_0"],
                0, 0, 0,
                vocab["Chord"]["N"]
            ])

        # [Step 3 ~ 5] 音符交錯：Melody -> Piano -> Bridge
        b_notes = bars_notes.get(b, [])
        for target_track in ["Melody", "Piano", "Bridge"]:
            track_notes = [n for n in b_notes if n["track"] == target_track]
            if not track_notes:
                continue

            track_notes.sort(key=lambda x: (x["pos"], x["pitch"]))

            for n in track_notes:
                pos_tok = f"Pos_{n['pos']}"
                pitch_tok = f"Pitch_{n['pitch']}"
                dur_tok = f"Dur_{n['dur']}"
                vel_tok = f"Vel_{n['vel']}"

                cp_sequence.append([
                    vocab["Track_Type"][target_track],
                    vocab["Position"].get(pos_tok, 0),
                    vocab["Pitch"].get(pitch_tok, 0),
                    vocab["Duration"].get(dur_tok, 0),
                    vocab["Velocity"].get(vel_tok, 0),
                    0   # Chord <IGN>
                ])

    # <EOS>
    cp_sequence.append([vocab["Track_Type"]["<EOS>"], 0, 0, 0, 0, 0])

    return np.array(cp_sequence, dtype=np.int16)

# =========================================================================
# 4. 主執行流程
# =========================================================================

def main():
    args = parse_args()

    dataset_path = pathlib.Path(args.dataset_path) if args.dataset_path else PROJECT_ROOT / "POP909" / "training"
    if not dataset_path.exists():
        dataset_path = SCRIPT_DIR.parent / "POP909" / "training"

    output_dir = pathlib.Path(args.output_dir) if args.output_dir else SCRIPT_DIR / "data"
    output_dir.mkdir(parents=True, exist_ok=True)

    shifts = [int(s.strip()) for s in args.pitch_shifts.split(",") if s.strip()]
    print("=" * 60)
    print(" [Compound Word (CP) Tokenization + Pitch Shifting Augmentation]")
    print("=" * 60)
    print(f"資料集路徑: {dataset_path}")
    print(f"輸出目錄: {output_dir}")
    print(f"資料擴增移調半音數: {shifts} (擴增倍率: {len(shifts)}x)")

    song_folders = sorted([d for d in dataset_path.iterdir() if d.is_dir()])
    print(f"共發現 {len(song_folders)} 首歌曲資料夾。")

    # 步驟 1: 預先收集全資料集所有原始和弦，以及所有移調後可能生成的和弦
    print("\n[1/3] 正在收集全資料集原始與移調後的所有和弦標籤...")
    all_chord_labels = set()
    for sf in song_folders:
        cf = sf / "chord_midi.txt"
        if cf.exists():
            with open(cf, "r", encoding="utf-8") as f:
                for line in f:
                    p = line.strip().split()
                    if len(p) >= 3 and p[2] != "N":
                        raw_c = p[2]
                        all_chord_labels.add(raw_c)
                        # 將所有預定移調後的可能結果也納入詞彙表，確保 100% 不會產生 OOV
                        for s in shifts:
                            if s != 0:
                                all_chord_labels.add(transpose_chord_label(raw_c, s))

    print(f"共萃取出 {len(all_chord_labels)} 種相異和弦標籤 (已涵蓋所有移調衍生和弦)。")

    # 步驟 2: 建立 6 個維度的詞彙表
    max_positions = args.max_beats_per_bar * args.pos_per_beat
    vocab = build_vocabularies(all_chord_labels, args.pos_per_beat, args.max_beats_per_bar)

    print("\n[2/3] 詞彙表維度大小 (Vocab Sizes):")
    for dim_name, v_dict in vocab.items():
        print(f"  - {dim_name:<12}: {len(v_dict):>4} tokens (Index 0 = <IGN>)")

    vocab_file = output_dir / "cp_vocab.json"
    with open(vocab_file, "w", encoding="utf-8") as f:
        json.dump(vocab, f, indent=2)
    print(f"詞彙表已儲存至: {vocab_file}")

    # 步驟 3: 批量處理每首歌曲並執行移調擴增
    print("\n[3/3] 開始轉換全曲並執行移調資料擴增...")
    all_sequences = {}
    total_tokens = 0

    for sf in song_folders:
        for shift in shifts:
            seq_mat = process_single_song_shifted(
                sf, vocab, shift=shift, pos_per_beat=args.pos_per_beat, max_positions=max_positions
            )
            if seq_mat is not None and len(seq_mat) > 10:
                shift_tag = f"s{shift:+d}" if shift != 0 else "orig"
                seq_key = f"{sf.name}_{shift_tag}"
                all_sequences[seq_key] = seq_mat
                total_tokens += len(seq_mat)

    expected_total = len(song_folders) * len(shifts)
    print(f"\n轉換完成！成功生成 {len(all_sequences)} / {expected_total} 個訓練序列 (包含擴增)。")
    print(f"全資料集總 CP Token 步數: {total_tokens:,} 步")

    # 匯出 .npz 壓縮檔
    output_npz = output_dir / "cp_sequences.npz"
    np.savez_compressed(output_npz, **all_sequences)
    print(f"二進位訓練資料集已輸出至: {output_npz} ({output_npz.stat().st_size / 1e6:.2f} MB)")
    print("=" * 60)

if __name__ == "__main__":
    main()

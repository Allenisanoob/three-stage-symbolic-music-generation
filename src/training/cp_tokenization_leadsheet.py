"""
cp_tokenization_leadsheet.py
階段一「模型零」(專職作曲家 / Lead Sheet Generator) 專用前處理腳本：
- 每個小節嚴格只保留: [Bar] -> [Chord] -> [Melody]
- 完全剔除 Piano 與 Bridge 軌道，大幅縮短序列長度，專注學習和聲進行與旋律發展邏輯
- 沿用相容的 6D Compound Word 格式與詞彙表，確保生成的 Lead Sheet 可直接無縫送入階段二「模型一」
- 支援 Pitch Shifting 資料擴增 (-1, 0, +1 半音)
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
import pretty_midi
import numpy as np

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
    return bar_idx, pos, max(0.001, b_end - b_start)

def process_single_song_leadsheet(song_folder, vocab, shift=0, pos_per_beat=16, max_positions=128):
    """
    僅處理單首歌曲的 Chord 與 Melody，剔除 Piano 與 Bridge
    """
    song_name = song_folder.name
    midi_path = song_folder / f"{song_name}.mid"
    beat_path = song_folder / "beat_midi.txt"
    chord_path = song_folder / "chord_midi.txt"

    if not midi_path.exists() or not beat_path.exists() or not chord_path.exists():
        return None

    midi_data = pretty_midi.PrettyMIDI(str(midi_path))

    # 1. 節拍
    beat_times, beat_orders = [], []
    with open(beat_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if not parts: continue
            beat_times.append(round(float(parts[0]), 6))
            beat_orders.append(float(parts[2]) if len(parts) > 2 else 0.0)

    beat_info = get_beat_info(beat_orders)

    # 2. 和弦
    chord_events = []
    with open(chord_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 3: continue
            c_start, c_end, raw_chord = float(parts[0]), float(parts[1]), parts[2]
            bar, pos, _ = time_to_grid(c_start, beat_times, beat_info, pos_per_beat)
            shifted_chord = transpose_chord_label(raw_chord, shift) if shift != 0 else raw_chord
            chord_events.append({
                "bar": bar,
                "pos": pos,
                "chord": shifted_chord
            })

    # 3. 僅解析 MELODY 軌道
    melody_notes = []
    for track_idx, inst in enumerate(midi_data.instruments):
        name = inst.name.strip().upper()
        # 嚴格只提取 MELODY 軌
        if "MELODY" in name or (track_idx == 0 and len(midi_data.instruments) > 1 and "PIANO" not in name):
            for note in inst.notes:
                bar, pos, b_len = time_to_grid(note.start, beat_times, beat_info, pos_per_beat)
                dur = max(1, min(max_positions * 2, int(((note.end - note.start) / b_len) * pos_per_beat)))
                vel = max(1, note.velocity // 4 * 4 + 1)
                pitch = max(21, min(108, note.pitch + shift))
                melody_notes.append({
                    "bar": bar,
                    "pos": pos,
                    "pitch": pitch,
                    "vel": vel,
                    "dur": dur
                })

    # 若該曲沒有任何旋律音符，跳過
    if not melody_notes:
        return None

    # 4. 按小節分組
    bars_chord = {}
    for c in chord_events:
        bars_chord.setdefault(c["bar"], []).append(c)

    bars_melody = {}
    for m in melody_notes:
        bars_melody.setdefault(m["bar"], []).append(m)

    all_melody_bars = sorted(list(bars_melody.keys()))
    if not all_melody_bars:
        return None

    first_bar = all_melody_bars[0]
    last_bar = all_melody_bars[-1]

    # 5. 打包 Lead Sheet Compound Word 序列: [Bar] -> [Chord] -> [Melody]
    cp_seq = [[vocab["Track_Type"]["<BOS>"], 0, 0, 0, 0, 0]]

    for b in range(first_bar, last_bar + 1):
        # [Step 1] [Bar]
        cp_seq.append([vocab["Track_Type"]["Bar"], 0, 0, 0, 0, 0])

        # [Step 2] [Chord]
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

        # [Step 3] [Melody Notes]
        b_mel = bars_melody.get(b, [])
        b_mel.sort(key=lambda x: (x["pos"], x["pitch"]))
        for m in b_mel:
            cp_seq.append([
                vocab["Track_Type"]["Melody"],
                vocab["Position"].get(f"Pos_{m['pos']}", 0),
                vocab["Pitch"].get(f"Pitch_{m['pitch']}", 0),
                vocab["Duration"].get(f"Dur_{m['dur']}", 0),
                vocab["Velocity"].get(f"Vel_{m['vel']}", 0),
                0
            ])

    # <EOS>
    cp_seq.append([vocab["Track_Type"]["<EOS>"], 0, 0, 0, 0, 0])
    return np.array(cp_seq, dtype=np.int16)

def parse_args():
    parser = argparse.ArgumentParser(description="Process POP909 into Lead Sheet (Chord + Melody only) CP sequences.")
    parser.add_argument("--dataset_path", type=str, default="", help="Path to POP909 training directory")
    parser.add_argument("--output_dir", type=str, default="", help="Output directory for leadsheet data")
    parser.add_argument("--pitch_shifts", type=str, default="-1,0,1", help="Pitch shift semitones")
    return parser.parse_args()

def main():
    args = parse_args()

    dataset_path = pathlib.Path(args.dataset_path) if args.dataset_path else PROJECT_ROOT / "POP909" / "training"
    if not dataset_path.exists():
        dataset_path = SCRIPT_DIR.parent / "POP909" / "training"

    output_dir = pathlib.Path(args.output_dir) if args.output_dir else SCRIPT_DIR / "data_leadsheet"
    output_dir.mkdir(parents=True, exist_ok=True)

    # 沿用現有完備的詞彙表 (包含全移調和弦與標準音高/位置)，確保與模型一完全相容！
    existing_vocab_file = SCRIPT_DIR / "data" / "cp_vocab.json"
    if existing_vocab_file.exists():
        with open(existing_vocab_file, "r", encoding="utf-8") as f:
            vocab = json.load(f)
        print(f"--> 成功沿用相容詞彙表: {existing_vocab_file}")
    else:
        raise FileNotFoundError(f"找不到標準詞彙表: {existing_vocab_file}")

    # 儲存副本至 data_leadsheet/
    with open(output_dir / "cp_vocab.json", "w", encoding="utf-8") as f:
        json.dump(vocab, f, indent=2)

    shifts = [int(s.strip()) for s in args.pitch_shifts.split(",") if s.strip()]
    song_folders = sorted([d for d in dataset_path.iterdir() if d.is_dir()])

    print("=" * 65)
    print(" [階段一：模型零 (專職作曲家 / Lead Sheet Generator) 資料前處理]")
    print(f" 資料集來源: {dataset_path} (共 {len(song_folders)} 首)")
    print(f" 輸出資料夾: {output_dir}")
    print(f" 移調擴增: {shifts}")
    print("=" * 65)

    all_sequences = {}
    total_tokens = 0
    total_bars = 0

    for sf in song_folders:
        for shift in shifts:
            seq_mat = process_single_song_leadsheet(sf, vocab, shift=shift)
            if seq_mat is not None and len(seq_mat) > 10:
                shift_tag = f"s{shift:+d}" if shift != 0 else "orig"
                seq_key = f"{sf.name}_{shift_tag}"
                all_sequences[seq_key] = seq_mat
                total_tokens += len(seq_mat)
                bars_in_song = int(np.sum(seq_mat[:, 0] == vocab["Track_Type"]["Bar"]))
                total_bars += bars_in_song

    output_npz = output_dir / "cp_sequences_leadsheet.npz"
    np.savez_compressed(output_npz, **all_sequences)

    avg_len = total_tokens / max(1, len(all_sequences))
    avg_bars = total_bars / max(1, len(all_sequences))
    tokens_per_bar = total_tokens / max(1, total_bars)

    print(f"\nLead Sheet 前處理完成！")
    print(f"  - 成功生成序列: {len(all_sequences)} 條")
    print(f"  - 總 Token 數: {total_tokens:,} 步")
    print(f"  - 平均每首長度: {avg_len:.1f} Tokens (平均 {avg_bars:.1f} 小節)")
    print(f"  - 平均每小節僅需: {tokens_per_bar:.2f} Tokens (相比全軌大幅縮短 ~4 倍！)")
    print(f"  - 檔案輸出至: {output_npz} ({output_npz.stat().st_size / 1e6:.2f} MB)")
    print("=" * 65)

if __name__ == "__main__":
    main()

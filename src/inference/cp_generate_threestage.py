"""
cp_generate_threestage.py
三階段層次化符號音樂生成引擎 (Three-Stage Hierarchical / Cascaded Music Generation Engine):

架構分工:
- 階段一：和弦小模型 (Stage 1: Chord/Form Generator, cp_model_chord.py)
  自迴歸預測 32 小節乾淨和聲進行: [Bar] -> [Chord(s)]
- 階段二：旋律作曲模型 (Stage 2: Lead Melodist, checkpoints_leadsheet/)
  以強制引導 (Forced Forcing) 鎖定 Stage 1 和弦，自迴歸填補主旋律 [Melody]，套用 Opt 3 調式遮蔽外掛
- 階段三：伴奏編曲模型 (Stage 3: Accompaniment Arranger, checkpoints_reg/)
  以強制引導 (Forced Forcing) 鎖定 Stage 2 完整藍圖，自迴歸編寫 [Piano] 與 [Bridge]，套用 5 大伴奏硬防呆

支援任務:
- Task A: 無條件 32 小節作曲與編曲 (20 首)
- Task B: 提示續寫 (3 首 x 3 種溫度 = 9 首)
- Bonus:  旋律條件伴奏編曲 (10 首)
"""

import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

import csv
import json
import random
import bisect
import pathlib
import argparse
import numpy as np
import pretty_midi
import torch
import torch.nn.functional as F

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent

for sub in [SCRIPT_DIR, PROJECT_ROOT / "src" / "models", PROJECT_ROOT / "src" / "evaluation"]:
    if str(sub) not in sys.path:
        sys.path.insert(0, str(sub))

from cp_model import CPMusicTransformer
from cp_model_chord import CPChordTransformer
from cp_generate import (
    compute_piece_pitch_entropy,
    compute_piece_groove_similarity,
    load_prompt_b_tokens,
    load_bonus_prompt
)

# =========================================================================
# 1. 採樣核心與樂理工具函數
# =========================================================================

def sample_multinomial(logits, temperature=0.9, top_k=30, top_p=0.9):
    if temperature <= 0.01:
        return torch.argmax(logits, dim=-1).item()

    logits = logits / temperature

    if top_k > 0:
        k = min(top_k, logits.size(-1))
        v, _ = torch.topk(logits, k)
        logits[logits < v[-1]] = -float("Inf")

    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        sorted_indices_to_remove = cumulative_probs > top_p
        sorted_indices_to_remove[1:] = sorted_indices_to_remove[:-1].clone()
        sorted_indices_to_remove[0] = False
        indices_to_remove = sorted_indices[sorted_indices_to_remove]
        logits[indices_to_remove] = -float("Inf")

    probs = F.softmax(logits, dim=-1)
    if torch.isnan(probs).any() or probs.sum() <= 0:
        return torch.argmax(logits).item()
    return torch.multinomial(probs, num_samples=1).item()

def get_diatonic_scale_pitch_classes(chord_str):
    """
    依據和弦標籤 (如 C:maj, A:min, G:7) 解析和弦內音與自然調式音階 (Pitch Classes 0~11)。
    回傳 (chord_pcs: set, scale_pcs: set)。若無法解析則回傳 (None, None)。
    """
    if not chord_str or ":" not in chord_str:
        return None, None
    parts = chord_str.split(":", 1)
    root = parts[0].strip()
    quality = parts[1].strip().split("/")[0]

    NOTE_PITCH_CLASS = {
        "C": 0, "B#": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3,
        "E": 4, "Fb": 4, "F": 5, "E#": 5, "F#": 6, "Gb": 6, "G": 7,
        "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11, "Cb": 11,
    }
    if root not in NOTE_PITCH_CLASS:
        return None, None
    r_pc = NOTE_PITCH_CLASS[root]

    is_minor = any(m in quality for m in ["min", "dim", "hdim"])
    if is_minor:
        scale_intervals = [0, 2, 3, 5, 7, 8, 10]
        chord_intervals = [0, 3, 7]
        if "7" in quality or "b7" in quality:
            chord_intervals.append(10)
    else:
        scale_intervals = [0, 2, 4, 5, 7, 9, 11]
        if "7" in quality and "maj7" not in quality:
            scale_intervals = [0, 2, 4, 5, 7, 9, 10]
        chord_intervals = [0, 4, 7]
        if "maj7" in quality:
            chord_intervals.append(11)
        elif "7" in quality:
            chord_intervals.append(10)
        elif "sus4" in quality:
            chord_intervals = [0, 5, 7]
        elif "sus2" in quality:
            chord_intervals = [0, 2, 7]

    scale_pcs = set((r_pc + interval) % 12 for interval in scale_intervals)
    chord_pcs = set((r_pc + interval) % 12 for interval in chord_intervals)
    return chord_pcs, scale_pcs

ROOT_TO_INT = {
    'C': 0, 'B#': 0, 'C#': 1, 'Db': 1, 'D': 2, 'D#': 3, 'Eb': 3,
    'E': 4, 'Fb': 4, 'F': 5, 'E#': 5, 'F#': 6, 'Gb': 6, 'G': 7,
    'G#': 8, 'Ab': 8, 'A': 9, 'A#': 10, 'Bb': 10, 'B': 11, 'Cb': 11
}
INT_TO_ROOT = ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B']

POPULAR_KEYS = [
    ("C", "maj"), ("G", "maj"), ("D", "maj"), ("A", "maj"),
    ("F", "maj"), ("Bb", "maj"), ("Eb", "maj")
]

def get_allowed_chords_for_key(key_root_str, mode="maj"):
    """
    全部以大調和聲思維為基準，涵蓋自然順階和弦、副屬和弦、
    以及常見銜接/經過和弦 (ivmin, ivmin6, IV#hdim7, vmin, vmin7, V#dim7, bVII 等)。
    """
    if key_root_str not in ROOT_TO_INT:
        return None
    r = ROOT_TO_INT[key_root_str]
    allowed = set()

    ENHARMONICS = {
        'C#': 'Db', 'Db': 'C#', 'D#': 'Eb', 'Eb': 'D#',
        'F#': 'Gb', 'Gb': 'F#', 'G#': 'Ab', 'Ab': 'G#',
        'A#': 'Bb', 'Bb': 'A#'
    }

    # 全部以大調進行思考 (Major Harmony Framework)
    degrees = [
        (0, ["maj", "maj7", "maj6", "sus2", "sus4", "7"]),          # I & V/IV
        (2, ["min", "min7", "min6", "7"]),                          # ii & V/V
        (4, ["min", "min7", "7"]),                                  # iii & V/vi
        (5, ["maj", "maj7", "maj6", "sus2", "sus4", "min", "min6", "min7"]), # IV & iv (ivmin, ivmin6)
        (6, ["hdim7", "dim", "dim7"]),                              # IV#hdim7 / #iv°7 (經過半減七/減七)
        (7, ["maj", "7", "sus4", "maj7", "min", "min7"]),           # V & v (vmin, vmin7)
        (8, ["dim", "dim7", "hdim7"]),                              # V#dim7 / #v°7 (銜接 vi 的升五度經過和弦)
        (9, ["min", "min7", "7"]),                                  # vi & V/ii
        (10, ["maj", "7"]),                                         # bVII (Backdoor Cadence)
        (11, ["dim", "hdim7"])                                      # vii°
    ]

    for interval, quals in degrees:
        root_name = INT_TO_ROOT[(r + interval) % 12]
        alt_root = ENHARMONICS.get(root_name, root_name)
        for q in quals:
            allowed.add(f"{root_name}:{q}")
            if alt_root != root_name:
                allowed.add(f"{alt_root}:{q}")

    return allowed

# =========================================================================
# 2. 模型載入器
# =========================================================================

def load_chord_generator_model(ckpt_path, vocab_path, device):
    print(f"[階段一：和弦小模型] 載入 Checkpoint: {ckpt_path}")
    if not pathlib.Path(vocab_path).exists():
        raise FileNotFoundError(f"找不到和弦詞彙表: {vocab_path}")
    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab_chord = json.load(f)

    vocab_sizes = {dim: len(vocab_chord[dim]) for dim in ["Type", "Position", "Duration", "Chord"]}
    checkpoint = torch.load(ckpt_path, map_location=device)
    cfg = checkpoint.get("model_config", {"d_model": 128, "n_layer": 4, "n_head": 4, "max_seq_len": 512})

    model = CPChordTransformer(
        vocab_sizes=vocab_sizes,
        d_model=cfg.get("d_model", 128),
        n_layer=cfg.get("n_layer", 4),
        n_head=cfg.get("n_head", 4),
        max_seq_len=cfg.get("max_seq_len", 512)
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    idx2tok_chord = {
        dim: {v: k for k, v in vocab_chord[dim].items()}
        for dim in vocab_chord
    }
    print(f"--> [階段一：和弦小模型] 載入完成！(Epoch: {checkpoint.get('epoch', '?')}, Val Loss: {checkpoint.get('val_loss', 0.0):.4f})")
    return model, vocab_chord, idx2tok_chord

def load_standard_cp_model(ckpt_path, device, role="模型", vocab_path=None):
    print(f"[{role}] 正在載入模型: {ckpt_path}")
    ckpt_p = pathlib.Path(ckpt_path)
    if vocab_path is None or not pathlib.Path(vocab_path).exists():
        candidates = [
            ckpt_p.parent / "cp_vocab.json",
            SCRIPT_DIR / "checkpoints" / "arranger" / "cp_vocab.json",
            SCRIPT_DIR / "checkpoints" / "leadsheet" / "cp_vocab.json",
            SCRIPT_DIR / "data" / "cp_vocab.json",
            SCRIPT_DIR / "data_leadsheet" / "cp_vocab.json"
        ]
        for c in candidates:
            if c.exists():
                vocab_path = c
                break
    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab = json.load(f)

    vocab_sizes = {dim: len(vocab[dim]) for dim in vocab}
    checkpoint = torch.load(ckpt_path, map_location=device)
    cfg = checkpoint.get("model_config", {})

    model = CPMusicTransformer(
        vocab_sizes=vocab_sizes,
        d_model=cfg.get("d_model", 512),
        n_layer=cfg.get("n_layer", 8),
        n_head=cfg.get("n_head", 8),
        max_seq_len=cfg.get("max_seq_len", 1024),
        dropout=cfg.get("dropout", 0.2),
        label_smoothing=cfg.get("label_smoothing", 0.1)
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    idx2tok = {dim: {v: k for k, v in vocab[dim].items()} for dim in vocab}
    print(f"--> [{role}] 載入完成！(Epoch: {checkpoint.get('epoch', '?')}, Val Loss: {checkpoint.get('val_loss', 0.0):.4f})")
    return model, vocab, idx2tok

# =========================================================================
# 3. MIDI 還原與 Velocity 平滑化
# =========================================================================

def cp_to_midi_smoothed(cp_tokens, vocab, idx2tok, beat_times=None, beat_orders=None,
                        default_tempo=120, pos_per_beat=16, vel_min=60, vel_max=85):
    has_beat_grid = (beat_times is not None and len(beat_times) >= 2 and beat_orders is not None)
    if has_beat_grid:
        avg_beat_len = (beat_times[-1] - beat_times[0]) / max(1, len(beat_times) - 1)
        calc_bpm = 60.0 / avg_beat_len
    else:
        calc_bpm = default_tempo
        avg_beat_len = 60.0 / default_tempo

    midi = pretty_midi.PrettyMIDI(initial_tempo=calc_bpm)
    melody_inst = pretty_midi.Instrument(program=0, name="MELODY")
    piano_inst = pretty_midi.Instrument(program=0, name="PIANO")
    bridge_inst = pretty_midi.Instrument(program=0, name="BRIDGE")

    instruments = {"Melody": melody_inst, "Piano": piano_inst, "Bridge": bridge_inst}

    if has_beat_grid:
        downbeat_indices = [i for i, order in enumerate(beat_orders) if order == 1.0]
        beats_per_bar = downbeat_indices[1] - downbeat_indices[0] if len(downbeat_indices) >= 2 else 4
        first_downbeat_idx = downbeat_indices[0] if downbeat_indices else 0

        beat_info = []
        bar_idx = -1
        beat_in_bar = 0
        for i in range(len(beat_orders)):
            if beat_orders[i] == 1.0 or bar_idx == -1:
                bar_idx += 1
                beat_in_bar = 0
            beat_info.append((bar_idx, beat_in_bar))
            beat_in_bar += 1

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
        track_name = idx2tok["Track_Type"].get(track_idx, "<IGN>")

        if track_name == "Bar":
            current_bar_idx += 1
            continue

        if track_name in ["Melody", "Piano", "Bridge"]:
            if current_bar_idx < 0:
                current_bar_idx = 0

            pos_tok = idx2tok["Position"].get(int(step[1]), "Pos_0")
            pitch_tok = idx2tok["Pitch"].get(int(step[2]), "Pitch_60")
            dur_tok = idx2tok["Duration"].get(int(step[3]), "Dur_4")
            vel_tok = idx2tok["Velocity"].get(int(step[4]), "Vel_64")

            try: pos = int(pos_tok.split("_")[1])
            except Exception: pos = 0
            try: pitch = int(pitch_tok.split("_")[1])
            except Exception: pitch = 60
            try: dur = int(dur_tok.split("_")[1])
            except Exception: dur = 4
            try: raw_vel = int(vel_tok.split("_")[1])
            except Exception: raw_vel = 64

            if track_name == "Melody":
                final_vel = min(110, max(65, raw_vel))
            else:
                final_vel = min(vel_max, max(vel_min, raw_vel))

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
            note = pretty_midi.Note(
                velocity=final_vel,
                pitch=min(108, max(21, pitch)),
                start=start_sec,
                end=end_sec
            )
            instruments[track_name].notes.append(note)

    for name in ["Melody", "Piano", "Bridge"]:
        if len(instruments[name].notes) > 0 or name in ["Melody", "Piano"]:
            midi.instruments.append(instruments[name])

    return midi

def assemble_task_b_midi(orig_midi_path, full_seq, standard_vocab, idx2tok,
                         beat_times, pos_per_beat=16, prompt_bars=8,
                         vel_min=60, vel_max=85):
    """
    組裝 Task B 的 MIDI：
    1. 前 prompt_bars 小節（t < t_prompt_end）：100% 原樣複製 orig_midi 中的音符，保證真品前奏完全不動！
    2. 設定正確的歌曲 BPM（由 beat_times 計算得出），徹底消除 120 BPM 預設偏差。
    3. 續寫小節（bar >= prompt_bars）：從 full_seq 提取音符，自 t_prompt_end 嚴格線性向後延伸，無縫銜接。
    """
    orig_midi = pretty_midi.PrettyMIDI(str(orig_midi_path))

    avg_beat_len = (beat_times[-1] - beat_times[0]) / max(1, len(beat_times) - 1)
    prompt_bpm = 60.0 / avg_beat_len
    prompt_bar_len = 4.0 * avg_beat_len
    t_prompt_end = beat_times[-1]

    midi_out = pretty_midi.PrettyMIDI(initial_tempo=prompt_bpm)

    inst_map = {}
    for inst in orig_midi.instruments:
        name_upper = inst.name.strip().upper()
        new_inst = pretty_midi.Instrument(program=int(inst.program), is_drum=inst.is_drum, name=name_upper)
        for n in inst.notes:
            if n.start < t_prompt_end:
                new_inst.notes.append(pretty_midi.Note(
                    velocity=int(n.velocity),
                    pitch=int(n.pitch),
                    start=float(n.start),
                    end=min(float(t_prompt_end + 0.1), float(n.end))
                ))
        inst_map[name_upper] = new_inst

    for required_name in ["MELODY", "PIANO", "BRIDGE"]:
        if required_name not in inst_map:
            inst_map[required_name] = pretty_midi.Instrument(program=0, is_drum=False, name=required_name)

    current_bar_idx = -1
    for step in full_seq:
        track_idx = int(step[0])
        track_name = idx2tok["Track_Type"].get(track_idx, "<IGN>")

        if track_name == "Bar":
            current_bar_idx += 1
            continue

        if current_bar_idx < prompt_bars:
            continue

        if track_name in ["Melody", "Piano", "Bridge"]:
            pos_tok = idx2tok["Position"].get(int(step[1]), "Pos_0")
            pitch_tok = idx2tok["Pitch"].get(int(step[2]), "Pitch_60")
            dur_tok = idx2tok["Duration"].get(int(step[3]), "Dur_4")
            vel_tok = idx2tok["Velocity"].get(int(step[4]), "Vel_64")

            try: pos = int(pos_tok.split("_")[1])
            except Exception: pos = 0
            try: pitch = int(pitch_tok.split("_")[1])
            except Exception: pitch = 60
            try: dur = int(dur_tok.split("_")[1])
            except Exception: dur = 4
            try: raw_vel = int(vel_tok.split("_")[1])
            except Exception: raw_vel = 64

            if track_name == "Melody":
                final_vel = min(110, max(65, raw_vel))
            else:
                final_vel = min(vel_max, max(vel_min, raw_vel))

            bar_offset = current_bar_idx - prompt_bars
            bar_start_sec = t_prompt_end + bar_offset * prompt_bar_len
            start_sec = bar_start_sec + (pos / float(pos_per_beat)) * avg_beat_len
            end_sec = max(start_sec + 0.04, start_sec + (dur / float(pos_per_beat)) * avg_beat_len)

            note = pretty_midi.Note(
                velocity=final_vel,
                pitch=min(108, max(21, pitch)),
                start=start_sec,
                end=end_sec
            )
            inst_map[track_name.upper()].notes.append(note)

    for name in ["MELODY", "PIANO", "BRIDGE"]:
        if len(inst_map[name].notes) > 0 or name in ["MELODY", "PIANO"]:
            midi_out.instruments.append(inst_map[name])

    return midi_out, prompt_bpm

# =========================================================================
# 4. 階段一：和弦小模型 (生成 32 小節和聲進程序列)
# =========================================================================

def generate_chord_progression_stage1(model_chord, vocab_chord, idx2tok_chord, device,
                                      target_bars=32, prompt_chord_events=None,
                                      key_root="auto", key_mode="auto",
                                      temp_intro=0.86, temp_body=0.74,
                                      top_k=5, top_p=0.90,
                                      chord_rep_penalty=0.6,
                                      echo_bonus=1.6,
                                      motif_reuse_prob=0.70,
                                      dynamic_temp=True):
    """
    呼叫微縮 GPT-2 和弦小模型，生成或續寫 32 小節乾淨和弦進行 (Opt 5: 隨機主題擲骰 70/30 與週期呼吸版):
    - 調性鎖定 (Key-Locked Diatonic Masking)
    - 徹底屏蔽 N 和弦 (禁止無和弦空白小節)
    - 首小節以主和弦 (Tonic I / i) 作為堅實起點
    - 4 小節週期性溫度震盪 (Cyclic Phrasing Breathing): 探索 (+0.06) -> 展開 (+0.02) -> 轉折 (-0.02) -> 終止收斂 (-0.08)
    - Stochastic Motif Coin-Flip (70% 借用、30% 全新):
      * 70% 機率判定為「借用 (Reuse)」：主動參考先前樂句 (p-1 或 p-2) 之對應小節和弦，前 3 小節全力施加回聲加權 (+1.6)，第 4 小節減半加權保留終止變奏空間；豁免歷史重複懲罰。
      * 30% 機率判定為「全新 (Fresh)」：完全不借用，開頭給予微小探索升溫 (+0.04)，全力施加重複懲罰驅使進入全新對比段落 (Verse/Chorus 對比)。
    - Top-k 縮減至 5，top_p 保持 0.90
    回傳: (bars_chord, chosen_key_str, form_desc)
    """
    bos_id = vocab_chord["Type"]["<BOS>"]
    bar_id = vocab_chord["Type"]["Bar"]
    chord_id = vocab_chord["Type"]["Chord"]
    n_chord_id = vocab_chord["Chord"].get("N", 0)

    bars_chord = {}
    recent_chords = []
    # 樂句曲式擲骰紀錄 (以 4 小節為一組 Phrase: p=0 為 Bars 0..3)
    phrase_decisions = {0: {"mode": "fresh", "source_phrase": None}}

    if prompt_chord_events is not None and len(prompt_chord_events) > 0:
        # Prompt 注入 (如 Task B 前 8 小節)
        seq = [[bos_id, 0, 0, 0]]
        prompt_max_bar = max(e["bar"] for e in prompt_chord_events)

        if key_root == "auto":
            for e in prompt_chord_events:
                if e.get("chord") and e["chord"] != "N":
                    c_clean = e["chord"].split("/")[0]
                    parts = c_clean.split(":")
                    if parts[0] in ROOT_TO_INT:
                        key_root = parts[0]
                        key_mode = "min" if (len(parts) > 1 and "min" in parts[1]) else "maj"
                        break
            if key_root == "auto":
                key_root, key_mode = "C", "maj"

        allowed_chords = get_allowed_chords_for_key(key_root, key_mode)
        tonic_chord = f"{key_root}:maj" if key_mode == "maj" else f"{key_root}:min"
        tonic_idx = vocab_chord["Chord"].get(tonic_chord, 1)

        for b in range(prompt_max_bar + 1):
            seq.append([bar_id, 0, 0, 0])
            b_chords = [e for e in prompt_chord_events if e["bar"] == b]
            b_chords.sort(key=lambda x: x["pos"])
            for c in b_chords:
                pos_tok = f"Pos_{c['pos']}"
                dur_tok = f"Dur_{c.get('dur', 32)}"
                p_idx = vocab_chord["Position"].get(pos_tok, 1)
                d_idx = vocab_chord["Duration"].get(dur_tok, 32)
                c_idx = vocab_chord["Chord"].get(c["chord"], tonic_idx)
                seq.append([chord_id, p_idx, d_idx, c_idx])
                bars_chord.setdefault(b, []).append({"pos": c["pos"], "dur": c.get("dur", 32), "chord_str": c["chord"]})
                recent_chords.append(c["chord"].split("/")[0])
        current_bars = prompt_max_bar + 1
    else:
        # Task A: 無條件隨機選擇熱門調性，以 Tonic 和弦開頭
        if key_root == "auto":
            key_root, key_mode = POPULAR_KEYS[np.random.randint(len(POPULAR_KEYS))]

        allowed_chords = get_allowed_chords_for_key(key_root, key_mode)
        tonic_chord = f"{key_root}:maj" if key_mode == "maj" else f"{key_root}:min"
        if tonic_chord not in vocab_chord["Chord"]:
            tonic_chord = f"{key_root}:maj" if f"{key_root}:maj" in vocab_chord["Chord"] else list(vocab_chord["Chord"].keys())[1]
        tonic_idx = vocab_chord["Chord"].get(tonic_chord, 1)

        pos_0_idx = vocab_chord["Position"].get("Pos_0", 1)
        dur_64_idx = vocab_chord["Duration"].get("Dur_64", 32)

        # 第 0 小節以 Tonic 坐鎮
        seq = [
            [bos_id, 0, 0, 0],
            [bar_id, 0, 0, 0],
            [chord_id, pos_0_idx, dur_64_idx, tonic_idx],
            [bar_id, 0, 0, 0]
        ]
        current_bars = 2
        bars_chord[0] = [{"pos": 0, "dur": 64, "chord_str": tonic_chord}]
        recent_chords = [tonic_chord]

    last_chord_pos = 0

    with torch.no_grad():
        for _ in range(target_bars * 8):
            input_tensor = torch.tensor([seq[-512:]], dtype=torch.long, device=device)
            out = model_chord(input_tensor)
            logits_dict = {dim: out["logits"][dim][0, -1, :].clone() for dim in model_chord.dim_names}

            # 只能預測 Bar 或 Chord
            t_l = logits_dict["Type"]
            mask = torch.ones_like(t_l, dtype=torch.bool)
            mask[bar_id] = False
            mask[chord_id] = False
            t_l[mask] = -float("Inf")

            curr_bar_num = current_bars - 1
            phrase_idx = curr_bar_num // 4
            bar_in_phrase = curr_bar_num % 4

            # Stochastic Motif Coin-Flip (70% 借用、30% 全新)
            if phrase_idx not in phrase_decisions:
                coin = random.random()
                if coin < motif_reuse_prob:
                    # 70% 借用 (Borrow from previous phrase)
                    # 大多數時候借用前一個樂句 (p - 1)；若 p >= 2 且隨機擲骰 < 0.3，借用 p - 2 (營造 ABAB 或 AABA 對稱結構)
                    if phrase_idx >= 2 and random.random() < 0.30:
                        src_p = phrase_idx - 2
                    else:
                        src_p = phrase_idx - 1
                    phrase_decisions[phrase_idx] = {"mode": "reuse", "source_phrase": src_p}
                else:
                    # 30% 全新 (Fresh exploration)
                    phrase_decisions[phrase_idx] = {"mode": "fresh", "source_phrase": None}

            decision = phrase_decisions.get(phrase_idx, {"mode": "fresh", "source_phrase": None})

            # 週期性樂句起伏呼吸 (4-bar cyclic temperature breathing):
            # 探索 (+0.06) -> 展開 (+0.02) -> 轉折 (-0.02) -> 終止收斂 (-0.08)
            if dynamic_temp:
                phrase_offsets = [0.06, 0.02, -0.02, -0.08]
                base_temp = temp_intro if curr_bar_num < 8 else temp_body
                if decision["mode"] == "fresh" and bar_in_phrase == 0:
                    base_temp += 0.04  # 全新段落首小節給予額外探索升溫，激發全新對比色彩
                curr_temp = max(0.55, min(1.1, base_temp + phrase_offsets[bar_in_phrase]))
            else:
                curr_temp = temp_intro

            type_idx = sample_multinomial(t_l, curr_temp, top_k=20, top_p=top_p)

            if type_idx == bar_id:
                current_bars += 1
                seq.append([bar_id, 0, 0, 0])
                last_chord_pos = 0
                if current_bars > target_bars:
                    break
                continue

            elif type_idx == chord_id:
                p_l = logits_dict["Position"]
                p_l[0] = -float("Inf")
                if last_chord_pos > 0 and last_chord_pos < len(p_l):
                    p_l[:last_chord_pos] = -float("Inf")
                pos_idx = sample_multinomial(p_l, curr_temp, top_k=top_k, top_p=top_p)
                last_chord_pos = pos_idx

                d_l = logits_dict["Duration"]
                d_l[0] = -float("Inf")
                dur_idx = sample_multinomial(d_l, curr_temp, top_k=top_k, top_p=top_p)

                c_l = logits_dict["Chord"]
                c_l[0] = -float("Inf")

                # 1. 屏蔽 N 和弦
                if n_chord_id in vocab_chord["Chord"].values():
                    c_l[n_chord_id] = -float("Inf")

                # 4 小節主題借用判定 (Stochastic Motif Borrowing)
                borrowed_chord = None
                if decision["mode"] == "reuse":
                    src_p = decision["source_phrase"]
                    src_bar = src_p * 4 + bar_in_phrase
                    if src_bar in bars_chord and len(bars_chord[src_bar]) > 0:
                        borrowed_chord = bars_chord[src_bar][0]["chord_str"].split("/")[0]

                # 回聲強度：樂句前 3 小節全力施加加權，第 4 小節 (終止式) 給予 0.5x 保留向心收束空間
                curr_echo_bonus = echo_bonus if bar_in_phrase < 3 else (echo_bonus * 0.5)

                is_first_chord_in_bar = (curr_bar_num not in bars_chord or len(bars_chord[curr_bar_num]) == 0)

                # 2. 調性順階和弦過濾 (Key-Locked Chord Masking) & 3. 70/30 樂句回聲加權 + 微弱 Repetition Penalty
                for c_tok, c_idx in vocab_chord["Chord"].items():
                    if c_tok in ["<IGN>", "N"]:
                        continue
                    base_c = c_tok.split("/")[0]

                    if allowed_chords and base_c not in allowed_chords:
                        c_l[c_idx] = -float("Inf")
                    else:
                        is_echo = False
                        # (a) Stochastic Motif 借用回聲加權
                        if is_first_chord_in_bar and decision["mode"] == "reuse" and borrowed_chord is not None:
                            if base_c == borrowed_chord:
                                c_l[c_idx] += curr_echo_bonus
                                is_echo = True

                        # (b) 和弦重複懲罰 (若為主題借用則豁免歷史次數懲罰；連續同和弦依舊懲罰)
                        if recent_chords and chord_rep_penalty > 0:
                            if not is_echo:
                                occ_c = recent_chords[-4:].count(base_c)
                                if occ_c > 0:
                                    c_l[c_idx] -= occ_c * chord_rep_penalty
                            # 與上一和弦完全相同時額外微弱懲罰，增加推進感
                            if recent_chords[-1] == base_c:
                                c_l[c_idx] -= chord_rep_penalty * 0.8

                # 防呆：若全部都被 mask 掉，恢復 Tonic
                if (c_l > -1e9).sum() == 0:
                    c_l[tonic_idx] = 0.0

                chord_idx = sample_multinomial(c_l, curr_temp, top_k=top_k, top_p=top_p)
                chord_str = idx2tok_chord["Chord"].get(chord_idx, tonic_chord)

                base_c = chord_str.split("/")[0]
                recent_chords.append(base_c)
                if len(recent_chords) > 10:
                    recent_chords.pop(0)

                pos_tok = idx2tok_chord["Position"].get(pos_idx, "Pos_0")
                dur_tok = idx2tok_chord["Duration"].get(dur_idx, "Dur_32")

                try: pos_val = int(pos_tok.split("_")[1])
                except Exception: pos_val = 0
                try: dur_val = int(dur_tok.split("_")[1])
                except Exception: dur_val = 32

                seq.append([chord_id, pos_idx, dur_idx, chord_idx])
                bars_chord.setdefault(current_bars - 1, []).append({
                    "pos": pos_val,
                    "dur": dur_val,
                    "chord_str": chord_str
                })

    # 確保所有小節都有至少一個和弦 (無和弦則填入 Tonic 主和弦，絕不留白)
    for b in range(target_bars):
        if b not in bars_chord or len(bars_chord[b]) == 0:
            bars_chord[b] = [{"pos": 0, "dur": 64, "chord_str": tonic_chord}]

    # 彙整曲式結構字串
    form_tokens = []
    for p in sorted(phrase_decisions.keys()):
        d = phrase_decisions[p]
        if p == 0:
            form_tokens.append("P0(Exp)")
        elif d["mode"] == "reuse":
            form_tokens.append(f"P{p}(Echo-P{d['source_phrase']})")
        else:
            form_tokens.append(f"P{p}(Fresh)")
    form_desc = "-".join(form_tokens)

    return bars_chord, f"{key_root} {key_mode}", form_desc

# =========================================================================
# 5. 階段二：旋律作曲模型 (在 Stage 1 和聲約束下，強制引導生成主旋律)
# =========================================================================

def generate_melody_conditioned_stage2(model_melody, bars_chord, standard_vocab, idx2tok, device,
                                       target_bars=32, prompt_melody_tokens=None,
                                       temperature=0.90, top_k=30, top_p=0.90,
                                       melody_rep_penalty=0.85,
                                       scale_mask_penalty=2.5):
    """
    以模型零 (Lead Sheet 模型) 在已知 Stage 1 和弦序列下，強制引導 (Forced Forcing) 生成主旋律 (Opt 3):
    - 逐小節鎖定注入 Stage 1 的 [Chord]
    - 遮蔽 Track_Type 的 Chord，禁止自發生成和弦
    - Opt 3 移除鄰近音級進加權，賦予旋律自由跳進與更豐富的起伏
    - 擴展重複懲罰範圍至 10 個音，並適度加重防跳針力度
    - 自然調式與和弦音引導 (Diatonic Masking)
    """
    bos_id = standard_vocab["Track_Type"]["<BOS>"]
    bar_id = standard_vocab["Track_Type"]["Bar"]
    chord_id = standard_vocab["Track_Type"]["Chord"]
    melody_id = standard_vocab["Track_Type"]["Melody"]

    seq = [[bos_id, 0, 0, 0, 0, 0]]

    # 若有 Prompt (Task B 前 8 小節)，先注入已知部分
    prompt_bars_melody = {}
    if prompt_melody_tokens is not None and len(prompt_melody_tokens) > 0:
        c_b = -1
        for step in prompt_melody_tokens:
            t = int(step[0])
            if t == bar_id:
                c_b += 1
            elif t == melody_id and c_b >= 0:
                prompt_bars_melody.setdefault(c_b, []).append(step)

    recent_melody_pitches = []

    for b in range(target_bars):
        # [Step 1] 注入 [Bar]
        seq.append([bar_id, 0, 0, 0, 0, 0])

        # [Step 2] 強制注入 Stage 1 已決定的和弦進行 (Forced Forcing Chord)
        b_chords = bars_chord.get(b, [{"pos": 0, "dur": 64, "chord_str": "N"}])
        b_chords.sort(key=lambda x: x["pos"])
        
        current_bar_primary_chord = b_chords[0]["chord_str"]
        for c in b_chords:
            pos_tok = f"Pos_{c['pos']}"
            p_idx = standard_vocab["Position"].get(pos_tok, 1)
            c_label = c["chord_str"] if c["chord_str"] in standard_vocab["Chord"] else "N"
            c_idx = standard_vocab["Chord"].get(c_label, standard_vocab["Chord"].get("N", 0))
            seq.append([chord_id, p_idx, 0, 0, 0, c_idx])

        # 若為 Task B 前 8 小節 (Prompt 區間)，嚴格維持 Prompt 旋律狀態
        if prompt_melody_tokens is not None and len(prompt_melody_tokens) > 0 and b < 8:
            if b in prompt_bars_melody:
                for m_step in prompt_bars_melody[b]:
                    seq.append(m_step.tolist() if hasattr(m_step, "tolist") else list(m_step))
                    p_val = int(m_step[2]) + 20
                    recent_melody_pitches.append(p_val)
                    if len(recent_melody_pitches) > 16:
                        recent_melody_pitches.pop(0)
            # 無論該小節是否有旋律（例如 001 前8小節純伴奏，或休止小節），絕不合成新旋律！
            continue

        # [Step 3] 自迴歸生成該小節 [Melody] 音符
        last_melody_pos = 0
        chord_pcs, scale_pcs = get_diatonic_scale_pitch_classes(current_bar_primary_chord)

        with torch.no_grad():
            for _ in range(16):  # 每小節最多 16 顆旋律音
                input_tensor = torch.tensor([seq[-1024:]], dtype=torch.long, device=device)
                out = model_melody(input_tensor)
                logits_dict = {dim: out["logits"][dim][0, -1, :].clone() for dim in model_melody.dim_names}

                # 軌道遮蔽：只准預測 Melody，或預測 Bar 結束本小節旋律
                t_l = logits_dict["Track_Type"]
                mask = torch.ones_like(t_l, dtype=torch.bool)
                mask[bar_id] = False
                mask[melody_id] = False
                # 嚴格遮蔽 Chord！絕不允許 Stage 2 自發生成和弦
                mask[chord_id] = True
                t_l[mask] = -float("Inf")

                track_idx = sample_multinomial(t_l, temperature, top_k, top_p)

                if track_idx == bar_id:
                    break

                # 抽樣 Position (單調遞增)
                p_l = logits_dict["Position"]
                p_l[0] = -float("Inf")
                if last_melody_pos > 0 and last_melody_pos < len(p_l):
                    p_l[:last_melody_pos] = -float("Inf")
                pos_idx = sample_multinomial(p_l, temperature, top_k, top_p)
                last_melody_pos = pos_idx

                # 抽樣 Pitch (套用 Opt 3: 調式遮蔽 + 階梯防跳針 + 溫潤級進)
                pitch_l = logits_dict["Pitch"]
                pitch_l[0] = -float("Inf")
                last_pitch = recent_melody_pitches[-1] if recent_melody_pitches else None

                for p_idx in range(1, len(pitch_l)):
                    p_val = p_idx + 20
                    p_pc = p_val % 12

                    # 1. 旋律防跳針與重複懲罰 (Opt 3: 作用範圍擴展至 10 個音，並適度加重懲罰)
                    if recent_melody_pitches:
                        occ_count = recent_melody_pitches[-10:].count(p_val)
                        if occ_count > 0:
                            pitch_l[p_idx] -= 0.65 * occ_count * melody_rep_penalty
                        # 連續同音微幅壓抑，避免原音盤旋
                        if len(recent_melody_pitches) >= 1 and recent_melody_pitches[-1] == p_val:
                            pitch_l[p_idx] -= 1.2 * melody_rep_penalty
                        # 連續 2 同音重罰
                        if len(recent_melody_pitches) >= 2 and recent_melody_pitches[-1] == p_val and recent_melody_pitches[-2] == p_val:
                            pitch_l[p_idx] -= 5.0
                        # 連續 3 同音絕對禁止
                        if len(recent_melody_pitches) >= 3 and recent_melody_pitches[-1] == p_val and recent_melody_pitches[-2] == p_val and recent_melody_pitches[-3] == p_val:
                            pitch_l[p_idx] = -float("Inf")

                    # 2. 極端大跳抑制 (> 1 個八度，Opt 3 徹底移除鄰近音級進加權)
                    if last_pitch is not None and abs(p_val - last_pitch) > 12:
                        pitch_l[p_idx] -= 1.5

                    # 3. 自然調式與和弦遮蔽 (Diatonic Masking)
                    if scale_mask_penalty > 0 and scale_pcs is not None:
                        if chord_pcs is not None and p_pc in chord_pcs:
                            pitch_l[p_idx] += 0.2
                        elif p_pc in scale_pcs:
                            pass
                        else:
                            pitch_l[p_idx] -= scale_mask_penalty

                pitch_idx = sample_multinomial(pitch_l, temperature, top_k, top_p)
                sampled_pitch_val = pitch_idx + 20
                recent_melody_pitches.append(sampled_pitch_val)
                if len(recent_melody_pitches) > 20:
                    recent_melody_pitches.pop(0)

                # 抽樣 Duration
                dur_l = logits_dict["Duration"]
                dur_l[0] = -float("Inf")
                dur_idx = sample_multinomial(dur_l, temperature, top_k, top_p)

                # 抽樣 Velocity
                vel_l = logits_dict["Velocity"]
                vel_l[0] = -float("Inf")
                vel_idx = sample_multinomial(vel_l, temperature, top_k, top_p)

                seq.append([melody_id, pos_idx, pitch_idx, dur_idx, vel_idx, 0])

    return np.array(seq, dtype=np.int16)

# =========================================================================
# 6. 階段三：伴奏編曲模型 (Stage 3: Accompaniment Arranger, 5 大硬防呆)
# =========================================================================

def arrange_accompaniment_forced_stage3(model_arranger, leadsheet_tokens, standard_vocab, idx2tok, device,
                                        prompt_full_tokens=None, prompt_bars_count=0,
                                        temperature=0.88, top_k=30, top_p=0.90,
                                        min_piano_notes_per_bar=4, max_piano_per_pos=4,
                                        max_bridge_per_pos=2, bridge_clash_penalty=4.0,
                                        downbeat_forcing=True, vel_suppress_threshold=100):
    """
    以模型一 (Arranger) 對 Stage 2 完整 Lead Sheet 進行強制引導伴奏編曲 (Opt 3):
    - 若提供 prompt_full_tokens，前 prompt_bars_count 小節直接保留 Prompt 原汁原味伴奏作為 Context
    - 注入每小節 [Bar] -> [Chord(s)] -> [Melody Notes]
    - 嚴格鎖定只生成 Piano 與 Bridge
    - 6 大硬防呆：每小節最少 4 音、鋼琴同拍 ≤ 4、Bridge 同拍 ≤ 2 防炸音、
      Bridge 與 Melody 二度撞音抑制 (Opt 3)、Pos_0 正拍對齊、Velocity 平滑化
    """
    bar_id = standard_vocab["Track_Type"]["Bar"]
    chord_id = standard_vocab["Track_Type"]["Chord"]
    melody_id = standard_vocab["Track_Type"]["Melody"]
    piano_id = standard_vocab["Track_Type"]["Piano"]
    bridge_id = standard_vocab["Track_Type"]["Bridge"]
    bos_id = standard_vocab["Track_Type"]["<BOS>"]

    # 若為 Task B，收集 Prompt 前 8 小節完整的真實 Event (含鋼琴與 Bridge)
    prompt_bar_events = {}
    if prompt_full_tokens is not None and len(prompt_full_tokens) > 0:
        c_b = -1
        for step in prompt_full_tokens:
            t = int(step[0])
            if t == bar_id:
                c_b += 1
                prompt_bar_events[c_b] = [step.tolist() if hasattr(step, "tolist") else list(step)]
            elif t != bos_id and c_b >= 0:
                prompt_bar_events.setdefault(c_b, []).append(step.tolist() if hasattr(step, "tolist") else list(step))

    bars_data = []
    current_b = []
    for step in leadsheet_tokens:
        t = int(step[0])
        if t == bar_id and current_b:
            bars_data.append(current_b)
            current_b = []
        if t != bos_id:
            current_b.append(step.tolist() if hasattr(step, "tolist") else list(step))
    if current_b:
        bars_data.append(current_b)

    final_full_seq = [[bos_id, 0, 0, 0, 0, 0]]

    for bar_idx, b_events in enumerate(bars_data):
        # 若為 Task B Prompt 區間 (bar_idx < prompt_bars_count)，直接注入 Prompt 完整音符 (含伴奏) 作為自迴歸 Context
        if bar_idx < prompt_bars_count and bar_idx in prompt_bar_events:
            final_full_seq.extend(prompt_bar_events[bar_idx])
            continue

        # [Step A] 注入 Stage 2 藍圖: [Bar] -> [Chord(s)] -> [Melody Notes]
        final_full_seq.extend(b_events)

        # [Step B] 伴奏自迴歸生成
        last_piano_pos = 0
        last_bridge_pos = 0
        piano_notes_per_pos = {}
        bridge_notes_per_pos = {}
        is_first_piano_note = True
        piano_notes_in_bar = 0

        # 收集當前小節所有 Melody 音符的時間區間與音高，供 Bridge 撞音檢測
        current_bar_melody_notes = []
        for step in b_events:
            if int(step[0]) == melody_id:
                p_tok = idx2tok["Position"].get(int(step[1]), "Pos_0")
                pitch_tok = idx2tok["Pitch"].get(int(step[2]), "Pitch_60")
                dur_tok = idx2tok["Duration"].get(int(step[3]), "Dur_4")
                try: m_pos = int(p_tok.split("_")[1])
                except Exception: m_pos = 0
                try: m_pitch = int(pitch_tok.split("_")[1])
                except Exception: m_pitch = 60
                try: m_dur = int(dur_tok.split("_")[1])
                except Exception: m_dur = 4
                current_bar_melody_notes.append({
                    "pos": m_pos,
                    "end_pos": m_pos + m_dur,
                    "pitch": m_pitch
                })

        max_notes_in_bar = 24

        with torch.no_grad():
            for _ in range(max_notes_in_bar):
                input_tensor = torch.tensor([final_full_seq[-1024:]], dtype=torch.long, device=device)
                out = model_arranger(input_tensor)
                logits_dict = {dim: out["logits"][dim][0, -1, :].clone() for dim in model_arranger.dim_names}

                t_logits = logits_dict["Track_Type"]
                mask = torch.ones_like(t_logits, dtype=torch.bool)
                
                # 規則 4: 鋼琴最少 4 音防呆，未滿門檻前禁止 Bar 提前收尾
                if piano_notes_in_bar >= min_piano_notes_per_bar:
                    mask[bar_id] = False
                else:
                    mask[bar_id] = True

                mask[piano_id] = False
                mask[bridge_id] = False
                t_logits[mask] = -float("Inf")

                track_idx = sample_multinomial(t_logits, temperature, top_k, top_p)

                if track_idx == bar_id:
                    break

                p_l = logits_dict["Position"]
                p_l[0] = -float("Inf")

                if track_idx == piano_id:
                    # 規則 3: Pos_0 正拍對齊加權
                    if is_first_piano_note and downbeat_forcing:
                        pos0_idx = standard_vocab["Position"].get("Pos_0", 1)
                        p_l[pos0_idx] += 3.5

                    # 規則 1: 單調時間遞增
                    if last_piano_pos > 0 and last_piano_pos < len(p_l):
                        p_l[:last_piano_pos] = -float("Inf")

                    # 規則 2: 鋼琴同拍上限 ≤ 4 (Melody 不計)
                    for pos_num, count in piano_notes_per_pos.items():
                        if count >= max_piano_per_pos:
                            pos_tok = f"Pos_{pos_num}"
                            if pos_tok in standard_vocab["Position"]:
                                p_l[standard_vocab["Position"][pos_tok]] = -float("Inf")

                    pos_idx = sample_multinomial(p_l, temperature, top_k, top_p)
                    last_piano_pos = pos_idx
                    is_first_piano_note = False
                    piano_notes_in_bar += 1

                    pos_tok = idx2tok["Position"].get(pos_idx, "Pos_0")
                    try: pos_num = int(pos_tok.split("_")[1])
                    except Exception: pos_num = 0
                    piano_notes_per_pos[pos_num] = piano_notes_per_pos.get(pos_num, 0) + 1

                else: # Bridge 軌
                    # 規則 1: 單調時間遞增
                    if last_bridge_pos > 0 and last_bridge_pos < len(p_l):
                        p_l[:last_bridge_pos] = -float("Inf")

                    # 規則 2: Bridge 同拍上限 ≤ max_bridge_per_pos (預設 2) 防止多重重疊炸音
                    for pos_num, count in bridge_notes_per_pos.items():
                        if count >= max_bridge_per_pos:
                            pos_tok = f"Pos_{pos_num}"
                            if pos_tok in standard_vocab["Position"]:
                                p_l[standard_vocab["Position"][pos_tok]] = -float("Inf")

                    pos_idx = sample_multinomial(p_l, temperature, top_k, top_p)
                    last_bridge_pos = pos_idx

                    pos_tok = idx2tok["Position"].get(pos_idx, "Pos_0")
                    try: pos_num = int(pos_tok.split("_")[1])
                    except Exception: pos_num = 0
                    bridge_notes_per_pos[pos_num] = bridge_notes_per_pos.get(pos_num, 0) + 1

                pitch_l = logits_dict["Pitch"]
                pitch_l[0] = -float("Inf")

                # Opt 3: Bridge 與 Melody 同拍/重疊之大小二度撞音防護遮蔽
                if track_idx == bridge_id and current_bar_melody_notes and bridge_clash_penalty > 0:
                    pos_tok_cur = idx2tok["Position"].get(pos_idx, "Pos_0")
                    try: b_pos_num = int(pos_tok_cur.split("_")[1])
                    except Exception: b_pos_num = 0

                    concurrent_mel_pitches = [
                        m["pitch"] for m in current_bar_melody_notes
                        if m["pos"] <= b_pos_num < m["end_pos"] or (m["pos"] == b_pos_num)
                    ]
                    for m_pitch in concurrent_mel_pitches:
                        for p_idx in range(1, len(pitch_l)):
                            cand_pitch = p_idx + 20
                            diff = abs(cand_pitch - m_pitch)
                            if diff in [1, 2]: # 上下小二度或大二度撞音
                                pitch_l[p_idx] -= bridge_clash_penalty
                            elif diff in [11, 13]: # 小九度 / 複二度撞音
                                pitch_l[p_idx] -= bridge_clash_penalty * 0.5

                pitch_idx = sample_multinomial(pitch_l, temperature, top_k, top_p)

                dur_l = logits_dict["Duration"]
                dur_l[0] = -float("Inf")
                dur_idx = sample_multinomial(dur_l, temperature, top_k, top_p)

                # 規則 5: Velocity 壓抑
                vel_l = logits_dict["Velocity"]
                vel_l[0] = -float("Inf")
                for v_tok, v_idx in standard_vocab["Velocity"].items():
                    if v_tok.startswith("Vel_"):
                        try:
                            if int(v_tok.split("_")[1]) > vel_suppress_threshold:
                                vel_l[v_idx] = -float("Inf")
                        except Exception: pass
                vel_idx = sample_multinomial(vel_l, temperature, top_k, top_p)

                final_full_seq.append([track_idx, pos_idx, pitch_idx, dur_idx, vel_idx, 0])

    return np.array(final_full_seq, dtype=np.int16)

# =========================================================================
# 7. 全任務執行流程 (Task A, Task B, Bonus)
# =========================================================================

def run_threestage_task_a(model_chord, model_melody, model_arranger,
                          vocab_chord, idx2tok_chord, standard_vocab, idx2tok,
                          device, output_dir, num_pieces=20, target_bars=32,
                          temp_intro=0.86, temp_body=0.74, temp_melody=0.90, temp_arranger=0.88,
                          top_k_chord=5, top_p_chord=0.90, top_k=30, top_p=0.90,
                          chord_rep_penalty=0.6, echo_bonus=1.6, motif_reuse_prob=0.70,
                          melody_rep_penalty=0.85, scale_mask_penalty=2.5,
                          min_piano_notes_per_bar=4, max_piano_per_pos=4, max_bridge_per_pos=2,
                          bridge_clash_penalty=4.0, downbeat_forcing=True,
                          key_root="auto", key_mode="auto",
                          subdir="task_a_threestage_opt5"):
    print("=" * 70)
    print(" [三階段 Task A: 層次化和聲骨架 -> 旋律作曲 -> 伴奏編曲 (Opt 5/6 隨機主題擲骰 70/30 與週期呼吸版)]")
    print(f" 生成數量: {num_pieces} 首 | 每首目標小節: {target_bars} Bars | 指定調性: {key_root}:{key_mode}")
    print(f" 採樣溫度: 和弦(Stage 1)=4小節週期呼吸震盪 (Intro基底: {temp_intro}, Body基底: {temp_body}) | 旋律(Stage 2)={temp_melody} | 伴奏(Stage 3)={temp_arranger}")
    print(f" 和弦外掛: 擲骰借用率={motif_reuse_prob} (70%借用/30%全新) | 借用回聲加權={echo_bonus} | 和弦重複懲罰={chord_rep_penalty} | Top-k={top_k_chord}")
    print(f" 旋律外掛: 重複懲罰={melody_rep_penalty} | 調式遮蔽={scale_mask_penalty} | Top-k={top_k} | Top-p={top_p}")
    print(f" 伴奏外掛: 鋼琴最少={min_piano_notes_per_bar} | 鋼琴同拍={max_piano_per_pos} | Bridge同拍={max_bridge_per_pos} | Bridge防撞音={bridge_clash_penalty} | 正拍對齊={downbeat_forcing}")
    print(f" 輸出資料夾: {output_dir / subdir}")
    print("=" * 70)

    task_a_dir = output_dir / subdir
    task_a_dir.mkdir(parents=True, exist_ok=True)

    remi_tok2idx = {"<PAD>": 0, "Bar": 1}
    for p in range(128): remi_tok2idx[f"Pos_{p}"] = len(remi_tok2idx)
    for p in range(21, 109): remi_tok2idx[f"Pitch_{p}"] = len(remi_tok2idx)

    pitch_evs = [remi_tok2idx[k] for k in remi_tok2idx if k.startswith("Pitch_")]
    pos_evs = [remi_tok2idx[k] for k in remi_tok2idx if k.startswith("Pos_")]
    pos_evs.sort(key=lambda x: [k for k, v in remi_tok2idx.items() if v == x][0])

    h1_list, h4_list, gs_list = [], [], []
    rows_a = []

    for i in range(1, num_pieces + 1):
        song_name = f"piece_{i:03d}"

        # 【Stage 1】和弦小模型生成 32 小節和聲進程序列 (Opt 5/6: 隨機主題擲骰 70/30 + 週期呼吸溫度)
        bars_chord, chosen_key, form_desc = generate_chord_progression_stage1(
            model_chord, vocab_chord, idx2tok_chord, device,
            target_bars=target_bars,
            key_root=key_root,
            key_mode=key_mode,
            temp_intro=temp_intro,
            temp_body=temp_body,
            top_k=top_k_chord,
            top_p=top_p_chord,
            chord_rep_penalty=chord_rep_penalty,
            echo_bonus=echo_bonus,
            motif_reuse_prob=motif_reuse_prob
        )

        # 【Stage 2】旋律模型在 Stage 1 和弦條件下強制引導生成主旋律 (Opt 3/4/5/6: 取消鄰近音加權，加重重複懲罰)
        leadsheet_seq = generate_melody_conditioned_stage2(
            model_melody, bars_chord, standard_vocab, idx2tok, device,
            target_bars=target_bars,
            temperature=temp_melody,
            top_k=top_k,
            top_p=top_p,
            melody_rep_penalty=melody_rep_penalty,
            scale_mask_penalty=scale_mask_penalty
        )

        # 【Stage 3】伴奏模型在 Stage 2 完整藍圖條件下強制引導生成 Piano/Bridge (Opt 3/4/5/6: Bridge 二度防撞音 + 限 2 音)
        full_seq = arrange_accompaniment_forced_stage3(
            model_arranger, leadsheet_seq, standard_vocab, idx2tok, device,
            temperature=temp_arranger,
            top_k=top_k,
            top_p=top_p,
            min_piano_notes_per_bar=min_piano_notes_per_bar,
            max_piano_per_pos=max_piano_per_pos,
            max_bridge_per_pos=max_bridge_per_pos,
            bridge_clash_penalty=bridge_clash_penalty,
            downbeat_forcing=downbeat_forcing
        )

        # 計算各聲部音符數與總音符數 (用於動態速度與統計)
        melody_cnt = sum(1 for step in full_seq if idx2tok["Track_Type"].get(int(step[0])) == "Melody")
        piano_cnt = sum(1 for step in full_seq if idx2tok["Track_Type"].get(int(step[0])) == "Piano")
        bridge_cnt = sum(1 for step in full_seq if idx2tok["Track_Type"].get(int(step[0])) == "Bridge")
        total_notes = melody_cnt + piano_cnt + bridge_cnt

        # 根據總音符數動態調升或調降 BPM (音符數越多，BPM 越低，控制在 [75, 125] 整數區間)
        # 基準：400 音符對應 125 BPM，900 音符對應 75 BPM
        ratio = (total_notes - 400.0) / (900.0 - 400.0)
        raw_bpm = 125.0 - ratio * (125.0 - 75.0)
        dynamic_bpm = int(np.clip(round(raw_bpm), 75, 125))

        # 匯出 MIDI (採用依音符密度動態適配的 dynamic_bpm)
        midi_obj = cp_to_midi_smoothed(full_seq, standard_vocab, idx2tok, default_tempo=dynamic_bpm)
        midi_path = task_a_dir / f"{song_name}.mid"
        midi_obj.write(str(midi_path))

        # 計算評測指標
        remi_seq = []
        for step in full_seq:
            t_name = idx2tok["Track_Type"].get(int(step[0]))
            if t_name == "Bar":
                remi_seq.append(remi_tok2idx["Bar"])
            elif t_name in ["Melody", "Piano", "Bridge"]:
                p_tok = idx2tok["Position"].get(int(step[1]), "Pos_0")
                pitch_tok = idx2tok["Pitch"].get(int(step[2]), "Pitch_60")
                if p_tok in remi_tok2idx: remi_seq.append(remi_tok2idx[p_tok])
                if pitch_tok in remi_tok2idx: remi_seq.append(remi_tok2idx[pitch_tok])

        h1 = compute_piece_pitch_entropy(remi_seq, 1, 1, pitch_evs)
        h4 = compute_piece_pitch_entropy(remi_seq, 4, 1, pitch_evs)
        gs = compute_piece_groove_similarity(remi_seq, 1, pos_evs, pitch_evs)

        if not np.isnan(h1): h1_list.append(h1)
        if not np.isnan(h4): h4_list.append(h4)
        if not np.isnan(gs): gs_list.append(gs)

        unique_chords = len(set(c["chord_str"] for b in bars_chord for c in bars_chord[b]))
        print(f" [{i:02d}/{num_pieces}] {song_name}.mid [調性: {chosen_key:<7}] [曲式: {form_desc}] 完成 (和弦種類: {unique_chords:>2}, 旋律音: {melody_cnt:>2}, 鋼琴音: {piano_cnt:>3}, 總音符: {total_notes:>3}, BPM: {dynamic_bpm:>3}) | H1: {h1:.3f} | H4: {h4:.3f} | GS: {gs:.3f}")

        rows_a.append({
            "song_name": song_name,
            "Key": chosen_key,
            "Form": form_desc,
            "Total Notes": total_notes,
            "BPM": dynamic_bpm,
            "H1 (Pitch Entropy 1-Bar)": h1,
            "H4 (Pitch Entropy 4-Bar)": h4,
            "GS (Groove Similarity)": gs
        })

    csv_path = task_a_dir / "unconditional_metrics.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["song_name", "Key", "Form", "Total Notes", "BPM", "H1 (Pitch Entropy 1-Bar)", "H4 (Pitch Entropy 4-Bar)", "GS (Groove Similarity)"])
        writer.writeheader()
        for r in rows_a:
            writer.writerow(r)

    print("\n" + "-" * 70)
    print(" [三階段 Task A 評測指標總結 (MusDr Metrics Summary)]")
    print(f"  - 平均 H1 (Pitch Entropy 1-Bar): {np.mean(h1_list):.4f}")
    print(f"  - 平均 H4 (Pitch Entropy 4-Bar): {np.mean(h4_list):.4f}")
    print(f"  - 平均 GS (Groove Similarity)  : {np.mean(gs_list):.4f}")
    print(f" 檔案已儲存至: {task_a_dir}")
    print("-" * 70)

def run_threestage_task_b(model_chord, model_melody, model_arranger,
                          vocab_chord, idx2tok_chord, standard_vocab, idx2tok,
                          device, output_dir, prompt_dir=None, target_bars=32,
                          temp_chord=0.86, temp_melody=0.90, temp_arranger=0.88,
                          top_k=30, top_p=0.90,
                          chord_rep_penalty=0.6, echo_bonus=1.6, motif_reuse_prob=0.70,
                          melody_rep_penalty=0.50, scale_mask_penalty=2.5,
                          min_piano_notes_per_bar=4, max_piano_per_pos=4, max_bridge_per_pos=2,
                          bridge_clash_penalty=4.0, downbeat_forcing=True,
                          selected_cfg="all",
                          subdir="task_b_threestage_opt6"):
    print("=" * 70)
    print(" [三階段 Task B: 提示續寫 (Prompt Continuation - Opt 6)]")
    print(f" 配置模式: {selected_cfg} | 每首目標小節: {target_bars} Bars")
    print("=" * 70)

    if prompt_dir is None:
        prompt_dir = PROJECT_ROOT / "POP909" / "prompts" / "basic-b"
        if not prompt_dir.exists():
            prompt_dir = SCRIPT_DIR.parent / "POP909" / "prompts" / "basic-b"

    task_b_dir = output_dir / subdir
    task_b_dir.mkdir(parents=True, exist_ok=True)

    all_configs = {
        "cfg1": {"temp_c": 0.80, "temp_m": 0.88, "temp_a": 0.85, "desc": "保守穩定 (Conservative)"},
        "cfg2": {"temp_c": 0.86, "temp_m": 0.95, "temp_a": 0.88, "desc": "標準平衡 (Balanced)"},
        "cfg3": {"temp_c": 0.94, "temp_m": 1.02, "temp_a": 0.92, "desc": "創意豐富 (Creative)"}
    }
    if selected_cfg in all_configs:
        configs = {selected_cfg: all_configs[selected_cfg]}
    elif selected_cfg == "custom":
        configs = {"custom": {"temp_c": temp_chord, "temp_m": temp_melody, "temp_a": temp_arranger, "desc": "自訂配置 (Custom)"}}
    else:
        configs = all_configs

    prompt_folders = sorted([d for d in prompt_dir.iterdir() if d.is_dir()])
    for pf in prompt_folders:
        song_id = pf.name
        prompt_tokens, beat_times, beat_orders = load_prompt_b_tokens(pf, standard_vocab, max_bars=8)

        # 從 Prompt 萃取前 8 小節和弦
        prompt_chord_events = []
        c_b = -1
        for step in prompt_tokens:
            t = int(step[0])
            if t == standard_vocab["Track_Type"]["Bar"]:
                c_b += 1
            elif t == standard_vocab["Track_Type"]["Chord"]:
                pos_tok = idx2tok["Position"].get(int(step[1]), "Pos_0")
                chord_str = idx2tok["Chord"].get(int(step[5]), "N")
                try: pos_val = int(pos_tok.split("_")[1])
                except Exception: pos_val = 0
                prompt_chord_events.append({"bar": c_b, "pos": pos_val, "chord": chord_str})

        print(f"\n--> 載入 Prompt {song_id} (前 8 小節，共 {len(prompt_tokens)} CP Tokens)")

        for cfg_name, cfg in configs.items():
            print(f"    正在生成 {song_id}_{cfg_name} [{cfg['desc']}]...")

            # Stage 1: 續寫和弦進行至 32 小節 (套用 Opt 6 主題借用與週期呼吸)
            bars_chord, chosen_key, form_desc = generate_chord_progression_stage1(
                model_chord, vocab_chord, idx2tok_chord, device,
                target_bars=target_bars,
                prompt_chord_events=prompt_chord_events,
                temp_intro=cfg["temp_c"],
                temp_body=cfg["temp_c"] * 0.9,
                chord_rep_penalty=chord_rep_penalty,
                echo_bonus=echo_bonus,
                motif_reuse_prob=motif_reuse_prob,
                dynamic_temp=True
            )

            # Stage 2: 續寫主旋律至 32 小節 (套用 Opt 6 旋律重複懲罰 0.50 + 溫度)
            leadsheet_seq = generate_melody_conditioned_stage2(
                model_melody, bars_chord, standard_vocab, idx2tok, device,
                target_bars=target_bars,
                prompt_melody_tokens=prompt_tokens,
                temperature=cfg["temp_m"],
                top_k=top_k,
                top_p=top_p,
                melody_rep_penalty=melody_rep_penalty,
                scale_mask_penalty=scale_mask_penalty
            )

            # Stage 3: 編曲伴奏至 32 小節 (套用 Opt 3/6 Bridge 二度防撞 + 鋼琴防呆)
            full_seq = arrange_accompaniment_forced_stage3(
                model_arranger, leadsheet_seq, standard_vocab, idx2tok, device,
                prompt_full_tokens=prompt_tokens,
                prompt_bars_count=8,
                temperature=cfg["temp_a"],
                top_k=top_k,
                top_p=top_p,
                min_piano_notes_per_bar=min_piano_notes_per_bar,
                max_piano_per_pos=max_piano_per_pos,
                max_bridge_per_pos=max_bridge_per_pos,
                bridge_clash_penalty=bridge_clash_penalty,
                downbeat_forcing=downbeat_forcing
            )

            out_path = task_b_dir / f"{song_id}_{cfg_name}.mid"
            orig_prompt_midi = pf / f"{song_id}.mid"
            midi_obj, prompt_bpm = assemble_task_b_midi(
                orig_midi_path=orig_prompt_midi,
                full_seq=full_seq,
                standard_vocab=standard_vocab,
                idx2tok=idx2tok,
                beat_times=beat_times,
                pos_per_beat=16,
                prompt_bars=8
            )
            midi_obj.write(str(out_path))

            bars_gen = sum(1 for step in full_seq if step[0] == standard_vocab["Track_Type"]["Bar"])
            inst_counts = {inst.name: len(inst.notes) for inst in midi_obj.instruments}
            print(f"    [OK] {out_path.name} (總小節: {bars_gen}, 速度: {prompt_bpm:.2f} BPM, 軌道音數: {inst_counts}, 曲式: {form_desc})")

    print(f"\n三階段 Task B 全部 9 首續寫樂曲已儲存至: {task_b_dir}")

def run_threestage_bonus(model_arranger, standard_vocab, idx2tok, device, output_dir,
                         prompt_dir=None, max_bars=16, temperature=0.88, top_k=30, top_p=0.90,
                         min_piano_notes_per_bar=4, max_piano_per_pos=4,
                         max_bridge_per_pos=2, bridge_clash_penalty=4.0,
                         downbeat_forcing=True, subdir="bonus_threestage_opt6"):
    """
    Bonus Task：Prompt 已提供完整旋律與和弦，直接調用階段三「伴奏模型」執行編曲！
    套用 Opt 3/6 之 Bridge 二度防撞音、同拍防炸音、鋼琴最少 4 音保底機制。
    """
    print("=" * 70)
    print(" [三階段架構 Bonus Task: 旋律條件伴奏編曲 (Accompaniment Arrangement - Opt 6)]")
    print(f" 10 首 Melody Prompt ({max_bars} Bars) -> 伴奏編曲溫度: {temperature} | Top-k: {top_k} | Top-p: {top_p}")
    print("=" * 70)

    if prompt_dir is None:
        prompt_dir = PROJECT_ROOT / "POP909" / "prompts" / "bonus"
        if not prompt_dir.exists():
            prompt_dir = SCRIPT_DIR.parent / "POP909" / "prompts" / "bonus"

    bonus_dir = output_dir / subdir
    bonus_dir.mkdir(parents=True, exist_ok=True)

    prompt_folders = sorted([d for d in prompt_dir.iterdir() if d.is_dir()])
    for pf in prompt_folders:
        song_id = pf.name
        bars_chord, bars_melody, beat_times, beat_orders = load_bonus_prompt(pf, standard_vocab, max_bars)

        leadsheet_seq = [[standard_vocab["Track_Type"]["<BOS>"], 0, 0, 0, 0, 0]]
        for b in range(max_bars):
            leadsheet_seq.append([standard_vocab["Track_Type"]["Bar"], 0, 0, 0, 0, 0])
            b_chords = bars_chord.get(b, [])
            if b_chords:
                b_chords.sort(key=lambda x: x["pos"])
                prev_c = None
                for c in b_chords:
                    if c["chord"] != prev_c:
                        c_label = c["chord"] if c["chord"] in standard_vocab["Chord"] else "N"
                        pos_idx = standard_vocab["Position"].get(f"Pos_{c['pos']}", 0)
                        chord_idx = standard_vocab["Chord"].get(c_label, standard_vocab["Chord"].get("N", 0))
                        leadsheet_seq.append([standard_vocab["Track_Type"]["Chord"], pos_idx, 0, 0, 0, chord_idx])
                        prev_c = c["chord"]
            else:
                pos0_idx = standard_vocab["Position"].get("Pos_0", 1)
                n_idx = standard_vocab["Chord"].get("N", 0)
                leadsheet_seq.append([standard_vocab["Track_Type"]["Chord"], pos0_idx, 0, 0, 0, n_idx])

            b_mel = bars_melody.get(b, [])
            b_mel.sort(key=lambda x: (x["pos"], x["pitch"]))
            for m in b_mel:
                m_pos = standard_vocab["Position"].get(f"Pos_{m['pos']}", 0)
                m_pitch = standard_vocab["Pitch"].get(f"Pitch_{m['pitch']}", 0)
                m_dur = standard_vocab["Duration"].get(f"Dur_{m['dur']}", 0)
                m_vel = standard_vocab["Velocity"].get(f"Vel_{m['vel']}", 0)
                leadsheet_seq.append([standard_vocab["Track_Type"]["Melody"], m_pos, m_pitch, m_dur, m_vel, 0])

        full_seq = arrange_accompaniment_forced_stage3(
            model_arranger, np.array(leadsheet_seq, dtype=np.int16), standard_vocab, idx2tok, device,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            min_piano_notes_per_bar=min_piano_notes_per_bar,
            max_piano_per_pos=max_piano_per_pos,
            max_bridge_per_pos=max_bridge_per_pos,
            bridge_clash_penalty=bridge_clash_penalty,
            downbeat_forcing=downbeat_forcing
        )

        out_path = bonus_dir / f"{song_id}.mid"
        midi_obj = cp_to_midi_smoothed(full_seq, standard_vocab, idx2tok, beat_times=beat_times, beat_orders=beat_orders)
        midi_obj.write(str(out_path))
        piano_notes = len(midi_obj.instruments[1].notes) if len(midi_obj.instruments) > 1 else 0
        bridge_notes = len(midi_obj.instruments[2].notes) if len(midi_obj.instruments) > 2 else 0
        print(f"  --> [OK] {out_path.name} 完成 (鋼琴音數: {piano_notes}, Bridge音數: {bridge_notes})")

    print(f"\n三階段 Bonus Task 全部 10 首編曲樂曲已儲存至: {bonus_dir}")

    # 自動執行客觀條件指標評測 (CA, DP, DV, DD, DIOI)
    try:
        from eval_bonus_mod import evaluate_song, METRIC_COLS, SkipSong
        print("\n" + "-" * 70)
        print(" [正在執行 Bonus 伴奏評測 (Evaluation against GT Piano)...]")
        print("-" * 70)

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
            print("\n" + "=" * 70)
            print(f" === Bonus 伴奏評測平均總結 (Pooled over {len(bonus_rows)} songs, {total_bars} bars) ===")
            for col in METRIC_COLS:
                pooled = sum(r[col] * r["n_bars"] for r in bonus_rows) / total_bars
                print(f"  - {col:<26}: {pooled:.4f}")
            print("=" * 70)
    except Exception as e:
        print(f"評測模組載入或執行失敗: {e}")

# =========================================================================
# 8. Main CLI
# =========================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Three-Stage Hierarchical Music Generation Engine")
    parser.add_argument("--task", type=str, default="task_a", choices=["all", "task_a", "task_b", "bonus"],
                        help="欲執行的任務 (預設: task_a)")
    parser.add_argument("--ckpt_chord", type=str, default="checkpoints_chord/best_checkpoint.pt",
                        help="階段一和弦小模型 Checkpoint 路徑")
    parser.add_argument("--vocab_chord", type=str, default="data_chord/cp_vocab_chord.json",
                        help="階段一和弦詞彙表路徑")
    parser.add_argument("--ckpt_melody", type=str, default="checkpoints_leadsheet/best_checkpoint.pt",
                        help="階段二旋律作曲模型 Checkpoint 路徑")
    parser.add_argument("--ckpt_arranger", type=str, default="checkpoints_reg/best_checkpoint.pt",
                        help="階段三伴奏編曲模型 Checkpoint 路徑")
    parser.add_argument("--output_dir", type=str, default="",
                        help="輸出根目錄 (預設: HW2/HW2_redo/output_threestage)")
    parser.add_argument("--device", type=str, default="", help="運算裝置")

    # 生成參數
    parser.add_argument("--num_pieces", type=int, default=20, help="Task A 生成首數 (預設: 20)")
    parser.add_argument("--target_bars", type=int, default=32, help="每首目標小節數 (預設: 32)")
    parser.add_argument("--temp_chord_intro", type=float, default=0.86, help="階段一和弦前8小節採樣基底溫度 (預設: 0.86)")
    parser.add_argument("--temp_chord_body", type=float, default=0.74, help="階段一和弦後24小節採樣基底溫度 (預設: 0.74)")
    parser.add_argument("--top_k_chord", type=int, default=5, help="階段一和弦 top_k (預設: 5)")
    parser.add_argument("--top_p_chord", type=float, default=0.90, help="階段一和弦 top_p (預設: 0.90)")
    parser.add_argument("--chord_rep_penalty", type=float, default=0.6, help="階段一和弦微弱重複懲罰 (預設: 0.6)")
    parser.add_argument("--echo_bonus", type=float, default=1.6, help="階段一樂句主題借用回聲加權 (預設: 1.6)")
    parser.add_argument("--motif_reuse_prob", type=float, default=0.70, help="階段一 Stochastic Motif Coin-Flip 借用機率 (預設: 0.70, 70% 借用, 30% 全新)")
    parser.add_argument("--temp_melody", type=float, default=0.98, help="階段二旋律採樣溫度 (預設: 0.98, Opt 6 調高增加節奏豐富度)")
    parser.add_argument("--temp_arranger", type=float, default=0.88, help="階段三伴奏採樣溫度 (預設: 0.88)")

    # 旋律外掛參數 (Opt 6: 降低重複懲罰至 0.50，提高旋律溫度至 0.98)
    parser.add_argument("--melody_rep_penalty", type=float, default=0.50, help="旋律重複音懲罰 (預設: 0.50, Opt 6 降低避免過度壓抑主題重複)")
    parser.add_argument("--scale_mask_penalty", type=float, default=2.5, help="自然調式軟遮蔽懲罰 (預設: 2.5)")

    # 伴奏外掛參數 (Opt 3/4/5/6: Bridge 防炸音 + 二度撞音抑制)
    parser.add_argument("--min_piano_notes_per_bar", type=int, default=4, help="每小節鋼琴最低音數防呆 (預設: 4)")
    parser.add_argument("--max_piano_per_pos", type=int, default=4, help="鋼琴同拍上限 (預設: 4)")
    parser.add_argument("--max_bridge_per_pos", type=int, default=2, help="Bridge 同拍上限防炸音 (預設: 2)")
    parser.add_argument("--bridge_clash_penalty", type=float, default=4.0, help="Bridge 與 Melody 二度撞音抑制懲罰 (預設: 4.0)")
    parser.add_argument("--no_downbeat_forcing", action="store_true", help="關閉正拍對齊")

    parser.add_argument("--subdir", type=str, default="task_a_threestage_opt6", help="Task A 輸出子目錄")
    parser.add_argument("--subdir_b", type=str, default="task_b_threestage_opt6", help="Task B 輸出子目錄")
    parser.add_argument("--subdir_bonus", type=str, default="bonus_threestage_opt6", help="Bonus 輸出子目錄")

    return parser.parse_args()

def main():
    args = parse_args()

    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用硬體裝置: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    output_dir = pathlib.Path(args.output_dir) if args.output_dir else SCRIPT_DIR / "output_threestage"
    output_dir.mkdir(parents=True, exist_ok=True)

    # 載入階段三模型 (Arranger) - 必用
    model_arr_path = SCRIPT_DIR / args.ckpt_arranger if not pathlib.Path(args.ckpt_arranger).is_absolute() else pathlib.Path(args.ckpt_arranger)
    model_arranger, standard_vocab, idx2tok = load_standard_cp_model(model_arr_path, device, role="階段三：伴奏編曲模型")

    downbeat_forcing = not args.no_downbeat_forcing

    # 載入階段一與階段二模型 (Task A & B 需要)
    model_chord = None
    model_melody = None
    vocab_chord = None
    idx2tok_chord = None

    if args.task in ["all", "task_a", "task_b"]:
        model_chord_path = SCRIPT_DIR / args.ckpt_chord if not pathlib.Path(args.ckpt_chord).is_absolute() else pathlib.Path(args.ckpt_chord)
        vocab_chord_path = SCRIPT_DIR / args.vocab_chord if not pathlib.Path(args.vocab_chord).is_absolute() else pathlib.Path(args.vocab_chord)
        model_chord, vocab_chord, idx2tok_chord = load_chord_generator_model(model_chord_path, vocab_chord_path, device)

        model_mel_path = SCRIPT_DIR / args.ckpt_melody if not pathlib.Path(args.ckpt_melody).is_absolute() else pathlib.Path(args.ckpt_melody)
        model_melody, _, _ = load_standard_cp_model(model_mel_path, device, role="階段二：旋律作曲模型")

    if args.task in ["all", "task_a"]:
        run_threestage_task_a(
            model_chord=model_chord,
            model_melody=model_melody,
            model_arranger=model_arranger,
            vocab_chord=vocab_chord,
            idx2tok_chord=idx2tok_chord,
            standard_vocab=standard_vocab,
            idx2tok=idx2tok,
            device=device,
            output_dir=output_dir,
            num_pieces=args.num_pieces,
            target_bars=args.target_bars,
            temp_intro=args.temp_chord_intro,
            temp_body=args.temp_chord_body,
            temp_melody=args.temp_melody,
            temp_arranger=args.temp_arranger,
            top_k_chord=args.top_k_chord,
            top_p_chord=args.top_p_chord,
            chord_rep_penalty=args.chord_rep_penalty,
            echo_bonus=args.echo_bonus,
            motif_reuse_prob=args.motif_reuse_prob,
            melody_rep_penalty=args.melody_rep_penalty,
            scale_mask_penalty=args.scale_mask_penalty,
            min_piano_notes_per_bar=args.min_piano_notes_per_bar,
            max_piano_per_pos=args.max_piano_per_pos,
            max_bridge_per_pos=args.max_bridge_per_pos,
            bridge_clash_penalty=args.bridge_clash_penalty,
            downbeat_forcing=downbeat_forcing,
            subdir=args.subdir
        )

    if args.task in ["all", "task_b"]:
        run_threestage_task_b(
            model_chord=model_chord,
            model_melody=model_melody,
            model_arranger=model_arranger,
            vocab_chord=vocab_chord,
            idx2tok_chord=idx2tok_chord,
            standard_vocab=standard_vocab,
            idx2tok=idx2tok,
            device=device,
            output_dir=output_dir,
            target_bars=32,
            temp_chord=args.temp_chord_intro,
            chord_rep_penalty=args.chord_rep_penalty,
            echo_bonus=args.echo_bonus,
            motif_reuse_prob=args.motif_reuse_prob,
            melody_rep_penalty=args.melody_rep_penalty,
            scale_mask_penalty=args.scale_mask_penalty,
            min_piano_notes_per_bar=args.min_piano_notes_per_bar,
            max_piano_per_pos=args.max_piano_per_pos,
            max_bridge_per_pos=args.max_bridge_per_pos,
            bridge_clash_penalty=args.bridge_clash_penalty,
            downbeat_forcing=downbeat_forcing,
            subdir=args.subdir_b
        )

    if args.task in ["all", "bonus"]:
        run_threestage_bonus(
            model_arranger=model_arranger,
            standard_vocab=standard_vocab,
            idx2tok=idx2tok,
            device=device,
            output_dir=output_dir,
            max_bars=16,
            temperature=args.temp_arranger,
            min_piano_notes_per_bar=args.min_piano_notes_per_bar,
            max_piano_per_pos=args.max_piano_per_pos,
            max_bridge_per_pos=args.max_bridge_per_pos,
            bridge_clash_penalty=args.bridge_clash_penalty,
            downbeat_forcing=downbeat_forcing,
            subdir=args.subdir_bonus
        )

    print("\n" + "=" * 70)
    print(" 三階段生成任務已順利完成！檔案存放於:", output_dir)
    print("=" * 70)

if __name__ == "__main__":
    main()


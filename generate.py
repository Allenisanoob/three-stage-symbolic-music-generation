import sys
import os
import pathlib
import argparse
import torch
import numpy as np
import pretty_midi
import soundfile

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
for sub in [SCRIPT_DIR, SCRIPT_DIR / "src" / "models", SCRIPT_DIR / "src" / "inference", SCRIPT_DIR / "src" / "evaluation"]:
    if str(sub) not in sys.path:
        sys.path.insert(0, str(sub))

from cp_generate_threestage import (
    load_chord_generator_model,
    load_standard_cp_model,
    run_threestage_task_a,
    run_threestage_task_b,
    run_threestage_bonus
)

def midi_to_wav(midi_path, wav_path, fs=22050):
    try:
        mid = pretty_midi.PrettyMIDI(str(midi_path))
        audio = mid.synthesize(fs=fs)
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            audio = audio / max_val * 0.95
        soundfile.write(str(wav_path), audio, fs)
    except Exception as e:
        print(f"    [Warning] Failed to synthesize WAV for {midi_path.name}: {e}")

def parse_args():
    parser = argparse.ArgumentParser(
        description="Three-Stage Hierarchical Music Generation Inference Engine (HW2)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # 1. 任務與輸出路徑 (Task & Paths)
    task_group = parser.add_argument_group("任務與輸出路徑 (Task & Paths)")
    task_group.add_argument("--task", type=str, default="all", choices=["all", "task_a", "task_b", "bonus"],
                            help="欲執行的任務: all (全部), task_a (無條件生成), task_b (提示續寫), bonus (伴奏編曲)")
    task_group.add_argument("--output_dir", type=str, default=str(SCRIPT_DIR / "inference_output"),
                            help="輸出目錄 (將同時儲存 .mid 與 .wav 試聽檔)")
    task_group.add_argument("--num_task_a", type=int, default=5,
                            help="Task A 生成樂曲數量 (預設 5 首供快速驗證，評測全集可填 20)")
    task_group.add_argument("--target_bars", type=int, default=32,
                            help="每首樂曲目標生成總小節數 (Task A/B 預設 32 小節，Bonus 預設 16 小節)")
    task_group.add_argument("--prompt_b_dir", type=str, default=str(SCRIPT_DIR / "prompts" / "basic-b"),
                            help="Task B 提示詞目錄路徑")
    task_group.add_argument("--prompt_bonus_dir", type=str, default=str(SCRIPT_DIR / "prompts" / "bonus"),
                            help="Bonus Task 提示詞目錄路徑")
    task_group.add_argument("--device", type=str, default="",
                            help="推論裝置: cuda 或 cpu (預設自動偵測)")
    task_group.add_argument("--no_wav", action="store_true",
                            help="若指定則跳過合成 WAV 試聽檔 (僅輸出 MIDI)")

    # 2. 抽樣溫度與核抽樣參數 (Sampling Parameters)
    sample_group = parser.add_argument_group("抽樣溫度與候選集合 (Sampling & Temperature)")
    sample_group.add_argument("--temperature", "-t", type=float, default=None,
                              help="全域基準取樣溫度 (若指定，將自動依比例同步縮放各階段溫度)")
    sample_group.add_argument("--temp_chord", "-tc", type=float, default=0.86,
                              help="Stage 1 和弦生成模型取樣溫度")
    sample_group.add_argument("--temp_melody", "-tm", type=float, default=0.90,
                              help="Stage 2 旋律作曲模型取樣溫度")
    sample_group.add_argument("--temp_arranger", "-ta", type=float, default=0.88,
                              help="Stage 3 伴奏編曲模型取樣溫度")
    sample_group.add_argument("--top_k", "-k", type=int, default=30,
                              help="Top-K 候選音符限制 (預設: 30)")
    sample_group.add_argument("--top_p", "-p", type=float, default=0.90,
                              help="Top-P 核抽樣累積機率門檻 (預設: 0.90)")

    # 3. 樂理歸納偏置與外掛防呆控制 (Opt 6 Controls)
    bias_group = parser.add_argument_group("Opt 6 樂理歸納偏置與防呆外掛 (Music Inductive Biases)")
    bias_group.add_argument("--key", type=str, default="auto",
                            help="Task A 指定主調性 (例如: C:maj, G:maj, A:min, Eb:maj 等，或 auto 隨機熱門調性)")
    bias_group.add_argument("--chord_rep_penalty", type=float, default=0.60,
                            help="Stage 1 和弦防原地盤旋重複懲罰係數")
    bias_group.add_argument("--motif_reuse_prob", type=float, default=0.70,
                            help="Stage 1 和弦動機借用率 (0.70 代表 70%% 借用前段和弦回聲發展，30%% 探索全新和弦進行)")
    bias_group.add_argument("--echo_bonus", type=float, default=1.60,
                            help="Stage 1 和弦回聲加權值")
    bias_group.add_argument("--melody_rep_penalty", type=float, default=0.85,
                            help="Stage 2 旋律防跳針重複懲罰係數")
    bias_group.add_argument("--scale_mask_penalty", type=float, default=2.50,
                            help="Stage 2 調式音階遮蔽懲罰 (壓抑離調雜音)")
    bias_group.add_argument("--min_piano_notes", type=int, default=4,
                            help="Stage 3 鋼琴每小節保底音符數 (未滿門檻前禁止提前換小節)")
    bias_group.add_argument("--max_piano_per_pos", type=int, default=4,
                            help="Stage 3 鋼琴同拍上限 (防止多指重疊炸音)")
    bias_group.add_argument("--max_bridge_per_pos", type=int, default=2,
                            help="Stage 3 Bridge 軌同拍上限")
    bias_group.add_argument("--bridge_clash_penalty", type=float, default=4.0,
                            help="Stage 3 Bridge 與 Melody 大小二度撞音防護懲罰")

    # 4. Task B 配置選擇
    task_b_group = parser.add_argument_group("Task B 配置專用選項 (Task B Config Selection)")
    task_b_group.add_argument("--task_b_cfg", type=str, default="all", choices=["all", "cfg1", "cfg2", "cfg3", "custom"],
                              help="Task B 欲執行的推論配置: all (生成全部 3 組 cfg), cfg1/cfg2/cfg3 (單組), 或 custom (使用自訂參數)")

    return parser.parse_args()

def main():
    args = parse_args()

    # 溫度自動適配
    tc = args.temp_chord
    tm = args.temp_melody
    ta = args.temp_arranger
    if args.temperature is not None:
        scale = args.temperature / 0.90
        tc = round(0.86 * scale, 3)
        tm = round(args.temperature, 3)
        ta = round(0.88 * scale, 3)

    # 調性解析
    key_root, key_mode = "auto", "auto"
    if args.key != "auto":
        parts = args.key.split(":")
        key_root = parts[0]
        key_mode = parts[1] if len(parts) > 1 else "maj"

    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n======================================================================")
    print(f" [Three-Stage Hierarchical Music Generation Engine - Full Parameter Control]")
    print(f" 運算裝置: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print(f" 目標任務: {args.task} | 輸出目錄: {args.output_dir}")
    print(f" 取樣溫度: 和弦(Stage 1)={tc} | 旋律(Stage 2)={tm} | 伴奏(Stage 3)={ta} | Top-K={args.top_k} | Top-P={args.top_p}")
    print(f" 偏置控制: 和弦借用率={args.motif_reuse_prob} | 和弦懲罰={args.chord_rep_penalty} | 旋律懲罰={args.melody_rep_penalty} | 鋼琴保底={args.min_piano_notes}音")
    if args.task in ["all", "task_a"]:
        print(f" Task A 設定: 預計生成 {args.num_task_a} 首, 每首 {args.target_bars} 小節, 調性: {args.key}")
    if args.task in ["all", "task_b"]:
        print(f" Task B 設定: 配置模式={args.task_b_cfg}")
    print(f"======================================================================\n")

    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_chord = SCRIPT_DIR / "checkpoints" / "chord" / "best_checkpoint.pt"
    vocab_chord = SCRIPT_DIR / "checkpoints" / "chord" / "cp_vocab_chord.json"
    ckpt_lead = SCRIPT_DIR / "checkpoints" / "leadsheet" / "best_checkpoint.pt"
    vocab_lead = SCRIPT_DIR / "checkpoints" / "leadsheet" / "cp_vocab.json"
    ckpt_arr = SCRIPT_DIR / "checkpoints" / "arranger" / "best_checkpoint.pt"
    vocab_arr = SCRIPT_DIR / "checkpoints" / "arranger" / "cp_vocab.json"

    # 載入三階段模型
    model_chord, v_chord, idx_chord = load_chord_generator_model(ckpt_chord, vocab_chord, device)
    model_arranger, standard_vocab, idx2tok = load_standard_cp_model(ckpt_arr, device, role="Arranger (伴奏編曲模型)", vocab_path=vocab_arr)
    model_melody, _, _ = load_standard_cp_model(ckpt_lead, device, role="Lead Sheet (旋律作曲模型)", vocab_path=vocab_lead)

    # 1. Task A: 無條件隨機生成
    if args.task in ["all", "task_a"]:
        print(f"\n>>> 正在執行 Task A: 無條件生成 ({args.num_task_a} 首, 每首 {args.target_bars} Bars)...")
        task_a_out = out_dir / "task_a"
        run_threestage_task_a(
            model_chord, model_melody, model_arranger,
            v_chord, idx_chord, standard_vocab, idx2tok,
            device, out_dir, num_pieces=args.num_task_a,
            target_bars=args.target_bars,
            temp_intro=tc,
            temp_body=round(tc * 0.86, 3),
            temp_melody=tm,
            temp_arranger=ta,
            top_k=args.top_k,
            top_p=args.top_p,
            chord_rep_penalty=args.chord_rep_penalty,
            echo_bonus=args.echo_bonus,
            motif_reuse_prob=args.motif_reuse_prob,
            melody_rep_penalty=args.melody_rep_penalty,
            scale_mask_penalty=args.scale_mask_penalty,
            min_piano_notes_per_bar=args.min_piano_notes,
            max_piano_per_pos=args.max_piano_per_pos,
            max_bridge_per_pos=args.max_bridge_per_pos,
            bridge_clash_penalty=args.bridge_clash_penalty,
            key_root=key_root,
            key_mode=key_mode,
            subdir="task_a"
        )
        if not args.no_wav:
            print("正在將 Task A MIDI 合成轉換為 WAV 試聽檔...")
            for mid_file in sorted(task_a_out.glob("*.mid")):
                wav_file = mid_file.with_suffix(".wav")
                if not wav_file.exists():
                    midi_to_wav(mid_file, wav_file)
        print(f"[Done] Task A 完成！檔案儲存至: {task_a_out}")

    # 2. Task B: 提示續寫
    if args.task in ["all", "task_b"]:
        print(f"\n>>> 正在執行 Task B: 提示續寫 (模式: {args.task_b_cfg})...")
        task_b_out = out_dir / "task_b"
        run_threestage_task_b(
            model_chord, model_melody, model_arranger,
            v_chord, idx_chord, standard_vocab, idx2tok,
            device, out_dir, prompt_dir=pathlib.Path(args.prompt_b_dir),
            target_bars=args.target_bars,
            temp_chord=tc,
            temp_melody=tm,
            temp_arranger=ta,
            top_k=args.top_k,
            top_p=args.top_p,
            chord_rep_penalty=args.chord_rep_penalty,
            echo_bonus=args.echo_bonus,
            motif_reuse_prob=args.motif_reuse_prob,
            melody_rep_penalty=args.melody_rep_penalty,
            scale_mask_penalty=args.scale_mask_penalty,
            min_piano_notes_per_bar=args.min_piano_notes,
            max_piano_per_pos=args.max_piano_per_pos,
            max_bridge_per_pos=args.max_bridge_per_pos,
            bridge_clash_penalty=args.bridge_clash_penalty,
            selected_cfg=args.task_b_cfg,
            subdir="task_b"
        )
        if not args.no_wav:
            print("正在將 Task B MIDI 合成轉換為 WAV 試聽檔...")
            for mid_file in sorted(task_b_out.glob("*.mid")):
                wav_file = mid_file.with_suffix(".wav")
                if not wav_file.exists():
                    midi_to_wav(mid_file, wav_file)
        print(f"[Done] Task B 完成！檔案儲存至: {task_b_out}")

    # 3. Bonus Task: 伴奏編曲
    if args.task in ["all", "bonus"]:
        bonus_bars = 16 if args.target_bars == 32 else args.target_bars
        print(f"\n>>> 正在執行 Bonus Task: 伴奏編曲 (每首 {bonus_bars} Bars)...")
        bonus_out = out_dir / "bonus"
        run_threestage_bonus(
            model_arranger, standard_vocab, idx2tok, device, out_dir,
            prompt_dir=pathlib.Path(args.prompt_bonus_dir),
            max_bars=bonus_bars,
            temperature=ta,
            top_k=args.top_k,
            top_p=args.top_p,
            min_piano_notes_per_bar=args.min_piano_notes,
            max_piano_per_pos=args.max_piano_per_pos,
            max_bridge_per_pos=args.max_bridge_per_pos,
            bridge_clash_penalty=args.bridge_clash_penalty,
            subdir="bonus"
        )
        if not args.no_wav:
            print("正在將 Bonus Task MIDI 合成轉換為 WAV 試聽檔...")
            for mid_file in sorted(bonus_out.glob("*.mid")):
                wav_file = mid_file.with_suffix(".wav")
                if not wav_file.exists():
                    midi_to_wav(mid_file, wav_file)
        print(f"[Done] Bonus Task 完成！檔案儲存至: {bonus_out}")

    print("\n======================================================================")
    print(f" 全數推論任務順利完成！檔案皆已儲存至: {out_dir}")
    print("======================================================================\n")

if __name__ == "__main__":
    main()

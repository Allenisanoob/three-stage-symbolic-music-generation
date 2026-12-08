"""
compute_si_metrics.py
計算 Task A 各主要技術節點與 POP909 (50首取樣) 之 Structureness Indicator (SI) 指標：
- SI_short:  [3, 8] 秒
- SI_mid:    [8, 15] 秒
- SI_long:   [15, 128] 秒 (或至歌曲長度)

採用 Numba JIT 加速 Dynamic Programming 累積得分矩陣計算，大幅提升運算效能。
"""

import os
import sys
import time
import math
import random
import pathlib
import argparse
import numpy as np
import pandas as pd
import pretty_midi
import librosa
import numba
from concurrent.futures import ProcessPoolExecutor

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from mueller_audio_tools.ssm_features import (
    compute_tempo_rel_set,
    smooth_downsample_feature_sequence,
    normalize_feature_sequence,
    compute_SM_TI,
    threshold_matrix
)
from mueller_audio_tools.scapeplot import (
    normalization_properties_SSM,
    compute_optimal_path_family,
    compute_fitness
)

# =========================================================================
# Numba JIT 加速 Dynamic Programming (DP)
# =========================================================================

@numba.njit
def compute_accumulated_score_matrix_fast(S_seg):
    N = S_seg.shape[0]
    M = S_seg.shape[1] + 1
    D = np.full((N, M), -np.inf)
    D[0, 0] = 0.0
    D[0, 1] = S_seg[0, 0]

    for n in range(1, N):
        D[n, 0] = max(D[n-1, 0], D[n-1, -1])
        D[n, 1] = D[n, 0] + S_seg[n, 0]
        for m in range(2, M):
            v1 = D[n-1, m-1]
            v2 = D[n-1, m-2]
            v3 = D[n-2, m-1]
            mx = v1 if v1 > v2 else v2
            if v3 > mx: mx = v3
            D[n, m] = S_seg[n, m-1] + mx

    score = max(D[N-1, 0], D[N-1, M-1])
    return D, score

def compute_fitness_scape_plot_fast(S):
    N = S.shape[0]
    SP_fitness = np.zeros((N, N))
    for length_minus_one in range(N):
        for start in range(N - length_minus_one):
            S_seg = S[:, start : start + length_minus_one + 1]
            D, score = compute_accumulated_score_matrix_fast(S_seg)
            path_family = compute_optimal_path_family(D)
            fitness, _, _, _, _, _ = compute_fitness(path_family, score, N)
            SP_fitness[length_minus_one, start] = fitness
    return SP_fitness

def compute_si_from_sp(SP, low_bound_sec=0, upp_bound_sec=128, sample_rate=2):
    low_bound_ts = int(low_bound_sec * sample_rate) - 1
    upp_bound_ts = int(upp_bound_sec * sample_rate)
    if low_bound_ts >= SP.shape[0]:
        return 0.0
    valid_range = SP[low_bound_ts : min(upp_bound_ts, SP.shape[0])]
    if len(valid_range) == 0:
        return 0.0
    return float(np.max(valid_range))

# =========================================================================
# 單首 MIDI 檔案的 SI 處理流程
# =========================================================================

def process_single_midi(midi_path):
    try:
        midi_path = pathlib.Path(midi_path)
        pm = pretty_midi.PrettyMIDI(str(midi_path))
        if len(pm.instruments) == 0 or sum(len(inst.notes) for inst in pm.instruments) == 0:
            return {"piece": midi_path.name, "SI_short": np.nan, "SI_mid": np.nan, "SI_long": np.nan}

        # 合成音訊並萃取 Chroma 特徵 (22050 Hz, 10 Hz feature rate)
        wav = pm.synthesize(fs=22050)
        Fs = 22050
        C = librosa.feature.chroma_stft(y=wav, sr=Fs, tuning=0, norm=2, hop_length=2205, n_fft=4410)
        Fs_C = Fs / 2205

        # 平滑與降採樣至 2 Hz 特徵序列
        X, Fs_feature = smooth_downsample_feature_sequence(C, Fs_C, filt_len=21, down_sampling=5)
        X = normalize_feature_sequence(X, norm='2', threshold=0.001)

        # 計算移調與速度不變性自相似矩陣 (SSM)
        tempo_rel_set = compute_tempo_rel_set(0.5, 2, 7)
        shift_set = np.array([x for x in range(12)])
        S, _ = compute_SM_TI(X, X, L=16, tempo_rel_set=tempo_rel_set, shift_set=shift_set, direction=2)
        S_thresh = threshold_matrix(S, thresh=0.25, strategy='relative', scale=1, penalty=-2, binarize=0)
        S_norm = normalization_properties_SSM(S_thresh)

        # 計算 Scape Plot
        SP = compute_fitness_scape_plot_fast(S_norm)

        # 計算三種時標的 Structureness Indicator (SI)
        si_short = compute_si_from_sp(SP, 3, 8, sample_rate=2)
        si_mid   = compute_si_from_sp(SP, 8, 15, sample_rate=2)
        si_long  = compute_si_from_sp(SP, 15, 128, sample_rate=2)

        return {
            "piece": midi_path.name,
            "SI_short": si_short,
            "SI_mid": si_mid,
            "SI_long": si_long
        }
    except Exception as e:
        print(f"處理 {midi_path.name} 發生錯誤: {e}", file=sys.stderr)
        return {"piece": midi_path.name, "SI_short": np.nan, "SI_mid": np.nan, "SI_long": np.nan}

# =========================================================================
# Main 批次計算
# =========================================================================

def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("=" * 75)
    print(" [Task A 各技術節點與 POP909 結構性指標 (SI) 批次評測]")
    print(" 評測指標: SI_short [3, 8s], SI_mid [8, 15s], SI_long [15, 128s]")
    print("=" * 75)

    # 1. 準備目標評測群組
    target_groups = [
        {
            "node_name": "1. One-stage Baseline",
            "dir": PROJECT_ROOT / "A_Generated" / "v1" / "checkpoint_best",
            "pattern": "*.mid",
            "limit": None
        },
        {
            "node_name": "2. Two-stage Baseline",
            "dir": SCRIPT_DIR / "output_twostage" / "task_a_twostage",
            "pattern": "*.mid",
            "limit": None
        },
        {
            "node_name": "3. Two-stage Opt 3",
            "dir": SCRIPT_DIR / "output_twostage" / "task_a_melody_opt3",
            "pattern": "*.mid",
            "limit": None
        },
        {
            "node_name": "4. Three-stage Opt 3",
            "dir": SCRIPT_DIR / "output_threestage" / "task_a_threestage_opt3",
            "pattern": "*.mid",
            "limit": None
        },
        {
            "node_name": "5. Three-stage Opt 6 (終點)",
            "dir": SCRIPT_DIR / "output_threestage" / "task_a_threestage_opt6",
            "pattern": "*.mid",
            "limit": None
        }
    ]

    # POP909 隨機抽樣 50 首
    pop909_train_dir = PROJECT_ROOT / "POP909" / "training"
    all_pop909_mids = sorted(list(pop909_train_dir.glob("*/*.mid")))
    random.seed(42)
    sample_50_pop909 = random.sample(all_pop909_mids, min(50, len(all_pop909_mids)))

    summary_rows = []
    out_dir = SCRIPT_DIR / "output_metrics"
    out_dir.mkdir(parents=True, exist_ok=True)

    num_workers = min(12, os.cpu_count() or 4)
    print(f"啟用 {num_workers} 個進程並行計算...\n")

    # 執行生成模型之節點評測
    for grp in target_groups:
        node_name = grp["node_name"]
        mid_files = sorted(list(grp["dir"].glob(grp["pattern"])))
        print(f"--> [正在計算] {node_name} (共 {len(mid_files)} 首)...")
        t_start = time.time()

        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            results = list(executor.map(process_single_midi, mid_files))

        df_grp = pd.DataFrame(results)
        si_s_mean = df_grp["SI_short"].mean()
        si_m_mean = df_grp["SI_mid"].mean()
        si_l_mean = df_grp["SI_long"].mean()
        elapsed = time.time() - t_start

        print(f"    完成！耗時: {elapsed:.1f}s | SI_short: {si_s_mean:.4f} | SI_mid: {si_m_mean:.4f} | SI_long: {si_l_mean:.4f}\n")

        summary_rows.append({
            "Node": node_name,
            "Count": len(df_grp),
            "SI_short": si_s_mean,
            "SI_mid": si_m_mean,
            "SI_long": si_l_mean
        })

    # 執行 POP909 50 首評測
    print(f"--> [正在計算] POP909 Ground Truth (隨機抽樣 50 首)...")
    t_start = time.time()
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        pop_results = list(executor.map(process_single_midi, sample_50_pop909))

    df_pop = pd.DataFrame(pop_results)
    si_s_pop = df_pop["SI_short"].mean()
    si_m_pop = df_pop["SI_mid"].mean()
    si_l_pop = df_pop["SI_long"].mean()
    elapsed = time.time() - t_start

    print(f"    完成！耗時: {elapsed:.1f}s | SI_short: {si_s_pop:.4f} | SI_mid: {si_m_pop:.4f} | SI_long: {si_l_pop:.4f}\n")

    summary_rows.insert(0, {
        "Node": "Ground Truth (POP909 Sample 50)",
        "Count": len(df_pop),
        "SI_short": si_s_pop,
        "SI_mid": si_m_pop,
        "SI_long": si_l_pop
    })

    # 儲存彙總結果
    summary_df = pd.DataFrame(summary_rows)
    csv_out = out_dir / "task_a_si_metrics_summary.csv"
    summary_df.to_csv(csv_out, index=False, encoding="utf-8")

    print("=" * 75)
    print(" [Task A 全部技術節點 SI 指標彙總總表]")
    print(summary_df.to_string(index=False))
    print(f"\n成果已存檔至: {csv_out}")
    print("=" * 75)

if __name__ == "__main__":
    main()

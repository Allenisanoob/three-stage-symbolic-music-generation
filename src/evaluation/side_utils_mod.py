import os
import numpy as np

N_PITCH_CLS = 12  # {C, C#, ..., Bb, B}

def compute_histogram_entropy(hist):
    """
    Computes the Shannon entropy (log base 2) of a normalised histogram.
    Mathematically identical to scipy.stats.entropy(hist) / np.log(2),
    but computed purely in numpy to bypass Windows DLL blocking policies.
    """
    hist = np.asarray(hist, dtype=float)
    # 僅計算大於 0 的機率，避免 log2(0)
    p = hist[hist > 0]
    if len(p) == 0:
        return 0.0
    return float(-np.sum(p * np.log2(p)))

def get_pitch_histogram(ev_seq, pitch_evs=range(128), verbose=False):
    """
    Computes the pitch-class histogram from an event sequence.
    (Mathematically identical to MusDr original, but uses pure numpy instead of pandas)
    """
    ev_seq = [x for x in ev_seq if x in pitch_evs]

    if not len(ev_seq):
        if verbose:
            print('[Info] The sequence contains no notes.')
        return None

    # compress sequence to pitch classes & get normalised counts
    pitch_classes = [x % N_PITCH_CLS for x in ev_seq]
    counts = np.bincount(pitch_classes, minlength=N_PITCH_CLS)
    hist = counts / len(pitch_classes)
    return hist

def get_onset_xor_distance(seq_a, seq_b, bar_ev_id, pos_evs, pitch_evs=range(128)):
    """
    Computes the XOR distance of onset positions between a pair of bars.
    """
    assert seq_a[0] == bar_ev_id and seq_b[0] == bar_ev_id
    assert seq_a.count(bar_ev_id) == 1 and seq_b.count(bar_ev_id) == 1

    n_pos = len(pos_evs)
    def make_onset_vec(seq):
        cur_pos = -1
        onset_vec = np.zeros((n_pos,))
        for ev in seq:
            if ev in pos_evs:
                cur_pos = ev - pos_evs[0]
            if ev in pitch_evs and 0 <= cur_pos < n_pos:
                onset_vec[cur_pos] = 1
        return onset_vec

    a_onsets, b_onsets = make_onset_vec(seq_a), make_onset_vec(seq_b)
    dist = np.sum(np.abs(a_onsets - b_onsets)) / n_pos
    return dist

def get_bars_crop(ev_seq, start_bar, end_bar, bar_ev_id, verbose=False):
    """
    Returns the designated crop (bars) of the input piece.
    """
    if start_bar < 0 or end_bar < 0:
        raise ValueError(f'Invalid start_bar: {start_bar}, or end_bar: {end_bar}.')

    ev_seq = np.array(ev_seq)
    bar_markers = np.where(ev_seq == bar_ev_id)[0]

    if start_bar > len(bar_markers) - 1:
        raise ValueError(f'start_bar: {start_bar} beyond end of piece.')

    if end_bar < len(bar_markers) - 1:
        cropped_seq = ev_seq[bar_markers[start_bar] : bar_markers[end_bar + 1]]
    else:
        if verbose:
            print(f'[Info] end_bar: {end_bar} beyond or equal the end of the input piece; only the last {len(bar_markers) - start_bar} bars are returned.')
        cropped_seq = ev_seq[bar_markers[start_bar] :]

    return cropped_seq.tolist()

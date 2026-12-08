# Three-Stage Symbolic Music Generation with Hierarchical Compound Word Transformers

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A hierarchical deep learning framework for **32-bar multi-track symbolic pop music generation**, **prompt continuation**, and **melody-conditioned accompaniment arrangement** trained from scratch on the **POP909** dataset.

> **Key Result:** By decoupling harmonic planning, melodic composition, and multi-track accompaniment into a **Three-Stage Hierarchical Orchestration** pipeline with **Compound Word (CP)** tokenization and music-theory inductive biases, our final model (**Opt 6**) achieves a **+65.7% improvement** in long-range Structureness Indicator ($\text{SI}_{\text{long}}$) over prior multi-stage baselines while closely matching human ground-truth pitch entropy ($H_4 = 2.5781$ vs. $2.6296$).

---

## 1. Motivation & Core Challenges

Autoregressive symbolic music generation on 32-bar multi-track pieces (`MELODY`, `PIANO`, `BRIDGE`, `CHORD`) faces three fundamental bottlenecks when modeled with a monolithic 1D REMI Transformer:

1. **Sequence Length Explosion**: 1D REMI token streams expand 32-bar multi-track pieces to **5,000–8,000 tokens**, far exceeding a standard 1024-token context window and causing long-range structural collapse.
2. **Inter-Track Interference**: Predicting chords, melody, and accompaniment jointly in one sequence causes attention dilution—random melodic fluctuations destabilize harmonic progressions.
3. **Lack of Macro Form & Degenerate Loops**: Purely data-driven sampling frequently suffers from note-repetition loops ("stuttering"), out-of-key dissonances, and vanishing phrase-level repetition.

---

## 2. System Architecture

We address these challenges via **Compound Word (CP) vectorization** (compressing 32 bars into **800–1,100 steps**) and a **Three-Stage Hierarchical Pipeline**:

```mermaid
flowchart LR
    S1["Stage 1: Chord Skeleton<br/>Micro GPT-2 (1.01M)<br/>4D: Type, Pos, Dur, Chord"] -->|"Forced Chord<br/>Conditioning"| S2["Stage 2: Lead Sheet<br/>CP Transformer (40.2M)<br/>6D Vector -> Melody"]
    S2 -->|"Forced Chord + Melody<br/>Conditioning"| S3["Stage 3: Arranger<br/>CP Transformer (40.2M)<br/>6D Vector -> Piano & Bridge"]
```

| Stage | Role | Architecture | Parameters | Representation | Key Inference Mechanisms |
| :---: | :--- | :--- | :---: | :--- | :--- |
| **Stage 1** | **Harmonic Skeleton** | Micro GPT-2 ($L=4, H=4, D=128$) | `1.01M` | 4D `[Type, Pos, Dur, Chord]` | Key-locked diatonic masking, 4-bar periodic breathing temperature, stochastic motif reuse ($p=0.70$) |
| **Stage 2** | **Melodic Composition** | CP Transformer ($L=8, H=8, D=512$) | `40.2M` | 6D `[Track, Pos, Pitch, Dur, Vel, Chord]` | Diatonic soft-masking ($-2.5$ out-of-key), tiered repetition penalty (10-note queue) |
| **Stage 3** | **Accompaniment Arranger** | CP Transformer ($L=8, H=8, D=512$) | `40.2M` | 6D `[Track, Pos, Pitch, Dur, Vel, Chord]` | Anti-clash Bridge masking ($-4.0$ on minor/major 2nds), min-4 piano notes/bar, downbeat alignment, density-adaptive BPM |

---

## 3. Supported Tasks

1. **Unconditional Generation (`task_a`)**: Generates full 32-bar multi-track compositions from scratch with key locking, phrase-level harmonic reuse, and density-adaptive tempo mapping ($75\text{–}125\text{ BPM}$).
2. **Prompt Continuation (`task_b`)**: Given an 8-bar MIDI prompt, preserves the original prompt note-for-note and seamlessly continues bars 8–31 under conservative (`cfg1`), balanced (`cfg2`), or creative (`cfg3`) sampling profiles while locking to the prompt's authentic BPM.
3. **Melody-Conditioned Accompaniment (`bonus`)**: Given a 16-bar `MELODY` and chord progression, generates expressive `PIANO` and `BRIDGE` accompaniment tracks.

---

## 4. Quantitative Evaluation

### A. Unconditional Generation (32 Bars, MusDr Metrics)
Evaluated over 20 generated pieces per configuration against 50 randomly sampled POP909 ground-truth pieces:

| Model / Iteration | $H_1$ | $H_4$ | $\text{GS}$ | $\text{SI}_{\text{short}}$ | $\text{SI}_{\text{mid}}$ | $\text{SI}_{\text{long}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **POP909 Ground Truth** | `2.1341` | `2.6296` | `0.9524` | `0.4355` | `0.4965` | `0.5269` |
| One-Stage REMI Baseline | `2.3479` | `2.7398` | `0.9411` | `0.2861` | `0.2535` | `0.1945` |
| Two-Stage CP Baseline | `2.1120` | `2.5059` | `0.9892` | `0.3139` | `0.2604` | `0.1409` |
| Two-Stage CP (Opt 3) | `2.1139` | `2.5073` | `0.9873` | `0.2952` | `0.2308` | `0.1687` |
| Three-Stage (Opt 3) | `2.2190` | `2.6602` | `0.9860` | `0.2878` | `0.2344` | `0.1594` |
| **Three-Stage (Opt 6, Ours)** | `2.0570` | **`2.5781`** | `0.9803` | **`0.3132`** | **`0.3114`** | **`0.2641`** |

### B. Accompaniment Generation (16 Bars, POP909 Test Prompts)
| Metric | One-Stage Baseline | Three-Stage Opt 6 (Ours) | Relative Gain |
| :--- | :---: | :---: | :---: |
| **Chord Accuracy (CA)** *(CA-ceiling = 0.7625)* | `0.5075` | **`0.5500`** | **+8.4%** *(72.1% of ceiling)* |
| **Pitch-class OA ($\text{DP}$)** | `0.7692` | **`0.8284`** | **+7.7%** |
| **Duration OA ($\text{DD}$)** | `0.4950` | **`0.5286`** | **+6.8%** |
| **Inter-Onset Interval OA ($\text{DIOI}$)** | `0.4708` | **`0.5181`** | **+10.0%** |
| **Velocity OA ($\text{DV}$)** | `0.3600` | `0.3582` | -0.5% *(smoothed to prevent clipping)* |

---

## 5. Repository Structure

```text
three-stage-symbolic-music-generation/
├── README.md
├── LICENSE
├── requirements.txt
├── generate.py                         # Unified CLI inference entrypoint (outputs MIDI + WAV)
├── src/
│   ├── models/
│   │   ├── cp_model.py                 # 6D Compound Word Transformer
│   │   └── cp_model_chord.py           # 4D Micro Chord Transformer
│   ├── inference/
│   │   ├── cp_generate_threestage.py   # Three-stage generation & music-theory biases
│   │   └── cp_generate.py              # Utilities, prompt loaders, MusDr metric functions
│   ├── training/
│   │   ├── cp_tokenization*.py         # 4D & 6D Compound Word tokenizers
│   │   └── cp_train*.py                # Training scripts for Chord, LeadSheet, and Arranger
│   └── evaluation/
│       ├── eval_basic_mod.py           # MusDr unconditional metrics (H1, H4, GS)
│       ├── eval_bonus_mod.py           # Conditional accompaniment metrics (CA, OA)
│       ├── compute_si_metrics.py       # Numba-accelerated Structureness Indicator (SI)
│       └── side_utils_mod.py
├── checkpoints/                        # Vocabularies included; download .pt weights separately
│   ├── chord/cp_vocab_chord.json
│   ├── leadsheet/cp_vocab.json
│   └── arranger/cp_vocab.json
├── prompts/                            # Test prompts for Task B (basic-b) and Bonus
├── samples/                            # Generated MIDIs, metric CSVs, and curated WAV demos
└── docs/
    ├── technical_report.pdf            # 10-page technical slide deck
    └── architecture_evolution.md       # Detailed engineering log across all 5 milestones
```

---

## 6. Quick Start

### Installation
```bash
git clone https://github.com/Allenisanoob/three-stage-symbolic-music-generation.git
cd three-stage-symbolic-music-generation
pip install -r requirements.txt
```

### Pretrained Checkpoints
Due to GitHub's 100 MB file size limit, pretrained `.pt` weights are hosted on [**GitHub Releases**](https://github.com/Allenisanoob/three-stage-symbolic-music-generation/releases). Download the three checkpoints and place them under `checkpoints/`:
- `checkpoints/chord/best_checkpoint.pt` (Stage 1 Chord Skeleton, 1.01M)
- `checkpoints/leadsheet/best_checkpoint.pt` (Stage 2 Lead Sheet, 40.2M)
- `checkpoints/arranger/best_checkpoint.pt` (Stage 3 Arranger, 40.2M)

### Running Inference
```bash
# 1. Run all tasks (Task A + Task B + Bonus) and synthesize WAV demos
python generate.py --task all --output_dir ./inference_output

# 2. Unconditional generation with custom key & temperature
python generate.py --task task_a --num_task_a 5 --key G:maj --temperature 0.95

# 3. Prompt continuation (conservative / balanced / creative / custom)
python generate.py --task task_b --task_b_cfg cfg2

# 4. Melody-conditioned accompaniment generation
python generate.py --task bonus --min_piano_notes 6 --bridge_clash_penalty 5.0
```

Run `python generate.py --help` for the full list of controllable sampling and music-theory parameters.

---

## 7. Documentation & Samples
- **Curated Audio Demos**: Listen directly in [`samples/audio_demos/`](samples/audio_demos/) (`.wav`) or inspect all 39 generated `.mid` files in [`samples/`](samples/).
- **Technical Report**: See [`docs/technical_report.pdf`](docs/technical_report.pdf) for visual breakdowns and ablation analyses.
- **Architecture Evolution Log**: See [`docs/architecture_evolution.md`](docs/architecture_evolution.md) for mathematical formulations (Cross-Entropy with Label Smoothing, Scapeplot SI, Tiered Repetition Penalty).

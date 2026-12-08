# HW2 Project History: From Monolithic Transformer to Hierarchical Three-Stage Orchestration
**專案終點選定版本：Three-Stage Opt 6**

---

## 目錄 (Table of Contents)
1. [專案執行脈絡與架構演進總覽](#sec-1)
2. [模型架構的演進](#sec-2)
   - [2.1 REMI-based 1D Transformer](#sec-2-1)
   - [2.2 CP Transformer](#sec-2-2)
   - [2.3 Two-stage CP Transformer (LeadSheet $\to$ Arranger)](#sec-2-3)
   - [2.4 Three-stage CP Transformer (Micro GPT-2 Chord $\to$ LeadSheet $\to$ Arranger)](#sec-2-4)
3. [五大主要節點](#sec-3)
   - [節點一：One-stage Baseline](#node-1)
   - [節點二：Two-stage Baseline](#node-2)
   - [節點三：Two-stage Opt 3 (Diatonic Scale Soft-Masking + Melody Repetition Penalty)](#node-3)
   - [節點四：Three-stage Opt 3 (Dynamic Chords Temperature + Bridge Clash Masking)](#node-4)
   - [節點五：Three-stage Opt 6 (Stochastic Chords Motif Coin-Flip + Adaptive BPM)](#node-5)
4. [算法公式集：機率分佈、Logits 遮蔽與獎懲機制](#sec-4)
5. [各任務生成與客觀評測紀錄](#sec-5)
   - [5.1 Task A: 無條件 32 小節音樂生成與指標對比](#sec-5-1)
   - [5.2 Task B: 提示續寫參數配置](#sec-5-2)
   - [5.3 Bonus Task: 旋律條件伴奏編曲與客觀指標對比](#sec-5-3)

---

## <a id="sec-1"></a>1. 專案執行脈絡與架構演進總覽

在流行音樂生成任務中（以 POP909 Dataset 為核心），主要遇到的問題有：
1. **長程依賴與上下文字元膨脹**：REMI 將單個音符拆解為多個 Token，導致 32 小節樂曲動輒膨脹至 5,000 ~ 8,000 個 Tokens，嚴重超出設定的 Transformer 的 Context Window (1024)。
2. **多軌多聲部互相干擾**：當模型同時在一維自迴歸流中預測主旋律（Melody）、鋼琴伴奏（Piano）、過渡裝飾（Bridge）與和弦（Chord）時，注意力權重分散，常導致和聲的調性亂跑、伴奏停頓空白、多音劇烈撞音、二度音程衝突等問題。
3. **曲式宏觀結構消失**：Dataset 樣本數不足以讓模型學會調性向心力與樂句段落感，容易陷入單調的 I-IV-V 級死循環或同和弦、同音盤旋跳針。

為了嘗試解決上述瓶頸，本專案在 HW2/HW2_scripts 與 HW2/HW2_redo 中歷經了從 One-Stage 到 Three-Stage Hierarchical Orchestration 的迭代。

```mermaid
flowchart TD
    subgraph S1["階段 1: One-Stage (單一扁平 Transformer)"]
        direction LR
        A["1D REMI Token Stream<br/> (Bar, Pos, Pitch, Dur, Track...)"] --> B["GPT-2(8L, 512D)<br/> (547 Categories)"]
    end

    subgraph S2["階段 2: Two-Stage CP (複合詞分階段生成)"]
        direction LR
        C["Stage 1: Lead Sheet Model<br/> (Chord, Melody)"] --> D["Stage 2: Arranger Model<br/> (Piano, Bridge)<br/>Forcing w/ Chords + Melody"]
    end

    subgraph S3["階段 3: Three-Stage (微型和聲骨架 + 旋律 + 伴奏)"]
        direction LR
        E["Stage 1: Micro GPT-2 (1.01M)<br/>Chord Gen. [Type, Pos, Dur, Chord]"] --> F["Stage 2: Lead Sheet Model (40M)<br/>Forcing w/ Chords"]
        F --> G["Stage 3: Arranger Model (40M)<br/>Forcing w/ Chords & Melody"]
    end

    S1 ==>|"CP Tokenization &<br/> Task Decoupling"| S2
    S2 ==>|"Seperated Chord Generation"| S3
```

---

## <a id="sec-2"></a>2. 模型架構的演進

### <a id="sec-2-1"></a>2.1 REMI-based 1D Transformer
在最初期 HW2_scripts/train.py 與 train_v2.py 中，專案沿用傳統 REMI-like 符號系統。所有音樂事件被展開並一維線性化為 Token Sequence：
$$\text{Event} = [\text{Bar}, \text{Position}, \text{Pitch}, \text{Duration}, \text{Velocity}]$$

#### 模型架構規格：
- **Backbone**：標準 HuggingFace `GPT2LMHeadModel`。
- **維度配置**：$L = 8$ 層 Transformer Decoder，$H = 8$ Attention Heads，$D = 512$ 隱藏層維度，FFN 中間層維度 $D_{\text{ffn}} = 2048$。
- **位置編碼**：絕對位置學習編碼 $P \in \mathbb{R}^{1024 \times 512}$。
- **參數量**：約 $25.4\text{M}$。
- **損失函數**：Cross-Entropy：
  $$\mathcal{L}_{\text{1D}} = -\frac{1}{T} \sum_{t=1}^T \log P(w_t \mid w_{<t})$$

#### 觀測結果：
- 模型在 Epoch 5 後 Validation Loss 就不再下降，但拿 Epoch 30 的生成 Task A 作對比， 即便明顯 Overfitting 聽起來的差別也不大。
- 短片段內 (半個 ~ 一個 Bar 內) 結構完整，但和聲與旋律幾乎沒有連貫性，不存在穩定的調性，大約一半的生成曲中間會有奇怪的 BPM 變動 Token。
- 偶而從某個時刻開始拍子會全部亂掉。

#### 本質缺陷：
- **長程記憶割裂**：一個包含三聲部的 4 小節片段平均消耗約 $800 \sim 1,000$ 個 Tokens。當上下文滑動視窗上限為 1024 時，模型「看見」過去的音樂長度不足 5 小節，根本無法建立 32 小節歌曲結構。
- **結構坍塌風險**：一旦自迴歸採樣在某一步驟遺漏了 `Bar` 或 `Position`，後續所有音高與時長的時空對齊將連鎖性徹底錯位。

---

### <a id="sec-2-2"></a>2.2 CP Transformer
為根治長度膨脹問題，專案自 HW2_redo/ 起徹底重新做Tokenization，引入 **Compound Word (CP) 向量化表徵**。在每一個時間步 $t$，輸入不再是一個單一 Token，而是一個固定維度的複合字元向量：
$$\mathbf{c}_t = \big[ c_t^{(\text{Type})}, c_t^{(\text{Pos})}, c_t^{(\text{Pitch})}, c_t^{(\text{Dur})}, c_t^{(\text{Vel})}, c_t^{(\text{Chord})} \big]^T$$

#### 詞彙空間因式分解 (Vocabulary Factorization)：
| 屬性分項 $d$ | 語義意義 | 詞彙維度 $\vert\mathcal{V}_d\vert$ | 範例 Tokens |
| :--- | :--- | :---: | :--- |
| **Track_Type** | 聲部軌道標記 | 5 | `Bar`, `Melody`, `Piano`, `Bridge`, `Chord` |
| **Position** | 小節內拍點位置 (1/16 拍精度) | 129 | `Pos_0` ~ `Pos_127`, `<IGN>` |
| **Pitch** | MIDI 音高編號 | 89 | `Pitch_21` ~ `Pitch_108`, `<IGN>` |
| **Duration** | 音符持續長度 | 129 | `Dur_1` ~ `Dur_128`, `<IGN>` |
| **Velocity** | 力度區間分箱 | 33 | `Vel_0` ~ `Vel_31`, `<IGN>` |
| **Chord** | 和弦根音與屬性標籤 | 326 | `C:maj`, `A:min7`, `G:7`, `N` |

#### 複合輸入嵌入融合 (Input Embedding Fusion)：
模型為每個屬性維度維護獨立的 Embedding Table $E_d: \mathcal{V}_d \to \mathbb{R}^D$。在輸入階段將各分項嵌入求和，並注入位置編碼：
$$\mathbf{h}_t^{(0)} = \sum_{d \in \mathcal{D}} E_d\big(c_t^{(d)}\big) + \text{PosEnc}(t), \quad \mathbf{h}_t^{(0)} \in \mathbb{R}^{512}$$

#### 多任務預測輸出頭 (Multi-Task Heads)：
Transformer 頂層表徵 $\mathbf{h}_t^{(L)}$ 同時饋入 6 個平行的全連接分類頭（Linear Heads）：
$$\hat{\mathbf{y}}_t^{(d)} = W_d \cdot \text{LayerNorm}\big(\mathbf{h}_t^{(L)}\big) + \mathbf{b}_d, \quad W_d \in \mathbb{R}^{|\mathcal{V}_d| \times D}$$
總體訓練損失採用多任務聯合 Cross Entropy 加權：
$$\mathcal{L}_{\text{CP}} = \sum_{d \in \mathcal{D}} \beta_d \cdot \mathcal{L}_{\text{CE}}\big(\hat{\mathbf{y}}_t^{(d)}, \mathbf{y}_t^{(d)}\big)$$
此處 $\beta_d = 1.0$（預設均衡加權），配合 Label Smoothing $\epsilon = 0.1$ 防止對稀有和弦過度自信。

> **效果**：CP 表徵將整首 32 小節樂曲的平均步數從 5,500 步急遽壓縮至 **800 ~ 1,100 步**，單一 1024 上下文視窗即可容納整首樂曲，從數學幾何上徹底解決了長程依賴丟失問題！

---

### <a id="sec-2-3"></a>2.3 Two-stage CP Transformer (LeadSheet $\to$ Arranger)
在 CP 架構確立後，專案首先實作了 **Two-Stage Pipeline**：
1. **階段一 (LeadSheet Model)**：模型僅專注於主導架構，訓練資料僅保留 `Track_Type \in \{Bar, Melody, Chord\}`，負責同步生成和弦進行與單音人聲主旋律。
2. **階段二 (Arranger Model)**：以階段一生成的 Lead Sheet 序列作為前置條件（Prefix Conditioning），固定 Melody 與 Chord，僅針對 `Piano` 與 `Bridge` 的出現拍點、音高與時長進行條件式填空補全。

#### 缺點：
由於 LeadSheet Model 依然是在同一個自迴歸解碼迴圈中「同時預測和弦與旋律」，模型在生成第 $t$ 步的音符時，往往會因為旋律音高的隨機波動而「反向干擾」和弦預測，造成和弦標記頻繁出現 `N`（無效和弦）或在單一小節內隨機突變成罕見離調和弦（如在 C 大調突然出現 $D\sharp:\text{min}$），後續進一步使曲子調性崩潰。

---

### <a id="sec-2-4"></a>2.4 Three-stage CP Transformer (Micro GPT-2 Chord $\to$ LeadSheet $\to$ Arranger)
為解決掉性崩潰的問題，達成真正的「作曲家思維」（先定骨架和聲 $\to$ 再譜主旋律線 $\to$ 最後編排伴奏織體），專案在 HW2_redo/cp_generate_threestage.py 中使用了 **三階段層次化架構**。

```mermaid
sequenceDiagram
    autonumber
    actor User as 使用者/生成指令
    participant S1 as 【Stage 1】和弦小模型 (Mini GPT-2, 1.01M)
    participant S2 as 【Stage 2】旋律作曲模型 (Leadsheet, 40M)
    participant S3 as 【Stage 3】伴奏編曲模型 (Arranger, 40M)

    User->>S1: 給定目標小節數 (32 Bars) 與調性鎖定
    Note over S1: [Type, Pos, Dur, Chord]<br/>動態溫度採樣 (0.88 -> 0.74)<br/>生成 32 小節純和弦骨架
    S1->>S2: 傳遞 32 小節和聲藍圖 (Fixed Chord Skeleton)
    Note over S2: 強制鎖定 Chord 軌道<br/>自然調式軟遮蔽 (Diatonic Masking)<br/>長程重複抑制 (10-note window)<br/>逐小節生成主旋律
    S2->>S3: 傳遞完整Lead Sheet: Chord + Melody
    Note over S3: 強制對齊 Pos_0 正拍<br/>Bridge 防撞音遮蔽 (Clash Penalty = 4.0)<br/>鋼琴密度防呆 (Min 4 notes/bar)<br/>生成 Piano & Bridge
    S3-->>User: 輸出多軌平衡之 32 Bars 完整 MIDI
```

#### 各階段模型規格與權責對照表：
| 模組屬性 | Stage 1: 和弦骨架模型 | Stage 2: 旋律作曲模型 | Stage 3: 伴奏編曲模型 |
| :--- | :--- | :--- | :--- |
| **腳本檔案** | HW2_redo/cp_train_chord.py | HW2_redo/cp_train_leadsheet.py | HW2_redo/cp_train.py |
| **Checkpoint** | HW2_redo/checkpoints_chord/best_checkpoint.pt | HW2_redo/checkpoints_leadsheet/best_checkpoint.pt | HW2_redo/checkpoints_reg/best_checkpoint.pt |
| **神經網路規格** | **$L=4, H=4, D=128$** | $L=8, H=8, D=512$ | $L=8, H=8, D=512$ |
| **參數量 (Params)** | ~1.01M | ~$40.2\text{M}$ | ~$40.2\text{M}$ |
| **I/O維度** | 4 維 `[Type, Pos, Dur, Chord]` | 6 維 `[Type, Pos, Pitch, Dur, Vel, Chord]` | 6 維 `[Type, Pos, Pitch, Dur, Vel, Chord]` |
| **生成任務** | 自迴歸產出整首 32 小節 Chords | 依據和弦骨架，生成 Melody | 依據 Chords + Melody，生成 Piano + Bridge |
| **控制自由度** | 隨機選調，硬限制使用順階和弦 + 附屬和弦 + 借用和弦、動態溫度 | Repetition Penalty | Piano notes/bar 保底、Bridge 二度撞音 Penalty、力度平滑 |

---

## <a id="sec-3"></a>3. 五大主要節點

---

### <a id="node-1"></a>節點一：One-stage Baseline
- **代表路徑**：HW2_scripts/train_v2.py $\to$ HW2/A_Generated/metrics/v2_best.csv
- **Eval 指標表現**：
  - **平均 $H_1$ (單小節音高熵)**：`2.3479`
  - **平均 $H_4$ (四小節音高熵)**：`2.7398`
  - **平均 $GS$ (節奏律動一致性)**：`0.9411`
- **留下的缺點**：
  - **Token Sequence長度問題**：1024 視窗只能覆蓋 4~6 小節，無法生成具備段落完整性的 32 小節音樂。
  - **連貫性問題**：常出現旋律突然中斷 8 小節、或節拍雜亂無章的情況。
  - **調性飄移**：和弦隨機生成，缺乏調性約束，常見前後小節調性相差半音的非自然轉調。

---

### <a id="node-2"></a>節點二：Two-stage Baseline
- **代表路徑**：HW2_redo/output_twostage/task_a_twostage
- **核心機制改變**：
  1. 由 1D 扁平 Token 變為 **6 維 Compound Word Vector**，在每個小節內嚴格用 [Bar] $\to$ [Chord(s)] $\to$ [MELODY] $\to$ [PIANO] $\to$ [BRIDGE] 順序排列 Token，控制生成順序。
  2. 首次實作兩階段解耦管線：LeadSheet Model 先行生成旋律與和弦，Arranger Model 後續透過全序列條件拼接補充鋼琴與 Bridge。
- **Eval 指標表現**：
  - **平均 $H_1$ (單小節音高熵)**：`2.1120`
  - **平均 $H_4$ (四小節音高熵)**：`2.5059`
  - **平均 $GS$ (節奏律動一致性)**：**`0.9892`**（相較 One-Stage 大幅上升，推測主要是因為跳針問題）
- **解決的問題**：
  - 徹底解決 Context Window 不夠長的問題，一首 POP909 平均僅需 1000 ~ 1300 個 CP Token，1024 個 Token 可以完整包含 32 小節。
  - 聲部職責分離，伴奏不會反過來影響旋律與和弦，確立因果關係。
- **留下的缺點**：
  - **和弦生成脆弱**：Stage 1 經常自發輸出 `N`（無和弦空白），導致 Stage 2 伴奏失去和聲指引，局部陷入混亂。
  - **旋律跳針問題 (Loop Stuttering)**：旋律經常在 2~3 個音符之間連續震盪 16 拍，聽感僵硬。
  - **伴奏音符飢餓 (Starvation)**：Stage 2 伴奏缺乏保底防呆，部分小節 Piano 完全不彈奏（0 音符）。

---

### <a id="node-3"></a>節點三：Two-stage Opt 3 (Diatonic Scale Soft-Masking + Melody Repetition Penalty)
- **代表路徑**：HW2_redo/output_twostage/task_a_melody_opt3
- **核心機制改變**：
  1. **自然調式音階軟遮蔽 (Diatonic Scale Soft-Masking)**：推論階段解析即時和弦，對離調音施以 $-2.5$ 懲罰，和弦內音給予 $+0.2$ 獎勵。
  2. **旋律防跳針階梯懲罰**：紀錄 Melody 過去的六個音給予同音懲罰，若已連續 2 同音施以 $-4.0$、已連續 3 同音則絕對禁止 ($-\infty$)。
  3. **伴奏硬防呆**：強制每小節鋼琴生成至少 4 顆音否則把 Bar Token Mask 掉，限制同 pos 最多 4 顆音，並於 `Pos_0` 給予正拍獎勵 $+3.5$。
- **Eval 指標表現**：
  - **平均 $H_1$ (單小節音高熵)**：`2.1139`
  - **平均 $H_4$ (四小節音高熵)**：`2.5073`
  - **平均 $GS$ (節奏律動一致性)**：`0.9867`
- **解決的問題**：
  - 徹底消除旋律走音、刺耳離調音以及局部旋律跳針。
  - 鋼琴伴奏節奏上更加合理，再無整小節空拍或同拍爆音現象。
- **留下的缺點**：
  - 缺乏結構規劃，和弦進行幾乎都是一四五級跳針或 Random Walk，沒有段落感與重複性。
  - 旋律依舊可能形成較長的跳針段落。

---

### <a id="node-4"></a>節點四：Three-stage Opt 3 (Dynamic Chords Temperature + Bridge Clash Masking)
- **代表路徑**：HW2_redo/output_threestage/task_a_threestage_opt3
- **核心機制改變**：
  1. **獨立 1.01M 微型 GPT-2 和弦生成小模型 (Stage 1)**：將和弦進行徹底從旋律模型中抽離，先產出整首 32 小節的和弦鎖定骨架。
  2. **動態和弦生成 Temperature (前高後穩)**：
     - 前 8 小節：$T_{\text{chord}} = 0.88$（增加起始動機的多樣性）。
     - 後 24 小節：$T_{\text{chord}} = 0.74$（增強進行穩定性）。
  3. **Bridge 聲部對抗撞音遮蔽 (Anti-Clash Masking)**：
     - 即時偵測同拍或相鄰拍點之旋律音，對 $\pm 1, \pm 2$ 半音（小二度、大二度刺耳摩擦音）施以強烈懲罰 $\lambda_{\text{clash}} = -4.0$。
  4. **長程旋律多樣性擴展 (10-Note Lookback)**：
     - Melody 的 Repetition Penalty Window 擴大至最近 10 顆音符，嘗試在更長的時間尺度下保持多樣性。
- **Eval 指標表現**：
  - **平均 $H_1$ (單小節音高熵)**：`2.2190`（音高分佈最富有色彩，旋律線條起伏生動）
  - **平均 $H_4$ (四小節音高熵)**：`2.5630`（長程向心力與多樣性顯著躍升）
  - **平均 $GS$ (節奏律動一致性)**：`0.9860`（伴奏織體節奏高度純淨工整）
- **解決的問題**：
  - 完美化解了流行音樂中和聲與旋律的雞生蛋、蛋生雞矛盾；先建立和聲主幹，使旋律始終在堅實的向心力下自由歌唱。
  - 徹底根除 Bridge 聲部與 Melody 人聲的尖銳大二度/小二度撞音。
- **留下的缺點 (促成 Opt 4~6 的動機)**：
  - **速度機制僵化**：固定以 120 BPM 播放所有曲目，密集音符顯得急促慌亂，稀疏抒情則過於拖沓。
  - **缺乏顯式主題復現**：段落感主要依靠動態溫度衰減，尚無法建立具重複性的主題重現（Motif Reuse）。
  - **旋律動機重複受限**：較高的重複懲罰（0.85）抑制了流行歌中天然的重複節奏 Hook。

---

### <a id="node-5"></a>節點五：Three-stage Opt 6 (Stochastic Chords Motif Coin-Flip + Adaptive BPM) ★★★
- **代表路徑**：[HW2_redo/output_threestage/task_a_threestage_opt6/version_notes.md](file:///c:/Users/tho13/Desktop/DL/HW2/HW2_redo/output_threestage/task_a_threestage_opt6/version_notes.md) $\to$ [unconditional_metrics.csv](file:///c:/Users/tho13/Desktop/DL/HW2/HW2_redo/output_threestage/task_a_threestage_opt6/unconditional_metrics.csv)
- **核心機制改變**：
  1. **Stage 1 和弦小模型 100 Epochs 深度記憶**：
     - 將和弦微型 GPT-2 接續訓練至 100 Epochs（Val Loss 降至 5.5031，Chord 預測損失降至 2.86），使模型硬背並牢固掌握 POP909 中的經典進行（I-V-vi-IV, ii-V-I）與終止式。
  2. **針對和弦生成的隨機主題切換與週期性 Temperature 震盪 (承襲 Opt 4 & Opt 5)**：
     - 70% 機率進行主題借用（Motif Reuse），給予 4 or 8 小節前的和弦獎勵；
     - 4 小節樂句內部套用 $[+0.06, +0.02, -0.02, -0.08]$ Temperature 循環。
  3. **旋律大幅升溫與降低懲罰**：
     - $T_{\text{melody}} = 0.98$ 配合 $\text{penalty} = 0.50$，解放音符時長 (Duration) 與音高的切分探索。
  4. **依據音符密度進行動態 BPM 調適**：
     - 根據全曲總音符數（400~900 音）動態線性映射至 $[75, 125]$ 整數 BPM，自動選擇適合的 BPM。
- **Eval 指標表現**：
  - **平均 $H_1$ (單小節音高熵)**：`2.0570`
  - **平均 $H_4$ (四小節音高熵)**：**`2.5781`**（Three-Stage 模型之最高紀錄，最逼近人類真值 2.6422）
  - **平均 $GS$ (節奏律動一致性)**：`0.9803`
- **解決的問題**：
  - 徹底解決了固定 120 BPM 與不同曲目音符密度不協調的聽感問題。
  - 解決了旋律總是卡在五聲音階反覆，多樣性不足的痛點。
  - 和弦進行表現明顯優於前幾個版本。
- **留下的缺點**：
  - **旋律缺乏重複動機**：局部旋律皆合理且符合調性，但缺乏貫穿段落的重複動機。
  - **缺乏明確的架構**：雖然隱約聽得出是四小節一組的結構，但全曲仍缺乏鮮明的架構與主軸。

---

## <a id="sec-4"></a>4. 算法公式集：機率分佈、Logits 遮蔽與獎懲機制

在專案所有進階優化中，推論階段的核心即是對 Transformer 輸出的未歸一化對數機率（Logits）進行數學變換與外掛引導。

### 4.1 調式順階音與和弦音軟遮蔽 (Diatonic Soft-Masking)
在 Stage 2 採樣旋律音高 $p \in \{21, \dots, 108\}$ 時，定義其音名類別（Pitch Class）為 $\text{pc}(p) = p \pmod{12}$。
給定當前小節即時和弦之自然調式音階集合 $\mathcal{S}_{\text{scale}} \subset \{0, \dots, 11\}$ 與和弦內音集合 $\mathcal{S}_{\text{chord}} \subset \mathcal{S}_{\text{scale}}$：

$$z_{\text{pitch}}(p) \leftarrow z_{\text{pitch}}(p) + \begin{cases} 
+0.2, & \text{if } \text{pc}(p) \in \mathcal{S}_{\text{chord}} \quad \text{(和弦協和音加權)} \\
0.0, & \text{if } \text{pc}(p) \in \mathcal{S}_{\text{scale}} \setminus \mathcal{S}_{\text{chord}} \quad \text{(調內音通過)} \\
-2.5, & \text{if } \text{pc}(p) \notin \mathcal{S}_{\text{scale}} \quad \text{(離調非自然半音軟遮蔽)}
\end{cases}$$

---

### 4.2 旋律防跳針與長程重複懲罰矩陣 (Tiered Repetition Penalty)
維護長度為 $H = 10$ 的旋律歷史佇列 $\mathcal{H}_{\text{mel}} = [p_{t-10}, \dots, p_{t-1}]$：
令候選音 $p$ 在歷史中的出現次數為 $C(p) = \sum_{j=1}^{10} \mathbb{I}(p_{t-j} = p)$：

$$z_{\text{pitch}}(p) \leftarrow z_{\text{pitch}}(p) - \Big( 0.65 \cdot C(p) \cdot \lambda_{\text{rep}} \Big) - \Delta_{\text{consec}}(p)$$

其中階梯式連續同音懲罰 $\Delta_{\text{consec}}(p)$ 定義為：
$$\Delta_{\text{consec}}(p) = \begin{cases}
+\infty, & \text{if } p_{t-1} = p_{t-2} = p_{t-3} = p \quad \text{(連續 3 同音絕對禁止)} \\
5.0, & \text{if } p_{t-1} = p_{t-2} = p \quad \text{(連續 2 同音重罰)} \\
1.2 \cdot \lambda_{\text{rep}}, & \text{if } p_{t-1} = p \quad \text{(連續 1 同音微弱推進)} \\
0.0, & \text{otherwise}
\end{cases}$$

---

### 4.3 Bridge 聲部對抗撞音遮蔽公式 (Anti-Clash Masking)
在 Stage 3 採樣 Bridge 音高 $p_b$ 時，檢索當前小節與相鄰拍點的所有 Melody 音高集合 $\mathcal{P}_{\text{mel}} = \{p_m\}$：
計算最小音程差 $\delta(p_b) = \min_{p_m \in \mathcal{P}_{\text{mel}}} |p_b - p_m|$：

$$z_{\text{bridge}}(p_b) \leftarrow z_{\text{bridge}}(p_b) - \begin{cases}
4.0, & \text{if } \delta(p_b) \in \{1, 2\} \quad \text{(強烈消除小二度與大二度撞音)} \\
2.0, & \text{if } \delta(p_b) \in \{11, 13\} \quad \text{(壓抑小九度與大七度摩擦)} \\
0.0, & \text{otherwise}
\end{cases}$$

---

### 4.4 音符密度動態 BPM 線性映射 (Density-Adaptive BPM)
給定全曲 32 小節各軌總音符數 $N_{\text{total}} = N_{\text{mel}} + N_{\text{piano}} + N_{\text{bridge}}$：
標準稠密基準區間設為 $[N_{\min}, N_{\max}] = [400, 900]$，對應播放速度區間 $[B_{\max}, B_{\min}] = [125, 75]$：

$$\text{Ratio} = \frac{N_{\text{total}} - 400}{900 - 400}$$
$$\text{BPM} = \operatorname{clip}\Big( \operatorname{round}\big(125 - 50 \cdot \text{Ratio}\big), \, 75, \, 125 \Big), \quad \text{BPM} \in \mathbb{Z}$$

---

## <a id="sec-5"></a>5. 各任務生成與客觀評測紀錄

### <a id="sec-5-1"></a>5.1 Task A: 無條件 32 小節音樂生成與指標對比

Task A 為 32 小節無條件（Unconditional）全曲生成。評測採用 MusDr 工具包（Window = 1 Bar, Step = 1 Bar, 4-Bar Window for $H_4$）與景觀適應度圖譜（Fitness Scape Plot，依作業簡報規格時標設定為 $[3, 8, 15]$ 秒），對比 POP909 人類真值（隨機抽樣 50 首）與各重大技術節點生成的 20 首樂曲客觀指標：

| 技術節點 / 演進版本 | 核心架構特徵 | 平均 $H_1$ | 平均 $H_4$ | 平均 $GS$ | $\text{SI}_{\text{short}}$ [3-8s] | $\text{SI}_{\text{mid}}$ [8-15s] | $\text{SI}_{\text{long}}$ [15-128s] | 調性穩定性、結構呼應與聽感綜合評價 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Ground Truth (POP909)** | 隨機抽樣 50 首人類演奏基準 | **`2.1341`** | **`2.6296`** | **`0.9524`** | **`0.4355`** | **`0.4965`** | **`0.5269`** | **人類真值：高度協和、段落對稱呼應、宏觀結構最豐富** |
| **1. One-stage (Validation)** | 1D REMI Token Stream + GPT-2 (8L) | 2.3479 | 2.7398 | 0.9411 | 0.2861 | 0.2535 | 0.1945 | 序列過長導致上下文截斷，伴奏空拍，長程結構消散 |
| **2. Two-stage Baseline** | CP Tokenization + LeadSheet / Arranger | 2.1120 | 2.5059 | 0.9892 | 0.3139 | 0.2604 | 0.1409 | 律動工整，但和弦易出 `N`，缺乏宏觀主題呼應 |
| **3. Two-stage Opt 3** | Diatonic 調式軟遮蔽 + 階梯防跳針 + 伴奏保底 | 2.1139 | 2.5073 | 0.9867 | 0.2952 | 0.2308 | 0.1687 | 音程純淨協和，但段落間無和聲重複主題 |
| **4. Three-stage Opt 3** | 和弦 $\to$ 旋律 $\to$ 伴奏 (動態和聲 + 防撞音) | 2.2190 | 2.5630 | 0.9860 | 0.2878 | 0.2344 | 0.1594 | 單小節色彩極豐富、二度音防撞，但長程主題仍具漫遊感 |
| **5. Three-stage Opt 6** ★★★ | **100-Epoch 和弦記憶 + 旋律升溫 + 隨機 Motif Reuse** | **`2.0570`** | **`2.5781`** | **`0.9803`** | **`0.3132`** | **`0.3114`** | **`0.2641`** | **$\text{SI}_{\text{mid}}$ 與 $\text{SI}_{\text{long}}$ 表現最好，整體聽測結果最為合理** |

---

### <a id="sec-5-2"></a>5.2 Task B: 提示續寫參數配置 (Prompt Continuation)

Task B 以前 8 小節已知旋律與和弦為 Prompt，調用三階段模型接續生成 24 小節至 32 小節完整樂曲（共 3 首 Prompt $\times$ 3 組配置 = 9 首樂曲）。在 Opt 6 架構下，三階段採樣溫度配置如下：

| 配置代號 | 風格定位 | 階段一和弦溫度 ($T_c$) | 階段二旋律溫度 ($T_m$) | 階段三伴奏溫度 ($T_a$) |
| :---: | :--- | :---: | :---: | :---: |
| **`cfg1`** | **保守穩定 (Conservative)** | 0.80 | 0.88 | 0.85 |
| **`cfg2`** | **標準平衡 (Balanced)** | 0.86 | 0.95 | 0.88 |
| **`cfg3`** | **創意豐富 (Creative)** | 0.94 | 1.02 | 0.92 |

*註：三組配置皆使用 Opt 6 的模型架構與機制。

---

### <a id="sec-5-3"></a>5.3 Bonus Task: 旋律條件伴奏編曲與客觀指標對比

在 Bonus Task（以 POP909 前 10 首 16 小節完整旋律與和弦作為條件，強制伴奏模型編寫 Piano / Bridge 伴奏）中，將生成的鋼琴伴奏與 Ground Truth Piano 進行客觀覆蓋重疊面積（Overlap Area, OA）與和弦正確率（Chord Accuracy, CA）之評測結果如下：

| 評測維度與客觀指標 | One-Stage Baseline | Three-Stage Opt 6 (本專案終點) | 效能提升幅度 | 指標意義說明 |
| :--- | :---: | :---: | :---: | :--- |
| **CA (Chord Accuracy)** | 0.5075 | **0.5500** | **+8.4%** | 生成伴奏與真值和弦的協和吻合度<br/>（CA-ceiling = 0.7625，相對達成率 72.1%） |
| **DP (Pitch-class OA)** | 0.7692 | **0.8284** | **+7.7%** | 伴奏音高分佈與真值鋼琴音高的重疊度，反映音域對位準確度 |
| **DV (Velocity OA)** | 0.3807 | **0.3582** | 略降（平滑防爆） | 伴奏力度分佈；Opt 6 經平滑化修剪，主動壓抑爆音與劇烈敲擊 |
| **DD (Duration OA)** | 0.4950 | **0.5286** | **+6.8%** | 伴奏音符長度重疊度；長短音交織比例顯著更貼近人類演奏 |
| **DIOI (Inter-Onset OA)** | 0.4708 | **0.5181** | **+10.0%** | 音符起始間隔（節奏音型）重疊度；伴奏織體律動大幅改善 |

> [!NOTE]
> **關於 CA-ceiling (0.7625)**：代表將完全相同的和弦估計器直接測量人類原始 Ground Truth Piano 測得的和弦準確度。由於原曲伴奏常包含裝飾音、掛留音（sus4）、加九音（add9）與琶音，稀釋了純三和弦能量，因此 0.7625 為該估計器的理論上限。Opt 6 的 CA 達 0.5500，相當於上限的 72.1%。

---
*本報告全景記錄了 HW2 所有代碼迭代、數學建模與實驗指標。所有生成作品與原始碼均完整歸檔。*

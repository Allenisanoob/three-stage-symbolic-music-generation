"""
cp_model.py
CPMusicTransformer: Multi-Embedding, GPT-2 Causal Backbone, and Multi-LM-Head Architecture.

Features:
- Multi-Embedding Layer with zero-masking for <IGN> (padding_idx=0)
- GPT-2 Decoder Backbone (trained from scratch)
- 6 Independent Linear Prediction Heads
- Multi-task Cross-Entropy Loss with Label Smoothing and ignore_index=0
- Hierarchical CP Sampling enforcing musical grammar
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2Config, GPT2Model

class CPMusicTransformer(nn.Module):
    def __init__(self, vocab_sizes, d_model=512, n_layer=8, n_head=8, max_seq_len=1024,
                 dropout=0.2, label_smoothing=0.1):
        """
        vocab_sizes: dict 包含 6 個屬性的詞彙量大小:
            {
                'Track_Type': int,
                'Position': int,
                'Pitch': int,
                'Duration': int,
                'Velocity': int,
                'Chord': int
            }
        """
        super().__init__()
        self.vocab_sizes = vocab_sizes
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.dropout_rate = dropout
        self.label_smoothing = label_smoothing

        self.dim_names = ["Track_Type", "Position", "Pitch", "Duration", "Velocity", "Chord"]

        # =====================================================================
        # 1. Multi-Embedding Layer (padding_idx=0 確保 <IGN> 全為零向量)
        # =====================================================================
        self.embeddings = nn.ModuleDict({
            dim: nn.Embedding(vocab_sizes[dim], d_model, padding_idx=0)
            for dim in self.dim_names
        })

        self.embed_layer_norm = nn.LayerNorm(d_model)
        self.embed_dropout = nn.Dropout(dropout)

        # =====================================================================
        # 2. GPT-2 Decoder Backbone (從頭隨機初始化)
        # =====================================================================
        self.gpt2_config = GPT2Config(
            vocab_size=1,  # 虛擬佔位，因我們直接傳入自定義 inputs_embeds
            bos_token_id=None,
            eos_token_id=None,
            n_positions=max_seq_len,
            n_ctx=max_seq_len,
            n_embd=d_model,
            n_layer=n_layer,
            n_head=n_head,
            activation_function="gelu_new",
            resid_pdrop=dropout,
            embd_pdrop=dropout,
            attn_pdrop=dropout,
            use_cache=True
        )
        self.backbone = GPT2Model(self.gpt2_config)

        # =====================================================================
        # 3. Multi-Head Output Projections (6 個獨立預測頭)
        # =====================================================================
        self.heads = nn.ModuleDict({
            dim: nn.Linear(d_model, vocab_sizes[dim], bias=False)
            for dim in self.dim_names
        })

    def forward(self, input_ids, attention_mask=None, labels=None, past_key_values=None, use_cache=False):
        batch_size, seq_len, num_dims = input_ids.shape
        assert num_dims == 6, f"預期 input_ids 最後一維為 6，但收到 {num_dims}"

        # 1. 提取各維度 Embedding 並加總合成
        x_embeds = torch.zeros((batch_size, seq_len, self.d_model), 
                               dtype=torch.float32, device=input_ids.device)

        for i, dim in enumerate(self.dim_names):
            token_ids_i = input_ids[:, :, i]
            x_embeds = x_embeds + self.embeddings[dim](token_ids_i)

        x_embeds = self.embed_layer_norm(x_embeds)
        x_embeds = self.embed_dropout(x_embeds)

        # 2. 通過 GPT-2 Decoder 骨幹
        transformer_outputs = self.backbone(
            inputs_embeds=x_embeds,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache
        )

        hidden_states = transformer_outputs.last_hidden_state  # [Batch, Seq_Len, d_model]
        pkv = transformer_outputs.past_key_values if use_cache else None

        # 3. 6 個預測頭同步輸出 Logits
        logits = {
            dim: self.heads[dim](hidden_states)
            for dim in self.dim_names
        }

        # 4. 若有傳入 labels，執行自迴歸 Next-Token 預測 Loss 計算 (結合 Label Smoothing)
        total_loss = None
        sub_losses = {}

        if labels is not None:
            shift_labels = labels[:, 1:, :].contiguous()  # [Batch, Seq_Len - 1, 6]

            loss_acc = 0.0
            for i, dim in enumerate(self.dim_names):
                shift_logit_dim = logits[dim][:, :-1, :].contiguous()  # [Batch, Seq_Len - 1, Vocab_Dim]
                target_dim = shift_labels[:, :, i].contiguous()        # [Batch, Seq_Len - 1]

                # ignore_index=0 自動忽略所有 <IGN>，label_smoothing 抑制過度自信與過擬合
                dim_loss = F.cross_entropy(
                    shift_logit_dim.view(-1, self.vocab_sizes[dim]),
                    target_dim.view(-1),
                    ignore_index=0,
                    label_smoothing=self.label_smoothing
                )
                sub_losses[dim] = dim_loss
                loss_acc = loss_acc + dim_loss

            total_loss = loss_acc

        return {
            "loss": total_loss,
            "sub_losses": sub_losses,
            "logits": logits,
            "past_key_values": pkv
        }

    @torch.no_grad()
    def sample_next_cp(self, next_logits_dict, temperature=1.0, top_k=30, top_p=0.9):
        """
        結構化複合詞採樣 (Hierarchical CP Sampling)
        """
        def filter_and_sample(logit_vec, temp=1.0, k=30, p=0.9):
            if temp <= 0:
                return int(torch.argmax(logit_vec).item())
            
            l = logit_vec.clone() / temp
            if k > 0:
                v, _ = torch.topk(l, min(k, l.size(-1)))
                l[l < v[-1]] = -float("Inf")
            if p < 1.0:
                sorted_l, sorted_indices = torch.sort(l, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_l, dim=-1), dim=-1)
                sorted_indices_to_remove = cumulative_probs > p
                sorted_indices_to_remove[1:] = sorted_indices_to_remove[:-1].clone()
                sorted_indices_to_remove[0] = False
                l[sorted_indices[sorted_indices_to_remove]] = -float("Inf")

            probs = F.softmax(l, dim=-1)
            return int(torch.multinomial(probs, num_samples=1).item())

        next_cp = [0, 0, 0, 0, 0, 0]

        # 1. 採樣 Track_Type (禁止抽中 0:<IGN>)
        track_logits = next_logits_dict["Track_Type"].squeeze().clone()
        track_logits[0] = -float("Inf")
        track_idx = filter_and_sample(track_logits, temp=temperature, k=top_k, p=top_p)
        next_cp[0] = track_idx

        # 2. 結構化限制分支：
        if track_idx in [1, 2]: # <BOS>, <EOS>
            return next_cp

        elif track_idx == 3: # Bar
            return next_cp

        elif track_idx == 4: # Chord
            pos_l = next_logits_dict["Position"].squeeze().clone()
            pos_l[0] = -float("Inf")
            next_cp[1] = filter_and_sample(pos_l, temp=temperature, k=top_k, p=top_p)

            chord_l = next_logits_dict["Chord"].squeeze().clone()
            chord_l[0] = -float("Inf")
            next_cp[5] = filter_and_sample(chord_l, temp=temperature, k=top_k, p=top_p)
            return next_cp

        else: # Note 事件: Melody (5), Piano (6), Bridge (7)
            for idx, dim in enumerate(["Position", "Pitch", "Duration", "Velocity"], start=1):
                l_vec = next_logits_dict[dim].squeeze().clone()
                l_vec[0] = -float("Inf")
                next_cp[idx] = filter_and_sample(l_vec, temp=temperature, k=top_k, p=top_p)

            return next_cp

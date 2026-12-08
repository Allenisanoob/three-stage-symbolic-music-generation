"""
cp_model_chord.py
三階段架構 - 階段一「和弦小模型 (Miniaturized GPT-2 Chord Generator)」模型架構：
- 採用微縮版 Hugging Face GPT-2 Backbone (n_layer=4, n_embd=128, n_head=4)
- 4 維 Multi-Embedding Layer (Type, Position, Duration, Chord)
- 4 平行線性預測頭 (Multi-LM-Heads)
- 具備標籤平滑 (Label Smoothing) 與 ignore_index=0 的多任務損失函數
- 參數規模極度輕巧 (約 1M 參數)，能極速收斂並強效記憶全曲長程和聲架構
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2Config, GPT2Model

class CPChordTransformer(nn.Module):
    def __init__(self, vocab_sizes, d_model=128, n_layer=4, n_head=4, max_seq_len=512,
                 dropout=0.1, label_smoothing=0.1):
        """
        vocab_sizes: dict 包含 4 個屬性的詞彙量大小:
            {
                'Type': int,
                'Position': int,
                'Duration': int,
                'Chord': int
            }
        """
        super().__init__()
        self.vocab_sizes = vocab_sizes
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.dropout_rate = dropout
        self.label_smoothing = label_smoothing

        self.dim_names = ["Type", "Position", "Duration", "Chord"]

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
        # 2. Miniaturized GPT-2 Backbone (微縮架構: 4層, 128維, 4頭)
        # =====================================================================
        self.gpt2_config = GPT2Config(
            vocab_size=1,  # 虛擬佔位，因直接注入自定義多屬性 Embeddings
            bos_token_id=None,
            eos_token_id=None,
            n_positions=max_seq_len,
            n_ctx=max_seq_len,
            n_embd=d_model,
            n_layer=n_layer,
            n_head=n_head,
            resid_pdrop=dropout,
            embd_pdrop=dropout,
            attn_pdrop=dropout,
            use_cache=True,
        )
        self.transformer = GPT2Model(self.gpt2_config)

        # =====================================================================
        # 3. Multi-Head Output Projections (4 平行輸出頭)
        # =====================================================================
        self.heads = nn.ModuleDict({
            dim: nn.Linear(d_model, vocab_sizes[dim], bias=False)
            for dim in self.dim_names
        })

        # 初始化權重
        self._init_weights()

    def _init_weights(self):
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.padding_idx is not None:
                    module.weight.data[module.padding_idx].zero_()

    def forward(self, input_ids, attention_mask=None, labels=None):
        """
        input_ids: [batch_size, seq_len, 4]
        labels: [batch_size, seq_len, 4] (若提供則計算多任務 Loss)
        """
        batch_size, seq_len, num_dims = input_ids.shape
        assert num_dims == len(self.dim_names), f"期望 4 個維度，實收 {num_dims}"

        # 1. 聚合 4 維 Embeddings
        hidden_states = 0
        for i, dim in enumerate(self.dim_names):
            dim_tokens = input_ids[:, :, i]
            hidden_states = hidden_states + self.embeddings[dim](dim_tokens)

        hidden_states = self.embed_layer_norm(hidden_states)
        hidden_states = self.embed_dropout(hidden_states)

        # 2. 通過 GPT-2 Decoder Backbone
        transformer_outputs = self.transformer(
            inputs_embeds=hidden_states,
            attention_mask=attention_mask,
            use_cache=False
        )
        sequence_output = transformer_outputs.last_hidden_state  # [batch_size, seq_len, d_model]

        # 3. 4 個投影頭計算 Logits
        logits_dict = {}
        for dim in self.dim_names:
            logits_dict[dim] = self.heads[dim](sequence_output)

        # 4. 多任務 Cross-Entropy 損失計算
        total_loss = None
        sub_losses = {}
        if labels is not None:
            total_loss = 0.0
            for i, dim in enumerate(self.dim_names):
                dim_logits = logits_dict[dim].view(-1, self.vocab_sizes[dim])
                dim_labels = labels[:, :, i].reshape(-1)

                loss_fn = nn.CrossEntropyLoss(
                    ignore_index=0,
                    label_smoothing=self.label_smoothing
                )
                dim_loss = loss_fn(dim_logits, dim_labels)

                if not torch.isnan(dim_loss) and not torch.isinf(dim_loss):
                    total_loss = total_loss + dim_loss
                    sub_losses[dim] = dim_loss.item()
                else:
                    sub_losses[dim] = 0.0

        return {
            "loss": total_loss,
            "sub_losses": sub_losses,
            "logits": logits_dict
        }


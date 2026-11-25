import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.nn.attention import SDPBackend


class PositionalEncoder(nn.Module):
    INF_VAL: float = 10000.0

    def __init__(
        self,
        d_model: int,
        max_len: int = 5000,
        xscale: float = None,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
        self.xscale = xscale
        self.dropout = nn.Dropout(p=dropout)

        # (1, 2*max_len - 1, D); строка r <-> относительное смещение (max_len - 1 - r)
        pe = self._generate_pe()
        self.register_buffer('pe', pe, persistent=False)

    def _generate_pe(self):
        # Позиции от (max_len - 1) до -(max_len - 1), по убыванию
        positions = torch.arange(self.max_len - 1, -self.max_len, -1, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, self.d_model, 2, dtype=torch.float32)
            * -(math.log(self.INF_VAL) / self.d_model)
        )
        pe = torch.zeros(positions.size(0), self.d_model)
        pe[:, 0::2] = torch.sin(positions * div_term)
        pe[:, 1::2] = torch.cos(positions * div_term)
        return pe.unsqueeze(0)

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.xscale:
            inputs = inputs * self.xscale

        input_len = inputs.size(1)
        center = self.max_len - 1
        # Центрируем окно: смещения от -(T-1) до +(T-1)
        pos_emb = self.pe[:, center - (input_len - 1) : center + input_len, :]  # (1, 2T-1, D)
        return self.dropout(inputs), pos_emb


class RelPositionMultiHeadAttention(nn.Module):
    def __init__(self, n_head: int, n_feat: int):
        super().__init__()
        self.d_k = n_feat // n_head
        self.h = n_head
        self.linear_q = nn.Linear(n_feat, n_feat, bias=True)
        self.linear_k = nn.Linear(n_feat, n_feat, bias=True)
        self.linear_v = nn.Linear(n_feat, n_feat, bias=True)
        self.linear_out = nn.Linear(n_feat, n_feat, bias=True)
        self.linear_pos = nn.Linear(n_feat, n_feat, bias=False)

        self.pos_bias_u = nn.Parameter(torch.zeros(self.h, self.d_k))
        self.pos_bias_v = nn.Parameter(torch.zeros(self.h, self.d_k))

    def forward_qkv(self, query, key, value):
        batch_size = query.size(0)
        q = self.linear_q(query).view(batch_size, -1, self.h, self.d_k).transpose(1, 2)
        k = self.linear_k(key).view(batch_size, -1, self.h, self.d_k).transpose(1, 2)
        v = self.linear_v(value).view(batch_size, -1, self.h, self.d_k).transpose(1, 2)
        # q/k/v = [batch_size, num_heads, seq_len, d_k]
        return q, k, v

    def rel_shift(self, x: torch.Tensor) -> torch.Tensor:
        """Безопасный сдвиг через gather (O(T^2))"""
        t = x.size(-2)
        i = torch.arange(t, device=x.device).unsqueeze(1)
        j = torch.arange(t, device=x.device).unsqueeze(0)
        idx = i - j + t - 1
        idx_expanded = idx.expand(x.size(0), x.size(1), t, t)
        return x.gather(-1, idx_expanded)

    def forward(self, query, key, value, pos_emb, padding_mask):
        batch_size = query.size(0)

        q, k, v = self.forward_qkv(query, key, value)
        p = self.linear_pos(pos_emb).view(1, -1, self.h, self.d_k).transpose(1, 2)

        q_with_bias_u = q + self.pos_bias_u.unsqueeze(0).unsqueeze(2)
        q_with_bias_v = q + self.pos_bias_v.unsqueeze(0).unsqueeze(2)

        matrix_bd = torch.matmul(q_with_bias_v, p.transpose(-2, -1))
        matrix_bd = self.rel_shift(matrix_bd)

        scale_factor = 1 / math.sqrt(self.d_k)
        matrix_bd *= scale_factor

        if padding_mask is not None:
            # padding_mask: (B, T) где True - это паддинг
            mask = padding_mask.unsqueeze(1).unsqueeze(1) # (B, 1, 1, T)
            matrix_bd = matrix_bd.masked_fill(mask, float('-inf'))

        with torch.nn.attention.sdpa_kernel([SDPBackend.MATH, SDPBackend.EFFICIENT_ATTENTION]):
            out = torch.nn.functional.scaled_dot_product_attention(
                q_with_bias_u, k, v, attn_mask=matrix_bd, dropout_p=0.1
            )
            
        out = out.transpose(1, 2).reshape(batch_size, -1, self.h * self.d_k)
        return self.linear_out(out)


class PointWiseFeedForward(nn.Module):
    def __init__(self, hidden_dim: int, pf_dim: int, dropout: float = 0.1):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(hidden_dim, pf_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(pf_dim, hidden_dim),
        )
    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.layers(inputs)


class RelPosTransformerLayer(nn.Module):
    def __init__(
        self,
        encoder_dim: int,
        num_heads: int,
        dropout: float,
    ):
        super().__init__()
        self.encoder_dim = encoder_dim
        self.num_heads = num_heads
        self.dropout = dropout

        self.norm_attn = nn.LayerNorm(encoder_dim)
        self.attn = RelPositionMultiHeadAttention(
            n_head=num_heads,
            n_feat=encoder_dim,
        )
        self.norm_ffn = nn.LayerNorm(encoder_dim)
        self.ffn = PointWiseFeedForward(encoder_dim, encoder_dim * 2, dropout)
        self.dropout = nn.Dropout(dropout, inplace=True)

    def forward(self, inputs: torch.Tensor, pos_emb: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
        residual = inputs
        x = self.norm_attn(inputs)
        x = self.attn(x, x, x, pos_emb, padding_mask)
        x = residual + self.dropout(x)

        residual = x
        x = self.norm_ffn(x)
        x = self.ffn(x)
        x = residual + x # Dropout уже внутри FFN

        # Безопасное маскирование паддинга (защита от утечки bias из FFN)
        if padding_mask is not None:
            mask = padding_mask.unsqueeze(1).unsqueeze(1) # (B, 1, 1, T)
            
            # ЗАЩИТА ОТ NAN: Проверяем, есть ли полностью пустые строки
            # mask: True - это паддинг. Если all(True), значит история пустая.
            is_all_pad = mask.all(dim=-1, keepdim=True) # [B, 1, 1, 1]
            
            # Снимаем маску с первого элемента (индекс 0) для пустых историй,
            # чтобы Softmax выдал 1.0 на первом элементе, а не NaN на всех.
            # На результат это не повлияет, так как Value первого элемента тоже обнулено.
            safe_mask = mask.clone()
            safe_mask[:, :, :, 0] = safe_mask[:, :, :, 0] & (~is_all_pad.squeeze(-1))
            
            x = x.masked_fill(safe_mask, float('-inf'))

        return x


class RopeFormerModel(nn.Module):
    def __init__(
        self,
        category_vocab_size: int = 55, 
        category_dim: int = 8,
        width: int = 256,
        hist_layers: int = 4,
        cand_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        # --- 1. ЭМБЕДДИНГИ И ПРОЕКЦИИ ---
        self.category_emb = nn.Embedding(category_vocab_size, category_dim, padding_idx=54)
        
        self.hist_cat_emb = nn.Embedding(category_vocab_size, category_dim, padding_idx=54)
        self.hist_type_emb = nn.Embedding(12, 4, padding_idx=0)
        self.hist_source_emb = nn.Embedding(32, 4, padding_idx=0)
        
        # Проекция кандидатов: num(5) + emb(128) + flags(2) + cat(8) = 143
        self.candidate_proj = nn.Sequential(
            nn.Linear(143, width),
            nn.LayerNorm(width),
            nn.GELU()
        )
        
        # Проекция юзера: emb(128) + flag(1) = 129
        self.user_proj = nn.Sequential(
            nn.Linear(129, width),
            nn.LayerNorm(width),
            nn.GELU()
        )
        
        # Проекция истории: emb(128) + flags(2) + cat(8) + type(4) + source(4) = 146
        self.hist_proj = nn.Sequential(
            nn.Linear(146, width),
            nn.LayerNorm(width),
            nn.GELU()
        )
        
        # --- 2. ЭНКОДЕР ИСТОРИИ (Relative Positions) ---
        self.pos_encoder = PositionalEncoder(d_model=width, dropout=dropout)
        self.hist_encoder = nn.ModuleList([
            RelPosTransformerLayer(encoder_dim=width, num_heads=num_heads, dropout=dropout)
            for _ in range(hist_layers)
        ])
        
        # --- 3. CROSS-ATTENTION (Кандидаты -> История) ---
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=width, 
            num_heads=num_heads, 
            dropout=dropout, 
            batch_first=True
        )
        self.cross_norm = nn.LayerNorm(width)
        self.cross_dropout = nn.Dropout(dropout)
        
        # --- 4. ЭНКОДЕР КАНДИДАТОВ (Внутрилентовый контекст) ---
        cand_layer = nn.TransformerEncoderLayer(
            d_model=width, 
            nhead=num_heads, 
            dim_feedforward=2 * width, 
            dropout=dropout, 
            batch_first=True, 
            norm_first=True
        )
        self.cand_encoder = nn.TransformerEncoder(
            cand_layer, 
            num_layers=cand_layers, 
            enable_nested_tensor=False
        )
        
        # --- 5. ФИНАЛЬНЫЙ СКОРИНГ ---
        self.score_head = nn.Linear(width, 1)

    def forward(self, features: dict[str, torch.Tensor]) -> torch.Tensor:
        B, M = features["candidate_mask"].shape
        device = features["candidate_mask"].device

        # ==========================================
        # 1. ПОДГОТОВКА ФИЧЕЙ
        # ==========================================

        # Сборка кандидатов
        c_flags = c_flags = torch.stack([
            features["candidate_embedding_present"],
            features["candidate_embedding_nonzero"]
        ], dim=-1).to(dtype=torch.float32)

        cand_features = torch.cat([
            features["candidate_numeric"],
            features["candidate_embedding"],
            c_flags,
            self.category_emb(features["candidate_category"])
        ], dim=-1)
        
        cand_tokens = self.candidate_proj(cand_features) # [B, M, width]
        
        # Сборка юзера
        u_flag = features["user_embedding_nonzero"].unsqueeze(-1).float()
        user_features = torch.cat([features["user_embedding"], u_flag], dim=-1)
        user_token = self.user_proj(user_features).unsqueeze(1) # [B, 1, width]
        
        # Сборка истории
        h_flags = h_flags = torch.stack([
            features["history_embedding_present"],
            features["history_embedding_nonzero"]
        ], dim=-1).to(dtype=torch.float32)
        
        hist_features = torch.cat([
            features["history_embedding"], h_flags,
            self.hist_cat_emb(features["history_category"]),
            self.hist_type_emb(features["history_event_type"]),
            self.hist_source_emb(features["history_event_source"])
        ], dim=-1)
        
        hist_tokens = self.hist_proj(hist_features) # [B, H, width]

        # ==========================================
        # 2. ЭНКОДЕР ИСТОРИИ (RoPE)
        # ==========================================
        hist_pad_mask = ~features["history_mask"] # True = паддинг
        
        # Получаем позиционные эмбеддинги
        hist_tokens, pos_emb = self.pos_encoder(hist_tokens)
        
        # Прогоняем через слои
        for layer in self.hist_encoder:
            hist_tokens = layer(hist_tokens, pos_emb, padding_mask=hist_pad_mask)

        # ==========================================
        # 3. CROSS-ATTENTION (Кандидаты -> Умная История)
        # ==========================================
        hist_context, _ = self.cross_attn(
            query=cand_tokens,
            key=hist_tokens,
            value=hist_tokens,
            key_padding_mask=hist_pad_mask, # Игнорируем паддинг истории
            need_weights=False
        )
        # Residual + Norm
        enriched_candidates = self.cross_norm(cand_tokens + self.cross_dropout(hist_context))

        # ==========================================
        # 4. SELF-ATTENTION КАНДИДАТОВ (Listwise Context)
        # ==========================================
        tokens = torch.cat([user_token, enriched_candidates], dim=1) # [B, 1 + M, width]
        
        cand_pad_mask = ~features["candidate_mask"]
        user_pad_mask = torch.zeros((B, 1), dtype=torch.bool, device=device)
        full_pad_mask = torch.cat([user_pad_mask, cand_pad_mask], dim=1)
        
        context = self.cand_encoder(tokens, src_key_padding_mask=full_pad_mask)
        
        # ==========================================
        # 5. СКОРИНГ
        # ==========================================
        candidate_context = context[:, 1:, :] # [B, M, width]
        scores = self.score_head(candidate_context).squeeze(-1) # [B, M]
        
        return scores

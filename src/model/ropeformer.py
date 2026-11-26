import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.nn.attention import SDPBackend


class RoPE(nn.Module):
    def __init__(self, head_dim: int, max_len: int = 512, base: float = 10000.0):
        super().__init__()
        self.head_dim = head_dim
        
        # 1. Считаем частоты (выполняется 1 раз)
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        
        # 2. Считаем углы для позиций до max_len
        positions = torch.arange(max_len).float()
        freqs = torch.einsum("i,j->ij", positions, inv_freq) # [max_len, head_dim // 2]
        
        # 3. Дублируем частоты для двух половин вектора: [f1, f2, f1, f2]
        emb = torch.cat((freqs, freqs), dim=-1) # [max_len, head_dim]
        
        # 4. Предвычисляем sin и cos и сохраняем как буферы (для ONNX и скорости)
        # Форма: [1, 1, max_len, head_dim], чтобы легко умножать на [Batch, Heads, Seq, Dim]
        self.register_buffer("cos_cached", emb.cos().unsqueeze(0).unsqueeze(0), persistent=False)
        self.register_buffer("sin_cached", emb.sin().unsqueeze(0).unsqueeze(0), persistent=False)

    def _rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        # Разбиваем вектор на 2 половины по последнему измерению
        x1, x2 = x.chunk(2, dim=-1)
        # Меняем местами и добавляем минус: [-x2, x1]
        return torch.cat((-x2, x1), dim=-1)

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # q и k имеют форму [Batch, Heads, SeqLen, HeadDim]
        seq_len = q.size(2)
        
        # Берем срезы предвычисленных sin и cos нужной длины
        cos = self.cos_cached[:, :, :seq_len, :]
        sin = self.sin_cached[:, :, :seq_len, :]
        
        # Применяем вращение
        q_embed = (q * cos) + (self._rotate_half(q) * sin)
        k_embed = (k * cos) + (self._rotate_half(k) * sin)
        
        return q_embed, k_embed


class RoPEMultiHeadAttention(nn.Module):
    def __init__(self, num_heads: int, d_model: int, max_len: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0
        
        self.num_heads = num_heads
        self.d_model = d_model
        self.head_dim = d_model // num_heads
        self.scale = math.sqrt(self.head_dim)
        
        self.dropout = nn.Dropout(dropout)
        
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model)
        
        # Инициализируем наш RoPE
        self.rope = RoPE(head_dim=self.head_dim, max_len=max_len)

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor = None) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape

        # Получаем Q, K, V
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        
        # Форма: [Batch, Heads, SeqLen, HeadDim]
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # === ПРИМЕНЯЕМ RoPE К Q И K ===
        q, k = self.rope(q, k)

        # Вычисляем Attention Scores
        scores = torch.matmul(q, k.transpose(-2, -1)) / self.scale

        # Применяем Padding Mask
        if padding_mask is not None:
            scores = scores.masked_fill(padding_mask[:, None, None, :], float("-inf"))

        attn = F.softmax(scores, dim=-1)
        self.last_attn_weights = attn.detach()
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        
        return self.out_proj(out)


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


class RoPETformerLayer(nn.Module):
    def __init__(self, encoder_dim: int, num_heads: int, max_len: int, dropout: float):
        super().__init__()
        self.norm_attn = nn.LayerNorm(encoder_dim)
        self.attn = RoPEMultiHeadAttention(num_heads, encoder_dim, max_len, dropout)
        self.norm_ffn = nn.LayerNorm(encoder_dim)
        self.ffn = PointWiseFeedForward(encoder_dim, encoder_dim * 2, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        inputs: torch.Tensor,
        padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        # Pre-norm attention
        x = self.norm_attn(inputs)
        x = self.attn(
            x,
            padding_mask=padding_mask,
        )
        x = inputs + self.dropout(x)

        # Pre-norm FFN
        residual = x
        x = self.norm_ffn(x)
        x = self.ffn(x)
        x = residual + x

        # Padding не должен участвовать в следующих слоях
        if padding_mask is not None:
            x = x.masked_fill(
                padding_mask.unsqueeze(-1),
                0.0,
            )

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
        self.hist_encoder = nn.ModuleList([
            RoPETformerLayer(encoder_dim=width, num_heads=num_heads, max_len=256, dropout=dropout)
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
        c_flags = torch.stack([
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
        h_flags = torch.stack([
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
        # 2. ЭНКОДЕР ИСТОРИИ
        # ==========================================
        history_mask = features["history_mask"]

        # True там, где история полностью отсутствует.
        empty_history = ~history_mask.any(dim=1)

        # Для пустой истории разрешаем один технический key/value-слот,
        # иначе softmax от всех -inf даст NaN.
        safe_hist_pad_mask = (~history_mask).clone()
        safe_hist_pad_mask[empty_history, 0] = False

        # Полностью пустую историю обнуляем.
        hist_tokens = hist_tokens.masked_fill(
            empty_history[:, None, None],
            0.0,
        )

        for layer in self.hist_encoder:
            hist_tokens = layer(
                hist_tokens,
                padding_mask=safe_hist_pad_mask,
            )

        # Даже если технический слот прошёл через Linear/FFN,
        # пустая история не должна создавать контекст.
        hist_tokens = hist_tokens.masked_fill(
            empty_history[:, None, None],
            0.0,
        )

        # ==========================================
        # 3. CROSS-ATTENTION (Кандидаты -> Умная История)
        # ==========================================
        hist_context, _ = self.cross_attn(
            query=cand_tokens,
            key=hist_tokens,
            value=hist_tokens,
            key_padding_mask=safe_hist_pad_mask, # Игнорируем паддинг истории
            need_weights=False
        )
        hist_context = hist_context.masked_fill(
            empty_history[:, None, None],
            0.0,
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

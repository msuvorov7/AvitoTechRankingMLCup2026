import torch
import torch.nn as nn
import torch.nn.functional as F


class RankingTransformerModel(nn.Module):
    """
    Listwise Reranker на базе Transformer (эквивалент официального бейзлайна).
    
    Особенности:
    - User embedding выступает как токен [CLS] на 0-й позиции.
    - Кандидаты выступают как токены на позициях 1..M.
    - Нет позиционного кодирования (эквивариантность к перестановкам).
    - Self-Attention моделирует и User-Item релевантность, и Item-Item контекст.
    """
    def __init__(
        self,
        category_vocab_size: int = 55, # 0..53 + 54 для padding
        category_dim: int = 8,
        width: int = 256,
        layers: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        # Эмбеддинг категорий (padding_idx=54, как мы задали в collate_fn)
        self.category_emb = nn.Embedding(
            num_embeddings=category_vocab_size, 
            embedding_dim=category_dim, 
            padding_idx=54
        )
        
        # Размерность фичей кандидата:
        # numeric (5) + item_emb (128) + flags (2) + category (8) = 143
        self.candidate_proj = nn.Linear(143, width)
        
        # Проекция юзера (128 -> width)
        self.user_proj = nn.Linear(128, width)

        # Паддинги берем из collate_fn
        self.hist_cat_emb = nn.Embedding(55, 8, padding_idx=54)
        self.hist_type_emb = nn.Embedding(12, 4, padding_idx=0)   # типы 1..10, pad 0
        self.hist_source_emb = nn.Embedding(32, 4, padding_idx=0) # источники 1..30, pad 0
        
        # Размерность истории: 128 (emb) + 2 (flags) + 8 (cat) + 4 (type) + 4 (source) = 146
        self.hist_proj = nn.Sequential(
            nn.Linear(146, width),
            nn.LayerNorm(width),
            nn.GELU()
        )
        
        # Слой слияния юзера и истории
        self.user_fusion = nn.Sequential(
            nn.Linear(width * 2, width),
            nn.LayerNorm(width),
            nn.GELU()
        )
        
        # Трансформер
        layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=8,
            dim_feedforward=2 * width,
            dropout=dropout,
            batch_first=True,
            norm_first=True
        )
        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=layers,
            enable_nested_tensor=False # Отключаем, чтобы не было warning'ов
        )
        
        # Финальный скоринг
        self.score_head = nn.Linear(width, 1)

    def forward(self, features: dict[str, torch.Tensor]) -> torch.Tensor:
        B, M = features["candidate_mask"].shape
        device = features["candidate_mask"].device

        # 1. Подготовка кандидатов (ОСТАЕТСЯ БЕЗ ИЗМЕНЕНИЙ)
        cat_emb = self.category_emb(features["candidate_category"])
        c_flags = torch.stack([
            features["candidate_embedding_present"],
            features["candidate_embedding_nonzero"]
        ], dim=-1).to(dtype=torch.float32)
        
        candidate_features = torch.cat([
            features["candidate_numeric"],
            features["candidate_embedding"],
            c_flags,
            cat_emb
        ], dim=-1)
        candidate_tokens = self.candidate_proj(candidate_features) # [B, M, width]
        
        # --- 2. ОБРАБОТКА ИСТОРИИ ---
        h_flags = torch.stack([
            features["history_embedding_present"],
            features["history_embedding_nonzero"]
        ], dim=-1).to(dtype=torch.float32)
        
        hist_features = torch.cat([
            features["history_embedding"],
            h_flags,
            self.hist_cat_emb(features["history_category"]),
            self.hist_type_emb(features["history_event_type"]),
            self.hist_source_emb(features["history_event_source"])
        ], dim=-1)
        
        # Проецируем каждое событие истории
        hist_tokens = self.hist_proj(hist_features) # [B, H, width]
        
        # Masked Mean Pooling
        hist_mask = features["history_mask"].unsqueeze(-1).to(dtype=torch.float32) # [B, H, 1]
        hist_sum = (hist_tokens * hist_mask).sum(dim=1) # [B, width]
        # Защита от деления на ноль (если история пустая, делим на 1)
        hist_lens = hist_mask.sum(dim=1).clamp(min=1.0) 
        hist_pooled = hist_sum / hist_lens # [B, width]
        
        # --- 3. СЛИЯНИЕ ЮЗЕРА И ИСТОРИИ ---
        user_token_raw = self.user_proj(features["user_embedding"]) # [B, width]
        
        # Склеиваем и проецируем обратно в width
        fused_user = self.user_fusion(torch.cat([user_token_raw, hist_pooled], dim=-1))
        
        # Делаем его 0-м токеном: [B, 1, width]
        user_token = fused_user.unsqueeze(1)
        
        # --- 4. ТРАНСФОРМЕР (ОСТАЕТСЯ БЕЗ ИЗМЕНЕНИЙ) ---
        tokens = torch.cat([user_token, candidate_tokens], dim=1) # [B, 1 + M, width]
        
        pad_mask = ~features["candidate_mask"] 
        user_mask = torch.zeros((B, 1), dtype=torch.bool, device=device)
        full_mask = torch.cat([user_mask, pad_mask], dim=1)
        
        context = self.encoder(tokens, src_key_padding_mask=full_mask)
        
        candidate_context = context[:, 1:, :] 
        scores = self.score_head(candidate_context).squeeze(-1) 
        
        return scores


class ListwiseTransformerModel(nn.Module):
    """
    Listwise Reranker с Cross-Attention историей (DIN-style).
    
    Архитектура:
    1. Кандидаты (Queries) "смотрят" на Историю (Keys/Values) через Cross-Attention.
       Каждый кандидат вытягивает релевантный только ему исторический контекст.
    2. Обогащенные кандидаты + Токен Пользователя подаются в Self-Attention Encoder 
       для моделирования внутрилентового контекста.
    """
    def __init__(
        self,
        category_vocab_size: int = 55,
        category_dim: int = 8,
        width: int = 256,
        layers: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        # --- ЭМБЕДДИНГИ ---
        self.category_emb = nn.Embedding(category_vocab_size, category_dim, padding_idx=54)
        
        self.hist_cat_emb = nn.Embedding(category_vocab_size, category_dim, padding_idx=54)
        self.hist_type_emb = nn.Embedding(12, 4, padding_idx=0)
        self.hist_source_emb = nn.Embedding(32, 4, padding_idx=0)
        
        # --- ПРОЕКЦИИ ---
        # numeric(5) + item_emb(128) + flags(2) + category(8) = 143
        self.candidate_proj = nn.Linear(143, width)
        
        # user_emb(128) -> width
        self.user_proj = nn.Linear(128, width)
        
        # hist_emb(128) + flags(2) + cat(8) + type(4) + source(4) = 146
        self.hist_proj = nn.Sequential(
            nn.Linear(146, width),
            nn.LayerNorm(width),
            nn.GELU()
        )
        
        # --- ATTENTION БЛОКИ ---
        # 1. Cross-Attention: Кандидаты смотрят на Историю
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=width,
            num_heads=8,
            dropout=dropout,
            batch_first=True
        )
        self.cross_norm = nn.LayerNorm(width)
        
        # 2. Self-Attention Encoder: Внутрилентовый контекст
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=8,
            dim_feedforward=2 * width,
            dropout=dropout,
            batch_first=True,
            norm_first=True
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=layers,
            enable_nested_tensor=False
        )
        
        # --- ФИНАЛЬНЫЙ СКОРИНГ ---
        self.score_head = nn.Linear(width, 1)

    def forward(self, features: dict[str, torch.Tensor]) -> torch.Tensor:
        B, M = features["candidate_mask"].shape
        device = features["candidate_mask"].device

        # ==========================================
        # 1. ПОДГОТОВКА КАНДИДАТОВ И ИСТОРИИ
        # ==========================================
        c_flags = torch.stack([
            features["candidate_embedding_present"],
            features["candidate_embedding_nonzero"]
        ], dim=-1).to(dtype=torch.float32)

        # num_feat = features["candidate_numeric"]
        # valid_mask = features["candidate_mask"].unsqueeze(-1).to(num_feat.dtype) # [B, M, 1]
        
        # # Считаем среднее по ленте (только для валидных)
        # valid_count = valid_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        # mean_num = (num_feat * valid_mask).sum(dim=1, keepdim=True) / valid_count
        
        # # Считаем стандартное отклонение
        # var_num = (((num_feat - mean_num) * valid_mask) ** 2).sum(dim=1, keepdim=True) / valid_count
        # std_num = torch.sqrt(var_num + 1e-5)
        
        # # Нормализуем
        # norm_numeric = (num_feat - mean_num) / std_num
        # # Зануляем паддинг
        # norm_numeric = norm_numeric.masked_fill(~features["candidate_mask"].unsqueeze(-1), 0.0)

        candidate_features = torch.cat([
            features["candidate_numeric"],
            features["candidate_embedding"],
            c_flags,
            self.category_emb(features["candidate_category"])
        ], dim=-1)
        
        cand_tokens = self.candidate_proj(candidate_features) # [B, M, width]
        
        h_flags = torch.stack([
            features["history_embedding_present"],
            features["history_embedding_nonzero"]
        ], dim=-1).to(dtype=torch.float32)
        
        hist_features = torch.cat([
            features["history_embedding"],
            h_flags,
            self.hist_cat_emb(features["history_category"]),
            self.hist_type_emb(features["history_event_type"]),
            self.hist_source_emb(features["history_event_source"])
        ], dim=-1)
        
        hist_tokens = self.hist_proj(hist_features) # [B, H, width]

        # ==========================================
        # 2. CROSS-ATTENTION (Кандидаты -> История)
        # ==========================================
        # В PyTorch маска для Attention требует True там, где ПАДДИНГ (игнорировать)
        hist_pad_mask = ~features["history_mask"] # [B, H]
        
        # query = кандидаты, key/value = история
        # Возвращает: attn_output [B, M, width], attn_weights [B, M, H]
        hist_context, _ = self.cross_attn(
            query=cand_tokens,
            key=hist_tokens,
            value=hist_tokens,
            key_padding_mask=hist_pad_mask,
            need_weights=False # Отключаем для скорости
        )
        
        # Residual connection + LayerNorm (стандартный паттерн Трансформера)
        enriched_candidates = self.cross_norm(cand_tokens + hist_context) # [B, M, width]

        # ==========================================
        # 3. SELF-ATTENTION (Внутрилентовый контекст)
        # ==========================================
        # Подготовка токена юзера (позиция 0)
        user_token = self.user_proj(features["user_embedding"]).unsqueeze(1) # [B, 1, width]
        
        # Склеиваем: [Юзер, Кандидат_1, ..., Кандидат_M]
        tokens = torch.cat([user_token, enriched_candidates], dim=1) # [B, 1 + M, width]
        
        # Маска для Self-Attention
        cand_pad_mask = ~features["candidate_mask"] # [B, M]
        user_pad_mask = torch.zeros((B, 1), dtype=torch.bool, device=device) # Юзер всегда реален
        full_pad_mask = torch.cat([user_pad_mask, cand_pad_mask], dim=1) # [B, 1 + M]
        
        # Прогон через энкодер
        context = self.encoder(tokens, src_key_padding_mask=full_pad_mask) # [B, 1 + M, width]
        
        # ==========================================
        # 4. СКОРИНГ
        # ==========================================
        # Отрезаем токен юзера (индекс 0) и берем только кандидатов
        candidate_context = context[:, 1:, :] # [B, M, width]
        
        scores = self.score_head(candidate_context).squeeze(-1) # [B, M]
        
        return scores
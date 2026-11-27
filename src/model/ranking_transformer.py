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
        self.candidate_proj = nn.Sequential(
            nn.Linear(143, width),
            nn.LayerNorm(width),
            nn.GELU(),
        )

        # Проекция юзера (129 -> width)
        self.user_proj = nn.Sequential(
            nn.Linear(129, width),
            nn.LayerNorm(width),
            nn.GELU(),
        )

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

    def forward(self, features: dict[str, torch.Tensor], metadata: dict[str, torch.Tensor] = None) -> torch.Tensor:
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
        # user_token_raw = self.user_proj(features["user_embedding"]) # [B, width]
        u_flag = features["user_embedding_nonzero"].unsqueeze(-1).float()
        user_features = torch.cat([features["user_embedding"], u_flag], dim=-1)  # [B, 129]
        user_token = self.user_proj(user_features).unsqueeze(1)  # [B, 1, width]
        
        # Склеиваем и проецируем обратно в width
        fused_user = self.user_fusion(torch.cat([user_token, hist_pooled], dim=-1))
        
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

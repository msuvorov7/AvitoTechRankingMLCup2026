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


class SequenceCrossLayer(nn.Module):
    """
    Оптимизированная версия Cross Network (DCN).
    Формула: x_{l+1} = x_0 * (W_l * x_l) + b_l + x_l
    Использует torch.einsum для быстрой работы на GPU и безопасного экспорта в ONNX.
    """
    def __init__(
        self,
        in_dim: int,
        num_layers: int = 2 # Снизили дефолт до 2 для предотвращения переобучения
    ):
        super().__init__()
        self.in_dim = in_dim
        self.num_layers = num_layers

        # В PyTorch ParameterList удобнее и безопаснее для экспорта, чем один большой тензор
        self.weights = nn.ParameterList([
            nn.Parameter(torch.empty(in_dim, 1)) for _ in range(num_layers)
        ])
        self.biases = nn.ParameterList([
            nn.Parameter(torch.empty(in_dim)) for _ in range(num_layers)
        ])

        self._reset_parameters()

    def _reset_parameters(self):
        # Инициализация Ксавье (Xavier) для весов и нули для смещений
        for w in self.weights:
            nn.init.xavier_normal_(w)
        for b in self.biases:
            nn.init.zeros_(b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: [batch_size, seq_len, in_dim]
        x_0 = x
        x_l = x

        for i in range(self.num_layers):
            # 1. Считаем скалярное произведение (проекцию) вектора фичей на веса
            # x_l: [B, L, D], weight: [D, 1] -> proj: [B, L, 1]
            # einsum 'b l d, d o -> b l o' означает: умножь последние измерения и сложи
            proj = torch.einsum('bld,do->blo', x_l, self.weights[i])
            
            # 2. Умножаем оригинальный вход на эту проекцию (Feature Crossing)
            # x_0: [B, L, D] * proj: [B, L, 1] -> cross: [B, L, D]
            cross = x_0 * proj
            
            # 3. Добавляем bias и residual connection (x_l)
            # bias: [D] автоматически бродкастится до [B, L, D]
            x_l = cross + self.biases[i] + x_l

        return x_l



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

        # --- ПОЗИЦИИ ---
        # Позиционные эмбеддинги истории (recency): позиция 0 = самое свежее
        self.max_hist_len = 256  # реальный максимум из данных
        self.hist_pos_emb = nn.Embedding(self.max_hist_len, width)
        nn.init.zeros_(self.hist_pos_emb.weight)  # старт == baseline
        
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

        # --- DCN для истории ---
        self.hist_dcn = SequenceCrossLayer(in_dim=146, num_layers=2)  # 146/4
        self.hist_dcn_norm = nn.LayerNorm(146)          # защита от масштаба
        self.hist_dcn_proj = nn.Linear(146, width)
        nn.init.zeros_(self.hist_dcn_proj.weight)       # старт == baseline
        nn.init.zeros_(self.hist_dcn_proj.bias)
        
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
        crossed = self.hist_dcn(self.hist_dcn_norm(hist_features))         # ветка кроссов
        hist_tokens = hist_tokens + self.hist_dcn_proj(crossed)            # суммарный фьюжн

        # --- позиционное кодирование истории ---
        H = hist_tokens.size(1)
        pos_ids = torch.arange(H, device=hist_tokens.device)
        hist_tokens = hist_tokens + self.hist_pos_emb(pos_ids).unsqueeze(0)
        # обнуляем паддинг, чтобы он не нёс позиционного сигнала
        hist_tokens = hist_tokens * features["history_mask"].unsqueeze(-1).to(hist_tokens.dtype)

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
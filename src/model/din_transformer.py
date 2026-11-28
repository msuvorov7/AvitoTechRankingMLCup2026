import torch
import torch.nn as nn
import torch.nn.functional as F


class SequenceCrossLayer(nn.Module):
    def __init__(self, in_dim: int, num_layers: int = 2, rank: int | None = None):
        super().__init__()
        self.num_layers = num_layers
        self.rank = rank  # None -> скалярный DCN-v1, иначе low-rank DCN-v2

        if rank is None:
            self.weights = nn.ParameterList([
                nn.Parameter(torch.empty(in_dim, 1)) for _ in range(num_layers)
            ])
        else:
            self.weights_u = nn.ParameterList([
                nn.Parameter(torch.empty(in_dim, rank)) for _ in range(num_layers)
            ])
            self.weights_v = nn.ParameterList([
                nn.Parameter(torch.empty(in_dim, rank)) for _ in range(num_layers)
            ])
        # biases сразу нулевые — отдельная инициализация не нужна
        self.biases = nn.ParameterList([
            nn.Parameter(torch.zeros(in_dim)) for _ in range(num_layers)
        ])

        self._reset_parameters()

    def _reset_parameters(self):
        # Xavier для всех матричных весов (в т.ч. weight формы (D, 1) у DCN-v1);
        # biases уже zeros, а p.dim() > 1 их отсеивает
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_normal_(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_0 = x
        for i in range(self.num_layers):
            if self.rank is None:
                proj = x @ self.weights[i]                        # (B,L,1), проще и быстрее einsum
            else:
                proj = (x @ self.weights_v[i]) @ self.weights_u[i].transpose(0, 1)  # (B,L,D)
            x = x_0 * proj + self.biases[i] + x
        return x


class FeatureEmbeddingBlock(nn.Module):
    """
    Собирает разнородные фичи в единый плотный тензор [B, SeqLen, Width].
    Поддерживает опциональный DCN-v2 для явного перемножения фичей.
    """
    def __init__(
        self, 
        input_dim: int, 
        width: int, 
        use_dcn: bool = False, 
        dcn_layers: int = 2
    ):
        super().__init__()
        self.use_dcn = use_dcn
        
        # Основная ветка проекции
        self.proj = nn.Sequential(
            nn.Linear(input_dim, width),
            nn.LayerNorm(width),
            nn.GELU()
        )
        
        # Параллельная ветка DCN
        if self.use_dcn:
            self.dcn_norm = nn.LayerNorm(input_dim)
            self.dcn = SequenceCrossLayer(in_dim=input_dim, num_layers=dcn_layers, rank=32)
            self.dcn_proj = nn.Linear(input_dim, width)
            
            # Zero-Init: на старте обучения DCN-ветка выдает строгие нули.
            # Это гарантирует стабильность (старт == baseline).
            nn.init.zeros_(self.dcn_proj.weight)
            nn.init.zeros_(self.dcn_proj.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        features: [B, SeqLen, input_dim] или [B, input_dim]
        Возвращает: [B, SeqLen, width] или [B, width]
        """
        # 1. Основная проекция
        out = self.proj(features)
        
        # 2. Обогащение через DCN (Residual)
        if self.use_dcn:
            crossed = self.dcn(self.dcn_norm(features))
            out = out + self.dcn_proj(crossed)
            
        return out


class HistoryEncoderBlock(nn.Module):
    """
    Блок обработки истории пользователя.
    
    Архитектура:
    1. Инжектит обучаемый токен [EMPTY_HIST] на 0-ю позицию (решает проблему холодных юзеров).
    2. Добавляет абсолютное позиционное кодирование (recency bias).
    3. (Опционально) Прогоняет через Self-Attention для осмысления временного ряда.
    """
    def __init__(
        self, 
        width: int, 
        max_hist_len: int = 256, 
        num_heads: int = 8, 
        layers: int = 0, # По умолчанию 0, если мы не хотим утяжелять модель
        dropout: float = 0.1
    ):
        super().__init__()
        self.width = width
        
        # 1. Токен пустой истории (будет стоять на позиции 0)
        self.empty_hist_token = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        
        # 2. Позиционные эмбеддинги (макс. длина + 1 из-за добавленного токена)
        self.pos_emb = nn.Embedding(max_hist_len + 1, width)
        nn.init.zeros_(self.pos_emb.weight) # Старт = baseline (без учета позиций)
        
        # 3. Опциональный Self-Attention для истории
        self.use_encoder = layers > 0
        if self.use_encoder:
            layer = nn.TransformerEncoderLayer(
                d_model=width,
                nhead=num_heads,
                dim_feedforward=2 * width, 
                dropout=dropout,
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(layer, num_layers=layers)

    def forward(self, hist_tokens: torch.Tensor, hist_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        hist_tokens: [B, H, width]
        hist_mask: [B, H] (True = реальные данные)
        
        Возвращает:
        - enriched_hist_tokens: [B, 1 + H, width]
        - extended_pad_mask: [B, 1 + H] (True = паддинг)
        """
        B, H, _ = hist_tokens.shape
        device = hist_tokens.device

        # 1. Добавляем токен [EMPTY_HIST] в начало каждой истории
        # [1, 1, width] -> [B, 1, width]
        empty_token_expanded = self.empty_hist_token.expand(B, -1, -1)
        
        # [B, 1 + H, width]
        hist_tokens_ext = torch.cat([empty_token_expanded, hist_tokens], dim=1)

        # 2. Обновляем маску: 0-й токен ВСЕГДА реален
        # hist_mask: True = реал. Нам нужна pad_mask: True = паддинг
        pad_mask = ~hist_mask 
        empty_token_mask = torch.zeros((B, 1), dtype=torch.bool, device=device)
        
        # [B, 1 + H]
        extended_pad_mask = torch.cat([empty_token_mask, pad_mask], dim=1)

        # 3. Добавляем позиционное кодирование
        # Позиции: 0, 1, 2... H
        pos_ids = torch.arange(H + 1, device=device)
        hist_tokens_ext = hist_tokens_ext + self.pos_emb(pos_ids).unsqueeze(0)
        
        # Обнуляем паддинг, чтобы позиционный сигнал не накапливался на мусоре
        # Инвертируем extended_pad_mask обратно в форму (True = реал)
        real_mask_ext = (~extended_pad_mask).unsqueeze(-1).to(hist_tokens_ext.dtype)
        hist_tokens_ext = hist_tokens_ext * real_mask_ext

        # 4. Прогоняем через Self-Attention (если включено)
        if self.use_encoder:
            hist_tokens_ext = self.encoder(hist_tokens_ext, src_key_padding_mask=extended_pad_mask)

        return hist_tokens_ext, extended_pad_mask


class CrossDecoderBlock(nn.Module):
    """
    Блок обогащения кандидатов контекстом из истории (DIN-style).
    
    Архитектура (Pre-LayerNorm):
    1. Cross-Attention: Кандидаты (Query) смотрят на Историю (Key/Value).
    2. Residual 1: cand + Dropout(Attn)
    3. FFN: Нелинейная обработка обогащенного сигнала.
    4. Residual 2: cand + Dropout(FFN)
    """
    def __init__(self, width: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        
        # Блок Cross-Attention
        self.norm1 = nn.LayerNorm(width)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=width, 
            num_heads=num_heads, 
            dropout=dropout, 
            batch_first=True
        )
        self.dropout1 = nn.Dropout(dropout)
        
        # Блок FFN
        self.norm2 = nn.LayerNorm(width)
        self.ffn = nn.Sequential(
            nn.Linear(width, width * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width * 2, width)
        )
        self.dropout2 = nn.Dropout(dropout)

    def forward(
        self, 
        cand_tokens: torch.Tensor, 
        hist_tokens_ext: torch.Tensor, 
        hist_pad_mask_ext: torch.Tensor
    ) -> torch.Tensor:
        """
        cand_tokens: [B, M, width]
        hist_tokens_ext: [B, 1+H, width] (включая токен [EMPTY_HIST])
        hist_pad_mask_ext: [B, 1+H] (True = паддинг)
        """
        
        # 1. Pre-Norm для Attention
        cand_norm1 = self.norm1(cand_tokens)
        
        # 2. Cross-Attention
        # Благодаря токену [EMPTY_HIST], hist_pad_mask_ext никогда не состоит целиком из True.
        # Поэтому attn_out гарантированно не содержит NaN.
        attn_out, _ = self.cross_attn(
            query=cand_norm1, 
            key=hist_tokens_ext, 
            value=hist_tokens_ext, 
            key_padding_mask=hist_pad_mask_ext, 
            need_weights=False
        )
        
        # 3. Residual 1
        cand_enriched = cand_tokens + self.dropout1(attn_out)
        
        # 4. Pre-Norm для FFN
        cand_norm2 = self.norm2(cand_enriched)
        
        # 5. FFN + Residual 2
        ffn_out = self.ffn(cand_norm2)
        out = cand_enriched + self.dropout2(ffn_out)
        
        return out


class HardOverlapExtractor(nn.Module):
    """
    Вычисляет жесткие (явные) пересечения между кандидатами и историей.
    Возвращает тензор [B, M, 4] с признаками:
    1. cat_match_count - количество совпадений по категории
    2. cat_match_rate  - доля совпадений по категории от длины истории
    3. item_match_count - количество точных совпадений по item_id
    4. item_match_rate  - доля точных совпадений по item_id
    """
    def __init__(self):
        super().__init__()

    def forward(self, features: dict[str, torch.Tensor], metadata: dict[str, torch.Tensor]) -> torch.Tensor:
        B, M = features["candidate_mask"].shape
        
        # --- Маски ---
        cand_mask_f = features["candidate_mask"].unsqueeze(-1).float()          # [B, M, 1]
        cand_mask_3 = features["candidate_mask"].unsqueeze(2)                   # [B, M, 1] для [B,M,H]
        hist_mask = features["history_mask"].unsqueeze(1) # [B, 1, H]
        hist_len = features["history_mask"].sum(dim=1, keepdim=True).clamp(min=1.0) # [B, 1]
        
        # --- 1. Пересечение по категории ---
        cand_cat = features["candidate_category"].unsqueeze(2) # [B, M, 1]
        hist_cat = features["history_category"].unsqueeze(1)   # [B, 1, H]
        
        cat_match = (cand_cat == hist_cat) & (cand_cat > 0) & hist_mask & cand_mask_3
        cat_count = cat_match.sum(dim=2, dtype=torch.float32)  # [B, M]
        cat_rate = cat_count / hist_len                        # [B, M]
        
        # --- 2. Пересечение по item_id (из metadata) ---
        if metadata is not None and "candidate_item_id" in metadata and "history_item_id" in metadata:
            cand_item = metadata["candidate_item_id"].unsqueeze(2) # [B, M, 1]
            hist_item = metadata["history_item_id"].unsqueeze(1)   # [B, 1, H]
            
            item_match = (cand_item == hist_item) & hist_mask & cand_mask_3
            item_count = item_match.sum(dim=2, dtype=torch.float32)
            item_rate = item_count / hist_len
        else:
            item_count = torch.zeros_like(cat_count)
            item_rate = torch.zeros_like(cat_rate)
            
        # Собираем 4 новые фичи: [B, M, 4]
        overlap_features = torch.stack([cat_count, cat_rate, item_count, item_rate], dim=-1)
        overlap_features = overlap_features * cand_mask_f
        return overlap_features


class MatchFeatureExtractor(nn.Module):
    """
    Явные пересечения кандидат <-> история.
    Выход: [B, M, 6]:
      0. cat_count_log1p   — log1p числа совпадений по категории
      1. cat_rate          — доля совпадений по категории от |истории|
      2. cat_recency       — 1/(pos+1) последнего (самого свежего) совпадения по категории
      3. item_count_log1p  — log1p точных совпадений по item_id
      4. item_rate         — доля точных совпадений
      5. item_recency      — 1/(pos+1) последнего точного совпадения
    Все фичи в ~[0, 1], паддинговые кандидаты занулены.
    """
    def __init__(self):
        super().__init__()

    def forward(self, features: dict, metadata: dict) -> torch.Tensor:
        assert "candidate_item_id" in metadata and "history_item_id" in metadata, \
            "MatchFeatureExtractor требует metadata с item_id (без fallback!)"

        B, M = features["candidate_mask"].shape
        H = features["history_mask"].shape[1]
        device = features["candidate_mask"].device

        hist_mask = features["history_mask"].unsqueeze(1)              # [B, 1, H]
        cand_mask_3 = features["candidate_mask"].unsqueeze(2)          # [B, M, 1]
        cand_mask_f = features["candidate_mask"].unsqueeze(-1).float() # [B, M, 1]
        hist_len = features["history_mask"].sum(1, keepdim=True).clamp(min=1.0)  # [B, 1]

        pos = torch.arange(H, device=device, dtype=torch.float32)      # 0 = самая свежая

        def match_stats(match: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            # match: [B, M, H] bool
            count = match.sum(dim=2, dtype=torch.float32)              # [B, M]
            rate = count / hist_len
            # индекс самой свежей позиции с совпадением; H = "нет совпадений"
            idx = torch.where(match, pos.expand_as(match), torch.full_like(match, H, dtype=torch.float32))
            idx = idx.min(dim=2).values                                # [B, M]
            recency = torch.where(idx < H, 1.0 / (idx + 1.0), torch.zeros_like(idx))
            return torch.log1p(count), rate.squeeze(-1) if rate.dim() == 3 else rate, recency

        # --- по категории (исключаем unknown/pad код 0 с обеих сторон) ---
        cand_cat = features["candidate_category"].unsqueeze(2)         # [B, M, 1]
        hist_cat = features["history_category"].unsqueeze(1)           # [B, 1, H]
        cat_match = (cand_cat == hist_cat) & (cand_cat > 0) & hist_mask & cand_mask_3
        cat_cnt_l, cat_rate, cat_rec = match_stats(cat_match)

        # --- по item_id ---
        cand_item = metadata["candidate_item_id"].unsqueeze(2)
        hist_item = metadata["history_item_id"].unsqueeze(1)
        item_match = (cand_item == hist_item) & hist_mask & cand_mask_3
        item_cnt_l, item_rate, item_rec = match_stats(item_match)

        out = torch.stack([cat_cnt_l, cat_rate, cat_rec,
                           item_cnt_l, item_rate, item_rec], dim=-1)   # [B, M, 6]
        return out * cand_mask_f   # паддинговые кандидаты -> строгий ноль


class InteractionScoringHead(nn.Module):
    """
    Финальный слой скоринга (Siamese Interaction).
    Явно перемножает и вычитает обновленные токены пользователя и кандидатов.
    """
    def __init__(self, width: int, extra_dim: int = 0, dropout: float = 0.1):
        super().__init__()
        
        # Входная размерность: 
        # cand (W) + user (W) + (cand * user) (W) + abs(cand - user) (W) = 4 * W
        input_dim = width * 4 + extra_dim
        
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, width),
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width, 1),
        )

    def forward(self, out_user: torch.Tensor, out_cand: torch.Tensor, extra_feats: torch.Tensor = None) -> torch.Tensor:
        """
        out_user: [B, 1, width] - токен юзера после Self-Attention
        out_cand: [B, M, width] - токены кандидатов после Self-Attention
        
        Возвращает: [B, M] - сырые логиты
        """
        B, M, width = out_cand.shape
        
        # Расширяем юзера до числа кандидатов: [B, 1, W] -> [B, M, W]
        u_expanded = out_user.expand(-1, M, -1)
        
        # Явные взаимодействия (Siamese Matching)
        inter_mul = u_expanded * out_cand
        inter_diff = torch.abs(u_expanded - out_cand)
        
        # Конкатенация всех 4 сигналов
        tensors_to_cat = [out_cand, u_expanded, inter_mul, inter_diff]
        if extra_feats is not None:
            tensors_to_cat.append(extra_feats)
            
        final_rep = torch.cat(tensors_to_cat, dim=-1)   # [B, M, 4 * width + extra_dim]
        
        # Прогон через MLP и удаление последней размерности 1
        scores = self.mlp(final_rep).squeeze(-1) # [B, M]
        
        return scores


class DINTransformerModel(nn.Module):
    """
    Модель ранжирования на базе Deep Interest Network (DIN) и Transformer.
    
    Особенности:
    - DCN-v2 для явного перемножения фичей кандидатов и пользователя (включая время).
    - Токен [EMPTY_HIST] для безопасной обработки "холодных" пользователей.
    - Cross-Attention для извлечения релевантного исторического контекста.
    - Self-Attention для внутрилентового контекста (Listwise Reranking).
    - Siamese Scoring Head для явного сравнения User и Item.
    """
    def __init__(
        self,
        category_vocab_size: int = 55, 
        category_dim: int = 8,
        width: int = 256,
        hist_layers: int = 1,  # 1 слой Self-Attention для истории
        cand_layers: int = 4,  # 3 слоя Self-Attention для ленты
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        # ==========================================
        # 0. СЛОВАРИ ЭМБЕДДИНГОВ
        # ==========================================
        self.cat_emb = nn.Embedding(category_vocab_size, category_dim, padding_idx=54)
        self.type_emb = nn.Embedding(12, 4, padding_idx=11)
        self.source_emb = nn.Embedding(32, 4, padding_idx=31)
        
        # Эмбеддинги времени (извлекаются из timestamp)
        self.hour_emb = nn.Embedding(24, 4)
        self.weekday_emb = nn.Embedding(7, 4)

        # Extractors
        self.match_extractor = MatchFeatureExtractor()
        
        # ==========================================
        # 1. ПОДГОТОВКА ПРИЗНАКОВ (FeatureEmbeddingBlock)
        # ==========================================
        # Кандидаты: num(5) + match(6) + item_emb(128) + flags(2) + cat(8) = 143
        self.cand_block = FeatureEmbeddingBlock(input_dim=149, width=width, use_dcn=True)
        
        # Юзер: user_emb(128) + flag(1) + hour(4) + weekday(4) = 137
        self.user_block = FeatureEmbeddingBlock(input_dim=137, width=width, use_dcn=True)
        
        # История: item_emb(128) + flags(2) + cat(8) + type(4) + source(4) = 146
        self.hist_block = FeatureEmbeddingBlock(input_dim=146, width=width, use_dcn=True)
        
        # ==========================================
        # 2. ОБРАБОТКА ИСТОРИИ (HistoryEncoderBlock)
        # ==========================================
        self.hist_encoder = HistoryEncoderBlock(
            width=width, num_heads=num_heads, layers=hist_layers, dropout=dropout
        )
        
        # ==========================================
        # 3. ОБОГАЩЕНИЕ КАНДИДАТОВ (CrossDecoderBlock)
        # ==========================================
        self.cross_decoder = CrossDecoderBlock(width=width, num_heads=num_heads, dropout=dropout)
        
        # ==========================================
        # 4. ВНУТРИЛЕНТОВЫЙ КОНТЕКСТ (Self-Attention)
        # ==========================================
        layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=num_heads,
            dim_feedforward=2 * width, 
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.cand_encoder = nn.TransformerEncoder(layer, num_layers=cand_layers, enable_nested_tensor=False)
        
        # ==========================================
        # 5. ФИНАЛЬНЫЙ СКОРИНГ (InteractionScoringHead)
        # ==========================================
        # self.overlap_extractor = HardOverlapExtractor()
        self.scoring_head = InteractionScoringHead(width=width, extra_dim=0, dropout=dropout)

    def _extract_time_features(self, timestamps: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Превращает Unix timestamp в часы и дни недели (UTC)."""
        # 3600 сек в часе, 86400 сек в дне. 
        # Добавляем 3 часа для MSK (UTC+3), хотя для нейросети абсолютный сдвиг не важен.
        ts_msk = timestamps + 3 * 3600
        
        hours = (ts_msk % 86400) // 3600
        # 1 Jan 1970 был четверг (4-й день недели, если Пн=0)
        days = ((ts_msk // 86400) + 3) % 7 
        
        return hours.long(), days.long()

    def forward(self, features: dict[str, torch.Tensor], metadata: dict[str, torch.Tensor] = None) -> torch.Tensor:
        B, M = features["candidate_mask"].shape
        device = features["candidate_mask"].device

        # ==========================================
        # 1. СБОРКА СЫРЫХ ТЕНЗОРОВ
        # ==========================================
        # 1.1 Кандидаты (с Z-Score нормализацией f1..f5)
        num_feat = features["candidate_numeric"]
        # cand_mask_f = features["candidate_mask"].unsqueeze(-1).to(num_feat.dtype)
        # v_count = cand_mask_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        
        # mean_num = (num_feat * cand_mask_f).sum(dim=1, keepdim=True) / v_count
        # var_num = (((num_feat - mean_num) * cand_mask_f) ** 2).sum(dim=1, keepdim=True) / v_count
        # norm_num = ((num_feat - mean_num) / torch.sqrt(var_num + 1e-4)).masked_fill(~features["candidate_mask"].unsqueeze(-1), 0.0)

        c_flags = torch.stack([
            features["candidate_embedding_present"],
            features["candidate_embedding_nonzero"]
        ], dim=-1).float()
        match_feats = self.match_extractor(features, metadata)
        cand_raw = torch.cat([
            num_feat,
            match_feats,
            features["candidate_embedding"],
            c_flags,
            self.cat_emb(features["candidate_category"])
        ], dim=-1)
        
        # 1.2 Пользователь + Время
        u_flag = features["user_embedding_nonzero"].unsqueeze(-1).float()
        
        # Извлекаем время из metadata (если передано)
        if metadata is not None and "timestamp" in metadata:
            hours, days = self._extract_time_features(metadata["timestamp"]) # [B]
            h_emb = self.hour_emb(hours)       # [B, 4]
            d_emb = self.weekday_emb(days)     # [B, 4]
        else:
            # Fallback для тестов без метадаты
            h_emb = torch.zeros(B, 4, device=device)
            d_emb = torch.zeros(B, 4, device=device)
            raise ValueError("metadata.timestamp is required")
            
        user_raw = torch.cat([
            features["user_embedding"],
            u_flag,
            h_emb,
            d_emb,
        ], dim=-1)
        
        # 1.3 История
        h_flags = torch.stack([
            features["history_embedding_present"],
            features["history_embedding_nonzero"],
        ], dim=-1).float()
        hist_raw = torch.cat([
            features["history_embedding"],
            h_flags,
            self.cat_emb(features["history_category"]),
            self.type_emb(features["history_event_type"]),
            self.source_emb(features["history_event_source"]),
        ], dim=-1)

        # ==========================================
        # 2. ПРОЕКЦИИ (DCN + Linear)
        # ==========================================
        cand_tokens = self.cand_block(cand_raw)             # [B, M, W]
        user_token = self.user_block(user_raw.unsqueeze(1)) # [B, 1, W]
        hist_tokens = self.hist_block(hist_raw)             # [B, H, W]

        # ==========================================
        # 3. ИСТОРИЯ И CROSS-ATTENTION
        # ==========================================
        # hist_tokens_ext: [B, 1+H, W], hist_pad_mask_ext: [B, 1+H]
        hist_tokens_ext, hist_pad_mask_ext = self.hist_encoder(hist_tokens, features["history_mask"])
        
        # Обогащаем кандидатов контекстом истории
        cand_tokens = self.cross_decoder(cand_tokens, hist_tokens_ext, hist_pad_mask_ext) # [B, M, W]

        # ==========================================
        # 4. SELF-ATTENTION (Контекст ленты)
        # ==========================================
        tokens = torch.cat([user_token, cand_tokens], dim=1) # [B, 1+M, W]
        
        # Маска: юзер (0-я позиция) всегда валиден
        user_pad_mask = torch.zeros((B, 1), dtype=torch.bool, device=device)
        cand_pad_mask = ~features["candidate_mask"]
        full_pad_mask = torch.cat([user_pad_mask, cand_pad_mask], dim=1) # [B, 1+M]
        
        context = self.cand_encoder(tokens, src_key_padding_mask=full_pad_mask) # [B, 1+M, W]
        
        # ==========================================
        # 5. СКОРИНГ (Siamese)
        # ==========================================
        out_user = context[:, 0:1, :] # [B, 1, W]
        out_cand = context[:, 1:, :]  # [B, M, W]
        
        # overlap_feats = self.overlap_extractor(features, metadata)
        scores = self.scoring_head(out_user, out_cand, None) # [B, M]
        
        return scores
    
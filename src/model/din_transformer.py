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
            self.dcn_out_norm = nn.LayerNorm(input_dim)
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
            crossed = self.dcn_out_norm(self.dcn(self.dcn_norm(features)))
            out = out + self.dcn_proj(crossed)
            
        return out


class FeedForwardModule(nn.Module):
    """Macaron-FFN оригинального Conformer: Swish вместо GELU, Dropout на обоих Linear."""
    def __init__(self, width: int, expand: int = 2, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(width, width * expand),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width * expand, width),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ConformerConvModule(nn.Module):
    """
    Conv-модуль Conformer (Pointwise -> GLU -> DepthwiseConv -> GroupNorm -> Swish -> Pointwise).

    Отличия от оригинальной статьи:
    - GroupNorm(1, width) вместо BatchNorm1d: BN считает статистики по всему тензору
      вместе с паддингом и имеет train/eval разрыв (running stats), что мешает
      парити-тестам PyTorch vs ONNX. GN(1, C) на [B, C, L] нормирует (каналы + позицию)
      на каждый сэмпл — осмысленно для выхода depthwise conv.
    - Zero-init pw2: ConvModule на старте = identity (в духе zero-init DCN-ветки).
    """
    def __init__(self, width: int, kernel: int = 15, dropout: float = 0.1):
        super().__init__()
        assert kernel % 2 == 1, "нечетный kernel нужен для 'same'-паддинга без обрезки"
        self.norm = nn.LayerNorm(width)
        self.pw1 = nn.Linear(width, 2 * width)          # 2W -> GLU
        self.dw = nn.Conv1d(width, width, kernel, padding=kernel // 2, groups=width)
        self.group_norm = nn.GroupNorm(1, width)
        self.pw2 = nn.Linear(width, width)
        self.dropout = nn.Dropout(dropout)

        nn.init.xavier_normal_(self.dw.weight)
        nn.init.zeros_(self.dw.bias)
        nn.init.zeros_(self.pw2.weight)                 # старт = identity
        nn.init.zeros_(self.pw2.bias)

    def forward(self, x: torch.Tensor, real_mask: torch.Tensor) -> torch.Tensor:
        # x: [B, L, W], real_mask: [B, L] (True = реал)
        m = real_mask.unsqueeze(-1).to(x.dtype)          # [B, L, 1]

        h = self.norm(x) * m
        a, b = self.pw1(h).chunk(2, dim=-1)              # GLU-гейтинг
        h = (a * torch.sigmoid(b)).transpose(1, 2) * m.transpose(1, 2)  # [B, W, L]

        h = self.dw(h)
        h = F.silu(self.group_norm(h)) * m.transpose(1, 2)

        h = self.dropout(self.pw2(h.transpose(1, 2)))    # [B, L, W]
        return x + h                                     # residual; паддинг занулен через m до residual


class ConformerBlock(nn.Module):
    """
    Один блок Conformer (Macaron-структура):
        x = x + 0.5 * FFN1(LN(x))
        x = x + MHSA(LN(x))
        x = ConvModule(LN(x))
        x = x + 0.5 * FFN2(LN(x))
        x = LN(x)

    Контракт маски совпадает с nn.TransformerEncoder: на вход pad_mask,
    где True = паддинг (семантика src_key_padding_mask).
    """
    def __init__(
        self,
        width: int,
        num_heads: int,
        ffn_expand: int = 2,
        conv_kernel: int = 15,
        dropout: float = 0.1,
    ):
        super().__init__()
        # 1. FFN (нижний, half-residual)
        self.ffn1_norm = nn.LayerNorm(width)
        self.ffn1 = FeedForwardModule(width, ffn_expand, dropout)

        # 2. Multi-Head Self-Attention
        self.attn_norm = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(
            embed_dim=width, num_heads=num_heads, dropout=dropout, batch_first=True
        )

        # 3. Conv-модуль
        self.conv = ConformerConvModule(width, conv_kernel, dropout)

        # 4. FFN (верхний, half-residual)
        self.ffn2_norm = nn.LayerNorm(width)
        self.ffn2 = FeedForwardModule(width, ffn_expand, dropout)

        self.out_norm = nn.LayerNorm(width)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        """
        x: [B, L, W]
        pad_mask: [B, L], True = паддинг — ТОТ ЖЕ контракт, что src_key_padding_mask
                  у nn.TransformerEncoder. Внутри инвертируется один раз для ConvModule.
        """
        real = ~pad_mask
        m = real.unsqueeze(-1).to(x.dtype)

        # 1. FFN (Macaron: половина residual'а до attention)
        x = x + 0.5 * self.ffn1(self.ffn1_norm(x)) * m

        # 2. MHSA: key_padding_mask с тем же True = pad, что и у TransformerEncoder
        h = self.attn_norm(x)
        attn_out, _ = self.attn(h, h, h, key_padding_mask=pad_mask, need_weights=False)
        x = (x + attn_out) * m

        # 3. Conv-модуль (инверсия маски: он работает с real-маской)
        x = self.conv(x, real)

        # 4. FFN (Macaron: вторая половина residual'а)
        x = (x + 0.5 * self.ffn2(self.ffn2_norm(x))) * m

        return self.out_norm(x) * m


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
        dropout: float = 0.1,
        hist_dropout: float = 0.0,
        encoder_type: str = "attention",  # "attention" | "conformer",
    ):
        super().__init__()
        self.width = width
        self.hist_dropout = hist_dropout
        self.encoder_type = encoder_type
        
        # 1. Токен пустой истории (будет стоять на позиции 0)
        self.empty_hist_token = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        
        # 2. Позиционные эмбеддинги (макс. длина + 1 из-за добавленного токена)
        self.pos_emb = nn.Embedding(max_hist_len + 1, width)
        nn.init.zeros_(self.pos_emb.weight) # Старт = baseline (без учета позиций)
        
        # 3. Опциональный Self-Attention для истории
        self.use_encoder = layers > 0
        if self.use_encoder:
            if encoder_type == "attention":
                layer = nn.TransformerEncoderLayer(
                    d_model=width,
                    nhead=num_heads,
                    dim_feedforward=2 * width,
                    dropout=dropout,
                    batch_first=True,
                    norm_first=True,
                )
                self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
            elif encoder_type == "conformer":
                self.encoder = nn.ModuleList([
                    ConformerBlock(width=width, num_heads=num_heads, dropout=dropout)
                    for _ in range(layers)
                ])
            else:
                raise ValueError(f"Unknown encoder_type: {encoder_type!r}")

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

        # 0. History dropout (только train)
        if self.training and self.hist_dropout > 0:
            keep = torch.rand(B, H, device=device) < (1.0 - self.hist_dropout)
            hist_mask = hist_mask & keep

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
            # extended_pad_mask: [B, 1+H], True = паддинг.
            # Оба энкодера получают ОДНУ И ТУ ЖЕ маску с одним контрактом:
            #   - nn.TransformerEncoder: src_key_padding_mask, True = pad
            #   - ConformerBlock: pad_mask, True = pad (инверсия для ConvModule внутри блока)
            if self.encoder_type == "conformer":
                for block in self.encoder:
                    hist_tokens_ext = block(hist_tokens_ext, extended_pad_mask)
            else:
                hist_tokens_ext = self.encoder(
                    hist_tokens_ext, src_key_padding_mask=extended_pad_mask
                )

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
        self.num_heads = num_heads
        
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
        hist_pad_mask_ext: torch.Tensor,
        attn_bias: torch.Tensor | None = None,   # [B, M, 1+H] float или None
    ) -> torch.Tensor:
        """
        cand_tokens: [B, M, width]
        hist_tokens_ext: [B, 1+H, width] (включая токен [EMPTY_HIST])
        hist_pad_mask_ext: [B, 1+H] (True = паддинг)
        """

        B, M, _ = cand_tokens.shape
        S = hist_tokens_ext.shape[1]
        
        # 1. Pre-Norm для Attention
        cand_norm1 = self.norm1(cand_tokens)

        if attn_bias is None:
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
        else:
            # Аддитивная маска: bias кандидата + паддинг (-inf) -> expand по головам
            key_add = (
                hist_pad_mask_ext.float()
                .masked_fill(hist_pad_mask_ext, float("-inf"))
                .unsqueeze(1)
            )  # [B, 1, S]
            attn_mask = (attn_bias + key_add).unsqueeze(1)                                     # [B, 1, M, S]
            attn_mask = attn_mask.expand(B, self.num_heads, M, S).reshape(B * self.num_heads, M, S)
            attn_out, _ = self.cross_attn(
                query=cand_norm1,
                key=hist_tokens_ext,
                value=hist_tokens_ext,
                attn_mask=attn_mask,
                need_weights=False,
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
    Вычисляет явные пересечения между кандидатами и историей.
    Возвращает тензор [B, M, 6] с признаками:
    0: cat_match_count  - количество совпадений по категории
    1: cat_match_rate   - доля совпадений по категории от длины истории
    2: cat_recency      - свежесть последнего совпадения по категории: 1 / (rank + 1)
    3: item_match_count - количество точных совпадений по item_id
    4: item_match_rate  - доля точных совпадений по item_id
    5: item_recency     - свежесть последнего совпадения по item_id
    """
    def __init__(self):
        super().__init__()

    def forward(self, features: dict[str, torch.Tensor], metadata: dict[str, torch.Tensor]) -> torch.Tensor:
        B, M = features["candidate_mask"].shape
        H = features["history_mask"].shape[1]
        device = features["candidate_mask"].device
        
        # --- Базовые маски ---
        cand_mask = features["candidate_mask"].unsqueeze(2) # [B, M, 1]
        hist_mask = features["history_mask"].unsqueeze(1)   # [B, 1, H]
        
        # Строгая маска валидных пар: отсекает паддинг с обеих сторон (защита от item_id=0)
        valid_pairs = cand_mask & hist_mask                 # [B, M, H]
        
        # Длина истории для расчета rate (защита от деления на ноль)
        hist_len = features["history_mask"].sum(dim=1, keepdim=True).unsqueeze(-1).clamp(min=1.0) # [B, 1, 1]
        
        # Вектор затухания для Recency: [1, 1/2, 1/3, ..., 1/H]
        # Форма [1, 1, H], чтобы умножать (broadcasting) на матрицу совпадений
        decay = 1.0 / (torch.arange(H, device=device, dtype=torch.float32) + 1.0)
        decay = decay.view(1, 1, H)

        # ==========================================
        # 1. ПЕРЕСЕЧЕНИЕ ПО КАТЕГОРИИ
        # ==========================================
        cand_cat = features["candidate_category"].unsqueeze(2) # [B, M, 1]
        hist_cat = features["history_category"].unsqueeze(1)   # [B, 1, H]
        
        # Совпадение + Исключение категории 0 + Проверка на паддинг
        cat_match = (cand_cat == hist_cat) & (cand_cat != 0) & valid_pairs
        
        cat_count = cat_match.sum(dim=2, dtype=torch.float32) # [B, M]
        cat_rate = cat_count / hist_len.squeeze(-1)           # [B, M]
        
        # Recency: умножаем True/False на затухание. 
        # max() выберет максимальный decay (то есть самое свежее событие с наименьшим индексом).
        # Если совпадений нет, max() даст 0.0.
        cat_recency = (cat_match * decay).max(dim=2).values   # [B, M]

        # ==========================================
        # 2. ПЕРЕСЕЧЕНИЕ ПО ITEM_ID
        # ==========================================
        assert "candidate_item_id" in metadata and "history_item_id" in metadata, \
            "MatchFeatureExtractor требует metadata с item_id (без fallback!)"
        if metadata is not None and "candidate_item_id" in metadata and "history_item_id" in metadata:
            cand_item = metadata["candidate_item_id"].unsqueeze(2) # [B, M, 1]
            hist_item = metadata["history_item_id"].unsqueeze(1)   # [B, 1, H]
            
            # Совпадение + Проверка на паддинг (защита от ложных нулей)
            item_match = (cand_item == hist_item) & valid_pairs
            
            item_count = item_match.sum(dim=2, dtype=torch.float32)
            item_rate = item_count / hist_len.squeeze(-1)
            item_recency = (item_match * decay).max(dim=2).values
        else:
            item_count = torch.zeros_like(cat_count)
            item_rate = torch.zeros_like(cat_rate)
            item_recency = torch.zeros_like(cat_recency)

        # ==========================================
        # 3. SOFT-СОВПАДЕНИЯ ПО ЭМБЕДДИНГАМ
        # ==========================================
        cand_e = features["candidate_embedding"].float()   # [B, M, D]
        hist_e = features["history_embedding"].float()     # [B, H, D]

        # Косинусная близость candidate × каждый исторический item.
        # Нормируем -> dot == cosine. Нулевые векторы (missing) дают 0 — ок.
        sim = torch.einsum(
            'bmd,bhd->bmh',
            F.normalize(cand_e, dim=-1),
            F.normalize(hist_e, dim=-1),
        )                                                  # [B, M, H]
        sim = sim.masked_fill(~valid_pairs, -1.0)          # -1 = минимум диапазона косинуса

        soft_match_max = sim.max(dim=2).values             # [B, M]: самый похожий исторический item
        soft_match_mean = sim.masked_fill(~valid_pairs, 0.0).sum(dim=2) / hist_len.squeeze(-1)

        # Recency-взвешенный soft-match: "похожесть на свежие события" ценнее старых.
        # Переиспользуем decay [1, 1, H] из блока базовых масок (decay[0]=1.0 — самый свежий).
        soft_match_recency = (sim.masked_fill(~valid_pairs, 0.0) * decay).max(dim=2).values  # [B, M]

        # Холодный юзер: все пары невалидны -> max выдаст -1 ("анти-похожесть"), это ложный сигнал.
        # Нейтрализуем нулем по индикатору наличия истории.
        has_hist = features["history_mask"].any(dim=1).unsqueeze(1).float()  # [B, 1]
        soft_match_max = soft_match_max * has_hist

        # User × candidate — фичи из бейлайна организаторов (embedding_cosine / embedding_dot).
        user_e = features["user_embedding"].float()        # [B, D]
        user_cos = torch.einsum('bmd,bd->bm', F.normalize(cand_e, dim=-1), F.normalize(user_e, dim=-1))

        # Сырой dot несет инфу о нормах эмбеддингов (организаторы дают оба варианта).
        # Масштаб может быть широким -> сжимаем sign * log1p(|dot|), симметрично вашему log1p для count.
        raw_dot = torch.einsum('bmd,bd->bm', cand_e, user_e)
        user_dot = torch.sign(raw_dot) * torch.log1p(raw_dot.abs())

        # ==========================================
        # 4. СБОРКА
        # ==========================================
        # log1p: счётчик может достигать |истории| (до 256), сырой он доминирует
        # в per-token LayerNorm'ах (dcn_norm, proj) и выдавливает остальные фичи.
        cat_count_f = torch.log1p(cat_count)    # [B, M], диапазон ~[0, log1p(256)] ~ [0, 5.5]
        item_count_f = torch.log1p(item_count)  # [B, M]

        overlap_features = torch.stack([
            cat_count_f, cat_rate, cat_recency,
            item_count_f, item_rate, item_recency,
            soft_match_max, soft_match_mean, soft_match_recency,
            user_cos, user_dot,
        ], dim=-1)                             # [B, M, 10]

        # Финальная зачистка на всякий случай (хотя valid_pairs уже отсекла паддинг)
        overlap_features = overlap_features.masked_fill(~features["candidate_mask"].unsqueeze(-1), 0.0)
        
        return overlap_features


class MultiInterestExtractor(nn.Module):
    """
    K обучаемых запросов читают историю -> матрица интересов [B, K, W].
    MIND/ComiRec-стиль, но для реранка: капсульный роутинг не нужен,
    т.к. кандидаты фиксированы — достаточно attention-pooling'а.
    """
    def __init__(self, width: int, num_interests: int = 4, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.num_interests = num_interests
        self.queries = nn.Parameter(torch.randn(1, num_interests, width) * 0.02)
        self.attn = nn.MultiheadAttention(width, num_heads, dropout=dropout, batch_first=True)
        self.norm_q = nn.LayerNorm(width)
        self.norm_kv = nn.LayerNorm(width)

    def forward(self, hist_tokens_ext: torch.Tensor, hist_pad_mask_ext: torch.Tensor):
        """
        hist_tokens_ext: [B, 1+H, W], hist_pad_mask_ext: [B, 1+H] (True = pad)
        Возвращает:
        - interests: [B, K, W]
        - assignment: [B, K, 1+H] — софт-распределение истории по интересам (для diversity loss / дебага)
        """
        B = hist_tokens_ext.shape[0]
        q = self.norm_q(self.queries.expand(B, -1, -1))
        kv = self.norm_kv(hist_tokens_ext)

        interests, assignment = self.attn(
            q, kv, kv,
            key_padding_mask=hist_pad_mask_ext,   # тот же контракт: True = pad
            need_weights=True,                    # здесь веса нужны
            average_attn_weights=False,
        )
        # assignment: [B, K*num_heads, 1+H] -> усредняем по головам
        assignment = assignment.view(B, self.num_interests, -1, hist_tokens_ext.shape[1]).mean(dim=2)
        return interests, assignment


class InteractionScoringHead(nn.Module):
    """
    Финальный слой скоринга (Siamese Interaction).
    Явно перемножает и вычитает обновленные токены пользователя и кандидатов.
    """
    def __init__(self, width: int, dropout: float = 0.1, extra_dim: int = 0):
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
        parts = [
            out_cand, u_expanded, inter_mul, inter_diff,
        ]
        if extra_feats is not None:
            parts.append(extra_feats)

        final_rep = torch.cat(parts, dim=-1)     # [B, M, 4 * width + extra_dim]
        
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
        hist_dropout: float = 0.1,
        use_interest_bias: bool = True,
    ):
        super().__init__()
        self.width = width
        self.use_interest_bias = use_interest_bias
        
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
        self.overlap_extractor = HardOverlapExtractor()
        self.interest_extractor = MultiInterestExtractor(
            width=width, num_interests=4, num_heads=4, dropout=dropout,
        )
        # Zero-init гейт: фичи стартуют нулями -> старт модели == текущий бейзлайн.
        # Модель сама решит, насколько доверять мультитематическому сигналу.
        self.interest_gate = nn.Parameter(torch.zeros(1))
        
        if self.use_interest_bias:
            # Zero-init: на старте bias = 0 * log(...) = 0 -> модель идентична текущей
            self.interest_bias_scale = nn.Parameter(torch.zeros(1))
        
        # ==========================================
        # 1. ПОДГОТОВКА ПРИЗНАКОВ (FeatureEmbeddingBlock)
        # ==========================================
        # Кандидаты: cand(5) + item_emb(128) + flags(2) + cat(8) + overlap(11) = 154
        self.cand_block = FeatureEmbeddingBlock(input_dim=154, width=width, use_dcn=True)
        
        # Юзер: user_emb(128) + flag(1) + hour(4) + weekday(4) = 137
        self.user_block = FeatureEmbeddingBlock(input_dim=137, width=width, use_dcn=True)
        
        # История: item_emb(128) + flags(2) + cat(8) + type(4) + source(4) = 146
        self.hist_block = FeatureEmbeddingBlock(input_dim=146, width=width, use_dcn=True)
        
        # ==========================================
        # 2. ОБРАБОТКА ИСТОРИИ (HistoryEncoderBlock)
        # ==========================================
        self.hist_encoder = HistoryEncoderBlock(
            width=width, num_heads=num_heads, layers=hist_layers, dropout=dropout, hist_dropout=hist_dropout, encoder_type='conformer',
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
        self.scoring_head = InteractionScoringHead(width=width, dropout=dropout, extra_dim=2)

    def _extract_time_features(self, timestamps: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Превращает Unix timestamp в часы и дни недели (UTC)."""
        # 3600 сек в часе, 86400 сек в дне. 
        # Добавляем 3 часа для MSK (UTC+3), хотя для нейросети абсолютный сдвиг не важен.
        ts_msk = timestamps + 3 * 3600
        
        hours = (ts_msk % 86400) // 3600
        # 1 Jan 1970 был четверг (4-й день недели, если Пн=0)
        days = ((ts_msk // 86400) + 3) % 7 
        
        return hours.long(), days.long()

    def forward(self, features: dict[str, torch.Tensor], metadata: dict[str, torch.Tensor] = None, return_aux: bool = False) -> torch.Tensor:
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
        overlap_feats = self.overlap_extractor(features, metadata) # [B, M, 6]
        cand_raw = torch.cat([
            num_feat,
            features["candidate_embedding"],
            c_flags,
            self.cat_emb(features["candidate_category"]),
            overlap_feats,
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

        # ===== MULTI-INTEREST (Level 1) =====
        interests, assignment = self.interest_extractor(hist_tokens_ext, hist_pad_mask_ext)  # [B, K, W]

        # ===== Interest-guided attention bias =====
        attn_bias = None
        if self.use_interest_bias:
            # Выбор интереса по ДО-энкодерному представлению кандидата:
            # кандидат "еще не читал" историю — выбор грани честный
            sel_sim = torch.einsum(
                'bmd,bkd->bmk',
                F.normalize(cand_tokens, dim=-1),
                F.normalize(interests, dim=-1),
            ) / (self.width ** 0.5)                              # [B, M, K]
            best_k = sel_sim.argmax(dim=2)                       # [B, M] — жесткий выбор интереса

            assign_h = assignment.permute(0, 2, 1)               # [B, 1+H, K]
            sel = assign_h.gather(
                2, best_k.unsqueeze(1).expand(-1, assign_h.shape[1], -1)
            )                                                    # [B, 1+H, M]
            # eps критичен: assignment может быть ~0, log(0) без eps = -inf,
            # а -inf * zero-init scale = NaN
            attn_bias = self.interest_bias_scale * torch.log(
                sel.permute(0, 2, 1) + 1e-6
            )                                                    # [B, M, 1+H]
        
        # Обогащаем кандидатов контекстом истории
        cand_tokens = self.cross_decoder(
            cand_tokens, hist_tokens_ext, hist_pad_mask_ext, attn_bias,
        ) # [B, M, W]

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

        cand_n = F.normalize(out_cand, dim=-1)
        int_n = F.normalize(interests, dim=-1)
        sim = torch.einsum('bmk,bnk->bmn', cand_n, int_n) / (self.width ** 0.5)  # [B, M, K]

        extra = torch.stack([
            sim.max(dim=2).values,               # max-выбор грани: [B, M]
            (sim.softmax(dim=2) * sim).sum(dim=2)  # мягкая агрегация: [B, M]
        ], dim=-1) * self.interest_gate          # [B, M, 2]
        
        scores = self.scoring_head(out_user, out_cand, extra) # [B, M]

        if return_aux:
            # Diversity loss прямо из векторов интересов (assignment не нужен)
            pairwise = torch.einsum('bkw,bnw->bkn', int_n, int_n)   # [B, K, K]
            
            K = pairwise.shape[1]
            off_diag = pairwise - torch.eye(K, device=pairwise.device) * 2.0
            diversity_loss = off_diag.abs().sum(dim=(1, 2)) / (K * (K - 1))

            aux = {
                "sharpness_loss": -(assignment * torch.log(assignment + 1e-8)).sum(dim=1).mean(),
                "diversity_loss": diversity_loss.mean(),
            }
            
            return scores, aux
        
        return scores

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.din_transformer import FeatureEmbeddingBlock


class SEBlock(nn.Module):
    """Squeeze-Excitation с mask-aware пулингом (усреднение только по реальным токенам)."""
    def __init__(self, width: int, reduction: int = 8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(width, width // reduction),
            nn.GELU(),
            nn.Linear(width // reduction, width),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor, real_mask: torch.Tensor) -> torch.Tensor:
        # x: [B, L, W], real_mask: [B, L] (True = реал)
        m = real_mask.unsqueeze(-1).to(x.dtype)
        pooled = (x * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)  # [B, W]
        scale = self.fc(pooled).unsqueeze(1)                       # [B, 1, W]
        return x * scale


class DepthwiseSeparableConv(nn.Module):
    """Контракт: [B, L, W] (tokens-last). Transpose внутрь Conv1d и обратно — внутри."""
    def __init__(self, width: int, kernel: int = 5, dilation: int = 1):
        super().__init__()
        assert kernel % 2 == 1, "нечетный kernel для 'same'-паддинга"
        self.dw = nn.Conv1d(width, width, kernel, dilation=dilation,
                            padding=(kernel // 2) * dilation, groups=width)
        self.pw = nn.Conv1d(width, 2 * width, 1)  # 2W -> GLU
        nn.init.xavier_normal_(self.dw.weight)
        nn.init.xavier_normal_(self.pw.weight)
        nn.init.zeros_(self.dw.bias)
        nn.init.zeros_(self.pw.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, W]
        h = x.transpose(1, 2)                     # [B, W, L] — channels-first для Conv1d
        h = self.dw(h)
        a, b = self.pw(h).chunk(2, dim=1)         # GLU по канальной оси
        h = a * torch.sigmoid(b)
        return h.transpose(1, 2)                  # [B, L, W]


class ConvResidualBlock(nn.Module):
    """Контракт: x [B, L, W], real_mask [B, L] (True = реал). Паддинг зачищается после каждой ветки."""
    def __init__(self, width: int, kernel: int, dilation: int, dropout: float, use_se: bool = True):
        super().__init__()
        self.conv1 = DepthwiseSeparableConv(width, kernel, dilation)
        self.norm1 = nn.LayerNorm(width)
        self.conv2 = DepthwiseSeparableConv(width, kernel, 1)  # вторая — без дилатации
        self.dropout = nn.Dropout(dropout)
        self.se = SEBlock(width) if use_se else None
        # Zero-init последнего слоя: блок на старте = identity
        nn.init.zeros_(self.conv2.dw.weight)
        nn.init.zeros_(self.conv2.dw.bias)
        nn.init.zeros_(self.conv2.pw.weight)
        nn.init.zeros_(self.conv2.pw.bias)

    def forward(self, x: torch.Tensor, real_mask: torch.Tensor) -> torch.Tensor:
        m = real_mask.unsqueeze(-1).to(x.dtype)   # [B, L, 1]
        h = self.dropout(F.gelu(self.norm1(self.conv1(x)))) * m
        h = self.conv2(h) * m
        out = (x + self.dropout(h)) * m
        if self.se is not None:
            out = self.se(out, real_mask)
        return out


class DSSMConvModel(nn.Module):
    """
    Two-tower DSSM на сверточной user-башне.

    User-башня:  hist_raw -> FeatureEmbeddingBlock -> masked dilated conv stack
                 -> masked attention pooling -> concat с user_raw -> MLP -> L2-norm
    Item-башня:  cand_raw (БЕЗ overlap-фич!) -> FeatureEmbeddingBlock -> MLP -> L2-norm
    Скор:        logit_scale * cos(u, v)

    Принципиально нет cross-attention / candidate-dependent взаимодействия —
    это и есть источник diversity для ансамбля (retrieval-класс в reranking-задаче).

    Зависимости: FeatureEmbeddingBlock, ConvResidualBlock (с сигнатурой
    forward(x, real_mask) и зачисткой паддинга внутри — фикс 1 из обсуждения NextItNet).
    """

    def __init__(
        self,
        category_vocab_size: int = 55,
        category_dim: int = 8,
        width: int = 256,
        emb_dim: int = 128,
        max_hist_len: int = 256,
        num_blocks: int = 5,          # дилатации 1..16, RF покрывает H=256
        kernel: int = 5,
        num_heads: int = 4,           # для attention pooling
        dropout: float = 0.1,
        hist_dropout: float = 0.1,
    ):
        super().__init__()
        self.width = width
        self.hist_dropout = hist_dropout

        # ==========================================
        # 0. СЛОВАРИ ЭМБЕДДИНГОВ (идентичны основной модели)
        # ==========================================
        self.cat_emb = nn.Embedding(category_vocab_size, category_dim, padding_idx=54)
        self.type_emb = nn.Embedding(12, 4, padding_idx=11)
        self.source_emb = nn.Embedding(32, 4, padding_idx=31)
        self.hour_emb = nn.Embedding(24, 4)
        self.weekday_emb = nn.Embedding(7, 4)

        # ==========================================
        # 1. USER-БАШНЯ
        # ==========================================
        # 1.1 Проекция истории: item_emb(128) + flags(2) + cat(8) + type(4) + source(4) = 146
        self.hist_block = FeatureEmbeddingBlock(input_dim=146, width=width, use_dcn=False)

        # 1.2 Токен пустой истории (холодные юзеры) + позиционные эмбеддинги (recency)
        self.empty_hist_token = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        self.pos_emb = nn.Embedding(max_hist_len + 1, width)
        nn.init.zeros_(self.pos_emb.weight)  # старт без позиционного сигнала

        # 1.3 Dilated conv stack (NextItNet-стиль): RF = 1 + 2*(k-1)*(2^n - 1) >> 256
        dilations = [2 ** i for i in range(num_blocks)]
        self.conv_blocks = nn.ModuleList([
            ConvResidualBlock(width, kernel, d, dropout, use_se=True) for d in dilations
        ])

        # 1.4 Masked attention pooling: query читает всю (сверточную) историю
        self.pool_query = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        self.pool_attn = nn.MultiheadAttention(width, num_heads, dropout=dropout, batch_first=True)

        # 1.5 Финал user-башни: pooled history(W) + user_raw(137) -> emb_dim
        #     user_raw = user_emb(128) + flag(1) + hour(4) + weekday(4)
        self.user_mlp = nn.Sequential(
            nn.Linear(width + 137, width),
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width, emb_dim),
        )

        # ==========================================
        # 2. ITEM-БАШНЯ
        # ==========================================
        # cand_raw = num(5) + item_emb(128) + flags(2) + cat(8) = 143.
        # Оверлап-фичи НЕ входят: чистая two-tower семантика.
        self.item_proj = FeatureEmbeddingBlock(input_dim=143, width=width, use_dcn=False)
        self.item_out = nn.Linear(width, emb_dim)

        # ==========================================
        # 3. МАСШТАБ КОСИНУСА (CLIP-стиль)
        # ==========================================
        self.logit_scale = nn.Parameter(torch.tensor(10.0).log())  # exp() -> ~10 на старте

    def _extract_time_features(self, timestamps: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Идентично основной модели: Unix timestamp -> часы и дни недели (MSK)."""
        ts_msk = timestamps + 3 * 3600
        hours = (ts_msk % 86400) // 3600
        days = ((ts_msk // 86400) + 3) % 7
        return hours.long(), days.long()

    def forward(self, features: dict[str, torch.Tensor], metadata: dict[str, torch.Tensor] = None, return_aux: bool = False) -> torch.Tensor:
        B, M = features["candidate_mask"].shape
        H = features["history_mask"].shape[1]
        device = features["candidate_mask"].device

        # ==========================================
        # 1. СБОРКА СЫРЫХ ТЕНЗОРОВ
        # ==========================================
        # 1.1 Пользователь + время запроса
        u_flag = features["user_embedding_nonzero"].unsqueeze(-1).float()
        if metadata is None or "timestamp" not in metadata:
            raise ValueError("metadata.timestamp is required")
        hours, days = self._extract_time_features(metadata["timestamp"])  # [B]
        user_raw = torch.cat([
            features["user_embedding"],        # [B, 128]
            u_flag,                            # [B, 1]
            self.hour_emb(hours),              # [B, 4]
            self.weekday_emb(days),            # [B, 4]
        ], dim=-1)                             # [B, 137]

        # 1.2 История (те же компоненты, что в основной модели)
        h_flags = torch.stack([
            features["history_embedding_present"],
            features["history_embedding_nonzero"],
        ], dim=-1).float()
        hist_raw = torch.cat([
            features["history_embedding"],               # [B, H, 128]
            h_flags,                                     # [B, H, 2]
            self.cat_emb(features["history_category"]),  # [B, H, 8]
            self.type_emb(features["history_event_type"]),    # [B, H, 4]
            self.source_emb(features["history_event_source"]),  # [B, H, 4]
        ], dim=-1)                                       # [B, H, 146]

        # 1.3 Кандидаты — БЕЗ overlap-фич
        num_feat = features["candidate_numeric"]         # [B, M, 5]
        c_flags = torch.stack([
            features["candidate_embedding_present"],
            features["candidate_embedding_nonzero"],
        ], dim=-1).float()
        cand_raw = torch.cat([
            num_feat,                                    # [B, M, 5]
            features["candidate_embedding"],             # [B, M, 128]
            c_flags,                                     # [B, M, 2]
            self.cat_emb(features["candidate_category"]),  # [B, M, 8]
        ], dim=-1)                                       # [B, M, 143]

        # ==========================================
        # 2. USER-БАШНЯ
        # ==========================================
        hist = self.hist_block(hist_raw)                 # [B, H, W]

        # 2.1 History dropout (только train) — тот же механизм, что в основной модели
        hist_mask = features["history_mask"]             # [B, H], True = реал
        if self.training and self.hist_dropout > 0:
            keep = torch.rand(B, H, device=device) < (1.0 - self.hist_dropout)
            hist_mask = hist_mask & keep

        # 2.2 Токен пустой истории: всегда валиден -> pooling никогда не all-masked, NaN исключены
        hist_ext = torch.cat([self.empty_hist_token.expand(B, -1, -1), hist], dim=1)  # [B, 1+H, W]
        real_ext = torch.cat([
            torch.ones(B, 1, dtype=torch.bool, device=device),
            hist_mask,
        ], dim=1)                                        # [B, 1+H], True = реал

        # 2.3 Позиционные эмбеддинги + зачистка паддинга (как в HistoryEncoderBlock)
        pos_ids = torch.arange(H + 1, device=device)
        hist_ext = (hist_ext + self.pos_emb(pos_ids).unsqueeze(0)) \
            * real_ext.unsqueeze(-1).to(hist_ext.dtype)

        # 2.4 Сверточный стек (маскирование внутри блоков)
        for blk in self.conv_blocks:
            hist_ext = blk(hist_ext, real_ext)

        # 2.5 Masked attention pooling: один запрос читает всю обработанную историю
        q = self.pool_query.expand(B, -1, -1)            # [B, 1, W]
        hist_vec, _ = self.pool_attn(
            q, hist_ext, hist_ext,
            key_padding_mask=~real_ext,                  # True = паддинг
            need_weights=False,
        )                                                # [B, 1, W]

        # 2.6 User-вектор: свертка истории + юзер-эмбеддинг + время
        u = self.user_mlp(torch.cat([hist_vec.squeeze(1), user_raw], dim=-1))  # [B, emb_dim]
        u = F.normalize(u, dim=-1)

        # ==========================================
        # 3. ITEM-БАШНЯ
        # ==========================================
        v = self.item_proj(cand_raw)                     # [B, M, W]
        v = self.item_out(v)                             # [B, M, emb_dim]
        v = F.normalize(v, dim=-1)

        # ==========================================
        # 4. СКОР: масштабированный косинус
        # ==========================================
        scale = self.logit_scale.exp().clamp(max=100.0)
        scores = scale * torch.einsum('bd,bmd->bm', u, v)  # [B, M]

        if return_aux:
            # Заглушка: у DSSM нет aux-лоссов. Нулевой тензор под штатным ключом,
            # чтобы training_step (loss + w * aux["diversity_loss"]) работал без ветвлений.
            return scores, {"diversity_loss": scores.new_zeros(())}

        return scores

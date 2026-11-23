from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class RankingBaselineConfig:
    user_embedding_dim: int = 128
    item_embedding_dim: int = 128
    numeric_dim: int = 5

    user_hidden_dim: int = 32
    item_hidden_dim: int = 32
    category_embedding_dim: int = 8

    category_vocab_size: int = 54  # 0..53
    mlp_hidden_dims: tuple[int, ...] = (128, 64)

    dropout: float = 0.1
    activation: str = "silu"


class RankingBaselineModel(nn.Module):
    """
    Первый pointwise baseline для ранжирования кандидатов.

    Использует:
    - user_embedding;
    - candidate_embedding;
    - candidate_numeric;
    - candidate_category;
    - признаки доступности эмбеддингов;
    - флаг ненулевого user_embedding.

    Не использует:
    - history;
    - pos;
    - item_id;
    - user_id;
    - timestamp;
    - порядок кандидатов;
    - глобальные статистики.

    На входе:
        features["user_embedding"]:       [B, 128]
        features["candidate_embedding"]:  [B, M, 128]
        features["candidate_numeric"]:    [B, M, 5]
        features["candidate_category"]:   [B, M]
        features["candidate_mask"]:       [B, M]

    На выходе:
        scores: [B, M]

    Scores — сырые значения без sigmoid.
    """

    def __init__(
        self,
        config: RankingBaselineConfig | None = None,
    ):
        super().__init__()

        self.config = (
            config
            if config is not None
            else RankingBaselineConfig()
        )

        self.user_projection = nn.Sequential(
            nn.Linear(
                self.config.user_embedding_dim,
                self.config.user_hidden_dim,
            ),
            nn.LayerNorm(self.config.user_hidden_dim),
            nn.SiLU(),
        )

        self.item_projection = nn.Sequential(
            nn.Linear(
                self.config.item_embedding_dim,
                self.config.item_hidden_dim,
            ),
            nn.LayerNorm(self.config.item_hidden_dim),
            nn.SiLU(),
        )

        self.category_embedding = nn.Embedding(
            num_embeddings=self.config.category_vocab_size,
            embedding_dim=self.config.category_embedding_dim,
        )

        self.candidate_flags_dim = 2
        self.user_flags_dim = 1

        mlp_input_dim = (
            self.config.user_hidden_dim
            + self.config.item_hidden_dim
            + 2 * self.config.item_hidden_dim
            + self.config.numeric_dim
            + self.config.category_embedding_dim
            + self.candidate_flags_dim
            + self.user_flags_dim
        )

        mlp_layers = []
        input_dim = mlp_input_dim

        for hidden_dim in self.config.mlp_hidden_dims:
            mlp_layers.extend(
                [
                    nn.Linear(input_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    self._make_activation(),
                    nn.Dropout(self.config.dropout),
                ]
            )
            input_dim = hidden_dim

        mlp_layers.append(nn.Linear(input_dim, 1))

        self.ranking_head = nn.Sequential(*mlp_layers)

        # self._initialize_weights()

    def _make_activation(self) -> nn.Module:
        if self.config.activation == "silu":
            return nn.SiLU()

        if self.config.activation == "relu":
            return nn.ReLU()

        if self.config.activation == "gelu":
            return nn.GELU()

        raise ValueError(
            f"Неизвестная activation: {self.config.activation}"
        )

    def _initialize_weights(self) -> None:
        """
        Небольшая инициализация embedding-слоя.

        Индекс 0 — unknown category, но не padding_idx:
        для настоящего кандидата category_id=0 должен оставаться
        отдельным обучаемым значением.

        Padding обнуляется в forward через candidate_mask.
        """
        nn.init.normal_(
            self.category_embedding.weight,
            mean=0.0,
            std=0.02,
        )

    def forward(
        self,
        features: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """
        Возвращает score для каждого кандидата.

        Возвращаемая форма: [B, M].
        """
        user_embedding = features["user_embedding"]
        candidate_embedding = features["candidate_embedding"]
        candidate_numeric = features["candidate_numeric"]
        candidate_category = features["candidate_category"]

        candidate_mask = features["candidate_mask"]
        candidate_embedding_present = (
            features["candidate_embedding_present"]
        )
        candidate_embedding_nonzero = (
            features["candidate_embedding_nonzero"]
        )
        user_embedding_nonzero = (
            features["user_embedding_nonzero"]
        )

        batch_size, candidate_count, _ = (
            candidate_embedding.shape
        )

        # ── User representation ──────────────────────────────────

        user_hidden = self.user_projection(
            user_embedding
        )

        user_hidden = user_hidden.unsqueeze(1).expand(
            batch_size,
            candidate_count,
            user_hidden.shape[-1],
        )

        user_nonzero = user_embedding_nonzero.to(
            dtype=user_hidden.dtype
        ).view(batch_size, 1, 1).expand(
            batch_size,
            candidate_count,
            1,
        )

        # ── Candidate representation ─────────────────────────────

        item_hidden = self.item_projection(
            candidate_embedding
        )

        category_hidden = self.category_embedding(
            candidate_category
        )

        # Для padding обнуляем category embedding.
        # Для реального кандидата category_id=0 сохраняется
        # как обучаемый unknown-category embedding.
        category_hidden = category_hidden.masked_fill(
            ~candidate_mask.unsqueeze(-1),
            0.0,
        )

        candidate_flags = torch.stack(
            [
                candidate_embedding_present.to(
                    dtype=candidate_embedding.dtype
                ),
                candidate_embedding_nonzero.to(
                    dtype=candidate_embedding.dtype
                ),
            ],
            dim=-1,
        )

        # Добавляем явные взаимодействия (Siamese matching)
        interaction_mul = user_hidden * item_hidden
        interaction_diff = torch.abs(user_hidden - item_hidden)

        candidate_representation = torch.cat(
            [
                user_hidden,
                item_hidden,
                interaction_mul,
                interaction_diff,
                candidate_numeric,
                category_hidden,
                candidate_flags,
                user_nonzero,
            ],
            dim=-1,
        )

        scores = self.ranking_head(
            candidate_representation
        ).squeeze(-1)

        return scores

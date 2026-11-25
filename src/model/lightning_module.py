import torch
import torch.nn as nn

from torch.nn import functional as F

import pytorch_lightning as pl_lightning
from pytorch_lightning.utilities import grad_norm

from src.model.loss import FeedAveragedBCELoss, FlattenedBCELoss
from src.model.metric import FeedNDCGMetric


class RankingLightningModule(pl_lightning.LightningModule):
    def __init__(
        self,
        model: nn.Module,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        pos_weight: float = 10.0,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["model"])
        
        self.model = model

        # Башня смещения (bias tower). 301 позиция (0..300) + 1 для паддинга (-1)
        # padding_idx=0 соответствует исходному pos=-1 (после сдвига на +1)
        # self.bias_tower = nn.Embedding(302, 1, padding_idx=0)
        # Инициализируем нулями, чтобы в начале она не мешала
        # nn.init.zeros_(self.bias_tower.weight)

        self.learning_rate = learning_rate
        self.weight_decay = weight_decay

        # self.loss_fn = FeedAveragedBCELoss(pos_weight=pos_weight)
        self.loss_fn = FlattenedBCELoss()
        
        # Предполагаем, что FeedNDCGMetric - это класс, унаследованный от torchmetrics.Metric
        # Инициализируем три метрики для валидации
        self.val_ndcg = FeedNDCGMetric(cutoff=None)
        self.val_ndcg_10 = FeedNDCGMetric(cutoff=10)
        self.val_ndcg_30 = FeedNDCGMetric(cutoff=30)
        
        # Для трейна обычно достаточно считать только полный NDCG, чтобы не тормозить обучение
        self.train_ndcg = FeedNDCGMetric(cutoff=None)

    def forward(self, features: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.model(features)

    def _get_batch_target(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        return batch["target"], batch["features"]["candidate_mask"]

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        features = batch["features"]
        scores = self.model(features)

        # DEBIASING
        # pos имеет значения от -1 до 300. Сдвигаем на +1 -> от 0 до 301.
        # pos = batch["metadata"]["pos"] + 1 
        # bias_scores = self.bias_tower(pos).squeeze(-1) # [B, M]
        
        # Складываем чистую релевантность и влияние позиции
        # logits = scores + bias_scores

        target, candidate_mask = self._get_batch_target(batch)

        loss = self.loss_fn(scores, target, candidate_mask)
        # Лосс считаем по СУММЕ, чтобы градиенты обновили обе башни
        # А вот метрики считаем ТОЛЬКО по чистым scores (как будет на тесте)
        # loss = self.loss_fn(logits, target, candidate_mask)

        # Логируем Loss
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True, batch_size=features["candidate_mask"].shape[0])
        
        # Обновляем метрику. Lightning сам вызовет compute() в конце эпохи и залогирует 'train_ndcg_epoch'
        self.train_ndcg(scores.detach(), target, candidate_mask)
        self.log("train_ndcg", self.train_ndcg, on_step=False, on_epoch=True, prog_bar=True)

        return loss

    def validation_step(self, batch: dict, batch_idx: int) -> None:
        features = batch["features"]
        scores = self.model(features)
        target, candidate_mask = self._get_batch_target(batch)

        loss = self.loss_fn(scores, target, candidate_mask)
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=features["candidate_mask"].shape[0])

        # Обновляем все три метрики. Lightning сам всё посчитает и сбросит в конце эпохи
        self.val_ndcg(scores, target, candidate_mask)
        self.val_ndcg_10(scores, target, candidate_mask)
        self.val_ndcg_30(scores, target, candidate_mask)
        
        self.log("val_ndcg", self.val_ndcg, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val_ndcg@10", self.val_ndcg_10, on_step=False, on_epoch=True)
        self.log("val_ndcg@30", self.val_ndcg_30, on_step=False, on_epoch=True)

    def predict_step(self, batch: dict, batch_idx: int, dataloader_idx: int = 0) -> dict[str, torch.Tensor]:
        features = batch["features"]
        scores = self.model(features)

        return {
            "scores": scores,
            "candidate_mask": features["candidate_mask"],
            "feed_id": batch["metadata"]["feed_id"],
            "candidate_length": batch["metadata"]["candidate_length"],
            "candidate_item_id": batch["metadata"]["candidate_item_id"],
        }

    def on_before_optimizer_step(self, optimizer):
        norm_order = 2.0
        norms = grad_norm(self, norm_type=norm_order)
        key = f'grad_{norm_order}_norm_total'
        
        if key in norms:
            self.log('gradient_norm', norms[key], on_step=True, on_epoch=False, prog_bar=True)

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        
        warmup_steps = 1500
        
        # Лямбда-функция для Inverse Square Root расписания
        def lr_lambda(current_step: int):
            if current_step < warmup_steps:
                # Линейный прогрев
                return float(current_step) / float(max(1, warmup_steps))
            # Бесконечное затухание (1 / sqrt(step))
            return (warmup_steps ** 0.5) / (current_step ** 0.5)

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        return [optimizer], [{'scheduler': scheduler, 'interval': 'step', 'frequency': 1}]

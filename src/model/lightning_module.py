import math

import torch
import torch.nn as nn

from torch.nn import functional as F

import pytorch_lightning as pl_lightning
from pytorch_lightning.utilities import grad_norm

from src.model.metric import FeedNDCGMetric


class RankingLightningModule(pl_lightning.LightningModule):
    def __init__(
        self,
        model: nn.Module,
        criterion: nn.Module,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        total_steps: int = None,
        anneal_start_frac: float = 0.3,  # до 30% обучения listwise на полную
        w_min: float = 0.2,              # до чего затухаем
        anneal: str = "cosine",          # "cosine" | "linear"
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["model"])
        
        self.model = model
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.total_steps = total_steps
        self.loss_fn = criterion

        self.anneal_start_frac = anneal_start_frac
        self.w_min = w_min
        self.anneal = anneal
        
        # Предполагаем, что FeedNDCGMetric - это класс, унаследованный от torchmetrics.Metric
        # Инициализируем три метрики для валидации
        self.val_ndcg = FeedNDCGMetric(cutoff=None)
        self.val_ndcg_10 = FeedNDCGMetric(cutoff=10)
        self.val_ndcg_30 = FeedNDCGMetric(cutoff=30)
        
        # Для трейна обычно достаточно считать только полный NDCG, чтобы не тормозить обучение
        self.train_ndcg = FeedNDCGMetric(cutoff=None)

    def _listwise_weight(self) -> float:
        p = self.global_step / self.total_steps
        if p <= self.anneal_start_frac:
            return 1.0
        t = (p - self.anneal_start_frac) / max(1e-8, 1.0 - self.anneal_start_frac)
        t = min(t, 1.0)
        if self.anneal == "cosine":
            return self.w_min + (1.0 - self.w_min) * 0.5 * (1.0 + math.cos(math.pi * t))
        return self.w_min + (1.0 - self.w_min) * (1.0 - t)   # linear

    def forward(self, features: dict[str, torch.Tensor], metadata: dict[str, torch.Tensor] = None, return_aux: bool = False) -> torch.Tensor:
        return self.model(features, metadata, return_aux)

    def _get_batch_target(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        return batch["target"], batch["features"]["candidate_mask"]

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        features = batch["features"]
        metadata = batch["metadata"]
        scores, aux = self(features, metadata, return_aux=True)

        target, candidate_mask = self._get_batch_target(batch)

        # annealing применяется только если лосс поддерживает (HybridLoss)
        if hasattr(self.loss_fn, "listwise_weight"):
            w = self._listwise_weight()
            self.loss_fn.listwise_weight = w
            self.log("listwise_weight", w, on_step=True, on_epoch=False, prog_bar=True)

        loss = self.loss_fn(scores, target, candidate_mask)
        loss = loss + 0.01 * aux["diversity_loss"]
        # loss = loss + 0.01 * aux["sharpness_loss"]

        if hasattr(self.loss_fn, "last_bce"):
            self.log("loss_bce", self.loss_fn.last_bce, on_step=True, on_epoch=True)
            self.log("loss_listwise", self.loss_fn.last_listwise, on_step=True, on_epoch=True)

        # --- 1. Размах скоров: маркер механизма роста норм (logit-дрейф) ---
        # self.log(
        #     "score_spread", (scores.max(1).values - scores.min(1).values).mean().detach(),
        #     on_step=True, on_epoch=True, reduce_fx="mean",
        # )

        # --- 2. Весовой дрейф головы: оптимум listwise уводит её в бесконечность ---
        # self.log(
        #     "head_wnorm", self.model.scoring_head.mlp[0].weight.norm().detach(),
        #     on_step=False, on_epoch=True, reduce_fx="mean",
        # )

        # self.log("train_diversity_loss", aux["diversity_loss"], prog_bar=False, on_step=True, on_epoch=True)

        # Логируем Loss
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True, batch_size=features["candidate_mask"].shape[0])
        
        # Обновляем метрику. Lightning сам вызовет compute() в конце эпохи и залогирует 'train_ndcg_epoch'
        self.train_ndcg(scores.detach(), target, candidate_mask)
        self.log("train_ndcg", self.train_ndcg, on_step=False, on_epoch=True, prog_bar=True)

        return loss

    def validation_step(self, batch: dict, batch_idx: int) -> None:
        features = batch["features"]
        metadata = batch["metadata"]
        scores, aux = self(features, metadata, return_aux=True)
        target, candidate_mask = self._get_batch_target(batch)

        loss = self.loss_fn(scores, target, candidate_mask)
        self.log("val_diversity_loss", aux["diversity_loss"], prog_bar=False, on_step=True, on_epoch=True)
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
        metadata = batch["metadata"]
        scores = self(features, metadata)

        out = {
            "scores": scores,
            "candidate_mask": features["candidate_mask"],
            "feed_id": batch["metadata"]["feed_id"],
            "candidate_length": batch["metadata"]["candidate_length"],
            "candidate_item_id": batch["metadata"]["candidate_item_id"],
        }
        if "target" in batch:          # есть только на val — для авто-подписи метрикой
            out["target"] = batch["target"]
        return out

    def on_before_optimizer_step(self, optimizer):
        norm_order = 2.0
        norms = grad_norm(self, norm_type=norm_order)
        key = f'grad_{norm_order}_norm_total'
        
        if key in norms:
            self.log('gradient_norm', norms[key], on_step=True, on_epoch=False, prog_bar=True)

        # топ-3 подмодуля по норме — раз в 1000 шагов, чтобы не засорять
        if self.global_step % 1000 == 0:
            per_param = {n: p.grad.norm().item() for n, p in self.named_parameters()
                        if p.grad is not None}
            top = sorted(per_param.items(), key=lambda kv: -kv[1])[:3]
            for name, v in top:
                self.log(f"gnorm/{name.replace('.', '/')}", v)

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

        if self.hparams.total_steps is None:
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        else:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, 
                T_max=self.hparams.total_steps,
                eta_min=1e-5
            )

        return [optimizer], [{'scheduler': scheduler, 'interval': 'step', 'frequency': 1}]

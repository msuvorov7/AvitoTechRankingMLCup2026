import argparse
import logging
import os
import sys

from pathlib import Path

import torch
import pytorch_lightning as plt

from src.features.data_module import RankingDataModule
from src.model.lightning_module import RankingLightningModule
from src.model.baseline import RankingBaselineConfig, RankingBaselineModel
from src.model.ranking_transformer import RankingTransformerModel
from src.model.listwise_transformer import ListwiseTransformerModel
from src.model.din_transformer import DINTransformerModel
from src.model.ropeformer import RopeFormerModel
from src.model.dssm_conv import DSSMConvModel

from src.model.loss import FeedAveragedBCELoss, FlattenedBCELoss, ListNetLoss, LambdaLoss, HybridLoss, UltimateRankingLoss


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)

torch.set_float32_matmul_precision('medium')


class SetDatasetEpochCallback(plt.Callback):
    """
    Передаёт текущую эпоху в RankingDataModule,
    чтобы train shuffle менялся между эпохами.
    """

    def on_train_epoch_start(
        self,
        trainer: plt.Trainer,
        pl_module: plt.LightningModule,
    ) -> None:
        if trainer.datamodule is not None:
            trainer.datamodule.set_epoch(
                trainer.current_epoch
            )


if __name__ == '__main__':
    args_parser = argparse.ArgumentParser()
    args_parser.add_argument('--epochs', default=7, dest='epochs', type=int)
    args_parser.add_argument('--batch_size', default=128, dest='batch_size', type=int)
    args_parser.add_argument('--acc_batch', default=1, dest='acc_batch', type=int)
    args = args_parser.parse_args()

    log_dir = Path("./logs")
    checkpoint_dir = Path("./checkpoints")

    log_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    lr_callback = plt.callbacks.LearningRateMonitor(
        logging_interval="step",
    )

    checkpoint_callback = plt.callbacks.ModelCheckpoint(
        dirpath=str(checkpoint_dir),
        filename="ranking-baseline-{epoch:02d}-{val_ndcg@30:.4f}",
        monitor="val_ndcg@30",
        mode="max",
        save_top_k=1,
        save_last=True,
    )

    tensorboard_logger = plt.loggers.TensorBoardLogger(
        save_dir=str(log_dir),
        name="ranking-baseline",
    )

    trainer = plt.Trainer(
        max_epochs=args.epochs,
        accelerator="cuda",
        devices=1,
        precision="bf16-mixed",
        accumulate_grad_batches=args.acc_batch,
        logger=tensorboard_logger,
        callbacks=[
            SetDatasetEpochCallback(),
            lr_callback,
            checkpoint_callback,
        ],
        gradient_clip_val=1,
        val_check_interval=2000,
        log_every_n_steps=10,
        enable_progress_bar=True,
        enable_model_summary=True,
    )

    data_module = RankingDataModule(
        competition_path="data/competition",
        batch_size=args.batch_size,
        num_workers=8,
        read_batch_size=256,
        shuffle_buffer_size=512,
        max_history_len=256,
        seed=42,
        pin_memory=False,
        persistent_workers=False,
        include_diagnostics=True,
        strict_validation=True,
    )

    model_config = RankingBaselineConfig(
        user_hidden_dim=32,
        item_hidden_dim=32,
        category_embedding_dim=8,
        mlp_hidden_dims=(128, 64),
        dropout=0.1,
    )

    # criterion = FeedAveragedBCELoss(pos_weight=pos_weight)
    # criterion = FlattenedBCELoss()
    # criterion = ListNetLoss(temperature=2)
    # criterion = LambdaLoss(temperature=2)
    criterion = HybridLoss(listwise='lambda')
    # criterion = UltimateRankingLoss()

    # baseline_model = RankingBaselineModel(model_config)
    # baseline_model = RankingTransformerModel()
    # baseline_model = ListwiseTransformerModel()
    # baseline_model = RopeFormerModel()
    # baseline_model = DINTransformerModel()
    baseline_model = DSSMConvModel()

    lightning_model = RankingLightningModule(
        model=baseline_model,
        criterion=criterion,
        learning_rate=5e-4,
        weight_decay=1e-3,
        total_steps=int(3_152_000 / args.batch_size / args.acc_batch) * args.epochs,
        anneal_start_frac=100,
    )

    trainer.fit(
        model=lightning_model,
        datamodule=data_module,
    )

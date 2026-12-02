# import argparse
# import logging
# import sys
# from pathlib import Path

# import numpy as np
# import polars as pl
# import pytorch_lightning as plt
# import torch

# from src.features.data_module import RankingDataModule
# from src.model.lightning_module import RankingLightningModule
# from src.model.din_transformer import DINTransformerModel


# logging.basicConfig(
#     level=logging.INFO,
#     format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
#     handlers=[logging.StreamHandler(sys.stdout)]
# )
# logger = logging.getLogger(__name__)


# def main():
#     parser = argparse.ArgumentParser(description="Инференс и сборка submission.parquet")
#     parser.add_argument("--checkpoint", required=True, type=str, help="Путь к файлу .ckpt")
#     parser.add_argument("--competition_path", default="data/competition", type=str)
#     parser.add_argument("--batch_size", default=128, type=int)
#     parser.add_argument("--output", default="submission.parquet", type=str)
#     args = parser.parse_args()

#     out_path = Path(args.output)
#     if out_path.exists():
#         raise FileExistsError(f"Файл {out_path} уже существует!")

#     logger.info("Инициализация DataModule (Test Split)...")
#     # Используем тот же DataModule, но нам нужен только test_dataloader
#     data_module = RankingDataModule(
#         competition_path=args.competition_path,
#         batch_size=args.batch_size,
#         num_workers=0,
#         read_batch_size=256,
#         shuffle_buffer_size=512, # Для test игнорируется
#         max_history_len=256,
#         include_diagnostics=False, # На тесте нет pos
#         strict_validation=False,   # Отключаем паранойю на тесте
#     )
#     # Инициализируем датасеты (создаст test_dataset)
#     data_module.setup("test")

#     logger.info(f"Загрузка модели из {args.checkpoint}...")
#     # Инициализируем архитектуру (должна совпадать с той, что была при обучении)
#     baseline_model = DINTransformerModel()
    
#     # Загружаем веса из чекпоинта
#     lightning_model = RankingLightningModule.load_from_checkpoint(
#         args.checkpoint,
#         model=baseline_model,
#         map_location="cuda"
#     )
#     lightning_model.eval()

#     # Настраиваем Trainer только для predict
#     trainer = plt.Trainer(
#         accelerator="cuda",
#         devices=1,
#         precision="bf16-mixed", # Оставляем как на трейне для скорости
#         logger=False,
#         enable_progress_bar=True,
#     )

#     logger.info("Запуск инференса...")
#     # trainer.predict возвращает список того, что отдал predict_step
#     predictions = trainer.predict(
#         model=lightning_model,
#         dataloaders=data_module.test_dataloader()
#     )

#     logger.info("Сборка результатов в формат submission...")
    
#     all_feed_ids = []
#     all_item_ids = []
#     all_scores = []

#     # Разворачиваем (flatten) батчи
#     for batch_result in predictions:
#         # scores: [B, M_max]
#         # mask: [B, M_max]
#         # feed_id: [B]
#         # candidate_item_id: [B, M_max]
        
#         scores = batch_result["scores"].float().cpu().numpy()
#         mask = batch_result["candidate_mask"].cpu().numpy()
#         feed_ids = batch_result["feed_id"].cpu().numpy()
#         item_ids = batch_result["candidate_item_id"].cpu().numpy()

#         batch_size = scores.shape[0]

#         for i in range(batch_size):
#             # Извлекаем только валидных кандидатов (без паддинга)
#             valid_mask = mask[i]
            
#             valid_scores = scores[i][valid_mask]
#             valid_items = item_ids[i][valid_mask]
            
#             # Повторяем feed_id для каждого валидного кандидата
#             valid_feeds = np.full(len(valid_scores), feed_ids[i], dtype=np.int32)

#             all_feed_ids.append(valid_feeds)
#             all_item_ids.append(valid_items)
#             all_scores.append(valid_scores)

#     # Конкатенируем все списки в единые 1D массивы
#     logger.info("Конкатенация массивов...")
#     final_feed_ids = np.concatenate(all_feed_ids)
#     final_item_ids = np.concatenate(all_item_ids)
#     final_scores = np.concatenate(all_scores)

#     logger.info("Сохранение в Parquet...")
#     # Создаем Polars DataFrame и сохраняем
#     submission_df = pl.DataFrame({
#         "feed_id": final_feed_ids,
#         "item_id": final_item_ids,
#         "score": final_scores
#     })

#     # Сортировка не обязательна по условиям, но хороший тон
#     # submission_df = submission_df.sort(["feed_id", "score"], descending=[False, True])

#     submission_df.write_parquet(out_path, compression="zstd")
    
#     logger.info(f"Готово! Сохранено {submission_df.height} строк в {out_path}")


# if __name__ == '__main__':
#     main()


"""
Инференс лучшего чекпоинта: предсказания на val/test в формате сабмита.

Имя файла: preds_{split}_{ts}_{lossname}[_ndcgXXXX].parquet
  - lossname — имя класса loss_fn в lower case (hybridloss, flattenedbceloss, ...)
  - ndcgXXXX — автоподпись на val (0.3196 -> ndcg3196); на test — через --ndcg-stamp

Примеры:
    python predict.py --checkpoint data/runs/.../ckpt_best.sd --split val
    python predict.py --checkpoint ... --split test --ndcg-stamp 3196 -o data/predictions
"""

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl
import pytorch_lightning as pl_lightning

from src.features.data_module import RankingDataModule
from src.model.lightning_module import RankingLightningModule
from src.model.din_transformer import DINTransformerModel
from src.model.metric import FeedNDCGMetric

# ---------- Компоненты ----------

class SubmissionBuilder:
    """Накапливает предсказания батчами, отдаёт плоский DataFrame формата сабмита."""

    def __init__(self):
        self._feeds: list[np.ndarray] = []
        self._items: list[np.ndarray] = []
        self._scores: list[np.ndarray] = []

    def add_batch(self, result: dict) -> None:
        scores = result["scores"].float().cpu().numpy()              # [B, M_max]
        mask = result["candidate_mask"].cpu().numpy()                # [B, M_max] bool
        feed_ids = result["feed_id"].cpu().numpy().astype(np.int32)  # [B]
        item_ids = result["candidate_item_id"].cpu().numpy()         # [B, M_max]

        lengths = mask.sum(axis=1).astype(np.int64)                  # валидных кандидатов на ленту
        flat_mask = mask.reshape(-1)

        self._feeds.append(np.repeat(feed_ids, lengths))             # feed_id -> каждому кандидату
        self._items.append(item_ids.reshape(-1)[flat_mask])
        self._scores.append(scores.reshape(-1)[flat_mask])

    def to_frame(self) -> pl.DataFrame:
        feed = np.concatenate(self._feeds)
        item = np.concatenate(self._items)
        score = np.concatenate(self._scores)
        return pl.DataFrame({
            "feed_id": feed.astype("int32"),
            "item_id": item.astype("int32"),
            "score": score.astype("float32"),
        })


def load_model(checkpoint: str) -> pl_lightning.LightningModule:
    baseline_model = DINTransformerModel()
    lightning_model = RankingLightningModule.load_from_checkpoint(
        checkpoint, model=baseline_model, map_location="cuda", weights_only=False,
    )
    lightning_model.eval()
    return lightning_model


def build_data_module(args, split: str):
    data_module = RankingDataModule(
        competition_path=args.competition_path,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        read_batch_size=256,
        shuffle_buffer_size=512,   # для predict не используется
        max_history_len=256,
        include_diagnostics=False,
        strict_validation=False,
    )
    data_module.setup("val" if split == "val" else "test")
    return data_module


def compute_val_ndcg(results: list[dict]) -> float | None:
    """NDCG@30 по собранным батчам; None, если таргетов нет (test)."""
    if not results or "target" not in results[0]:
        return None
    metric = FeedNDCGMetric(cutoff=30)
    for r in results:
        metric(r["scores"], r["target"], r["candidate_mask"])
    return float(metric.compute())


def resolve_output_path(args, split: str, lightning_model, ndcg: float | None) -> Path:
    loss_name = type(lightning_model.loss_fn).__name__.lower()   # hybridloss, flattenedbceloss, ...
    ts = datetime.now().strftime("%m%d-%H%M")
    name = f"preds_{split}_{ts}_{loss_name}"
    stamp = ndcg if ndcg is not None else args.ndcg_stamp
    if stamp is not None:
        name += f"_ndcg{round(stamp * 10**4)}"                   # 0.3196 -> ndcg3196
    path = Path(args.output_dir) / f"{name}.parquet"
    if path.exists():
        raise FileExistsError(f"Файл {path} уже существует — не перезаписываю.")
    return path


# ---------- Main ----------

def parse_args():
    parser = argparse.ArgumentParser(description="Инференс чекпоинта: preds на val/test")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", required=True, choices=["val", "test"])
    parser.add_argument("--competition_path", default="data/competition")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--output_dir", default="data/predictions")
    # Для test: проставить метрику лучшего val-прогона вручную (например, из summary)
    parser.add_argument("--ndcg_stamp", type=float, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    split = args.split

    lightning_model = load_model(args.checkpoint)
    data_module = build_data_module(args, split)
    dataloader = data_module.val_dataloader() if split == "val" else data_module.test_dataloader()

    trainer = pl_lightning.Trainer(
        accelerator="cuda",
        devices=1,
        precision="bf16-mixed",
        logger=False,
        enable_progress_bar=True,
    )
    results = trainer.predict(model=lightning_model, dataloaders=dataloader)

    submission = SubmissionBuilder()
    for r in results:
        submission.add_batch(r)
    df = submission.to_frame()

    ndcg = compute_val_ndcg(results) if split == "val" else None
    out_path = resolve_output_path(args, split, lightning_model, ndcg)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out_path, compression="zstd")

    print(f"Готово: {out_path} | строк: {df.height} | лент: {df['feed_id'].n_unique()}")
    if ndcg is not None:
        print(f"val_ndcg@30 = {ndcg:.4f}")


if __name__ == "__main__":
    main()

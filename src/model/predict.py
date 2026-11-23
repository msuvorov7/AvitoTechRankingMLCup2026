import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytorch_lightning as plt
import torch

from src.features.data_module import RankingDataModule
from src.model.lightning_module import RankingLightningModule
from src.model.transformer import RankingTransformerModel


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Инференс и сборка submission.parquet")
    parser.add_argument("--checkpoint", required=True, type=str, help="Путь к файлу .ckpt")
    parser.add_argument("--competition_path", default="data/competition", type=str)
    parser.add_argument("--batch_size", default=128, type=int)
    parser.add_argument("--output", default="submission.parquet", type=str)
    args = parser.parse_args()

    out_path = Path(args.output)
    if out_path.exists():
        raise FileExistsError(f"Файл {out_path} уже существует!")

    logger.info("Инициализация DataModule (Test Split)...")
    # Используем тот же DataModule, но нам нужен только test_dataloader
    data_module = RankingDataModule(
        competition_path=args.competition_path,
        batch_size=args.batch_size,
        num_workers=0,
        read_batch_size=256,
        shuffle_buffer_size=512, # Для test игнорируется
        max_history_len=256,
        include_diagnostics=False, # На тесте нет pos
        strict_validation=False,   # Отключаем паранойю на тесте
    )
    # Инициализируем датасеты (создаст test_dataset)
    data_module.setup("test")

    logger.info(f"Загрузка модели из {args.checkpoint}...")
    # Инициализируем архитектуру (должна совпадать с той, что была при обучении)
    baseline_model = RankingTransformerModel()
    
    # Загружаем веса из чекпоинта
    lightning_model = RankingLightningModule.load_from_checkpoint(
        args.checkpoint,
        model=baseline_model,
        map_location="mps" if torch.backends.mps.is_available() else "cpu"
    )
    lightning_model.eval()

    # Настраиваем Trainer только для predict
    trainer = plt.Trainer(
        accelerator="mps" if torch.backends.mps.is_available() else "cpu",
        devices=1,
        precision="16-mixed", # Оставляем как на трейне для скорости
        logger=False,
        enable_progress_bar=True,
    )

    logger.info("Запуск инференса...")
    # trainer.predict возвращает список того, что отдал predict_step
    predictions = trainer.predict(
        model=lightning_model,
        dataloaders=data_module.test_dataloader()
    )

    logger.info("Сборка результатов в формат submission...")
    
    all_feed_ids = []
    all_item_ids = []
    all_scores = []

    # Разворачиваем (flatten) батчи
    for batch_result in predictions:
        # scores: [B, M_max]
        # mask: [B, M_max]
        # feed_id: [B]
        # candidate_item_id: [B, M_max]
        
        scores = batch_result["scores"].float().cpu().numpy()
        mask = batch_result["candidate_mask"].cpu().numpy()
        feed_ids = batch_result["feed_id"].cpu().numpy()
        item_ids = batch_result["candidate_item_id"].cpu().numpy()

        batch_size = scores.shape[0]

        for i in range(batch_size):
            # Извлекаем только валидных кандидатов (без паддинга)
            valid_mask = mask[i]
            
            valid_scores = scores[i][valid_mask]
            valid_items = item_ids[i][valid_mask]
            
            # Повторяем feed_id для каждого валидного кандидата
            valid_feeds = np.full(len(valid_scores), feed_ids[i], dtype=np.int32)

            all_feed_ids.append(valid_feeds)
            all_item_ids.append(valid_items)
            all_scores.append(valid_scores)

    # Конкатенируем все списки в единые 1D массивы
    logger.info("Конкатенация массивов...")
    final_feed_ids = np.concatenate(all_feed_ids)
    final_item_ids = np.concatenate(all_item_ids)
    final_scores = np.concatenate(all_scores)

    logger.info("Сохранение в Parquet...")
    # Создаем Polars DataFrame и сохраняем
    submission_df = pl.DataFrame({
        "feed_id": final_feed_ids,
        "item_id": final_item_ids,
        "score": final_scores
    })

    # Сортировка не обязательна по условиям, но хороший тон
    # submission_df = submission_df.sort(["feed_id", "score"], descending=[False, True])

    submission_df.write_parquet(out_path, compression="zstd")
    
    logger.info(f"Готово! Сохранено {submission_df.height} строк в {out_path}")


if __name__ == '__main__':
    main()
from __future__ import annotations

from pathlib import Path
from typing import Optional

from torch.utils.data import DataLoader
import pytorch_lightning as plt

from src.features.dataset import RankingFeedDataset, collate_feeds


class RankingDataModule(plt.LightningDataModule):
    """
    Lightning DataModule для RankingFeedDataset.

    Один элемент Dataset — одна целая feed-лента.
    Padding выполняется внутри collate_feeds.
    """

    def __init__(
        self,
        competition_path: str | Path = "data/competition",
        batch_size: int = 16,
        num_workers: int = 0,
        read_batch_size: int = 256,
        shuffle_buffer_size: int = 512,
        max_history_len: int = 256,
        seed: int = 42,
        pin_memory: bool = False,
        persistent_workers: bool = False,
        prefetch_factor: Optional[int] = None,
        drop_last: bool = False,
        include_diagnostics: bool = True,
        strict_validation: bool = True,
    ):
        super().__init__()

        self.competition_path = Path(competition_path)

        self.batch_size = batch_size
        self.num_workers = num_workers
        self.read_batch_size = read_batch_size
        self.shuffle_buffer_size = shuffle_buffer_size
        self.max_history_len = max_history_len
        self.seed = seed

        self.pin_memory = pin_memory
        self.persistent_workers = persistent_workers
        self.prefetch_factor = prefetch_factor
        self.drop_last = drop_last

        self.include_diagnostics = include_diagnostics
        self.strict_validation = strict_validation

        self.current_epoch = 0

        self.train_dataset: Optional[RankingFeedDataset] = None
        self.val_dataset: Optional[RankingFeedDataset] = None
        self.test_dataset: Optional[RankingFeedDataset] = None

    def _get_split_paths(
        self,
        split: str,
    ) -> tuple[list[str], Path, Path]:
        """
        Возвращает:
            parquet-файлы,
            путь к data.memmap,
            путь к data.meta.
        """
        split_path = self.competition_path / split

        impressions_path = split_path / "impressions"
        embeddings_dir = split_path / "item_embeddings"

        files = sorted(
            str(path)
            for path in impressions_path.glob("part-*.parquet")
        )

        if not files:
            raise FileNotFoundError(
                f"Parquet-файлы не найдены: {impressions_path}"
            )

        embeddings_path = embeddings_dir / "data.memmap"
        embeddings_meta_path = embeddings_dir / "data.meta"

        if not embeddings_path.exists():
            raise FileNotFoundError(
                f"Файл эмбеддингов не найден: {embeddings_path}"
            )

        if not embeddings_meta_path.exists():
            raise FileNotFoundError(
                f"Метаданные эмбеддингов не найдены: "
                f"{embeddings_meta_path}"
            )

        return (
            files,
            embeddings_path,
            embeddings_meta_path,
        )

    def _create_dataset(
        self,
        split: str,
        shuffle: bool,
        include_diagnostics: bool,
    ) -> RankingFeedDataset:
        """
        Создаёт RankingFeedDataset для одного split.
        """
        (
            files,
            embeddings_path,
            embeddings_meta_path,
        ) = self._get_split_paths(split)

        return RankingFeedDataset(
            files=files,
            embeddings_path=embeddings_path,
            embeddings_meta_path=embeddings_meta_path,
            split=split,
            read_batch_size=self.read_batch_size,
            shuffle_buffer_size=self.shuffle_buffer_size,
            max_history_len=self.max_history_len,
            seed=self.seed,
            shuffle=shuffle,
            include_diagnostics=include_diagnostics,
            strict_validation=self.strict_validation,
        )

    def setup(
        self,
        stage: Optional[str] = None,
    ) -> None:
        """
        Создаёт датасеты.

        Dataset создаётся только один раз, чтобы не открывать
        и не пересоздавать объекты при каждом вызове loader-а.
        """
        if stage in (None, "fit"):
            if self.train_dataset is None:
                self.train_dataset = self._create_dataset(
                    split="train",
                    shuffle=True,
                    include_diagnostics=self.include_diagnostics,
                )

            if self.val_dataset is None:
                self.val_dataset = self._create_dataset(
                    split="val",
                    shuffle=False,
                    include_diagnostics=False,
                )

        if stage in (None, "validate"):
            if self.val_dataset is None:
                self.val_dataset = self._create_dataset(
                    split="val",
                    shuffle=False,
                    include_diagnostics=False,
                )

        if stage in (None, "test", "predict"):
            if self.test_dataset is None:
                self.test_dataset = self._create_dataset(
                    split="test",
                    shuffle=False,
                    include_diagnostics=False,
                )

    def set_epoch(self, epoch: int) -> None:
        """
        Устанавливает эпоху для train shuffle.

        Вызывать перед началом новой эпохи, если обучение
        запускается вручную.
        """
        if epoch < 0:
            raise ValueError("epoch должен быть >= 0")

        self.current_epoch = epoch

        if self.train_dataset is not None:
            self.train_dataset.set_epoch(epoch)

        if self.val_dataset is not None:
            self.val_dataset.set_epoch(epoch)

        if self.test_dataset is not None:
            self.test_dataset.set_epoch(epoch)

    def _dataloader_kwargs(self) -> dict:
        """
        Общие параметры DataLoader.

        Для IterableDataset параметр shuffle не передаём.
        """
        kwargs = {
            "batch_size": self.batch_size,
            "collate_fn": collate_feeds,
            "num_workers": self.num_workers,
            "pin_memory": self.pin_memory,
            "drop_last": self.drop_last,
        }

        if self.num_workers > 0:
            kwargs["persistent_workers"] = self.persistent_workers

            if self.prefetch_factor is not None:
                kwargs["prefetch_factor"] = self.prefetch_factor

        return kwargs

    def train_dataloader(self) -> DataLoader:
        if self.train_dataset is None:
            self.setup("fit")
            
        # Если у нас есть доступ к trainer (PL инжектит его в DataModule)
        if hasattr(self, "trainer") and self.trainer is not None:
            self.current_epoch = self.trainer.current_epoch
            
        self.train_dataset.set_epoch(self.current_epoch)
        return DataLoader(self.train_dataset, **self._dataloader_kwargs())

    def val_dataloader(self) -> DataLoader:
        """
        DataLoader для validation.

        Порядок файлов и лент фиксированный.
        """
        if self.val_dataset is None:
            self.setup("validate")

        return DataLoader(
            self.val_dataset,
            **self._dataloader_kwargs(),
        )

    def test_dataloader(self) -> DataLoader:
        """
        DataLoader для test.
        """
        if self.test_dataset is None:
            self.setup("test")

        return DataLoader(
            self.test_dataset,
            **self._dataloader_kwargs(),
        )

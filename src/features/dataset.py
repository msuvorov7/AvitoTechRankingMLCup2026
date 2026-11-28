from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import polars as pl
import pyarrow.parquet as pq
import torch
from torch.utils.data import IterableDataset, get_worker_info

from torch.nn.utils.rnn import pad_sequence


CANDIDATE_COLUMNS = [
    "category_id",
    "f1",
    "f2",
    "f3",
    "f4",
    "f5",
    "item_id__embedding_idx",
    "item_id",
]

HISTORY_COLUMNS = [
    "history__item_id",
    "history__category_id",
    "history__event_type",
    "history__event_source",
    "history__item_id__embedding_idx",
]


class RankingFeedDataset(IterableDataset):
    """
    Потоковый датасет для ranking-задачи.

    Один элемент датасета = одна целая лента feed_id без padding.

    Padding выполняется отдельно в collate_fn, после проверки этого класса.

    Dataset отвечает за:
    - чтение Parquet-батчами;
    - шардирование файлов между rank/worker;
    - shuffle лент в train;
    - чтение item-эмбеддингов из memmap;
    - обработку missing embeddings;
    - проверку согласованности массивов;
    - преобразование одной ленты в torch.Tensor.
    """

    def __init__(
        self,
        files: list[str | Path],
        embeddings_path: str | Path,
        embeddings_meta_path: str | Path,
        split: str,
        read_batch_size: int = 256,
        shuffle_buffer_size: int = 512,
        max_history_len: int = 256,
        seed: int = 42,
        rank: int = 0,
        world_size: int = 1,
        shuffle: bool | None = None,
        include_diagnostics: bool = False,
        strict_validation: bool = True,
    ):
        super().__init__()

        self.files = [str(Path(file)) for file in files]
        self.files = sorted(self.files)

        self.embeddings_path = str(embeddings_path)
        self.embeddings_meta_path = str(embeddings_meta_path)

        self.split = split
        self.read_batch_size = read_batch_size
        self.shuffle_buffer_size = shuffle_buffer_size
        self.max_history_len = max_history_len

        self.seed = seed
        self.rank = rank
        self.world_size = world_size

        self.shuffle = split == "train" if shuffle is None else shuffle
        self.include_diagnostics = include_diagnostics
        self.strict_validation = strict_validation

        self.epoch = 0

        self.embedding_shape, self.embedding_dtype = (
            self._read_embeddings_meta()
        )

    def set_epoch(self, epoch: int) -> None:
        """
        Устанавливает эпоху для воспроизводимого shuffle.

        Вызывать перед началом каждой новой эпохи.
        """
        if epoch < 0:
            raise ValueError("epoch должен быть >= 0")

        self.epoch = epoch

    def _read_embeddings_meta(self) -> tuple[tuple[int, int], np.dtype]:
        """
        Читает и проверяет data.meta.
        """
        meta_path = Path(self.embeddings_meta_path)

        if not meta_path.exists():
            raise FileNotFoundError(
                f"Файл метаданных эмбеддингов не найден: {meta_path}"
            )

        with meta_path.open("r", encoding="utf-8") as file:
            meta = json.load(file)

        required_keys = {"dtype", "shape", "order"}
        missing_keys = required_keys - set(meta)

        if missing_keys:
            raise ValueError(
                f"В {meta_path} отсутствуют поля: {missing_keys}"
            )

        shape = tuple(meta["shape"])

        dtype = np.dtype(meta["dtype"])

        return (int(shape[0]), int(shape[1])), dtype

    def _get_rng(self, worker_id: int) -> random.Random:
        """
        Локальный детерминированный RNG.
        """
        rng_seed = (
            self.seed
            + self.epoch * 1_000_003
            + self.rank * 10_007
            + worker_id * 97
        )

        return random.Random(rng_seed)

    def _get_worker_files(
        self,
        worker_id: int,
        num_workers: int,
        rng: random.Random,
    ) -> list[str]:
        """
        Возвращает файлы текущего rank и worker.

        Сначала файлы распределяются между rank,
        затем локальные файлы распределяются между workers.
        """
        files = list(self.files)

        if self.shuffle:
            rng.shuffle(files)

        # Шардирование между DDP-процессами.
        rank_files = files[self.rank :: self.world_size]

        # Шардирование между DataLoader workers.
        worker_files = rank_files[worker_id :: num_workers]

        return worker_files

    def _open_embeddings(self) -> np.memmap:
        """
        Открывает memmap внутри текущего процесса/worker.
        """
        path = Path(self.embeddings_path)

        if not path.exists():
            raise FileNotFoundError(
                f"Файл эмбеддингов не найден: {path}"
            )

        return np.memmap(
            path,
            mode="r",
            dtype=self.embedding_dtype,
            shape=self.embedding_shape,
            order="C",
        )

    def _get_columns(self) -> list[str]:
        """
        Возвращает колонки, которые нужно читать из Parquet.
        """
        columns = [
            "feed_id",
            "timestamp",
            "user_id",
            "user_embedding",
            *CANDIDATE_COLUMNS,
            *HISTORY_COLUMNS,
        ]

        if self.split in {"train", "val"}:
            columns.append("target")

        if self.include_diagnostics and self.split == "train":
            columns.append("pos")

        return columns

    def _stream_rows(
        self,
        files: list[str],
    ) -> Iterator[tuple[dict[str, Any], str, int]]:
        """
        Читает Parquet небольшими record batches.

        Возвращает:
            row,
            file_path,
            row_number
        """
        columns = self._get_columns()

        for file_path in files:
            parquet_file = pq.ParquetFile(file_path)

            for arrow_batch in parquet_file.iter_batches(
                batch_size=self.read_batch_size,
                columns=columns,
                use_threads=True,
            ):
                for row in pl.from_arrow(arrow_batch).iter_rows(named=True):
                    yield row

    def _shuffle_rows(
        self,
        rows: Iterator[tuple[dict[str, Any], str, int]],
        rng: random.Random,
    ) -> Iterator[tuple[dict[str, Any], str, int]]:
        """
        Ограниченный shuffle-buffer.

        В buffer хранятся сырые строки со списками,
        но item-эмбеддинги ещё не извлекаются.
        """
        buffer: list[tuple[dict[str, Any], str, int]] = []

        for row_info in rows:
            if len(buffer) < self.shuffle_buffer_size:
                buffer.append(row_info)
                continue

            index = rng.randrange(len(buffer))
            selected = buffer[index]
            buffer[index] = row_info

            yield selected

        while buffer:
            index = rng.randrange(len(buffer))
            yield buffer.pop(index)

    def _iter_feed_rows(
        self,
        files: list[str],
        rng: random.Random,
    ) -> Iterator[tuple[dict[str, Any], str, int]]:
        """
        Возвращает строки в нужном порядке.
        """
        rows = self._stream_rows(files)

        if self.shuffle:
            yield from self._shuffle_rows(rows, rng)
        else:
            yield from rows

    def _normalize_matrix(self, matrix: np.ndarray) -> np.ndarray:
        """
        Векторизованная L2-нормализация матрицы [N, 128] или вектора [128]
        """
        matrix = np.asarray(matrix, dtype=np.float32)
        # Считаем норму по последней оси (keepdims=True для broadcasting)
        norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
        # Защита от деления на ноль: если норма 0, делим на 1 (вектор останется нулевым)
        norms[norms == 0.0] = 1.0
        
        return matrix / norms

    def _lookup_embeddings(
        self, indices: list[int],
        embedding_table: np.memmap,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Извлекает и нормализует item-векторы.
        
        Возвращает:
            embeddings: [N, 128]
            present:    [N]
            nonzero:    [N]
        """
        indices = np.asarray(indices, dtype=np.int64)
        n_items = len(indices)

        # 1. Маски присутствия
        present = indices >= 0
        valid_idx = indices[present]

        # 2. Инициализируем выходную матрицу нулями
        embeddings = np.zeros((n_items, self.embedding_shape[1]), dtype=np.float32)

        if len(valid_idx) > 0:
            # 3. Достаем все валидные векторы одним махом и нормализуем
            raw_vectors = embedding_table[valid_idx]
            norm_vectors = self._normalize_matrix(raw_vectors)
            
            # 4. Кладем обратно на правильные позиции
            embeddings[present] = norm_vectors

        # 5. Маска ненулевых (если есть хотя бы один ненулевой элемент в векторе)
        nonzero = np.any(embeddings != 0.0, axis=-1)

        return (
            torch.from_numpy(embeddings),
            torch.from_numpy(present),
            torch.from_numpy(nonzero)
        )

    def _extract_tensors(
        self,
        row: dict[str, Any],
        embedding_table: np.memmap,
    ) -> dict[str, Any]:
        """
        Преобразует одну целую ленту в набор unpadded-тензоров.
        """

        candidate_len = len(row["item_id"])
        history_len = len(row["history__item_id"])

        user_embedding = self._normalize_matrix(row["user_embedding"])

        user_embedding_nonzero = bool(np.any(user_embedding != 0.0))

        candidate_numeric = np.column_stack(
            [
                np.asarray(row["f1"], dtype=np.float32),
                np.asarray(row["f2"], dtype=np.float32),
                np.asarray(row["f3"], dtype=np.float32),
                np.asarray(row["f4"], dtype=np.float32),
                np.asarray(row["f5"], dtype=np.float32),
            ]
        )

        candidate_category = torch.tensor(
            row["category_id"],
            dtype=torch.long,
        )

        history_category = torch.tensor(
            row["history__category_id"],
            dtype=torch.long,
        )

        history_event_type = torch.tensor(
            row["history__event_type"],
            dtype=torch.long,
        )

        history_event_source = torch.tensor(
            row["history__event_source"],
            dtype=torch.long,
        )

        candidate_embedding, candidate_present, candidate_nonzero = (
            self._lookup_embeddings(
                row["item_id__embedding_idx"],
                embedding_table,
            )
        )

        history_embedding, history_present, history_nonzero = (
            self._lookup_embeddings(
                row["history__item_id__embedding_idx"],
                embedding_table,
            )
        )

        features = {
            "user_embedding": torch.from_numpy(user_embedding),
            "user_embedding_nonzero": torch.tensor(
                user_embedding_nonzero,
                dtype=torch.bool,
            ),
            "candidate_numeric": torch.from_numpy(
                candidate_numeric
            ),
            "candidate_category": candidate_category,
            "candidate_embedding": candidate_embedding,
            "candidate_embedding_present": candidate_present,
            "candidate_embedding_nonzero": candidate_nonzero,
            "history_embedding": history_embedding,
            "history_category": history_category,
            "history_event_type": history_event_type,
            "history_event_source": history_event_source,
            "history_embedding_present": history_present,
            "history_embedding_nonzero": history_nonzero,
        }

        metadata = {
            "feed_id": int(row["feed_id"]),
            "user_id": int(row["user_id"]),
            "timestamp": int(row["timestamp"]),
            "candidate_item_id": torch.tensor(
                row["item_id"],
                dtype=torch.long,
            ),
            "candidate_length": candidate_len,
            "history_length": history_len,
        }

        if self.include_diagnostics:
            metadata["candidate_embedding_idx"] = torch.tensor(
                row["item_id__embedding_idx"],
                dtype=torch.long,
            )

            metadata["history_item_id"] = torch.tensor(
                row["history__item_id"],
                dtype=torch.long,
            )

            metadata["history_embedding_idx"] = torch.tensor(
                row["history__item_id__embedding_idx"],
                dtype=torch.long,
            )

            if self.split == "train" and "pos" in row:
                metadata["pos"] = torch.tensor(
                    row["pos"],
                    dtype=torch.long,
                )

        result = {
            "features": features,
            "metadata": metadata,
        }

        if self.split in {"train", "val"}:
            result["target"] = torch.tensor(
                row["target"],
                dtype=torch.float32,
            )

        return result

    def __iter__(self) -> Iterator[dict[str, Any]]:
        """
        Основной генератор датасета.
        """
        worker_info = get_worker_info()

        if worker_info is None:
            worker_id = 0
            num_workers = 1
        else:
            worker_id = worker_info.id
            num_workers = worker_info.num_workers

        rng = self._get_rng(worker_id)

        files_to_read = self._get_worker_files(
            worker_id=worker_id,
            num_workers=num_workers,
            rng=rng,
        )

        if not files_to_read:
            return

        embedding_table = self._open_embeddings()

        rows = self._iter_feed_rows(
            files=files_to_read,
            rng=rng,
        )

        for row in rows:
            yield self._extract_tensors(
                row=row,
                embedding_table=embedding_table,
            )


from typing import Any

import torch

CANDIDATE_FEATURE_KEYS = [
    "candidate_numeric",
    "candidate_category",
    "candidate_embedding",
    "candidate_embedding_present",
    "candidate_embedding_nonzero",
]

HISTORY_FEATURE_KEYS = [
    "history_embedding",
    "history_category",
    "history_event_type",
    "history_event_source",
    "history_embedding_present",
    "history_embedding_nonzero",
]

CANDIDATE_METADATA_KEYS = [
    "candidate_item_id",
    "candidate_embedding_idx",
    "pos",
]

HISTORY_METADATA_KEYS = [
    "history_item_id",
    "history_embedding_idx",
]


def _pad_tensor_sequence(
    values: list[torch.Tensor],
    max_length: int,
    pad_value: int | float | bool,
) -> torch.Tensor:
    """
    Padding последовательности по первой размерности.
    """
    if not values:
        raise ValueError("Получен пустой список тензоров")

    first = values[0]

    result_shape = (
        len(values),
        max_length,
        *first.shape[1:],
    )

    result = torch.full(
        result_shape,
        fill_value=pad_value,
        dtype=first.dtype,
    )

    for batch_idx, value in enumerate(values):
        length = value.shape[0]

        if length > max_length:
            raise ValueError(
                f"Длина элемента {length} больше max_length={max_length}"
            )

        result[batch_idx, :length] = value

    return result


def _pad_mask(
    lengths: torch.Tensor,
    max_length: int,
) -> torch.Tensor:
    """
    True — настоящий элемент, False — padding.
    """
    positions = torch.arange(max_length).unsqueeze(0)

    return positions < lengths.unsqueeze(1)


def collate_feeds(
    batch: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Собирает batch целых лент.

    На входе:
        batch[i]["features"]  — unpadded-тензоры одной ленты
        batch[i]["target"]    — target одной ленты
        batch[i]["metadata"]  — служебные данные

    На выходе:
        features:
            candidate_*: [B, M_max, ...]
            history_*:   [B, H_max, ...]
            user_*:      [B, ...]

        labels:
            target: [B, M_max]

        masks:
            candidate_mask: [B, M_max]
            history_mask:   [B, H_max]

        metadata:
            padded ID/diagnostic tensors и длины.
    """
    if not batch:
        raise ValueError("Нельзя собрать batch из пустого списка")

    features_list = [sample["features"] for sample in batch]
    metadata_list = [sample["metadata"] for sample in batch]

    has_target = "target" in batch[0]

    if any(("target" in sample) != has_target for sample in batch):
        raise ValueError(
            "В одном batch смешаны samples с target и без target"
        )

    candidate_lengths = torch.tensor(
        [
            int(metadata["candidate_length"])
            for metadata in metadata_list
        ],
        dtype=torch.long,
    )

    history_lengths = torch.tensor(
        [
            int(metadata["history_length"])
            for metadata in metadata_list
        ],
        dtype=torch.long,
    )

    max_candidate_length = int(candidate_lengths.max())
    max_history_length = max(
        1,
        int(history_lengths.max()),
    )

    # ── Features ─────────────────────────────────────────────────

    features: dict[str, torch.Tensor] = {}

    # User-level признаки имеют одинаковую форму во всех samples.
    features["user_embedding"] = torch.stack(
        [
            item["user_embedding"]
            for item in features_list
        ],
        dim=0,
    )

    features["user_embedding_nonzero"] = torch.stack(
        [
            item["user_embedding_nonzero"]
            for item in features_list
        ],
        dim=0,
    )

    # Candidate-level признаки.
    candidate_pad_values = {
        "candidate_numeric": 0.0,
        "candidate_category": 54,
        "candidate_embedding": 0.0,
        "candidate_embedding_present": False,
        "candidate_embedding_nonzero": False,
    }

    for key in CANDIDATE_FEATURE_KEYS:
        features[key] = _pad_tensor_sequence(
            values=[item[key] for item in features_list],
            max_length=max_candidate_length,
            pad_value=candidate_pad_values[key],
        )

    # History-level признаки.
    history_pad_values = {
        "history_embedding": 0.0,
        "history_category": 54,
        "history_event_type": 11,
        "history_event_source": 31,
        "history_embedding_present": False,
        "history_embedding_nonzero": False,
    }

    for key in HISTORY_FEATURE_KEYS:
        features[key] = _pad_tensor_sequence(
            values=[item[key] for item in features_list],
            max_length=max_history_length,
            pad_value=history_pad_values[key],
        )

    features["candidate_mask"] = _pad_mask(
        lengths=candidate_lengths,
        max_length=max_candidate_length,
    )

    features["history_mask"] = _pad_mask(
        lengths=history_lengths,
        max_length=max_history_length,
    )

    # ── Labels ────────────────────────────────────────────────────

    result: dict[str, Any] = {
        "features": features,
    }

    if has_target:
        target_values = [
            sample["target"]
            for sample in batch
        ]
    
        result["target"] = _pad_tensor_sequence(
            values=target_values,
            max_length=max_candidate_length,
            pad_value=0.0,
        )

    # ── Metadata ──────────────────────────────────────────────────

    metadata: dict[str, Any] = {
        "feed_id": torch.tensor(
            [
                int(item["feed_id"])
                for item in metadata_list
            ],
            dtype=torch.long,
        ),
        "user_id": torch.tensor(
            [
                int(item["user_id"])
                for item in metadata_list
            ],
            dtype=torch.long,
        ),
        "timestamp": torch.tensor(
            [
                int(item["timestamp"])
                for item in metadata_list
            ],
            dtype=torch.long,
        ),
        "candidate_length": candidate_lengths,
        "history_length": history_lengths,
    }

    candidate_metadata_pad_values = {
        "candidate_item_id": 0,
        "candidate_embedding_idx": -1,
        "pos": -1,
    }

    for key in CANDIDATE_METADATA_KEYS:
        if all(key in item for item in metadata_list):
            metadata[key] = _pad_tensor_sequence(
                values=[item[key] for item in metadata_list],
                max_length=max_candidate_length,
                pad_value=candidate_metadata_pad_values[key],
            )

    history_metadata_pad_values = {
        "history_item_id": 0,
        "history_embedding_idx": -1,
    }

    for key in HISTORY_METADATA_KEYS:
        if all(key in item for item in metadata_list):
            metadata[key] = _pad_tensor_sequence(
                values=[item[key] for item in metadata_list],
                max_length=max_history_length,
                pad_value=history_metadata_pad_values[key],
            )

    result["metadata"] = metadata

    return result
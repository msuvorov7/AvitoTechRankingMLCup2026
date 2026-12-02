"""
Rank-усреднение N сабмитов.

Использование:
    python ensemble.py --inputs submit_1.parquet submit_2.parquet [submit_3.parquet ...] -o submit_ens.parquet

Формат входа/выхода: колонки feed_id (int32), item_id (int32), score (float32).
Итоговый score = -(средний ранг внутри ленты): чем больше, тем лучше.
"""

import argparse

import pandas as pd


def load_submission(path: str) -> pd.DataFrame:
    if path.endswith(".parquet"):
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path)
    cols = {"feed_id", "item_id", "score"}
    if not cols.issubset(df.columns):
        raise ValueError(f"{path}: нет колонок {cols}, есть {set(df.columns)}")
    return df[["feed_id", "item_id", "score"]]


def rank_per_feed(scores: pd.Series, feed_ids: pd.Series) -> pd.Series:
    """Ранг внутри ленты: 1 = лучший скор. Средние ранги при tie'ах."""
    return scores.groupby(feed_ids).rank(method="average", ascending=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True, help="2+ файлов сабмитов в одинаковом формате")
    parser.add_argument("-o", "--output", default="submit_ensemble.parquet")
    args = parser.parse_args()

    if len(args.inputs) < 2:
        parser.error("Нужно минимум 2 файла — усреднять нечего")

    # --- Загрузка и проверки согласованности ---
    frames, names = [], []
    for i, path in enumerate(args.inputs):
        df = load_submission(path)
        if df.duplicated(["feed_id", "item_id"]).any():
            raise ValueError(f"Сабмит {path}: дубликаты пар (feed_id, item_id)")
        frames.append(df.rename(columns={"score": f"score_{i}"}))
        names.append(path)

    # Inner-join всех сабмитов по (feed_id, item_id)
    merged = frames[0]
    for f in frames[1:]:
        merged = merged.merge(f, on=["feed_id", "item_id"], how="inner", validate="one_to_one")

    dropped = [len(f) - len(merged) for f in frames]
    if any(dropped):
        print(f"WARNING: потеряно строк по файлам: {dropped} "
              f"(пары, отсутствующие в одном из сабмитов)")
    if len(merged) == 0:
        raise ValueError("После слияния не осталось строк — проверьте feed_id/item_id")

    # --- Rank-усреднение по всем моделям сразу ---
    feed_ids = merged["feed_id"]
    rank_cols = []
    for i, name in enumerate(names):
        col = f"rank_{i}"
        merged[col] = rank_per_feed(merged[f"score_{i}"], feed_ids)
        rank_cols.append(col)
    merged["score"] = -merged[rank_cols].mean(axis=1)   # больше = лучше

    per_feed = merged.groupby("feed_id").size()
    print(f"Моделей: {len(names)}, лент: {merged['feed_id'].nunique()}, "
          f"строк: {len(merged)}, кандидатов на ленту: "
          f"min={per_feed.min()}, max={per_feed.max()}")

    out = merged[["feed_id", "item_id", "score"]].astype(
        {"feed_id": "int32", "item_id": "int32", "score": "float32"}
    )
    out.to_parquet(args.output, index=False)
    print(f"Сохранено: {args.output}")


if __name__ == "__main__":
    main()

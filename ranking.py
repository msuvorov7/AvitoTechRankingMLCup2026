"""
Rank-усреднение двух сабмитов.

Использование:
    python ensemble.py --a submit_lambda.parquet --b submit_bce.parquet -o submit_ens.parquet

Формат входа/выхода: колонки feed_id (int32), item_id (int32), score (float32).
Итоговый score = -(средний ранг внутри ленты): чем больше, тем лучше.
"""

import argparse

import numpy as np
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
    parser.add_argument("--a", required=True, help="первый сабмит")
    parser.add_argument("--b", required=True, help="второй сабмит")
    parser.add_argument("-o", "--output", default="submit_ensemble.parquet")
    args = parser.parse_args()

    a = load_submission(args.a).rename(columns={"score": "score_a"})
    b = load_submission(args.b).rename(columns={"score": "score_b"})

    # --- Проверки согласованности ---
    for name, df in [("A", a), ("B", b)]:
        if df.duplicated(["feed_id", "item_id"]).any():
            raise ValueError(f"Сабмит {name}: дубликаты пар (feed_id, item_id)")

    # Внутреннее слияние: пары, предсказанные обеими моделями
    merged = a.merge(b, on=["feed_id", "item_id"], how="inner", validate="one_to_one")

    n_dropped_a, n_dropped_b = len(a) - len(merged), len(b) - len(merged)
    if n_dropped_a or n_dropped_b:
        print(f"WARNING: потеряно строк: из A {n_dropped_a}, из B {n_dropped_b} "
              f"(пары, отсутствующие в одном из сабмитов)")
    if len(merged) == 0:
        raise ValueError("После слияния не осталось строк — проверьте feed_id/item_id")

    # --- Rank-усреднение ---
    feed_ids = merged["feed_id"]
    merged["rank_a"] = rank_per_feed(merged["score_a"], feed_ids)
    merged["rank_b"] = rank_per_feed(merged["score_b"], feed_ids)
    merged["score"] = -(merged["rank_a"] + merged["rank_b"]) / 2.0   # больше = лучше

    # --- Сани ---
    per_feed = merged.groupby("feed_id").size()
    print(f"Лент: {merged['feed_id'].nunique()}, строк: {len(merged)}, "
          f"кандидатов на ленту: min={per_feed.min()}, max={per_feed.max()}")

    out = merged[["feed_id", "item_id", "score"]].astype(
        {"feed_id": "int32", "item_id": "int32", "score": "float32"}
    )
    out.to_parquet(args.output, index=False)
    print(f"Сохранено: {args.output}")


if __name__ == "__main__":
    main()

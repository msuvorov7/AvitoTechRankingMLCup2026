"""
Структурный анализ ансамбля по сабмитам: корреляции, leave-one-out, фьюжн-варианты.
Вход: одиночные сабмиты членов (как отправляли на public).
"""
import itertools
import numpy as np
import pandas as pd

PATHS = [
    "data/predictions/preds_test_1203-1639_hybridloss_ndcg3203.parquet",
    "data/predictions/preds_test_1204-0945_hybridloss_ndcg3219.parquet",
    "data/predictions/preds_test_1204-2155_hybridloss_ndcg3223.parquet",
    "data/predictions/preds_test_1207-0637_hybridloss_ndcg3243.parquet",
    "data/predictions/sol15.parquet",
    "data/predictions/sol6.parquet",
    "data/predictions/sol12.parquet",
    "data/predictions/sol14.parquet",
]
TOPK = 30

# --- Загрузка и выравнивание (как в ensemble.py) ---
frames = []
for i, p in enumerate(PATHS):
    df = pd.read_parquet(p)[["feed_id", "item_id", "score"]].rename(columns={"score": f"s{i}"})
    frames.append(df)

m = frames[0]
for f in frames[1:]:
    m = m.merge(f, on=["feed_id", "item_id"], how="inner", validate="one_to_one")

n = len(frames)
rank_cols = []
for i in range(n):
    c = f"r{i}"
    m[c] = m.groupby("feed_id")[f"s{i}"].rank(method="average", ascending=False)
    rank_cols.append(c)

# ==========================================
# 1. ПОПАРНЫЕ КОРРЕЛЯЦИИ (по рангам внутри лент)
# ==========================================
# Ранги уже посчитаны per-feed, корреляция по всем строкам =
# средневзвешенная по размеру лент ранговая корреляция.
corr = m[rank_cols].corr(method="spearman")
print("=== Pairwise Spearman (по рангам) ===")
print(corr.round(3))

# ==========================================
# 2. LEAVE-ONE-OUT: кто реально держит ансамбль
# ==========================================
print("\n=== Leave-one-out влияние членов ===")
ens_full = -m[rank_cols].mean(axis=1)
top_full = ens_full.groupby(m["feed_id"]).rank(method="first", ascending=False) <= TOPK

for i in range(n):
    cols_wo = [c for j, c in enumerate(rank_cols) if j != i]
    ens_wo = -m[cols_wo].mean(axis=1)
    top_wo = ens_wo.groupby(m["feed_id"]).rank(method="first", ascending=False) <= TOPK
    churn = (top_full != top_wo).mean()                       # доля слотов top-30, изменившихся без члена
    tau = ens_full.corr(ens_wo, method="spearman")            # глобальная согласованность ранжирований
    print(f"member {i}: top-{TOPK} churn = {churn:.4f}, corr(с ансамблем без него) = {tau:.4f}")

# ==========================================
# 3. ФЬЮЖН-ВАРИАНТЫ: меняют ли они вообще топ-30?
# ==========================================
print("\n=== Альтернативные фьюжны vs линейный rank-mean ===")
R = m[rank_cols]
ens_linear = -R.mean(axis=1)
top_linear = ens_linear.groupby(m["feed_id"]).rank(method="first", ascending=False) <= TOPK

for k in [5, 10, 20, 60]:
    rrf = (1.0 / (k + R)).mean(axis=1)
    top_rrf = rrf.groupby(m["feed_id"]).rank(method="first", ascending=False) <= TOPK
    diff = (top_linear != top_rrf).mean()
    print(f"RRF k={k}: top-{TOPK} отличается на {diff:.4f} слотов")

# Взвешенный вариант: занижение пары близнецов (индексы подставьте после п.1)
# w = np.ones(n); w[3] = 0.5; w[4] = 0.5   # например, conformer-пара
# ens_w = -(R * w).sum(axis=1) / w.sum()
# ... аналогичный churn-подсчет против ens_full

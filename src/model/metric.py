import torch
from torchmetrics import Metric
from typing import Optional


class FeedNDCGMetric(Metric):
    """
    Macro-NDCG по лентам, совместимый с torchmetrics.
    Полностью векторизованная реализация, эквивалентная официальному скрипту.
    """
    # Сообщаем torchmetrics, что состояние метрики накапливается
    full_state_update = False

    def __init__(self, cutoff: Optional[int] = None, **kwargs):
        super().__init__(**kwargs)

        if cutoff is not None and cutoff <= 0:
            raise ValueError("cutoff должен быть положительным или None")

        self.cutoff = cutoff

        # Используем add_state для корректной работы в DDP (даже если пока 1 GPU)
        self.add_state("sum_ndcg", default=torch.tensor(0.0, dtype=torch.float32), dist_reduce_fx="sum")
        self.add_state("n_feeds", default=torch.tensor(0, dtype=torch.long), dist_reduce_fx="sum")

    def update(
        self,
        scores: torch.Tensor,
        target: torch.Tensor,
        candidate_mask: torch.Tensor,
    ) -> None:
        if scores.shape != target.shape or scores.shape != candidate_mask.shape:
            raise ValueError("Формы scores, target и candidate_mask должны совпадать")
        if scores.ndim != 2:
            raise ValueError("Ожидалась форма [B, M]")

        scores = scores.detach()
        target = target.detach().to(dtype=torch.float32)
        candidate_mask = candidate_mask.detach()
        
        batch_size, max_len = scores.shape
        
        # 1. Защита от паддинга: уводим скоры паддинга на дно (-inf)
        scores = scores.masked_fill(~candidate_mask, float('-inf'))
        
        # 2. Pessimistic ties: вычитаем микро-штраф за таргет.
        # Если скоры равны, кандидат с target=1 станет чуть меньше и окажется НИЖЕ кандидата с target=0.
        eps = 1e-6
        adjusted_scores = scores - target * eps
        
        # 3. Ранжируем таргеты
        order = torch.argsort(adjusted_scores, dim=1, descending=True)
        ranked_target = torch.gather(target, dim=1, index=order)
        
        # 4. Формируем идеальный таргет (все единицы сверху)
        ideal_target = torch.sort(target, dim=1, descending=True).values
        
        # 5. Применяем cutoff
        if self.cutoff is not None:
            ranked_target = ranked_target[:, :self.cutoff]
            ideal_target = ideal_target[:, :self.cutoff]
            eval_len = min(self.cutoff, max_len)
        else:
            eval_len = max_len
            
        # 6. Считаем дисконты (1 / log2(rank + 2))
        positions = torch.arange(eval_len, device=scores.device, dtype=torch.float32)
        discounts = 1.0 / torch.log2(positions + 2.0) # Эквивалентно np.log2(np.arange() + 2)
        discounts = discounts.unsqueeze(0) # [1, eval_len]
        
        # 7. Вычисляем DCG и IDCG
        dcg = (ranked_target * discounts).sum(dim=1)
        idcg = (ideal_target * discounts).sum(dim=1)
        
        # 8. Обработка лент без позитивов
        n_positive = target.sum(dim=1)
        ndcg = torch.zeros_like(dcg)
        
        no_pos_mask = (n_positive == 0)
        ndcg[no_pos_mask] = 1.0 # По правилам соревнования
        
        valid_mask = (~no_pos_mask) & (idcg > 0)
        ndcg[valid_mask] = dcg[valid_mask] / idcg[valid_mask]
        
        # 9. Накапливаем состояние
        self.sum_ndcg += ndcg.sum().to(torch.float32)
        self.n_feeds += batch_size

    def compute(self) -> torch.Tensor:
        if self.n_feeds == 0:
            return torch.tensor(0.0, dtype=torch.float32, device=self.sum_ndcg.device)
        return (self.sum_ndcg / self.n_feeds).to(torch.float32)
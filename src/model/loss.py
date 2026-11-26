import torch
import torch.nn as nn
import torch.nn.functional as F


class FeedAveragedBCELoss(nn.Module):
    """
    BCEWithLogitsLoss с равным весом каждой ленты.

    - Сначала считается средний loss внутри каждой ленты.
    - Затем берется среднее по всем лентам в батче.
    - Padding исключается через candidate_mask.
    - Поддерживает pos_weight для борьбы с дисбалансом классов (positive_rate ~ 2.2%).
    """

    def __init__(self, pos_weight: float = 10.0):
        super().__init__()
        self.pos_weight = pos_weight

    def forward(
        self,
        scores: torch.Tensor,
        target: torch.Tensor,
        candidate_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            scores:         [B, M] - сырые логиты модели
            target:         [B, M] - бинарные метки (0.0 или 1.0)
            candidate_mask: [B, M] - True для реальных кандидатов, False для padding

        Returns:
            scalar loss
        """
        # 1. Приводим target к типу scores (обычно float32 или float16)
        target = target.to(dtype=scores.dtype)
        
        # 2. Подготавливаем тензор весов для позитивного класса
        pos_weight_t = torch.tensor(
            [self.pos_weight], 
            dtype=scores.dtype, 
            device=scores.device
        )

        # 3. Считаем поэлементный BCE лосс
        elementwise_loss = F.binary_cross_entropy_with_logits(
            scores,
            target,
            reduction="none",
            pos_weight=pos_weight_t
        )

        # 4. Обнуляем лосс на позициях паддинга
        elementwise_loss = elementwise_loss.masked_fill(~candidate_mask, 0.0)

        # 5. Считаем количество валидных кандидатов в каждой ленте
        valid_count = candidate_mask.sum(dim=1, dtype=scores.dtype)

        # 6. Усредняем лосс внутри каждой ленты. 
        # Добавляем 1e-6 для защиты от деления на 0 (OOM/Crash safe, без CPU sync)
        feed_loss = elementwise_loss.sum(dim=1) / (valid_count + 1e-6)

        # 7. Возвращаем среднее по батчу
        return feed_loss.mean()


class FlattenedBCELoss(nn.Module):
    """
    Классический BCE, усредненный по всем валидным кандидатам в батче.
    Эквивалентно официальному скрипту организаторов.
    """
    def __init__(self):
        super().__init__()

    def forward(
        self,
        scores: torch.Tensor,
        target: torch.Tensor,
        candidate_mask: torch.Tensor,
    ) -> torch.Tensor:
        
        # Выбираем только реальных кандидатов (вытягиваем в 1D тензоры)
        valid_scores = scores[candidate_mask]
        valid_target = target[candidate_mask].to(dtype=scores.dtype)
        
        if valid_scores.numel() == 0:
            return torch.tensor(0.0, device=scores.device, requires_grad=True)
            
        # Считаем стандартный средний BCE
        return F.binary_cross_entropy_with_logits(valid_scores, valid_target)


class ListNetLoss(nn.Module):
    """
    Listwise функция потерь. Оптимизирует весь список кандидатов целиком.
    Идеально коррелирует с метриками ранжирования (NDCG).
    """
    def __init__(self, temperature: float = 1.0):
        super().__init__()
        self.temperature = temperature

    def forward(self, scores: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        assert not torch.isnan(scores).any(), "NaN пришел прямо из модели!"
        # Оставляем только те ленты, где есть позитивы
        target_sum = target.sum(dim=1)
        valid_feeds = target_sum > 0
        
        if not valid_feeds.any():
            return torch.tensor(0.0, device=scores.device, requires_grad=True)
            
        scores_v = scores[valid_feeds] / self.temperature
        target_v = target[valid_feeds]
        mask_v = mask[valid_feeds]
        
        # 1. Нормализуем таргеты
        target_prob = target_v / target_sum[valid_feeds].unsqueeze(-1)
        
        # 2. Ручной, OOM-safe и Mask-aware Log-Softmax
        # Чтобы избежать переполнения (Overflow), вычитаем максимум (только по валидным!)
        # masked_fill здесь нужен только для поиска максимума, чтобы паддинг не стал максимумом
        max_scores = scores_v.masked_fill(~mask_v, float('-inf')).max(dim=1, keepdim=True).values
        
        # Вычитаем максимум
        shifted_scores = scores_v - max_scores
        
        # Считаем экспоненты (для паддинга принудительно ставим 0.0)
        exp_scores = torch.exp(shifted_scores).masked_fill(~mask_v, 0.0)
        
        # Сумма экспонент по ленте (паддинг не участвует, так как он 0.0)
        sum_exp = exp_scores.sum(dim=1, keepdim=True)
        
        # Защита от деления на ноль (хотя sum_exp всегда >= 1.0 из-за максимума)
        log_sum_exp = torch.log(sum_exp + 1e-8)
        
        # Финальный Log-Softmax (только для валидных элементов)
        log_probs = shifted_scores - log_sum_exp
        
        # 3. Считаем лосс
        elementwise_loss = target_prob * log_probs
        
        # Зануляем лосс на паддинге (теперь там нет -inf, там обычные числа, так что NaN не будет!)
        elementwise_loss = elementwise_loss.masked_fill(~mask_v, 0.0)
        
        # Суммируем по ленте и берем среднее
        loss = -elementwise_loss.sum(dim=1).mean()
        
        return loss
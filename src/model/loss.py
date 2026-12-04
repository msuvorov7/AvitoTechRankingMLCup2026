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
    """ListNet top-1 = CE(q, softmax(s/T)).
    - несколько позитивов: q = multi-hot / count
    - ноль позитивов: лента исключается
    - label smoothing: конечный оптимум -> нет дрейфа логитов/роста градиентов
    """
    def __init__(self, temperature: float = 2.0, smoothing: float = 0.1):
        super().__init__()
        assert smoothing >= 0.0
        self.T = temperature
        self.smoothing = smoothing

    def forward(self, scores, target, mask):
        scores = scores.masked_fill(~mask, -1e4) / self.T
        target = target.float()

        valid = (target.sum(1) > 0) & (mask.sum(1) > 0)
        if not valid.any():
            return scores.sum() * 0.0

        q = target[valid]
        q = q / q.sum(1, keepdim=True)
        # smoothing: q > 0 у всех -> конечный оптимум
        q = q * (1.0 - self.smoothing) + self.smoothing / q.size(1)

        log_p = F.log_softmax(scores[valid], dim=1)

        # CE-форма KL (энтропия H(q) — константа, на градиенты не влияет);
        # нормировка на элементы — масштаб градиента сопоставим с BCE-mean
        n_elem = mask[valid].sum()
        return F.kl_div(log_p, q, reduction="sum") / n_elem


class LambdaLoss(nn.Module):
    """Pairwise logistic loss, взвешенный ΔNDCG (LambdaRank / LambdaLoss-ECE)."""
    def __init__(self, temperature: float = 1.0, normalize: str = "pairs"):
        super().__init__()
        self.T = temperature
        self.normalize = normalize  # "pairs" | "sum" | "none"

    def forward(self, scores: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, M = scores.shape
        device = scores.device
        target = target.float()

        with torch.no_grad():
            # ранги (1-based) при текущих скорах
            order = scores.argsort(dim=1, descending=True)
            ranks = torch.empty_like(order)
            ranks.scatter_(1, order, torch.arange(1, M + 1, device=device).expand_as(order))
            disc = 1.0 / torch.log2(ranks.float() + 1.0)          # (B, M)

            # IDCG каждой ленты (идеальный порядок по таргетам)
            ideal = 1.0 / torch.log2(torch.arange(1, M + 1, device=device, dtype=torch.float32) + 1.0)
            idcg = (target.sort(dim=1, descending=True).values * ideal).sum(1).clamp_min(1e-6)  # (B,)

        # ΔNDCG-веса для всех пар (i, j)
        dg = (target.unsqueeze(2) - target.unsqueeze(1)).abs()     # |G_i − G_j|
        dp = (disc.unsqueeze(2) - disc.unsqueeze(1)).abs()         # |D(r_i) − D(r_j)|
        W = dg * dp / idcg.view(-1, 1, 1)                          # (B, M, M)

        # weighted pairwise logistic: для (позитив i, негатив j) хотим s_i > s_j
        diff = scores.unsqueeze(2) - scores.unsqueeze(1)           # s_i − s_j
        pair_loss = F.softplus(-diff / self.T)

        pos_neg = (target.unsqueeze(2) > target.unsqueeze(1)) \
                  & mask.unsqueeze(2) & mask.unsqueeze(1)          # только валидные pos-neg пары

        wsum = (W * pos_neg).sum(dim=(1, 2))
        loss_per_feed = (W * pair_loss * pos_neg).sum(dim=(1, 2))

        if self.normalize == "pairs":
            loss_per_feed = loss_per_feed / pos_neg.sum(dim=(1, 2)).clamp_min(1)
        elif self.normalize == "sum":
            loss_per_feed = loss_per_feed / wsum.clamp_min(1e-6)

        valid = (target.sum(1) > 0) & (mask.sum(1) > 0)
        if not valid.any():
            return scores.sum() * 0.0
        return loss_per_feed[valid].mean()


class MixedRankingLoss(nn.Module):
    """
    Комбинирует Pointwise (BCE) и Listwise (ListNet/Lambda) лоссы.
    alpha регулирует долю BCE (1.0 = только BCE, 0.0 = только Ranking).
    """
    def __init__(self, bce_loss_fn: nn.Module, rank_loss_fn: nn.Module, alpha: float = 0.5):
        super().__init__()
        self.bce_loss_fn = bce_loss_fn
        self.rank_loss_fn = rank_loss_fn
        self.alpha = alpha

    def forward(self, scores: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        loss_bce = self.bce_loss_fn(scores, target, mask)
        loss_rank = self.rank_loss_fn(scores, target, mask)
        
        # Логируем компоненты (опционально, если хочешь видеть их отдельно)
        # print(f"BCE: {loss_bce.item():.4f}, Rank: {loss_rank.item():.4f}")
        
        return self.alpha * loss_bce + (1.0 - self.alpha) * loss_rank


# class HybridLoss(nn.Module):
#     """alpha * FlattenedBCE + (1 - alpha) * ListNet.
#     BCE якорит масштаб скоров (конечный оптимум), ListNet добавляет listwise давление.
#     """
#     def __init__(self, alpha: float = 0.7, temperature: float = 2.0, smoothing: float = 0.1):
#         super().__init__()
#         self.alpha = alpha
#         self.bce = FlattenedBCELoss()
#         self.listnet = ListNetLoss(temperature=temperature, smoothing=smoothing)

#     def forward(self, scores, target, mask):
#         bce = self.bce(scores, target, mask)
#         ln = self.listnet(scores, target, mask)
#         return self.alpha * bce + (1.0 - self.alpha) * ln


class HybridLoss(nn.Module):
    """
    alpha * FlattenedBCE + listwise_weight * (1 - alpha) * listwise_loss.

    listwise_weight управляется извне (annealing): 1.0 в начале обучения,
    затухание к w_min в конце. BCE-якорь остаётся постоянным — конечный оптимум.
    """
    def __init__(
        self,
        alpha: float = 0.7,
        listwise: str = "listnet",          # "listnet" | "lambda"
        temperature: float = 2.0,
        smoothing: float = 0.1,
        listwise_weight: float = 1.0,
    ):
        super().__init__()
        self.alpha = alpha
        self.listwise_weight = listwise_weight
        self.bce = FlattenedBCELoss()
        if listwise == "listnet":
            self.listwise_fn = ListNetLoss(temperature=temperature, smoothing=smoothing)
        elif listwise == "lambda":
            # lambda не имеет smoothing; стабилизация только через якорь и затухание
            self.listwise_fn = LambdaLoss(temperature=temperature)
        else:
            raise ValueError(listwise)

    def forward(self, scores, target, candidate_mask):
        bce = self.bce(scores, target, candidate_mask)
        lw = self.listwise_fn(scores, target, candidate_mask)
        # компоненты — для логирования извне (тензоры, чтобы grad-граф не рвался)
        self.last_bce = bce.detach()
        self.last_listwise = lw.detach()
        return self.alpha * bce + self.listwise_weight * (1.0 - self.alpha) * lw


class UltimateRankingLoss(nn.Module):
    """
    Симбиоз ListNet (listwise, KL-форма) и LambdaLoss (pairwise, ΔNDCG-взвешенный).
    Без pointwise BCE: чистый listwise+pairwise член ансамбля, декоррелированный
    с BCE-семейством (члены 1-3).

    Контракт: scores, target: [B, M]; mask: [B, M], True = валидный кандидат.
    Маскирование, исключение лент без позитивов и нормировка — внутри компонентов.
    """
    def __init__(
        self,
        alpha_listnet: float = 0.5,        # вес ListNet; (1 - alpha) уходит в Lambda
        # --- ListNet ---
        temp_listnet: float = 2.0,         # дефолт вашего ListNetLoss
        smoothing: float = 0.1,
        # --- Lambda ---
        temp_lambda: float = 1.0,
        normalize_lambda: str = "pairs",   # "pairs" | "sum" | "none"
        # --- якорь ---
        l2_weight: float = 0.0,            # включать только при видимом дрейфе логитов
    ):
        super().__init__()
        self.alpha = alpha_listnet
        self.l2_weight = l2_weight
        self.listnet = ListNetLoss(temperature=temp_listnet, smoothing=smoothing)
        self.lambdaloss = LambdaLoss(temperature=temp_lambda, normalize=normalize_lambda)

    def forward(
        self,
        scores: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
        return_components: bool = False,   # для дебага баланса градиентов
    ):
        loss_listnet = self.listnet(scores, target, mask)
        loss_lambda = self.lambdaloss(scores, target, mask)

        total = self.alpha * loss_listnet + (1.0 - self.alpha) * loss_lambda

        if self.l2_weight > 0:
            total = total + self.l2_weight * (scores[mask] ** 2).mean()

        if return_components:
            return total, {"listnet": loss_listnet.detach(), "lambda": loss_lambda.detach()}
        return total

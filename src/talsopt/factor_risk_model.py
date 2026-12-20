"""Monthly factor risk model: market beta, 12 industries, the style scores, size and volatility.

Size, size cubed and stock-specific volatility are used for risk only, never as a signal: without
them an optimized long/short book looked much safer than it turned out to be.

Factor returns come from one cross-sectional regression per month. The covariance used on a date
only contains months that had ended before that date, so nothing looks ahead. Early months, with
little history, lean on a fixed starting guess.
"""

import numpy as np
from scipy import linalg

INDUSTRIES = 12
STYLE_NAMES = ("value", "momentum", "quality", "lowvol")
RISK_ONLY_NAMES = ("size", "size_cubed", "residual_vol")
WINDOW = 120  # months of factor returns kept
HALF_LIFE = 36.0
PRIOR_MONTHS = 24  # weight of the starting guess, in months of data
PRIOR_MARKET_VOL = 0.17
PRIOR_INDUSTRY_VOL = 0.07
PRIOR_STYLE_VOL = 0.03
PRIOR_SPECIFIC_RATIO = 0.9  # factor-model residual variance over market-model residual variance


def _over_members(values, members, winsor=3.0):
    sd = np.std(values[members])
    if sd <= 1e-12:
        return np.zeros(len(values))
    return np.clip((values - np.mean(values[members])) / sd, -winsor, winsor)


def risk_only_scores(data, t):
    """Size, size cubed and specific volatility of all stocks on a date, against the members."""
    members = data.member[t]
    size = _over_members(np.log(data.market_cap[t]), members)
    return np.column_stack(
        [
            size,
            _over_members(size**3, members),
            _over_members(np.log(data.idio_vol[t]), members),
        ]
    )


def style_scores(data, t, names=STYLE_NAMES, winsor=3.0):
    """Scores of all stocks on a date, standardized over the members. Blank means 0."""
    out = np.zeros((data.n, len(names)))
    members = data.member[t]
    for k, name in enumerate(names):
        raw = data.scores[t, :, data.signal_names.index(name)]
        known = members & np.isfinite(raw)
        if known.sum() < 2:
            continue
        clipped = np.clip(raw, -winsor, winsor)
        sd = np.std(clipped[known])
        if sd > 1e-12:
            z = (clipped - np.mean(clipped[known])) / sd
            out[:, k] = np.where(np.isfinite(raw), z, 0.0)
    return out


class FactorRiskModel:
    def __init__(self, data):
        self.data = data
        self.styles = tuple(n for n in STYLE_NAMES if n in data.signal_names)
        self.k = 1 + INDUSTRIES + len(self.styles) + len(RISK_ONLY_NAMES)
        self.factor_returns = np.full((data.T, self.k), np.nan)
        self._residual = np.zeros(data.T)
        self._specific = np.zeros(data.T)
        for s in range(data.T):
            self._regress(s)

    def exposures(self, t, assets):
        data = self.data
        dummies = np.eye(INDUSTRIES)[data.sector[t, assets]]
        return np.column_stack(
            [
                data.beta[t, assets],
                dummies,
                style_scores(data, t, self.styles)[assets],
                risk_only_scores(data, t)[assets],
            ]
        )

    def _regress(self, s):
        data = self.data
        use = np.flatnonzero(data.member[s] & data.tradeable[s] & data.has_return[s])
        if len(use) <= self.k:
            return
        raw = data.total_return[s, use] - data.cash_return[s]
        returns = np.clip(raw, *np.quantile(raw, [0.01, 0.99]))  # for the factor returns only
        weight = np.sqrt(data.market_cap[s, use])
        weight /= weight.sum()
        X = self.exposures(s, use)
        industry = X[:, 1 : 1 + INDUSTRIES]
        # The cap-weighted industry returns add to zero, so the market factor keeps the market.
        cap = data.market_cap[s, use] @ industry
        free = linalg.null_space(cap[None, :] / cap.sum())
        design = np.column_stack([X[:, 0], industry @ free, X[:, 1 + INDUSTRIES :]])
        root = np.sqrt(weight)
        coef = np.linalg.lstsq(design * root[:, None], returns * root, rcond=None)[0]
        self.factor_returns[s] = np.r_[
            coef[0], free @ coef[1 : 1 + free.shape[1]], coef[1 + free.shape[1] :]
        ]
        # Specific risk keeps the extreme returns, and counts small and large companies alike.
        residual = raw - design @ coef
        self._residual[s] = 12 * np.mean(residual**2)
        self._specific[s] = np.mean(data.idio_vol[s, use] ** 2)

    def prior(self):
        vol = np.r_[
            PRIOR_MARKET_VOL,
            np.full(INDUSTRIES, PRIOR_INDUSTRY_VOL),
            np.full(len(self.styles) + len(RISK_ONLY_NAMES), PRIOR_STYLE_VOL),
        ]
        return np.diag(vol**2)

    def covariance(self, t):
        """Annual factor covariance and specific-variance ratio known when trading on date t.

        Month s ends at the close of date s + 1, so only months s <= t - 2 are used.
        """
        end = max(0, t - 1)
        months = np.arange(max(0, end - WINDOW), end)
        months = months[np.isfinite(self.factor_returns[months]).all(axis=1)]
        prior = self.prior()
        if not len(months):
            return prior, PRIOR_SPECIFIC_RATIO
        weight = 0.5 ** ((months[-1] - months) / HALF_LIFE)
        weight /= weight.sum()
        returns = self.factor_returns[months]
        centred = returns - weight @ returns
        sample = 12 * (centred * weight[:, None]).T @ centred
        trust = len(months) / (len(months) + PRIOR_MONTHS)
        ratio = (weight @ self._residual[months]) / max(weight @ self._specific[months], 1e-12)
        ratio = trust * ratio + (1 - trust) * PRIOR_SPECIFIC_RATIO
        return trust * sample + (1 - trust) * prior, float(np.clip(ratio, 0.3, 1.5))

    def for_optimizer(self, t, assets):
        """Loadings and factor variances in the optimizer's diagonal form, plus specific risk.

        The covariance is rotated so that its factors are independent. Column 0 is the market
        beta with zero variance: the optimizer reads it for the beta limit only.
        """
        cov, ratio = self.covariance(t)
        values, vectors = np.linalg.eigh(cov)
        B = self.exposures(t, assets)
        X = np.column_stack([B[:, 0], B @ vectors])
        variances = np.r_[0.0, np.clip(values, 0.0, None)]
        specific = self.data.idio_vol[t, assets] * np.sqrt(ratio)
        return X, variances, specific

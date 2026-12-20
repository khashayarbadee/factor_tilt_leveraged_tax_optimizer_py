"""Language-neutral deterministic synthetic equity universe."""

import numpy as np

from .dates import days_from_iso, weekday_dates
from .rng import Xoshiro256ss
from .schema import Dataset, validate_dataset

PRESETS = {
    "tiny": (8, 2, 252),
    "small": (50, 5, 1260),
    "medium": (200, 10, 2520),
    "large": (500, 11, 2520),
}
NAMES = ["value", "momentum", "quality", "lowvol"]
PHI = np.array([0.97, 0.80, 0.97, 0.95])


def generate(preset="small", seed=42, ic_true=0.05):
    if preset not in PRESETS or not 0 <= seed < 2**64 or not np.isfinite(ic_true):
        raise ValueError("Invalid preset, seed, or IC")
    n, S, T = PRESETS[preset]
    rng = Xoshiro256ss(seed)
    normal = lambda count: np.array([rng.normal() for _ in range(count)])
    uniform = lambda count: np.array([rng.uniform() for _ in range(count)])
    sector = np.arange(n) % S
    beta = np.clip(1 + 0.2 * normal(n), 0.5, 1.5)
    idio = 0.25 * np.exp(0.3 * normal(n))
    previous = 100 * np.exp(0.3 * normal(n))
    shares = 1e7 * np.exp(0.4 * normal(n))
    dy = np.clip(0.02 + 0.01 * normal(n), 0, 0.06)
    spread = 2 + 8 * uniform(n)
    borrow = 0.003 + 0.027 * uniform(n)
    turnover = 0.004 * np.exp(0.5 * normal(n))
    X = np.column_stack([beta, np.eye(S)[sector]])
    dates = np.array(weekday_dates(days_from_iso("2015-01-05"), T))
    prices, dividends, adv = (np.empty((T, n)) for _ in range(3))
    signals = []
    z = np.zeros((n, 4))
    for t in range(T):
        if t % 21 == 0:
            e = normal(4 * n).reshape(4, n).T
            z = e if t == 0 else PHI * z + np.sqrt(1 - PHI**2) * e
            signals.append(z.copy())
        mkt = 0.07 / 252 + 0.16 / np.sqrt(252) * rng.normal()
        sec = 0.08 / np.sqrt(252) * normal(S)
        ret = beta * mkt + sec[sector] + idio / np.sqrt(252) * normal(n)
        ret += ic_true * idio * (z @ np.array([0.3, 0.3, 0.2, 0.2])) / 252
        dividends[t] = dy / 4 * previous if t % 63 == 62 else 0
        adv[t] = turnover * shares * previous
        prices[t] = np.maximum(previous * (1 + ret) - dividends[t], 0.01)
        previous = prices[t]
    ds = Dataset(
        [f"A{i:04d}" for i in range(n)],
        sector,
        shares,
        spread,
        borrow,
        idio,
        dates,
        prices,
        dividends,
        adv,
        dates[::21],
        NAMES.copy(),
        np.array(signals),
        ["market"] + [f"sector_{s}" for s in range(S)],
        np.array([0.16**2] + [0.08**2] * S),
        X,
        {
            "schema_version": 1,
            "n": n,
            "S": S,
            "T": T,
            "seed": seed,
            "preset": preset,
            "generator": "synthetic-v1",
            "ic_true": ic_true,
        },
    )
    validate_dataset(ds)
    return ds

"""Daily observations -> training-fitted numerical and semantic inputs."""

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from scipy.special import softmax

EPS = 1e-8
H = np.array([1, 3, 7])
CITIES = ["Beijing", "Shanghai", "Guangzhou", "BiciMad"]
METRO = [
    "Rainfall impact",
    "Fuel-price cost pressure",
    "Migration activity",
    "Search attention",
    "Holiday effect",
]
BIKE = ["Rainfall impact", "Temperature condition", "Holiday effect"]
TEMP = ["temperature", "temp_max", "temp_min"]
AIR = ["aqi", "pm25", "pm10", "so2", "co", "no2", "o3"]
EXT = ["rain", "duration", "p92", "p95", "inflow", "outflow", "search"]
# Supplement A.4: pre, post for BJ, SH and GZ, respectively.
WINDOWS = {
    "Spring Festival": [7, 7, 6, 6, 7, 7],
    "National Day": [7, 7, 5, 6, 3, 7],
    "Qingming Festival": [4, 7, 7, 5, 5, 5],
    "Labor Day": [7, 6, 5, 5, 2, 6],
    "Dragon Boat Festival": [1, 7, 3, 4, 3, 4],
    "Mid-Autumn Festival": [1, 1, 4, 7, 1, 3],
    "New Year's Day": [5, 7, 5, 4, 1, 4],
}
DEFAULT_PROMPT_FORMAT = "concise"
PROMPT_FORMATS = ("legacy", "compact", "concise")
MODES = "full all static fixed random uniform no_weights shuffle_names shuffle_weights history no_prompt numeric direct no_wcmte no_cmaf no_sfe".split()


def resolve_prompt_format(city, requested=None):
    """Choose the layout by dataset before rendering any prompt."""
    if requested is None:
        return "legacy" if city == "BiciMad" else DEFAULT_PROMPT_FORMAT
    if requested not in PROMPT_FORMATS:
        raise ValueError(f"Unknown prompt format {requested!r}")
    return requested


def origins(n, train, valid, rel):
    t = np.arange(max(49, rel) - 1, n - 7)
    return [t[(t + 1 >= a) & (t + 7 < b)] for a, b in [(0, train), (train, valid), (valid, n)]]


def rho(x, y):
    a, b = x - x.mean(0), y - y.mean()
    den = np.linalg.norm(a, axis=0) * np.linalg.norm(b)
    return np.where((np.ptp(x, axis=0) > 0) & (np.ptp(y) > 0), (a.T @ b) / (den + EPS), 0.0)


def holiday(labels, days, y, n, city):
    # Eqs. 10–15. labels are official event days, not padded intervals.
    i = np.arange(len(y))
    base = np.array([y[(i < n) & (days == d) & (labels == "None")].mean() for d in range(7)])
    if not np.isfinite(base).all():
        raise ValueError("Missing nonholiday training weekday")
    total, beta = np.zeros(len(y)), {}
    for name in sorted(set(labels) - {"None"}):
        if city == "BiciMad":
            pre, post = 0, 0
        else:
            j = 2 * CITIES.index(city)
            if name not in WINDOWS:
                raise ValueError(f"Unknown holiday: {name}, use {list(WINDOWS)}")
            pre, post = WINDOWS[name][j : j + 2]
        mask = labels == name
        q = mask & (i < n)
        if not q.any():
            raise ValueError(f"No training dates for holiday {name}")
        ref = base[days[q]]
        beta[name] = float(np.mean(abs(y[q] - ref) / (ref + EPS)))
        edges = np.diff(np.r_[0, mask.astype(int), 0])
        kernel = np.zeros(len(i))
        for start, end in zip(np.where(edges == 1)[0], np.where(edges == -1)[0] - 1):
            kernel = np.maximum(
                kernel,
                np.minimum(1 + (i - start) / (pre + 1), 1 + (end - i) / (post + 1)).clip(0, 1),
            )
        total += beta[name] * kernel
    return total, beta


def zscore(a, n):
    sd = a[:n].std(0)
    return (a - a[:n].mean(0)) / np.where(sd < EPS, 1, sd)


def pca(a, n):
    z = zscore(a, n)
    _, s, v = np.linalg.svd(z[:n], full_matrices=False)
    k = 1 + np.searchsorted(np.cumsum(s * s), 0.9 * (s @ s))
    return z @ v[:k].T


def choose(scores, glob, k, tau, mode, seed, t):
    rng = np.random.default_rng([seed, int(t)])
    if mode == "static":
        scores = glob
    rank = lambda r: np.argsort(-abs(r), kind="stable")
    idx = rank(scores)[:k]
    if mode == "all":
        idx = rank(scores)
    elif mode == "fixed":
        idx = rank(glob)[:k]
    elif mode == "random":
        idx = rng.choice(len(scores), k, replace=False)
    if mode in ("fixed", "random"):
        idx = idx[rank(scores[idx])]
    w = softmax(abs(scores[idx]) / tau)
    if mode == "uniform":
        w[:] = 1 / k
    if mode == "shuffle_weights":
        rng.shuffle(w)
    names = idx.copy()
    if mode == "shuffle_names":
        rng.shuffle(names)
    return names, scores[idx], w


class Series:
    def __init__(self, frame, city, rel=49, k=None, tau=0.4, mode="full", seed=42, demo=False):
        bike = city == "BiciMad"
        self.city, self.rel, self.mode, self.seed = city, rel, mode, seed
        self.names = BIKE if bike else METRO
        self.k, self.tau = (2 if bike else 3) if k is None else k, tau
        if not (1 <= self.k <= len(self.names) and tau > 0 and rel >= 2 and mode in MODES):
            raise ValueError("Invalid context settings")
        f = frame.reset_index(drop=True).copy()
        self.date = dates = pd.DatetimeIndex(pd.to_datetime(f.date))
        if not dates.equals(pd.date_range(dates[0], periods=len(f))):
            raise ValueError("Dates must be unique, ascending, contiguous daily observations")
        n, v, end = (1744, 1993, 2492) if bike else (1235, 1411, 1765)
        if demo:
            n, v = int(0.7 * len(f)), int(0.8 * len(f))
        elif len(f) != end or str(dates[0].date()) != ("2014-08-21" if bike else "2021-01-01"):
            raise ValueError("Expected Table 5 period for the selected dataset")
        self.splits = origins(len(f), n, v, rel)
        if not all(map(len, self.splits)):
            raise ValueError("Empty partition")
        self.labels = labels = f.holiday.fillna("None").replace("", "None").to_numpy(str)
        self.phase = f.phase.fillna("None").to_numpy(str)
        self.adj = f.adjusted.to_numpy(float)
        if not np.isin(self.adj, [0, 1]).all():
            raise ValueError("adjusted must be binary")
        days = dates.day_of_week.to_numpy()
        self.y = y = f.flow.to_numpy(float)
        if not np.isfinite(y).all() or min(y) < 0:
            raise ValueError("Invalid raw targets")
        hist = y.copy()
        if "confirmed_error" in f:
            if not f.confirmed_error.isin([0, 1]).all():
                raise ValueError("confirmed_error must be binary")
            bad = f.confirmed_error.to_numpy(bool)
            for j in np.where(bad)[0]:
                past = y[:j][(~bad[:j]) & (days[:j] == days[j])]
                if not len(past):
                    raise ValueError("No valid earlier same-weekday observation")
                hist[j] = np.median(past)
        self.hist = hist
        self.mean, self.sd = hist[:n].mean(), hist[:n].std()
        if self.sd < EPS:
            raise ValueError("Constant training target")
        self.cal = np.c_[np.eye(7)[days], labels != "None", self.adj]
        h, beta = holiday(labels, days, hist, n, city)
        cols = ["rain", "temperature"] if bike else EXT
        raw = f[cols].to_numpy(float)
        z = ((raw - raw[:n].min(0)) / (np.ptp(raw[:n], axis=0) + EPS)).clip(0, 1)
        self.info = dict(
            beta=beta, counts=list(map(len, self.splits)), mean=float(self.mean), sd=float(self.sd)
        )
        if bike:
            self.cal = np.c_[self.cal, days >= 5, np.eye(12)[dates.month - 1]]
            other = raw
            self.s = np.c_[np.log1p(z[:, 0]), z[:, 1], h]
        else:
            self.cal = np.c_[self.cal, np.column_stack([labels == a for a in WINDOWS])]
            other = np.c_[raw, pca(f[TEMP].to_numpy(float), n), pca(f[AIR].to_numpy(float), n)]
            gamma = abs(rho(rankdata(z[:n, 2:4], axis=0), rankdata(hist[:n]))) + EPS
            w = gamma / gamma.sum()
            self.info["fuel_weights"] = w.tolist()
            self.s = np.c_[
                np.log1p(z[:, 0] * z[:, 1]),
                np.log1p(z[:, 2:4] @ w),
                np.log1p(z[:, 4] + z[:, 5]),
                np.log1p(z[:, 6]),
                h,
            ]
        if mode == "no_sfe":
            self.s = (
                np.c_[z[:, 0], z[:, 1], labels != "None"]
                if bike
                else np.c_[z[:, 0], z[:, 2:4].mean(1), z[:, 4:6].mean(1), z[:, 6], labels != "None"]
            )
        self.glob = rho(self.s[:n], hist[:n])
        self.x = np.c_[zscore(hist, n), self.cal]
        if mode != "history":
            self.x = np.c_[self.x, zscore(other, n)]
        if not np.isfinite(self.x).all() or not np.isfinite(self.s).all():
            raise ValueError("Missing or non-finite covariates")
        self.x = self.x.astype("float32")

    def context(self, t):
        """Select factor IDs, signed associations and weights using data through day t."""
        win = slice(t - self.rel + 1, t + 1)
        scores = rho(self.s[win], self.hist[win])
        return choose(scores, self.glob, self.k, self.tau, self.mode, self.seed, t)

    def prompt(self, t, h, ctx, *, prompt_format=None):
        """Render a prompt for day t + h using the context selected at t.

        The 49-day history ends at t. The target date supplies calendar fields.
        All formats use the same context and numerical precision.
        """
        prompt_format = resolve_prompt_format(self.city, prompt_format)
        compact = prompt_format in ("compact", "concise")
        concise = prompt_format == "concise"
        ids, r, w = ctx
        a = self.hist[t - 48 : t + 1]
        date = self.date[t + h]
        target = str(date.date())
        bike = self.city == "BiciMad"
        task = "bicycle demand" if bike else "metro passenger flow"
        cities = "Madrid" if bike else "Beijing, Shanghai, and Guangzhou"
        factors = (
            "rainfall impact, temperature condition, and holiday effect"
            if bike
            else "holiday effect, rainfall impact, fuel-price cost pressure, migration activity, and search attention"
        )
        unit = "trips" if bike else "10^4 passengers"
        if concise:
            intro = (
                f"Forecast daily {task} for {cities}. "
                "Account for short-term fluctuations, weekly cycles and long-term variation."
            )
        else:
            intro = (
                f"Static task context: The task is horizon-conditioned daily {task} forecasting for {cities}. "
                f"{task.capitalize()} exhibits short-term fluctuations, weekly periodicity, and long-term variations."
            )
        parts = [intro]
        instance = "" if concise else "Forecasting instance: "
        if self.mode != "history":
            parts.append(f"Candidate contextual factors include {factors}.")
        parts += [
            f'{instance}City: {self.city}; Historical window: {self.date[t-48].date()} to {self.date[t].date()} (49 days); Forecasting horizon: {h} day{"s" if h>1 else ""}; Target date: {target}.',
            f"Historical-window statistics: Mean: {a.mean():.2f}; Standard deviation: {a.std():.2f}; Minimum: {a.min():.2f}; Maximum: {a.max():.2f} (all in {unit}). Relative net change: {(a[-1]-a[0])/(abs(a[0])+EPS):.4f} (dimensionless).",
        ]
        if self.mode != "history":
            parts.append(
                f'Top-{len(ids)} semantic context (ranked by {"training" if self.mode=="static" else "window-specific"} relevance):'
            )
            if compact:
                fields = "Factor | signed association | relevance magnitude"
                if self.mode != "no_weights":
                    fields += " | normalized prompt weight"
                parts.append(fields)
            for j, (i, c, p) in enumerate(zip(ids, r, w), 1):
                if compact:
                    row = f"{j}. {self.names[i]} | {c:.4f} | {abs(c):.4f}"
                    if self.mode != "no_weights":
                        row += f" | {p:.4f}"
                    parts.append(row)
                    continue
                suffix = "" if self.mode == "no_weights" else f"; Normalized prompt weight: {p:.4f}"
                parts.append(
                    f"{j}. {self.names[i]}; Signed association: {c:.4f}; Relevance magnitude: {abs(c):.4f}{suffix}."
                )
        label = self.labels[t + h]
        parts += [
            f'Target-day calendar context: Day of week: {date.day_name()}; Public holiday: {"No" if label=="None" else "Yes"}; Adjusted working day: {"Yes" if self.adj[t+h] else "No"}; Holiday type: {label}; Holiday phase: {self.phase[t+h]}.',
            f"Forecasting instruction: Predict the {task} of {self.city} on {target}, corresponding to the {h}-day-ahead forecasting horizon, using only information available at the forecast origin.",
        ]
        if compact:
            # The city, target date and lead time are already in the instance block.
            parts[-1] = (
                f"Predict {task} for the specified target using only information "
                "available at the forecast origin."
            )
        return "\n".join(parts)

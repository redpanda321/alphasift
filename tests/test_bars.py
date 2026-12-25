"""The fast aggregation and pivot paths must equal the pandas loops they replaced."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from alphasift.bars import resample_bars
from alphasift.daily import _in_date_order, _normalize_daily_history
from alphasift.lifecycle import _bottom_divergence, _pivots, compute_lifecycle_features, may_be_a

HOW = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}


def _bars(seed: int, sessions: int = 900) -> pd.DataFrame:
    random = np.random.default_rng(seed)
    index = pd.bdate_range("2019-01-02", periods=sessions + 200)
    index = index[np.sort(random.choice(len(index), sessions, replace=False))]
    # Rounded prices repeat, so pivots see ties.
    close = np.round(20 * np.exp(np.cumsum(random.normal(0, 0.03, sessions))), 1)
    return pd.DataFrame(
        {
            "open": close,
            "high": close + 0.3,
            "low": close - 0.3,
            "close": close,
            "volume": random.integers(0, 10_000, sessions).astype(float),
        },
        index=index.rename("date"),
    )


@pytest.mark.parametrize("rule", ["W-FRI", "ME"])
@pytest.mark.parametrize("volume", ["whole", "fractional", "gaps", "integer"])
def test_resample_bars_matches_pandas(rule, volume):
    frame = _bars(1)
    # A month without a single session.
    frame = frame[(frame.index < "2020-03-01") | (frame.index >= "2020-04-01")].copy()
    if volume == "fractional":
        frame["volume"] = frame["volume"] / 7
    elif volume == "gaps":
        frame.loc[frame.index[::9], "volume"] = np.nan
    elif volume == "integer":
        frame["volume"] = frame["volume"].astype("int64")

    expected = frame.resample(rule).agg(HOW).dropna()

    pd.testing.assert_frame_equal(
        resample_bars(frame, rule, HOW).dropna(), expected, check_exact=True, check_freq=False
    )


def _loop_pivots(series: pd.Series, window: int):
    highs, lows = [], []
    values = series.to_numpy()
    for i in range(window, len(values) - window):
        block = values[i - window : i + window + 1]
        if values[i] == block.max() and values[i] > values[i - 1] and values[i] >= values[i + 1]:
            highs.append((series.index[i], float(values[i])))
        if values[i] == block.min() and values[i] < values[i - 1] and values[i] <= values[i + 1]:
            lows.append((series.index[i], float(values[i])))
    return highs, lows


@pytest.mark.parametrize("window", [1, 4])
def test_pivots_match_the_loop(window):
    for seed in range(20):
        series = _bars(seed, 120)["close"]
        for length in (0, 2 * window, 2 * window + 1, len(series)):
            assert _pivots(series.iloc[:length], window) == _loop_pivots(series.iloc[:length], window)


def _loop_divergence(close: pd.Series, rsi: pd.Series) -> bool:
    recent = close.tail(160)
    lows = [recent.index[i] for i in range(5, len(recent) - 5)
            if recent.iloc[i] == recent.iloc[i - 5 : i + 6].min()]
    if len(lows) < 2:
        return False
    first, second = lows[-2], lows[-1]
    return bool(close.loc[second] < close.loc[first] * 0.99 and rsi.loc[second] > rsi.loc[first] + 2)


def test_bottom_divergence_matches_the_loop():
    found = 0
    for seed in range(200):
        close = _bars(seed, 200)["close"].reset_index(drop=True)
        rsi = pd.Series(np.random.default_rng(seed).uniform(0, 100, len(close)))
        found += _loop_divergence(close, rsi)
        assert _bottom_divergence(close, rsi) == _loop_divergence(close, rsi)
    assert found  # the comparison covers both answers


def test_an_a_is_never_screened_out():
    screened = eligible = 0
    for seed in range(60):
        daily = _normalize_daily_history(_bars(seed).reset_index())
        for length in range(504, len(daily), 7):
            prefix = daily.iloc[:length]
            possible = may_be_a(prefix)
            screened += not possible
            if compute_lifecycle_features(prefix, profile={"lookback_days": 0})["a_eligible"]:
                eligible += 1
                assert possible
            if eligible and screened > 20:
                return
    assert eligible and screened


@pytest.mark.parametrize(
    "dates, ordered",
    [
        ([date(2024, 1, 2), date(2024, 1, 3)], True),
        (["2024-01-02", "2024-01-03"], True),
        (pd.to_datetime(["2024-01-02", "2024-01-03"]), True),
        ([date(2024, 1, 3), date(2024, 1, 2)], False),
        ([date(2024, 1, 2), date(2024, 1, 2)], False),
        (["2024-01-02", None], False),
        ([9, 10], False),  # text order differs from numeric order
        ([date(2024, 1, 2), "2024-01-03"], False),
    ],
)
def test_date_order_shortcut(dates, ordered):
    assert _in_date_order(pd.Series(dates)) is ordered

"""Calendar aggregation of daily bars without building a date range per call."""

import numpy as np
import pandas as pd


def resample_bars(frame: pd.DataFrame, rule: str, how: dict[str, str]) -> pd.DataFrame:
    """``frame.resample(rule).agg(how)`` without the empty periods.

    ``frame`` has a sorted, timezone-naive DatetimeIndex; ``rule`` is ``W-FRI``
    or ``ME``; each aggregation is first, last, max, min or sum. pandas builds
    weekly and monthly bins one offset at a time, which dominated a market scan.
    """
    days = frame.index.normalize()
    if rule == "W-FRI":
        labels = days + pd.to_timedelta((4 - days.day_of_week) % 7, unit="D")
    elif rule == "ME":
        labels = days + pd.offsets.MonthEnd(0)
    else:
        raise ValueError(f"unsupported rule: {rule}")
    labels = labels.as_unit(frame.index.unit)
    columns = {name: frame[name].to_numpy() for name in how}
    if not len(frame) or not all(_reducible(columns[name], how[name]) for name in how):
        return frame.groupby(labels)[list(how)].agg(how)
    keys = labels.asi8
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    ends = np.r_[starts[1:], len(keys)] - 1
    reduce = {
        "first": lambda values: values[starts],
        "last": lambda values: values[ends],
        "max": lambda values: np.maximum.reduceat(values, starts),
        "min": lambda values: np.minimum.reduceat(values, starts),
        "sum": lambda values: np.add.reduceat(values, starts),
    }
    return pd.DataFrame(
        {name: reduce[how[name]](columns[name]) for name in how}, index=labels[starts]
    )


def _reducible(values: np.ndarray, how: str) -> bool:
    """Whether plain NumPy reduction equals pandas, which skips gaps and
    compensates float sums."""
    if values.dtype.kind in "iu":
        return True
    if values.dtype.kind != "f" or np.isnan(values).any():
        return False
    return how != "sum" or bool((values == np.trunc(values)).all())

"""Exchange-session checks; retrieval time is never a quote timestamp."""

from collections.abc import Callable
from datetime import datetime

import pandas as pd

_cn_session_resolver: Callable[[datetime], str] | None = None


def set_cn_session_resolver(resolver: Callable[[datetime], str] | None) -> None:
    """Let a host answer for "cn" from its own exchange calendar; None restores the library.

    The resolver takes an aware UTC datetime and returns the latest completed session as YYYY-MM-DD.
    It raises when it cannot say.
    """
    global _cn_session_resolver
    _cn_session_resolver = resolver


def latest_completed_session(market: str, now=None) -> str:
    if market not in {"cn", "us"}:
        raise ValueError("market must be cn or us")
    instant = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
    if instant.tzinfo is None:
        raise ValueError("scan time must include timezone")
    instant = instant.tz_convert("UTC")
    if market == "cn" and _cn_session_resolver is not None:
        return _cn_session_resolver(instant.to_pydatetime())
    import exchange_calendars as calendars

    calendar = calendars.get_calendar("XSHG" if market == "cn" else "XNYS")
    day = instant.tz_localize(None).normalize()
    if day < calendar.first_session or day > calendar.last_session:
        raise RuntimeError(
            "Trading calendar does not cover scan date; refresh calendar dependency"
        )
    schedule = calendar.schedule.loc[day - pd.Timedelta(days=40) : day]
    completed = schedule[schedule["close"] <= instant]
    if completed.empty:
        raise RuntimeError("Cannot establish latest completed session")
    return completed.index[-1].date().isoformat()

# -*- coding: utf-8 -*-
"""US equity snapshot via yfinance.

Pluggable adapter for AlphaSift's L1 pipeline. Fetches a configurable
equity universe and returns the standard snapshot DataFrame schema.

Since the market registry, US runs use the Yahoo screener
(``snapshot_yahoo``) first; this per-ticker adapter is the fallback, and the
only path when ``ALPHASIFT_US_TICKERS`` pins an explicit list.
"""

import logging
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime
import numpy as np
import pandas as pd

from alphasift.jsonutil import finite_float, safe_int
from alphasift.normalize import safe_text

logger = logging.getLogger(__name__)

_SP500_WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
_US_LISTED_EXCHANGES = ("NMS", "NGM", "NCM", "NYQ", "ASE")
_US_SCREEN_PAGE_SIZE = 250
_US_SCREEN_MAX_RETRIES = 3

_DEFAULT_US_UNIVERSE = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "BRK-B",
    "AVGO", "JPM", "LLY", "V", "MA", "UNH", "XOM", "COST", "HD", "PG",
    "JNJ", "ABBV", "WMT", "NFLX", "BAC", "KO", "CRM", "CVX", "MRK",
    "PEP", "AMD", "TMO", "LIN", "ACN", "CSCO", "MCD", "ABT", "ADBE",
    "WFC", "GE", "DHR", "TXN", "PM", "ISRG", "MS", "NEE", "INTU",
    "DIS", "QCOM", "CAT", "NOW",
]


def fetch_us_universe(source: str = "auto") -> list[str]:
    """Return US equity tickers from a full or explicitly limited source."""
    if isinstance(source, bool):
        raise ValueError(f"Unknown US universe source: {source}")
    src = safe_text(source).lower() or "auto"
    if src in {"auto", "full", "yahoo_screen"}:
        quotes = _fetch_yahoo_screen_quotes()
        tickers = [str(item.get("symbol") or "").strip() for item in quotes]
        tickers = [ticker for ticker in tickers if ticker]
        if not tickers:
            raise RuntimeError("Yahoo listed-equity screen returned no US tickers")
        logger.info("US universe from yahoo_screen: %d tickers", len(tickers))
        return tickers

    if src == "sp500":
        return _fetch_sp500_tickers()
    elif src == "env":
        cleaned = _normalize_tickers(os.getenv("ALPHASIFT_US_TICKERS", ""))
        if not cleaned:
            raise ValueError("ALPHASIFT_US_TICKERS not set")
        return cleaned
    elif src == "default":
        return list(_DEFAULT_US_UNIVERSE)
    else:
        raise ValueError(f"Unknown US universe source: {source}")


def _fetch_yahoo_screen_quotes() -> list[dict]:
    """Fetch every exchange-listed US equity, rejecting partial pagination."""
    import yfinance as yf

    query = yf.EquityQuery("and", [
        yf.EquityQuery("eq", ["region", "us"]),
        yf.EquityQuery("is-in", ["exchange", *_US_LISTED_EXCHANGES]),
    ])
    quotes: list[dict] = []
    expected_total: int | None = None
    offset = 0

    while expected_total is None or offset < expected_total:
        response = None
        last_error: Exception | None = None
        for attempt in range(_US_SCREEN_MAX_RETRIES):
            try:
                response = yf.screen(
                    query,
                    offset=offset,
                    size=_US_SCREEN_PAGE_SIZE,
                    sortField="ticker",
                    sortAsc=True,
                )
                break
            except Exception as exc:
                last_error = exc
                if attempt + 1 < _US_SCREEN_MAX_RETRIES:
                    time.sleep(0.25 * (attempt + 1))
        if response is None:
            raise RuntimeError(
                f"Yahoo US equity screen failed at offset {offset}: {last_error}"
            ) from last_error

        page = response.get("quotes") or []
        page_total = int(response.get("total") or 0)
        if expected_total is None:
            expected_total = page_total
        elif page_total != expected_total:
            logger.warning(
                "Yahoo US equity total changed during pagination: %d -> %d",
                expected_total,
                page_total,
            )
            expected_total = max(expected_total, page_total)
        if not page and offset < expected_total:
            raise RuntimeError(
                f"Yahoo US equity screen returned a partial result at offset {offset} "
                f"of {expected_total}"
            )
        quotes.extend(item for item in page if isinstance(item, dict))
        offset += len(page)

    deduplicated: dict[str, dict] = {}
    for quote in quotes:
        symbol = str(quote.get("symbol") or "").strip()
        if symbol:
            deduplicated[symbol] = quote
    if expected_total and len(deduplicated) < expected_total:
        raise RuntimeError(
            "Yahoo US equity screen was incomplete after de-duplication: "
            f"expected {expected_total}, received {len(deduplicated)}"
        )
    return list(deduplicated.values())


def _screen_quotes_to_snapshot(quotes: list[dict]) -> pd.DataFrame:
    """Map Yahoo screener records to AlphaSift's snapshot schema."""
    rows = []
    for quote in quotes:
        symbol = str(quote.get("symbol") or "").strip()
        price = quote.get("regularMarketPrice")
        if not symbol or price is None:
            continue
        volume = quote.get("regularMarketVolume") or 0
        average_volume = quote.get("averageDailyVolume3Month") or 0
        shares = quote.get("sharesOutstanding") or quote.get("impliedSharesOutstanding") or 0
        rows.append({
            "code": symbol,
            "name": quote.get("shortName") or quote.get("longName") or symbol,
            "price": price,
            "change_pct": quote.get("regularMarketChangePercent"),
            "amount": float(volume) * float(price),
            "total_mv": quote.get("marketCap"),
            "circ_mv": quote.get("marketCap"),
            "pe_ratio": quote.get("trailingPE"),
            "pb_ratio": quote.get("priceToBook"),
            "volume_ratio": round(float(volume) / float(average_volume), 2) if average_volume else None,
            "turnover_rate": round(float(volume) / float(shares) * 100, 4) if shares else None,
            "industry": quote.get("industry") or quote.get("sector") or "",
        })

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("Yahoo listed-equity screen returned no valid quote rows")
    numeric_cols = [
        "price", "change_pct", "amount", "total_mv", "circ_mv",
        "pe_ratio", "pb_ratio", "volume_ratio", "turnover_rate",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["price"])
    df = df[df["price"] > 0].reset_index(drop=True)
    df.attrs["snapshot_source"] = "yahoo_screen"
    return df


def _fetch_sp500_tickers() -> list[str]:
    tables = pd.read_html(_SP500_WIKI_URL)
    for tbl in tables:
        if "Symbol" in tbl.columns:
            return sorted(tbl["Symbol"].dropna().str.strip().str.replace(".", "-", regex=False).tolist())
    raise RuntimeError("Could not find Symbol column in S&P 500 Wikipedia table")


def _clean_label(value: object) -> str:
    if isinstance(value, bool):
        return ""
    text = safe_text(value)
    return "" if text.lower() in {"n/a", "-"} else text


def _normalize_tickers(tickers: object) -> list[str]:
    if isinstance(tickers, str):
        raw_items = [part for part in tickers.split(",")]
    elif isinstance(tickers, (list, tuple, set)):
        raw_items = list(tickers)
    else:
        return []
    cleaned = [_clean_label(item).upper() for item in raw_items]
    return list(dict.fromkeys(item for item in cleaned if item))


def _dedupe_columns(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.columns.has_duplicates:
        return frame.loc[:, ~frame.columns.duplicated(keep="first")].copy()
    return frame


def _finite_series(raw: pd.Series | pd.DataFrame) -> pd.Series:
    """Coerce Series to finite float64, scrubbing bool/np.bool_ and +/-Inf to NaN."""
    series = raw.iloc[:, 0] if isinstance(raw, pd.DataFrame) else raw
    if pd.api.types.is_bool_dtype(series):
        return pd.Series(float("nan"), index=series.index, dtype="float64")
    cleaned = (
        series.mask(series.map(lambda v: isinstance(v, (bool, np.bool_))))
        if series.dtype == object
        else series
    )
    return (
        pd.to_numeric(cleaned, errors="coerce")
        .astype("float64")
        .replace([float("inf"), float("-inf")], float("nan"))
    )


def _flatten_single_ticker_columns(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    if isinstance(out.columns, pd.MultiIndex):
        if "Ticker" in out.columns.names:
            out.columns = out.columns.droplevel("Ticker")
        elif out.columns.nlevels > 1:
            out.columns = out.columns.droplevel(1)
    return _dedupe_columns(out)


def _extract_ticker_history(data: pd.DataFrame, ticker: str, *, single: bool) -> pd.DataFrame | None:
    if single:
        return _flatten_single_ticker_columns(data)
    if not isinstance(data.columns, pd.MultiIndex):
        return None
    if ticker in data.columns.get_level_values(0):
        return _dedupe_columns(data[ticker].copy())
    if data.columns.nlevels > 1 and ticker in data.columns.get_level_values(1):
        return _dedupe_columns(data.xs(ticker, level=1, axis=1).copy())
    return None


def fetch_us_snapshot(
    tickers: list[str] | str | None = None,
    *,
    universe_source: str = "auto",
    max_workers: int = 8,
) -> pd.DataFrame:
    """Fetch US equity snapshot in AlphaSift standard schema.

    The default path paginates Yahoo's complete listed-equity screen.
    Explicit tickers and explicitly limited universe sources retain the
    historical-price path. The returned frame uses the standard snapshot
    columns consumed by AlphaSift filters.
    """
    import yfinance as yf

    if tickers is None and universe_source.lower() in {"auto", "full", "yahoo_screen"}:
        df = _screen_quotes_to_snapshot(_fetch_yahoo_screen_quotes())
        logger.info("US snapshot: %d rows from yahoo_screen", len(df))
        return df

    if tickers is None:
        tickers = fetch_us_universe(universe_source)
    tickers = _normalize_tickers(tickers)
    if not tickers:
        raise RuntimeError("No valid US tickers provided")
    workers = max(1, safe_int(max_workers, default=8))

    logger.info("Fetching US snapshot for %d tickers", len(tickers))

    hist_end = pd.Timestamp.now(tz="UTC").normalize().tz_localize(None) + pd.Timedelta(days=2)
    hist_start = hist_end - pd.Timedelta(days=32)
    data = yf.download(
        tickers,
        start=hist_start.strftime("%Y-%m-%d"),
        end=hist_end.strftime("%Y-%m-%d"),
        group_by="ticker",
        auto_adjust=True,
        progress=False,
        threads=True,
    )
    if data is None or getattr(data, "empty", True):
        raise RuntimeError("yfinance returned no valid data for any ticker")

    rows = []
    quote_dates: list[str] = []

    def _process_ticker(ticker: str) -> tuple[dict, str] | None:
        try:
            hist = _extract_ticker_history(data, ticker, single=(len(tickers) == 1))
            if hist is None or hist.empty or "Close" not in hist.columns:
                return None

            close_vals = _finite_series(hist["Close"])
            hist = hist[close_vals.notna() & (close_vals > 0)]
            if len(hist) < 2:
                return None

            raw_idx = hist.index[-1]
            bar_date = ""
            if isinstance(raw_idx, (pd.Timestamp, datetime, date)) or (
                isinstance(raw_idx, str) and raw_idx.strip()
            ):
                latest_ts = pd.to_datetime(raw_idx, errors="coerce")
                if pd.notna(latest_ts):
                    if getattr(latest_ts, "tzinfo", None) is not None:
                        latest_ts = latest_ts.tz_convert("America/New_York")
                    bar_date = latest_ts.strftime("%Y-%m-%d")

            latest = hist.iloc[-1]
            prev = hist.iloc[-2]
            price = finite_float(latest["Close"])
            prev_close = finite_float(prev["Close"])
            if price is None or price <= 0:
                return None
            change_pct = (
                ((price - prev_close) / prev_close * 100.0)
                if (prev_close is not None and prev_close > 0)
                else 0.0
            )

            if "Volume" in hist.columns:
                raw_vol = finite_float(latest["Volume"])
                volume = raw_vol if (raw_vol is not None and raw_vol >= 0) else 0.0
                vol_series = _finite_series(hist["Volume"]).dropna()
                vol_series = vol_series[vol_series >= 0]
                vol_20d = finite_float(vol_series.tail(20).mean()) or 0.0
                vol_10d = finite_float(vol_series.tail(10).mean()) or 0.0
            else:
                volume = 0.0
                vol_20d = 0.0
                vol_10d = 0.0
            volume_ratio = (volume / vol_20d) if vol_20d > 0 else 1.0

            market_cap = 0.0
            shares = 0.0
            try:
                info = yf.Ticker(ticker).fast_info
                mc_val = finite_float(getattr(info, "market_cap", None))
                if mc_val is not None and mc_val > 0:
                    market_cap = mc_val
                sh_val = finite_float(getattr(info, "shares", None))
                if sh_val is not None and sh_val > 0:
                    shares = sh_val
            except Exception as exc:
                logger.debug("fast_info failed for %s: %s", ticker, exc)
            turnover_rate = (volume / shares * 100.0) if shares > 0 else 0.0

            return (
                {
                    "code": ticker,
                    "name": ticker,
                    "price": price,
                    "change_pct": round(change_pct, 2),
                    "amount": round(volume * price, 0),
                    "avg_amount": round(vol_10d * price, 0),
                    "avg_amount_usd": round(vol_10d * price, 0),
                    "total_mv": market_cap,
                    "circ_mv": market_cap,
                    "pe_ratio": None,
                    "pb_ratio": None,
                    "volume_ratio": round(volume_ratio, 2),
                    "turnover_rate": round(turnover_rate, 4),
                    "industry": "",
                },
                bar_date,
            )
        except Exception as e:
            logger.debug("Failed to process %s: %s", ticker, e)
            return None

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_process_ticker, t): t for t in tickers}
        for future in as_completed(futures):
            result = future.result()
            if result:
                row, bar_date = result
                rows.append(row)
                if bar_date:
                    quote_dates.append(bar_date)

    if not rows:
        raise RuntimeError("yfinance returned no valid data for any ticker")

    df = pd.DataFrame(rows)

    numeric_cols = [
        "price", "change_pct", "amount", "avg_amount", "avg_amount_usd", "total_mv", "circ_mv",
        "pe_ratio", "pb_ratio", "volume_ratio", "turnover_rate",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").replace(
                [float("inf"), float("-inf")],
                pd.NA,
            )

    df = df.dropna(subset=["price"])
    df = df[df["price"] > 0]

    _enrich_info_fields(df)

    df.attrs["snapshot_source"] = "yfinance"
    df.attrs["market"] = "us"
    if quote_dates:
        df.attrs["quote_date"] = max(quote_dates)
    logger.info("US snapshot: %d rows from yfinance", len(df))
    return df


def _enrich_info_fields(df: pd.DataFrame) -> None:
    """Best-effort enrichment of pe_ratio, pb_ratio, industry from yfinance info."""
    if df.empty:
        return

    import yfinance as yf

    from alphasift.snapshot_yahoo import sanitize_yahoo_pb

    needs_pe = df["pe_ratio"].isna().sum() > len(df) * 0.5
    if not needs_pe:
        return

    for idx in df.index:
        ticker = df.at[idx, "code"]
        try:
            info = yf.Ticker(ticker).info or {}
            if not isinstance(info, dict):
                continue
            if pd.isna(df.at[idx, "pe_ratio"]) or df.at[idx, "pe_ratio"] == 0:
                pe_val = finite_float(info.get("trailingPE"))
                if pe_val is not None:
                    df.at[idx, "pe_ratio"] = pe_val
            if pd.isna(df.at[idx, "pb_ratio"]) or df.at[idx, "pb_ratio"] == 0:
                trading_currency = _clean_label(info.get("currency"))
                financial_currency = _clean_label(info.get("financialCurrency")) or trading_currency
                df.at[idx, "pb_ratio"] = sanitize_yahoo_pb(
                    info.get("priceToBook"),
                    trading_currency=trading_currency,
                    financial_currency=financial_currency,
                )
            if not _clean_label(df.at[idx, "industry"]):
                industry = _clean_label(info.get("industry"))
                if industry:
                    df.at[idx, "industry"] = industry
            cur_name = _clean_label(df.at[idx, "name"])
            if not cur_name or cur_name == ticker:
                short_name = _clean_label(info.get("shortName"))
                if short_name:
                    df.at[idx, "name"] = short_name
        except Exception:
            pass


def fetch_daily_history_yfinance(
    ticker: str,
    *,
    lookback_days: int = 120,
    retries: int = 3,
) -> pd.DataFrame:
    """Fetch daily OHLCV history for a US ticker via yfinance.

    Returns a DataFrame with columns: date, open, high, low, close, volume
    matching the schema expected by alphasift.daily's enrichment logic.

    Thousands of tickers get fetched per daily scan from a single provider
    (deliberately, so both cross-check windows share one adjustment basis);
    transient rate-limiting or network blips on any single request otherwise
    excludes that stock from the whole scan. Retries with backoff turn most
    of those transient failures into successes instead of a permanent FAILED.
    """
    import yfinance as yf

    clean_ticker = _clean_label(ticker).upper()
    if not clean_ticker:
        raise RuntimeError(f"Invalid US ticker: {ticker!r}")
    requested_days = safe_int(lookback_days, default=120)
    days = max(1, requested_days)
    # Yahoo's end date is exclusive. Include today's completed session; never
    # silently lag one session merely because the machine is in US time.
    timezone = "Asia/Shanghai" if clean_ticker.endswith((".SS", ".SZ", ".BJ")) else "America/New_York"
    local_now = pd.Timestamp.now(tz=timezone)
    end = local_now.normalize().tz_localize(None) + pd.Timedelta(days=1)
    start = end - pd.Timedelta(days=max(days * 2, 180))
    history_range = {"period": "max"} if requested_days == 0 else {
        "start": start.strftime("%Y-%m-%d"), "end": end.strftime("%Y-%m-%d")
    }
    attempts = max(1, int(retries))
    hist = None
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            # The scan already parallelizes by symbol. Disabling yfinance's
            # nested downloader threads avoids curl_cffi lock contention in
            # long-lived jobs; an explicit timeout prevents a single ticker
            # from blocking a full scan.
            hist = yf.download(
                clean_ticker,
                **history_range,
                auto_adjust=True,
                progress=False,
                threads=False,
                timeout=20,
            )
        except Exception as exc:  # noqa: BLE001 -- retried below; final attempt re-raises
            last_error = exc
            hist = None
        if hist is not None and not hist.empty:
            break
        if attempt + 1 < attempts:
            time.sleep(min(1.5 * (2**attempt), 10) + random.uniform(0, 0.5))
    if hist is None or hist.empty:
        if last_error is not None:
            raise RuntimeError(f"yfinance daily history empty for {clean_ticker}") from last_error
        raise RuntimeError(f"yfinance daily history empty for {clean_ticker}")

    hist = _flatten_single_ticker_columns(hist)

    from alphasift.freshness import latest_completed_session

    completed_session = latest_completed_session(
        "cn" if timezone == "Asia/Shanghai" else "us", local_now
    )
    hist = hist[hist.index.strftime("%Y-%m-%d") <= completed_session]
    hist = hist.tail(max(days, 30)).copy() if requested_days else hist.copy()
    hist = hist.rename(columns={
        "Open": "开盘", "High": "最高", "Low": "最低",
        "Close": "收盘", "Volume": "成交量",
    })
    for col in ("开盘", "最高", "最低", "收盘", "成交量"):
        if col in hist.columns:
            hist[col] = _finite_series(hist[col])
    if "收盘" in hist.columns:
        hist = hist[hist["收盘"].notna() & (hist["收盘"] > 0)].copy()
        if hist.empty:
            raise RuntimeError(f"yfinance daily history has no positive finite closes for {clean_ticker}")
    hist.index.name = "日期"
    hist = hist.reset_index()
    hist.attrs["data_source"] = "Yahoo Finance/yfinance adjusted daily OHLCV"
    hist.attrs["retrieved_at"] = pd.Timestamp.now(tz="UTC").isoformat()
    return hist

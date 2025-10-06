from typing import Iterable, Dict
import pandas as pd
from pykrx import stock

FIELDS = ["open", "high", "low", "close", "volume"]

def _fetch_one(ticker: str, start: str, end: str) -> pd.DataFrame:
    df = stock.get_market_ohlcv_by_date(start, end, ticker)
    df.index.name = "date"
    df = df.rename(columns={"시가":"open","고가":"high","저가":"low","종가":"close","거래량":"volume"})[FIELDS]
    return df.astype(float).sort_index()

def _to_multiindex(df_dict: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    frames = []
    for tic, ohlcv in df_dict.items():
        sub = ohlcv[FIELDS].copy()
        sub.columns = pd.MultiIndex.from_product([FIELDS, [tic]], names=["field","ticker"])
        frames.append(sub)
    prices = pd.concat(frames, axis=1).sort_index()
    fields = pd.Index(FIELDS, name="field")
    tickers = pd.Index(sorted(prices.columns.get_level_values(1).unique()), name="ticker")
    return prices.reindex(pd.MultiIndex.from_product([fields, tickers], names=["field","ticker"]), axis=1)

def _align_union(prices: pd.DataFrame) -> pd.DataFrame:
    idx = pd.Index([])
    for f in prices.columns.get_level_values(0).unique():
        idx = idx.union(prices.xs(f, level=0, axis=1).index)
    return prices.reindex(idx).sort_index()

def load_from_pykrx(tickers: Iterable[str], start: str, end: str) -> pd.DataFrame:
    df_dict = {tic: _fetch_one(tic, start, end) for tic in tickers}
    prices = _to_multiindex(df_dict)
    return _align_union(prices)

from typing import Iterable, Dict, List, Tuple
import pandas as pd
import yfinance as yf


FIELDS = ["open", "high", "low", "close", "volume"]


def _fetch_one(ticker: str, start: str, end: str, auto_adjust: bool=False) -> pd.DataFrame:
    data = yf.download(ticker, start=start, end=end, auto_adjust=auto_adjust, progress=False, threads=False)
    if data is None or data.empty:
        raise RuntimeError(f"No data for {ticker}")
    df = data.rename(columns={"Open":"open","High":"high","Low":"low","Close":"close","Volume":"volume"})[FIELDS]
    df.index.name = "date"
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


def load_from_yfinance(tickers: Iterable[str], 
                       start: str, 
                       end: str,
                       auto_adjust: bool=False) -> Tuple[pd.DataFrame, List[str]]:
    
    df_dict: Dict[str, pd.DataFrame] = {}
    failed: List[str] = []

    for tic in tickers:
        try:
            df_dict[tic] = _fetch_one(tic, start, end, auto_adjust=auto_adjust)
        except Exception as e:
            print(f"[WARN] failed to fetch {tic}: {e}")
            failed.append(tic)

    if not df_dict:
        raise RuntimeError("모든 티커 다운로드 실패")

    prices = _to_multiindex(df_dict)
    prices = _align_union(prices)
    return prices, failed


def load_from_yfinance_retry(tickers: Iterable[str], 
                             start: str, 
                             end: str,
                             max_retry: int,
                             name: str) -> Tuple[pd.DataFrame, List[str]]:
    
    all_prices = None
    failed_total = []
    attempt = 0

    while tickers and attempt < max_retry:
        print(f"[INFO] Attempt {attempt+1}, tickers={len(tickers)}")
        prices, failed = load_from_yfinance(tickers, start, end)

        if all_prices is None:
            all_prices = prices
        else:
            all_prices = pd.concat([all_prices, prices], axis=1)

        all_prices.to_csv(f"{name}_auto_save.csv") # 중간 저장

        if not failed:  # 실패 없음
            print("[INFO] 모든 티커 다운로드 성공")
            all_prices.sort_index(axis=1)


        print(f"[WARN] 실패 티커 {len(failed)}개: {failed}")
        failed_total.extend(failed)
        tickers = failed  # 다음 루프에서 실패한 티커만 재시도
        attempt += 1

    if attempt >= max_retry and tickers:
        print(f"[ERROR] {max_retry}번 재시도 후에도 실패한 티커: {tickers}")

    all_prices.sort_index(axis=1)
    all_prices.to_csv(f"{name}.csv")

    

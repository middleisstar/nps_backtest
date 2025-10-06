import pandas as pd
import numpy as np
from typing import Dict, Tuple

from load_yf import load_from_yfinance

# 예시 데이터
prices = pd.read_csv(r"C:\Users\middl\Desktop\nps_backtest\input_data\nps_portfolio_prices.csv", header=[0,1], index_col=0, parse_dates=True)
weights = pd.read_csv(r"C:\Users\middl\Desktop\nps_backtest\input_data\nps_2024_portfolio.csv")
total_weight = weights["자산군 내 비중 (%)"].sum()
weights["normalize_weight"] = weights["자산군 내 비중 (%)"] / total_weight
weights_dict = dict(zip(weights["ticker"], weights["normalize_weight"]))


# 필드 선택(종가, 시가, 고가, 저가, 거래량 중)
def select_field(prices: pd.DataFrame, field: str = "close") -> pd.DataFrame:
    assert isinstance(prices.columns, pd.MultiIndex), "columns must be MultiIndex (field,ticker)"
    assert prices.columns.names == ["field", "ticker"], "columns level names must be ['field','ticker']"
    assert field in prices.columns.get_level_values(0), f"{field=} not in columns"
    out = prices.xs(field, level="field", axis=1)
    return out.reindex(sorted(out.columns), axis=1)


# 각 종목별 일일 수익률 계산
def daily_return(prices: pd.DataFrame, field: str = "close", fill_method: str = "ffill") -> pd.DataFrame:
    px = select_field(prices, field).copy()
    if fill_method:
        px = px.fillna(method=fill_method)
    rets = px.pct_change()
    rets = rets.replace([np.inf, -np.inf], np.nan).fillna(0.0) # 0으로 나눠서 inf/-inf 생기는 것 방지
    return rets # 각 종목별 일일 수익률

daily_return_sample = daily_return(prices)
# print(daily_return_sample)


# 초기 비중으로 시작, 포트폴리오 일일 수익률 계산 및 종목별 일일 수익률에 따라 비중 다시 계산
def portfolio_return_buy_and_hold(rets: pd.DataFrame, init_weights: Dict[str, float]) -> Tuple[pd.Series, pd.DataFrame]:
    w0 = pd.Series(init_weights, dtype=float)
    tickers = sorted(set(rets.columns) & set(w0.index)) # 교집합 티커
    if not tickers:
        raise ValueError("return과 weights의 교집합 ticker가 없습니다.")
    R = rets[tickers].copy() # 교집합 티커만 추출
    w = (w0[tickers] / w0[tickers].sum()).values.astype(float) # 종목별 비중 합이 1이 되도록 정규화

    port, W = [], []
    for _, r in R.iterrows(): #
        # 오늘 포트폴리오 수익률 계산(전일 비중 기준)
        r_vec = r.values.astype(float)
        rp = float(np.dot(w, r_vec))
        port.append(rp)

        # 종목별 비중 업데이트
        denom = 1.0 + rp
        w = w * (1.0 + r_vec) / denom if denom != 0 else w

        # 다시 정규화
        s = w.sum()
        if s != 0: w = w / s
        W.append(w.copy())

    port = pd.Series(port, index=R.index, name="daily_return")
    W = pd.DataFrame(W, index=R.index, columns=tickers)
    return port, W

portfolio_return_sample, weights_sample = portfolio_return_buy_and_hold(daily_return_sample, weights_dict)
# print(portfolio_return_sample)

portfolio_return_sample.to_csv(r"C:\Users\middl\Desktop\nps_backtest\output_data\nps_portfolio_return.csv")
weights_sample.to_csv(r"C:\Users\middl\Desktop\nps_backtest\output_data\nps_weights.csv")
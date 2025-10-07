import pandas as pd
import numpy as np
from typing import Dict, Tuple, Union, List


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


# 초기 비중으로 시작, 포트폴리오 일일 수익률 계산 및 종목별 일일 수익률에 따라 비중 다시 계산
def portfolio_return_buy_and_hold(
        rets: pd.DataFrame, 
        init_weights: Dict[str, float], 
        rebal_date: Union[str, pd.Timestamp, None] = None) -> Tuple[pd.Series, pd.DataFrame]:
    
    if isinstance(rebal_date, str):
        rebal_date = pd.Timestamp(rebal_date)
    if isinstance(rebal_date, pd.Timestamp):
        rebal_date = rebal_date.tz_localize(None) if rebal_date.tz is not None else rebal_date
        rebal_date = rebal_date.normalize()

    w0 = pd.Series(init_weights, dtype=float)
    tickers = sorted(set(rets.columns) & set(w0.index)) # 교집합 티커
    if not tickers:
        raise ValueError("return과 weights의 교집합 ticker가 없습니다.")
    R = rets[tickers].copy() # 교집합 티커만 추출
    w = (w0[tickers] / w0[tickers].sum()).values.astype(float) # 종목별 비중 합이 1이 되도록 정규화

    port, W = [], []
    for d, r in R.iterrows(): #
        # 일일 포트폴리오 수익률 계산(전일 비중 기준)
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

        if rebal_date is not None and d >= rebal_date:
            break
    
    idx = R.index[:len(port)]
    port = pd.Series(port, index=idx, name="daily_return")
    W = pd.DataFrame(W, index=idx, columns=tickers)
    return port, W


# def backtest_with_rebalancings(
#     rets: pd.DataFrame,
#     init_weights: Dict[str, float],
#     schedule: List[Tuple[Union[str, pd.Timestamp], Dict[str, float]]],
#     start_date: Union[str, pd.Timestamp, None] = None,
#     end_date: Union[str, pd.Timestamp, None] = None) -> Tuple[pd.Series, pd.DataFrame]:
    
#     rebal_weights = [init_weights]
#     rebal_dates = []

#     for d, w in schedule:
#         start_date = start_date
#         rebal_weights.append(w)
#         rebal_dates.append(d)

#     rebal_dates.append(end_date)
    
#     all_port, all_W = [], []
#     for weight, date in zip(rebal_weights, rebal_dates):
#         start_date = start_date
#         sub_rets = rets.loc[rets.index > start_date]

#         port, W = portfolio_return_buy_and_hold(sub_rets, weights, date)
#         all_port.append(port)
#         all_W.append(W)

#         start_date = date
    
#     out_port = pd.concat(all_port).sort_index()
#     all_cols = sorted({c for W in all_W for c in W.columns})
#     out_W = pd.concat([W.reindex(columns=all_cols, fill_value=0.0) for W in all_W]).sort_index()

#     return out_port, out_W


def _normalize_date(d: Union[str, pd.Timestamp, None]) -> Union[pd.Timestamp, None]:
    if d is None:
        return None
    if isinstance(d, str):
        d = pd.Timestamp(d)
    if isinstance(d, pd.Timestamp):
        d = d.tz_localize(None) if d.tz is not None else d
        d = d.normalize()
    return d


def backtest_with_rebalancings(
    rets: pd.DataFrame,
    init_weights: Dict[str, float],
    schedule: List[Tuple[Union[str, pd.Timestamp], Dict[str, float]]],
    start_date: Union[str, pd.Timestamp, None] = None,
    end_date: Union[str, pd.Timestamp, None] = None
) -> Tuple[pd.Series, pd.DataFrame]:

    # 0) 날짜 정규화 & 스케줄 정렬
    start_date = _normalize_date(start_date)
    end_date   = _normalize_date(end_date)
    schedule   = [(_normalize_date(d), w) for d, w in schedule]
    schedule.sort(key=lambda x: x[0])

    # 1) 시작/종료 경계값 잡기
    full_idx = rets.index
    if full_idx.empty:
        raise ValueError("rets가 비어 있습니다.")

    cur_start = start_date if start_date is not None else full_idx[0]
    last_end  = end_date if end_date is not None else full_idx[-1]

    # 2) 리밸런싱 weights/dates 목록 구성
    rebal_weights = [init_weights] + [w for _, w in schedule]
    rebal_dates   = [d for d, _ in schedule] + [end_date]  # 마지막은 종료일

    # 3) 구간별 계산
    all_port, all_W = [], []
    for weight, date in zip(rebal_weights, rebal_dates):
        # 상한(다음 리밸런싱 시점) 포함-배제 처리: [cur_start, date)
        if date is None:
            sub = rets.loc[rets.index >= cur_start]
        else:
            sub = rets.loc[(rets.index >= cur_start) & (rets.index < date)]

        if sub.empty:
            cur_start = date  # 다음 루프로 진행
            continue

        # 구간 슬라이스 했으니 rebal_date=None로 깔끔하게 계산
        port, W = portfolio_return_buy_and_hold(sub, weight, rebal_date=None)
        all_port.append(port)
        all_W.append(W)

        # 다음 구간의 시작은 이번 리밸런싱일(= 새 가중치 적용 시점)
        cur_start = date

        # 조기 종료 안전장치
        if date is not None and date > last_end:
            break

    if not all_port:
        return pd.Series(dtype=float, name="daily_return"), pd.DataFrame()

    # 4) 결과 병합 + 정리
    out_port = pd.concat(all_port).sort_index()
    all_cols = sorted({c for wdf in all_W for c in wdf.columns})
    out_W = pd.concat([wdf.reindex(columns=all_cols, fill_value=0.0) for wdf in all_W]).sort_index()

    # 인덱스 중복 제거(혹시 있을 경우)
    out_port = out_port[~out_port.index.duplicated(keep="first")]
    out_W    = out_W[~out_W.index.duplicated(keep="first")]

    # (옵션) 최종적으로 start_date~end_date 범위만 유지하고 싶다면 아래 두 줄 활성화
    # out_port = out_port.loc[(out_port.index >= (start_date or out_port.index[0])) & (out_port.index <= (end_date or out_port.index[-1]))]
    # out_W    = out_W.loc[(out_W.index    >= (start_date or out_W.index[0]))    & (out_W.index    <= (end_date or out_W.index[-1]))]

    return out_port, out_W
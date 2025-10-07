import pandas as pd
import numpy as np
from typing import Dict, Union, Sequence, Optional
import matplotlib.pyplot as plt
import koreanize_matplotlib


def evaluate_portfolio(portfolio_return: pd.DataFrame, rf: float = 0.02, periods_per_year: int = 252) -> None:
    # 결측값 제거
    r = portfolio_return["daily_return"].dropna().astype(float)

    # 누적수익률
    cumulative_return = (1 + r).prod() - 1

    # 연환산수익률
    ann_return = (1 + cumulative_return) ** (periods_per_year / len(r)) - 1

    # 연환산 변동성
    ann_volatility = r.std() * np.sqrt(periods_per_year)

    # Sharpe Ratio
    sharpe_ratio = (ann_return - rf) / ann_volatility if ann_volatility != 0 else np.nan

    # Max Drawdown
    cumulative = (1 + r).cumprod()
    rolling_max = cumulative.cummax()
    drawdown = cumulative / rolling_max - 1
    max_drawdown = drawdown.min()

    # 출력
    print("========== Portfolio Performance ==========")
    print(f"누적수익률 (Cumulative Return): {cumulative_return:.2%}")
    print(f"연환산수익률 (Annualized Return): {ann_return:.2%}")
    print(f"연환산변동성 (Annualized Volatility): {ann_volatility:.2%}")
    print(f"Sharpe Ratio (rf={rf:.2%}): {sharpe_ratio:.3f}")
    print(f"최대 낙폭 (Max Drawdown): {max_drawdown:.2%}")
    print("===========================================")


def _normalize_date(d):
    if isinstance(d, str):
        d = pd.Timestamp(d)
    if isinstance(d, pd.Timestamp):
        d = d.tz_localize(None) if d.tz is not None else d
        d = d.normalize()
    return d


def plot_nav(
    portfolios: Dict[str, Union[pd.DataFrame, pd.Series]],
    start_nav: Union[float, Dict[str, float]] = 100.0,
    out_img: str = r"output_data\portfolio_nav.png",
    rebal_dates: Optional[Union[Sequence[Union[str, pd.Timestamp]],
                                Dict[str, Sequence[Union[str, pd.Timestamp]]]]] = None,
    mark: str = "o",          # 마커 모양
    mark_size: float = 40,    # 마커 크기
    draw_vlines: bool = False, # 공통 리스트일 때만 전역 세로선
    short_vlines: bool = False # dict일 때 해당 시리즈 근처에 짧은 세로선
) -> pd.DataFrame:

    # x축(합집합) 구성 + 입력 정제
    union_index = None
    cleaned_returns = {}
    for label, obj in portfolios.items():
        if isinstance(obj, pd.Series):
            r = obj.copy()
        elif isinstance(obj, pd.DataFrame):
            if "daily_return" not in obj.columns:
                raise ValueError(f"'{label}' DataFrame에 'daily_return' 컬럼이 없습니다.")
            r = obj["daily_return"].copy()
        else:
            raise TypeError(f"'{label}' 값은 Series 또는 DataFrame이어야 합니다.")

        r = pd.to_numeric(r, errors="coerce").dropna()
        cleaned_returns[label] = r
        union_index = r.index if union_index is None else union_index.union(r.index)

    union_index = union_index.sort_values()

    # NAV 계산
    nav_df = pd.DataFrame(index=union_index)
    for label, r in cleaned_returns.items():
        r_u = r.reindex(union_index).fillna(0.0)
        start_val = start_nav[label] if isinstance(start_nav, dict) else float(start_nav)
        nav = (1.0 + r_u).cumprod() * start_val
        nav_df[label] = nav.values

    # 플롯
    plt.figure(figsize=(11, 4.5))
    ax = plt.gca()
    for label in nav_df.columns:
        plt.plot(nav_df.index, nav_df[label], label=label, linewidth=1.8)

    # 라인 색상 매핑(마커/선 색을 곡선과 맞추기)
    line_colors = {}
    for line, label in zip(ax.lines, nav_df.columns):
        line_colors[label] = line.get_color()

    # ── 리밸런싱 마커/세로선 추가 ──
    if rebal_dates is not None:
        # 케이스 1) 공통 리스트: 전역 세로선 옵션 사용 가능
        if not isinstance(rebal_dates, dict):
            dates = [_normalize_date(d) for d in rebal_dates]
            for d in dates:
                # 정확히 없는 날짜는 다음 거래일로 스냅
                if d not in nav_df.index:
                    pos = nav_df.index.searchsorted(d, side="left")
                    if pos >= len(nav_df.index):
                        continue
                    d = nav_df.index[pos]
                if draw_vlines:
                    plt.axvline(d, linewidth=1, alpha=0.3)
                # 모든 라인에 마커
                for label in nav_df.columns:
                    y = nav_df.at[d, label]
                    plt.scatter(d, y, marker=mark, s=mark_size, zorder=4, c=line_colors.get(label))

        # 케이스 2) 포트폴리오별 dict: 전역 세로선은 혼선이므로 사용하지 않음
        else:
            for label, dates in rebal_dates.items():
                if label not in nav_df.columns:
                    continue
                dates = [_normalize_date(d) for d in dates]
                for d in dates:
                    if d not in nav_df.index:
                        pos = nav_df.index.searchsorted(d, side="left")
                        if pos >= len(nav_df.index):
                            continue
                        d = nav_df.index[pos]
                    y = nav_df.at[d, label]

                    # 선택 1) 해당 라인 위에 마커만
                    plt.scatter(d, y, marker=mark, s=mark_size, zorder=6, c=line_colors.get(label))

                    # 선택 2) 짧은 세로선(옵션)
                    if short_vlines:
                        yr = nav_df[label].agg(['min', 'max'])
                        ymin, ymax = float(yr['min']), float(yr['max'])
                        span = ymax - ymin if ymax > ymin else (abs(y) if y != 0 else 1.0)
                        h = 0.03 * span  # 전체 높이의 3%
                        plt.plot([d, d], [y - h/2, y + h/2],
                                 linewidth=1.5, zorder=5, color=line_colors.get(label))

    plt.title("Portfolio NAV", fontsize=13)
    plt.xlabel("Date")
    plt.ylabel("NAV")
    plt.grid(True, alpha=0.3)
    plt.legend(ncol=min(4, len(nav_df.columns)))
    plt.tight_layout()
    plt.savefig(out_img, dpi=150)
    plt.close()
    print(f"그래프 저장 완료: {out_img}")
    return nav_df







nps_return = pd.read_csv(r"C:\Users\middl\Desktop\nps_backtest\output_data\nps_portfolio_return.csv",
                 index_col=0, parse_dates=True)
whalewisdom_return = pd.read_csv(r"C:\Users\middl\Desktop\nps_backtest\output_data\whalewisdom_returns.csv",
                                 index_col=0, parse_dates=True)

evaluate_portfolio(nps_return)

rebal_dict = {
    "국민연금_13f": ["2025-03-31", "2025-06-30"]
}

plot_nav(
    portfolios={"국민연금": nps_return, "국민연금_13f": whalewisdom_return},
    start_nav=10000,
    rebal_dates=rebal_dict,
    draw_vlines=False,
    short_vlines=True,
    mark='X',           # 마커 모양: 별(*)
    mark_size=200       # 마커 크기: 기본(40)보다 크게
)
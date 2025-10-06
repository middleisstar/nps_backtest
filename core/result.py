import pandas as pd
import numpy as np
from typing import Dict, Union
import matplotlib.pyplot as plt
import koreanize_matplotlib


start_nav = 10000
out_img = "nav.png"
nps_return = pd.read_csv(r"C:\Users\middl\Desktop\nps_backtest\output_data\nps_portfolio_return.csv",
                 index_col=0, parse_dates=True)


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


def plot_nav(portfolios: Dict[str, Union[pd.DataFrame, pd.Series]], start_nav: Union[float, Dict[str, float]] = 100.0,
                   out_img: str = "portfolio_nav.png") -> pd.DataFrame:
    
    # x축 계산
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
        
        # float 변환 + 결측 제거(일단 dropna, 이후 합집합 리샘플에서 다시 채움)
        r = pd.to_numeric(r, errors="coerce").dropna()
        cleaned_returns[label] = r
        
        union_index = r.index if union_index is None else union_index.union(r.index)
    
    union_index = union_index.sort_values()
    
    # 포트폴리오별 NAV 계산
    nav_df = pd.DataFrame(index=union_index)
    for label, r in cleaned_returns.items():
        r_u = r.reindex(union_index).fillna(0.0)
        start_val = start_nav[label] if isinstance(start_nav, dict) else float(start_nav)
        nav = (1.0 + r_u).cumprod() * start_val
        nav_df[label] = nav.values
    
    # 시각화
    plt.figure(figsize=(11, 4.5))
    for label in nav_df.columns:
        plt.plot(nav_df.index, nav_df[label], label=label, linewidth=1.8)
    
    plt.title("Portfolio NAV", fontsize=13)
    plt.xlabel("Date")
    plt.ylabel("NAV")
    plt.grid(True, alpha=0.3)
    plt.legend(ncol=min(4, len(nav_df.columns)))
    plt.tight_layout()
    plt.savefig(out_img, dpi=150)
    plt.close()
    print(f"그래프 저장 완료: {out_img}")


evaluate_portfolio(nps_return)

portfolios = {
    "국민연금": nps_return,
}

plot_nav(portfolios, start_nav=100)
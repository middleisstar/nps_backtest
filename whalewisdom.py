from core.load_yf import load_from_yfinance_retry
from core.backtest import daily_return, backtest_with_rebalancings
import pandas as pd
import numpy as np

df1 = pd.read_csv(r"C:\Users\middl\Desktop\nps_backtest\input_data\whalewisdom_241231.csv")
df2 = pd.read_csv(r"C:\Users\middl\Desktop\nps_backtest\input_data\whalewisdom_250331.csv")
df3 = pd.read_csv(r"C:\Users\middl\Desktop\nps_backtest\input_data\whalewisdom_250630.csv")

df1 = df1[df1["% of portfolio"] > 0][["stock", "% of portfolio"]]
df2 = df2[df2["% of portfolio"] > 0][["stock", "% of portfolio"]]
df3 = df3[df3["% of portfolio"] > 0][["stock", "% of portfolio"]]

set1 = set(df1["stock"].str.replace(".","-"))
set2 = set(df2["stock"].str.replace(".","-"))
set3 = set(df3["stock"].str.replace(".","-"))

# tickers = set1.union(set2).union(set3)
# load_from_yfinance_retry(tickers, "2024-12-31", "2025-09-30", 10, "whalewisdom_prices")

init_w = dict(zip(df1["stock"], df1["% of portfolio"]))
rebal_w1 = dict(zip(df2["stock"], df2["% of portfolio"]))
rebal_w2 = dict(zip(df3["stock"], df3["% of portfolio"]))


# print(init_w)

prices = pd.read_csv(r"C:\Users\middl\Desktop\nps_backtest\input_data\whalewisdom_prices.csv", header=[0,1], index_col=0, parse_dates=True)

rets = daily_return(prices, "close", "ffill")
init_weights = init_w
schedule = [
    ("2025-03-31", rebal_w1),
    ("2025-06-30", rebal_w2)
]
start_date = "2024-12-31"
end_date = "2025-09-30"

out_port, out_W = backtest_with_rebalancings(rets, init_weights, schedule, start_date, end_date)

out_port.to_csv("whalewisdom_returns.csv")
out_W.to_csv("whalewisdom_weights.csv")
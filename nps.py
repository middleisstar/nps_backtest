from core.load_yf import load_from_yfinance_retry
from core.backtest import daily_return, portfolio_return_buy_and_hold
import pandas as pd
import numpy as np

weights = pd.read_csv(r"C:\Users\middl\Desktop\nps_backtest\input_data\nps_2024_portfolio.csv")
weights_dict = dict(zip(weights["ticker"], weights["자산군 내 비중 (%)"]))

prices = pd.read_csv(r"C:\Users\middl\Desktop\nps_backtest\input_data\nps_portfolio_prices.csv", header=[0,1], index_col=0, parse_dates=True)

rets = daily_return(prices, "close", "ffill")
init_weights = weights_dict
rebal_date = None

port, W = portfolio_return_buy_and_hold(rets, init_weights, rebal_date)

port.to_csv(r"C:\Users\middl\Desktop\nps_backtest\output_data\nps_portfolio_return.csv")
W.to_csv(r"C:\Users\middl\Desktop\nps_backtest\output_data\nps_weights.csv")
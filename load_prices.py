from core.load_yf import load_from_yfinance

import pandas as pd
import numpy as np


df = pd.read_csv(r"C:\Users\middl\Desktop\nps_backtest\input_data\국민연금 2024년 말 포트폴리오.csv")
tickers = df["ticker"].tolist()

all_prices = None
failed_total = []
attempt = 0
max_retry = 10


while tickers and attempt < max_retry:
        print(f"[INFO] Attempt {attempt+1}, tickers={len(tickers)}")
        prices, failed = load_from_yfinance(tickers, start="2024-12-31", end="2025-09-30")

        if all_prices is None:
            all_prices = prices
        else:
            all_prices = pd.concat([all_prices, prices], axis=1)

        all_prices.to_csv("sample prices.csv") # 중간 저장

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
all_prices.to_csv("nps_portfolio_prices.csv")


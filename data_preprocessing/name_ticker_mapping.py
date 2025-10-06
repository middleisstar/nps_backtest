import requests, pandas as pd, time, json, os
from collections import deque

APIKEY = "c5e4168d-cf23-4226-aa4d-d255e89c175a"
URL = "https://api.openfigi.com/v3/search"
HEADERS = {"Content-Type": "application/json", "X-OPENFIGI-APIKEY": APIKEY}

US_MICS = ["XNAS", "XNYS", "ARCX", "XASE", "IEXG"]

# ---- 1) 레이트리미터: 60초에 20회 ----
WINDOW_SEC = 60
MAX_CALLS = 20
call_times = deque()

def rate_limit():
    now = time.monotonic()
    # 윈도우 밖 타임스탬프 제거
    while call_times and now - call_times[0] > WINDOW_SEC:
        call_times.popleft()
    if len(call_times) >= MAX_CALLS:
        sleep_for = WINDOW_SEC - (now - call_times[0]) + 0.1
        time.sleep(sleep_for)
    call_times.append(time.monotonic())

# ---- 2) 429 등 에러 대비 재시도 ----
def post_with_retry(payload, max_retry=5):
    backoff = 2.0
    for i in range(max_retry):
        rate_limit()
        r = requests.post(URL, headers=HEADERS, json=payload, timeout=30)
        if r.status_code == 429:
            time.sleep(backoff)
            backoff = min(backoff * 1.7, 30)
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError("OpenFIGI 429 지속 발생: 재시도 초과")

# ---- 3) CSV 로드 + 이름 키 준비 ----
oss = pd.read_csv("2024년 말 종목.csv", encoding="utf-8-sig")
oss["name_key"] = (oss["종목명"].astype(str).str.strip().str.upper())

unique_names = oss["name_key"].dropna().unique().tolist()

# ---- 4) 캐시(중복 호출 방지, 재시작 용) ----
CACHE_FILE = "openfigi_search_cache.json"
cache = {}
if os.path.exists(CACHE_FILE):
    with open(CACHE_FILE, "r", encoding="utf-8") as f:
        cache = json.load(f)

rows = []

for idx, name in enumerate(unique_names, 1):
    if name in cache:
        hit = cache[name]
    else:
        hit = None
        # 미국 거래소 우선 탐색
        for mic in US_MICS:
            payload = {
                "query": name, 
                "micCode": mic,
                "marketSecDes": "Equity",
            }
            res = post_with_retry(payload)
            data = res.get("data") or []
            if data:
                hit = data[0]   # 첫 결과 채택
                break
        cache[name] = hit  # 성공/실패 모두 캐시에 기록

    rows.append({
        "name_key": name,
        "ticker": hit.get("ticker") if hit else None,
        "micCode": hit.get("micCode") if hit else None,
        "marketSector": hit.get("marketSector") if hit else None,
        "securityType": hit.get("securityType") if hit else None,
        "securityType2": hit.get("securityType2") if hit else None,
    })

    if idx % 10 == 0:
        # 중간 저장(캐시 + 부분 결과)
        with open(CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(cache, f, ensure_ascii=False)
        pd.DataFrame(rows).to_csv("mapping_progress.csv", index=False, encoding="utf-8-sig")
        print(f"[진행] {idx}/{len(unique_names)}")

# 최종 저장
with open(CACHE_FILE, "w", encoding="utf-8") as f:
    json.dump(cache, f, ensure_ascii=False)

mapping_df = pd.DataFrame(rows)
final = oss.merge(mapping_df, on="name_key", how="left").drop(columns=["name_key"])
final.to_excel("oss_stk_mapped.xlsx", index=False)
print("✅ 완료")

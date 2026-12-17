"""多語系支援（i18n）：繁體中文（zh）、英文（en）、韓文（ko）。"""

from __future__ import annotations

import pandas as pd

LANGS = ("zh", "en", "ko")
LANG_PILL: dict[str, str] = {
    "zh": "繁中",
    "en": "EN",
    "ko": "한국어",
}
LANG_FULL: dict[str, str] = {
    "zh": "🌐 繁體中文",
    "en": "🌐 English",
    "ko": "🌐 한국어",
}


def norm_lang(lang: str | None) -> str:
    if not lang:
        return "zh"
    s = str(lang).strip().lower()
    if s.startswith("en"):
        return "en"
    if s.startswith("ko") or s == "kr":
        return "ko"
    return "zh"


def pick(lang: str | None, zh, en, ko):
    lg = norm_lang(lang)
    if lg == "en":
        return en
    if lg == "ko":
        return ko
    return zh


# ---------------------------------------------------------------------------
# 常見台美股英文／韓文顯示名稱與搜尋別名
# ---------------------------------------------------------------------------
STOCK_NAMES_EN: dict[str, str] = {
    # 台股 ETF
    "0050": "Yuanta Taiwan 50 ETF",
    "006208": "Fubon Taiwan 50 ETF",
    "0056": "Yuanta High Dividend ETF",
    "00878": "Cathay ESG High Dividend ETF",
    "00919": "Capital TIP High Dividend ETF",
    "00981A": "UPAMC Taiwan Growth Active ETF",
    # 台股個股（含熱門快選與盤中巡邏池）
    "2330": "TSMC",
    "2317": "Hon Hai (Foxconn)",
    "2454": "MediaTek",
    "2308": "Delta Electronics",
    "2382": "Quanta Computer",
    "2327": "Yageo",
    "3231": "Wistron",
    "6669": "Wiwynn",
    "2345": "Accton",
    "3017": "Asia Vital Components",
    "2303": "UMC",
    "3711": "ASE Technology",
    "2357": "ASUS",
    "2412": "Chunghwa Telecom",
    "2881": "Fubon Financial",
    "2882": "Cathay Financial",
    "2891": "CTBC Financial",
    "1301": "Formosa Plastics",
    "2603": "Evergreen Marine",
    "2618": "EVA Air",
    "3034": "Novatek",
    "2379": "Realtek",
    "3661": "Alchip Technologies",
    "2408": "Nanya Technology",
    "2376": "Gigabyte",
    "3037": "Unimicron",
    "2368": "Gold Circuit Electronics",
    "1519": "Fortune Electric",
    # 美股科技與 AI 半導體
    "NVDA": "NVIDIA",
    "AAPL": "Apple",
    "MSFT": "Microsoft",
    "GOOGL": "Alphabet (Google)",
    "GOOG": "Alphabet (Google)",
    "AMZN": "Amazon",
    "META": "Meta",
    "AVGO": "Broadcom",
    "AMD": "AMD",
    "TSLA": "Tesla",
    "TSM": "TSMC ADR",
    "ASML": "ASML",
    "ARM": "Arm Holdings",
    "MU": "Micron",
    "INTC": "Intel",
    "QCOM": "Qualcomm",
    "TXN": "Texas Instruments",
    "AMAT": "Applied Materials",
    "LRCX": "Lam Research",
    "KLAC": "KLA",
    "MRVL": "Marvell",
    "SMCI": "Super Micro Computer",
    "PLTR": "Palantir",
    "ORCL": "Oracle",
    "CRM": "Salesforce",
    "ADBE": "Adobe",
    "NFLX": "Netflix",
    "NOW": "ServiceNow",
    "PANW": "Palo Alto Networks",
    "CRWD": "CrowdStrike",
    "SNOW": "Snowflake",
    "APP": "AppLovin",
    "VRT": "Vertiv",
    "ANET": "Arista Networks",
    "DELL": "Dell Technologies",
    "IBM": "IBM",
    "CSCO": "Cisco",
    "UBER": "Uber",
    "COIN": "Coinbase",
    "MSTR": "Strategy (MicroStrategy)",
    # 美股金融、醫療、消費、工業、能源
    "BRK-B": "Berkshire Hathaway",
    "JPM": "JPMorgan Chase",
    "BAC": "Bank of America",
    "GS": "Goldman Sachs",
    "V": "Visa",
    "MA": "Mastercard",
    "LLY": "Eli Lilly",
    "UNH": "UnitedHealth",
    "JNJ": "Johnson & Johnson",
    "ABBV": "AbbVie",
    "MRK": "Merck",
    "ISRG": "Intuitive Surgical",
    "COST": "Costco",
    "WMT": "Walmart",
    "HD": "Home Depot",
    "MCD": "McDonald's",
    "PG": "Procter & Gamble",
    "KO": "Coca-Cola",
    "PEP": "PepsiCo",
    "NKE": "Nike",
    "DIS": "Disney",
    "XOM": "Exxon Mobil",
    "CVX": "Chevron",
    "GE": "GE Aerospace",
    "CAT": "Caterpillar",
    "BA": "Boeing",
    "LMT": "Lockheed Martin",
    "CEG": "Constellation Energy",
    "VST": "Vistra",
    # 美股常用 ETF
    "SPY": "SPDR S&P 500 ETF",
    "VOO": "Vanguard S&P 500 ETF",
    "VTI": "Vanguard Total Stock Market ETF",
    "QQQ": "Invesco QQQ (Nasdaq 100)",
    "QQQM": "Invesco Nasdaq 100 ETF",
    "SOXX": "iShares Semiconductor ETF",
    "SMH": "VanEck Semiconductor ETF",
    "IWM": "iShares Russell 2000 ETF",
    "DIA": "SPDR Dow Jones ETF",
    "SCHD": "Schwab US Dividend Equity ETF",
    "TLT": "iShares 20+ Year Treasury ETF",
    "GLD": "SPDR Gold Shares ETF",
}

STOCK_NAMES_KO: dict[str, str] = {
    # 台股 ETF
    "0050": "유안타 대만50 ETF",
    "006208": "푸본 대만50 ETF",
    "0056": "유안타 고배당 ETF",
    "00878": "캐세이 ESG 고배당 ETF",
    "00919": "캐피탈 대만 고배당 ETF",
    "00981A": "통일 대만성장 액티브 ETF",
    # 台股個股
    "2330": "TSMC (대만반도체)",
    "2317": "폭스콘 (훙하이정밀)",
    "2454": "미디어텍",
    "2308": "델타전자",
    "2382": "콴타컴퓨터",
    "2327": "야게오 (궈쥐)",
    "3231": "위스트론",
    "6669": "위윈",
    "2345": "액톤테크놀로지",
    "3017": "AVC (치훙)",
    "2303": "UMC",
    "3711": "ASE 홀딩스",
    "2357": "에이수스 (ASUS)",
    "2412": "중화전신",
    "2881": "푸본금융지주",
    "2882": "캐세이금융지주",
    "2891": "CTBC 금융지주",
    "1301": "포모사플라스틱",
    "2603": "에버그린해운",
    "2618": "에바항공",
    "3034": "노바텍",
    "2379": "리얼텍",
    "3661": "알칩테크놀로지",
    "2408": "난야테크놀로지",
    "2376": "기가바이트",
    "3037": "유니마이크론",
    "2368": "골드서킷일렉트로닉스",
    "1519": "화청전기",
    # 美股科技與 AI 半導體
    "NVDA": "엔비디아",
    "AAPL": "애플",
    "MSFT": "마이크로소프트",
    "GOOGL": "알파벳 (구글)",
    "GOOG": "알파벳 (구글)",
    "AMZN": "아마존",
    "META": "메타",
    "AVGO": "브로드컴",
    "AMD": "AMD",
    "TSLA": "테슬라",
    "TSM": "TSMC ADR",
    "ASML": "ASML",
    "ARM": "ARM 홀딩스",
    "MU": "마이크론",
    "INTC": "인텔",
    "QCOM": "퀄컴",
    "TXN": "텍사스인스트루먼트",
    "AMAT": "어플라이드머티어리얼즈",
    "LRCX": "램리서치",
    "KLAC": "KLA",
    "MRVL": "마벨테크놀로지",
    "SMCI": "슈퍼마이크로컴퓨터",
    "PLTR": "팔란티어",
    "ORCL": "오라클",
    "CRM": "세일즈포스",
    "ADBE": "어도비",
    "NFLX": "넷플릭스",
    "NOW": "서비스나우",
    "PANW": "팔로알토네트웍스",
    "CRWD": "크라우드스트라이크",
    "SNOW": "스노우플레이크",
    "APP": "앱러빈",
    "VRT": "버티브",
    "ANET": "아리스타네트웍스",
    "DELL": "델테크놀로지스",
    "IBM": "IBM",
    "CSCO": "시스코",
    "UBER": "우버",
    "COIN": "코인베이스",
    "MSTR": "스트래티지 (MSTR)",
    # 美股金融、醫療、消費、工業、能源
    "BRK-B": "버크셔해서웨이",
    "JPM": "JP모건체이스",
    "BAC": "뱅크오브아메리카",
    "GS": "골드만삭스",
    "V": "비자",
    "MA": "마스터카드",
    "LLY": "일라이릴리",
    "UNH": "유나이티드헬스",
    "JNJ": "존슨앤드존슨",
    "ABBV": "애브비",
    "MRK": "머크",
    "ISRG": "인튜이티브서지컬",
    "COST": "코스트코",
    "WMT": "월마트",
    "HD": "홈디포",
    "MCD": "맥도날드",
    "PG": "P&G",
    "KO": "코카콜라",
    "PEP": "펩시코",
    "NKE": "나이키",
    "DIS": "디즈니",
    "XOM": "엑슨모빌",
    "CVX": "셰브론",
    "GE": "GE 에어로스페이스",
    "CAT": "캐터필러",
    "BA": "보잉",
    "LMT": "록히드마틴",
    "CEG": "컨스텔레이션에너지",
    "VST": "비스트라",
    # 美股常用 ETF
    "SPY": "S&P 500 ETF",
    "VOO": "뱅가드 S&P 500 ETF",
    "VTI": "뱅가드 미국 전체시장 ETF",
    "QQQ": "나스닥 100 ETF",
    "QQQM": "나스닥 100 미니 ETF",
    "SOXX": "필라델피아 반도체 ETF",
    "SMH": "반에크 반도체 ETF",
    "IWM": "러셀 2000 ETF",
    "DIA": "다우존스 ETF",
    "SCHD": "슈왑 미국 배당주 ETF",
    "TLT": "미국 장기국채(20년+) ETF",
    "GLD": "금(Gold) ETF",
}

# 額外搜尋別名（支援韓文與常見英文名稱搜尋）
EXTRA_SEARCH_ALIASES: dict[str, str] = {
    # 한국어 별칭
    "대만50": "0050",
    "유안타대만50": "0050",
    "대만반도체": "2330",
    "티에스엠씨": "2330",
    "폭스콘": "2317",
    "훙하이": "2317",
    "미디어텍": "2454",
    "델타전자": "2308",
    "콴타": "2382",
    "야게오": "2327",
    "궈쥐": "2327",
    "위스트론": "3231",
    "위윈": "6669",
    "에이수스": "2357",
    "중화전신": "2412",
    "에버그린": "2603",
    "엔비디아": "NVDA",
    "애플": "AAPL",
    "마이크로소프트": "MSFT",
    "구글": "GOOGL",
    "알파벳": "GOOGL",
    "아마존": "AMZN",
    "메타": "META",
    "페이스북": "META",
    "브로드컴": "AVGO",
    "테슬라": "TSLA",
    "마이크론": "MU",
    "인텔": "INTC",
    "퀄컴": "QCOM",
    "팔란티어": "PLTR",
    "오라클": "ORCL",
    "넷플릭스": "NFLX",
    "크라우드스트라이크": "CRWD",
    "스노우플레이크": "SNOW",
    "코인베이스": "COIN",
    "버크셔": "BRK-B",
    "버크셔해서웨이": "BRK-B",
    "일라이릴리": "LLY",
    "코스트코": "COST",
    "월마트": "WMT",
    "맥도날드": "MCD",
    "코카콜라": "KO",
    "나이키": "NKE",
    "디즈니": "DIS",
    "보잉": "BA",
    "나스닥": "QQQ",
    # English common names (uppercased in parse_inputs)
    "TSMC": "2330",
    "FOXCONN": "2317",
    "MEDIATEK": "2454",
    "YAGEO": "2327",
    "NVIDIA": "NVDA",
    "APPLE": "AAPL",
    "MICROSOFT": "MSFT",
    "GOOGLE": "GOOGL",
    "ALPHABET": "GOOGL",
    "AMAZON": "AMZN",
    "BROADCOM": "AVGO",
    "TESLA": "TSLA",
    "NETFLIX": "NFLX",
    "PALANTIR": "PLTR",
    "ORACLE": "ORCL",
    "MICRON": "MU",
    "QUALCOMM": "QCOM",
    "INTEL": "INTC",
    "BERKSHIRE": "BRK-B",
    "COSTCO": "COST",
    "WALMART": "WMT",
}

PERIOD_KEYS = ("3M", "6M", "1Y", "2Y", "5Y")
PERIOD_MONTHS: dict[str, int] = {"3M": 3, "6M": 6, "1Y": 12, "2Y": 24, "5Y": 60}
PERIOD_LABELS: dict[str, dict[str, str]] = {
    "zh": {"3M": "3個月", "6M": "6個月", "1Y": "1年", "2Y": "2年", "5Y": "5年"},
    "en": {"3M": "3M", "6M": "6M", "1Y": "1Y", "2Y": "2Y", "5Y": "5Y"},
    "ko": {"3M": "3개월", "6M": "6개월", "1Y": "1년", "2Y": "2년", "5Y": "5년"},
}

FACTOR_NAMES_I18N: dict[str, dict[str, str]] = {
    "zh": {
        "tech": "📈 技術與波浪",
        "chips": "🏦 籌碼面",
        "fund": "📊 基本面",
        "value": "💰 估值",
        "news": "📰 消息面",
    },
    "en": {
        "tech": "📈 Tech & Waves",
        "chips": "🏦 Institutional / Flow",
        "fund": "📊 Fundamentals",
        "value": "💰 Valuation",
        "news": "📰 News Sentiment",
    },
    "ko": {
        "tech": "📈 기술·파동",
        "chips": "🏦 수급·자금흐름",
        "fund": "📊 펀더멘털",
        "value": "💰 밸류에이션",
        "news": "📰 뉴스 심리",
    },
}


def factor_names(lang: str = "zh") -> dict[str, str]:
    return FACTOR_NAMES_I18N[norm_lang(lang)]


# ---------------------------------------------------------------------------
# DataFrame 欄位與儲存格多語系轉換（維持內部欄位名稱不變，顯示時即時翻譯）
# ---------------------------------------------------------------------------
DF_COL_MAP: dict[str, tuple[str, str]] = {
    # model.backtest
    "持有期間": ("Holding Period", "보유 기간"),
    "訊號次數": ("Signals", "신호 횟수"),
    "訊號勝率": ("Signal Win %", "신호 승률"),
    "訊號平均報酬": ("Signal Avg Ret", "신호 평균수익"),
    "訊號報酬中位數": ("Signal Median Ret", "신호 중앙값"),
    "隨便哪天買的勝率": ("Random Day Win %", "임의매수 승률"),
    "隨便哪天買的平均報酬": ("Random Day Avg Ret", "임의매수 평균수익"),
    "日期": ("Date", "날짜"),
    "買進價": ("Entry Price", "매수가"),
    "分數": ("Score", "점수"),
    "1 個月後報酬": ("1M Return", "1개월 후 수익률"),
    "3 個月後報酬": ("3M Return", "3개월 후 수익률"),
    "6 個月後報酬": ("6M Return", "6개월 후 수익률"),
    "動態停損停利報酬(60日內)": ("ATR Dynamic Exit (≤60d)", "ATR 동적 손절·익절(60일내)"),
    # keybar.backtest_events
    "期間": ("Period", "구간"),
    "有效K日期": ("Key Bar Date", "유효캔들 일자"),
    "確認日期": ("Confirm Date", "확인 일자"),
    "確認方式": ("Confirmation", "확인 방식"),
    "進場價": ("Entry Price", "진입가"),
    "K低停損": ("K-Low Stop", "K저가 손절선"),
    "停損距離": ("Stop Dist %", "손절 거리"),
    "1個月後報酬": ("1M Return", "1개월 후 수익률"),
    "3個月後報酬": ("3M Return", "3개월 후 수익률"),
    "1季後報酬": ("1Q Return", "1분기 후 수익률"),
    "半年後報酬": ("6M Return", "6개월 후 수익률"),
    "期間內跌破K低": ("Broke K-Low", "기간내 K저가 이탈"),
    # waves.match_historical_patterns
    "排名": ("Rank", "순위"),
    "歷史日期": ("Historical Date", "과거 일자"),
    "相似度": ("Similarity", "유사도"),
    "當時RSI": ("RSI Then", "당시 RSI"),
    "1個月內最深再跌": ("1M Max Drawdown", "1개월내 최대하락"),
    "3個月內最高漲幅": ("3M Max Gain", "3개월내 최대상승"),
    # model.performance
    "總報酬": ("Total Return", "총수익률"),
    "年化報酬": ("CAGR", "연환산 수익률"),
    "年化波動度": ("Annualized Vol", "연환산 변동성"),
    "最大回撤": ("Max Drawdown", "최대 낙폭(MDD)"),
    "報酬/風險比": ("Return / Risk", "수익/위험비"),
    # scanner
    "名單": ("Watch", "관심"),
    "代號": ("Ticker", "코드"),
    "名稱": ("Name", "종목명"),
    "類型": ("Stage", "분류"),
    "訊號": ("Signals", "신호"),
    "收盤": ("Close", "종가"),
    "漲跌%": ("Chg %", "등락%"),
    "成交值(億台幣)": ("Turnover (100M TWD)", "거래대금(억 TWD)"),
    "成交值(億美元)": ("Turnover ($100M)", "거래대금(억 USD)"),
    "成交值(億)": ("Turnover (100M)", "거래대금(억)"),
    "K高": ("K-High", "K고가"),
    "K低(停損)": ("K-Low (Stop)", "K저가(손절)"),
    "距K低%": ("To K-Low %", "K저가 대비%"),
    "買進時機": ("Buy Timing", "매수 타이밍"),
    "波浪階段": ("Wave Stage", "파동 단계"),
    "波浪情境": ("Wave Context", "파동 맥락"),
}

DF_CELL_MAP: dict[str, tuple[str, str]] = {
    "1 個月": ("1 Month", "1개월"),
    "3 個月": ("3 Months", "3개월"),
    "6 個月": ("6 Months", "6개월"),
    "1個月": ("1 Month", "1개월"),
    "3個月": ("3 Months", "3개월"),
    "1季": ("1 Quarter", "1분기"),
    "半年": ("6 Months", "6개월"),
    "2016–2020": ("2016–2020", "2016–2020"),
    "2021 至今": ("2021–Present", "2021~현재"),
    "突破K高": ("Break Above K-High", "K고가 돌파"),
    "回測1/2不破": ("Hold 1/2 Body Retest", "몸통 1/2 지지 반등"),
    "剛啟動": ("Just Triggered", "막 시동"),
    "準備啟動": ("Setting Up", "시동 준비"),
    "拉回買點": ("Pullback Buy", "눌림목 매수"),
}

SIGNAL_TOKEN_MAP: dict[str, tuple[str, str]] = {
    "🧘 長線起漲確認": ("🧘 Long-Term Breakout Confirmed", "🧘 장기 시동 확인"),
    "🧘 長線等待確認": ("🧘 Long-Term Awaiting Confirm", "🧘 장기 확인 대기"),
    "🚶 中線起漲確認": ("🚶 Mid-Term Breakout Confirmed", "🚶 중기 시동 확인"),
    "🚶 中線等待確認": ("🚶 Mid-Term Awaiting Confirm", "🚶 중기 확인 대기"),
    "🎯 拉回買點": ("🎯 Pullback Buy", "🎯 눌림목 매수"),
}


def col_label(col: str, lang: str = "zh") -> str:
    lg = norm_lang(lang)
    if lg == "zh" or col not in DF_COL_MAP:
        return col
    return DF_COL_MAP[col][0 if lg == "en" else 1]


def cell_label(val, lang: str = "zh"):
    lg = norm_lang(lang)
    if lg == "zh" or not isinstance(val, str):
        return val
    idx = 0 if lg == "en" else 1
    if val in DF_CELL_MAP:
        return DF_CELL_MAP[val][idx]
    if "、" in val or val in SIGNAL_TOKEN_MAP:
        parts = [SIGNAL_TOKEN_MAP.get(p, (p, p))[idx] for p in val.split("、")]
        sep = ", " if lg == "en" else " · "
        return sep.join(parts)
    return val


def localize_df(df: pd.DataFrame, lang: str = "zh") -> pd.DataFrame:
    lg = norm_lang(lang)
    if lg == "zh" or df.empty:
        return df
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_string_dtype(out[c]) or out[c].dtype == object:
            out[c] = out[c].map(lambda v: cell_label(v, lg))
    out = out.rename(columns={c: col_label(c, lg) for c in out.columns})
    return out


def localize_col_cfg(cfg: dict, lang: str = "zh") -> dict:
    lg = norm_lang(lang)
    if lg == "zh":
        return cfg
    return {col_label(k, lg): v for k, v in cfg.items()}


SECTOR_MAP: dict[str, tuple[str, str]] = {
    "Technology": ("科技", "기술(IT)"),
    "Financial Services": ("金融服務", "금융서비스"),
    "Healthcare": ("醫療保健", "헬스케어"),
    "Consumer Cyclical": ("非必需消費", "경기소비재"),
    "Communication Services": ("通訊服務", "커뮤니케이션"),
    "Industrials": ("工業", "산업재"),
    "Consumer Defensive": ("必需消費", "필수소비재"),
    "Energy": ("能源", "에너지"),
    "Utilities": ("公用事業", "유틸리티"),
    "Real Estate": ("不動產", "부동산"),
    "Basic Materials": ("原物料", "소재"),
}


def sector_label(sector: str, lang: str = "zh") -> str:
    lg = norm_lang(lang)
    if lg == "en" or sector not in SECTOR_MAP:
        return sector
    return SECTOR_MAP[sector][0 if lg == "zh" else 1]


def research_callout(is_tw: bool, lang: str = "zh") -> str:
    lg = norm_lang(lang)
    if is_tw:
        if lg == "en":
            return (
                "📚 **🇹🇼 Empirical Study on 14 Taiwan Large-Caps Since 2016** (Excess = Signal Return − Random-Day Buy on Same Stock)\n\n"
                "- **Long-Term (Weekly Key Bar) is Most Reliable**: 1-quarter hold across 120 signals achieved a **69.2%** win rate (vs. 63.5% random), average excess return **+8.5%** (+5.2% in 2016–2020, +10.3% since 2021).\n"
                "- **Mid-Term (Daily Key Bar) is Less Consistent**: 3-month hold averaged +3.9% excess return, with win rate similar to random entry (+0.6% in 2016–2020).\n"
                "- **Always Wait for Confirmation**: Buying on the Key Bar day itself breaks below K-Low within 20 days ~55% of the time; waiting for confirmation drops this to ~38%.\n"
                "- **Short-Term (1 Week) Has No Statistical Edge**, and **Bearish Key Bars are short-term risk alerts—not sell signals**."
            )
        if lg == "ko":
            return (
                "📚 **🇹🇼 대만 대형주 14종목 2016년 이후 실증 연구** (초과수익 = 신호 수익률 − 동일 종목 임의일 매수)\n\n"
                "- **장기(주봉 유효 캔들)가 가장 안정적**: 1분기 보유 120회 기준 승률 **69.2%**(임의매수 63.5%), 평균 초과수익 **+8.5%**(2016–2020 +5.2%, 2021년 이후 +10.3%).\n"
                "- **중기(일봉 유효 캔들)는 변동성 존재**: 3개월 보유 평균 초과수익 +3.9%, 승률은 임의매수와 유사(2016–2020 +0.6%).\n"
                "- **반드시 확인 후 진입**: 유효 캔들 당일 바로 매수하면 20일 내 K저가 이탈 확률이 약 55%지만, 상승 확인 후 진입하면 약 38%로 낮아집니다.\n"
                "- **단기(1주)는 통계적 우위가 없으며**, **유효 음봉은 단기 주의 신호일 뿐 매도 신호가 아닙니다**."
            )
        return (
            "📚 **🇹🇼 14 檔台股大型股、2016 年起整體研究**（超額 = 訊號報酬 − 同一檔隨便哪天買）\n\n"
            "- **長線（週線有效K）最穩定**：持有 1 季 120 次，勝率 69.2%（隨便買 63.5%），平均超額 +8.5%；2016–2020 +5.2%、2021 年後 +10.3%。\n"
            "- **中線（日線有效K）不穩定**：持有 3 個月平均超額 +3.9%，但勝率與隨便買打平；2016–2020 只有 +0.6%。\n"
            "- **一定要等確認**：有效K當天就買，約 55% 會在 20 天內跌破K低；等確認後降到約 38%。\n"
            "- **短線（1 週）沒有優勢**；**有效黑K不是賣出訊號**。"
        )

    if lg == "en":
        return (
            "📚 **🇺🇸 Empirical Study on 15 US Mega-Caps Since 2016** (NVDA, AAPL, MSFT, AMZN, GOOGL, META, AVGO, TSLA, AMD, JPM, UNH, COST, LLY, XOM, WMT)\n\n"
            "- **System 1 — Pullback Buy (Threshold 70)**: 3-month hold across 714 signals achieved a **67.9%** win rate and **+8.0%** avg return (on par with random-day buy at 68.1% / +8.0%, slightly outperforming on 9 of 15 stocks).\n"
            "- **System 2 — Key Bar Breakout (Daily / Weekly)**: ~65% win rate over 3 months (+6% to +7.6% avg), and **76.8%** win rate over 6 months on weekly signals (+18.2% avg). However, due to strong secular uptrends in US leaders and post-earnings gap pullbacks, **average excess return trails random-day entry by −1.7% to −3.2%**.\n"
            "- **Practical Takeaway**: For US stocks, the primary value of both systems is **providing objective stabilization criteria and disciplined K-Low / ATR stops to avoid chasing tops or catching falling knives**, rather than beating long-term DCA."
        )
    if lg == "ko":
        return (
            "📚 **🇺🇸 미국 대표 대형주 15종목 2016년 이후 실증 연구** (NVDA, AAPL, MSFT, AMZN, GOOGL, META, AVGO, TSLA, AMD, JPM, UNH, COST, LLY, XOM, WMT)\n\n"
            "- **모델 1 — 눌림목 매수 (기준 70점)**: 3개월 보유 714회 기준 승률 **67.9%**, 평균 수익률 **+8.0%**(임의매수 68.1% / +8.0%와 동등, 15종목 중 9종목 소폭 우위).\n"
            "- **모델 2 — 유효 캔들 돌파 (일봉 / 주봉)**: 3개월 보유 승률 약 65%(평균 +6%~+7.6%), 6개월 주봉 승률 **76.8%**(평균 +18.2%). 다만 미국 빅테크의 강한 장기 우상향 및 실적 갭상승 후 단기 조정 특성상 **평균 초과수익은 임의매수 대비 약 −1.7%~−3.2%**입니다.\n"
            "- **실전 해석**: 미국 주식에서 두 신호의 핵심 가치는 장기 적립식 보유를 이기는 것이 아니라, **명확한 하락 진정 확인과 K저가·ATR 손절 원칙을 제공해 추격 매수와 떨어지는 칼날 잡기를 방지하는 것**입니다."
        )
    return (
        "📚 **🇺🇸 15 檔美股龍頭股、2016 年起實測研究**（NVDA、AAPL、MSFT、AMZN、GOOGL、META、AVGO、TSLA、AMD、JPM、UNH、COST、LLY、XOM、WMT）\n\n"
        "- **第一套拉回買（門檻 70）**：持有 3 個月 714 次，勝率 **67.9%**、平均報酬 **+8.0%**（與隨便買 68.1%／+8.0% 打平，15 檔中 9 檔略勝）。\n"
        "- **第二套有效K（中線日線／長線週線）**：持有 3 個月勝率約 65%（平均 +6%～+7.6%），持有半年週線勝率 **76.8%**（平均 +18.2%），"
        "但因為美股權值股長期上漲趨勢極強、且財報日跳空後常短線拉回，**平均超額報酬低於「隨便哪天買」（約 −1.7%～−3.2%）**。\n"
        "- **實戰解讀**：在美股上，這兩套訊號的主要價值在於「**提供明確的止跌條件、K低／ATR 停損紀律，避免追高與接刀**」，"
        "而不是保證打敗長期定期定額持有。"
    )


def scan_rules_callout(lang: str = "zh") -> str:
    lg = norm_lang(lang)
    if lg == "en":
        return (
            "**Three Radar Categories** (Shared rules for Taiwan & US markets)\n\n"
            "- **Just Triggered**: Mid-term (Daily Bullish Key Bar + rising 240MA) confirmed within 5 days, or Long-term (Weekly Bullish Key Bar + rising 40W MA) confirmed within 2 weeks.\n"
            "- **Setting Up**: A Bullish Key Bar has appeared; waiting for a close above K-High or a successful retest of the 1/2 body level. Invalidated if close drops below K-Low.\n"
            "- **Pullback Buy**: Buy Timing score meets threshold and passes the stabilization gate (TW scans omit the institutional filter during batch scan; full institutional check runs once added to Watchlist)."
        )
    if lg == "ko":
        return (
            "**3가지 레이더 분류 안내** (대만·미국 공통 규칙 적용)\n\n"
            "- **막 시동**: 중기(일봉 유효 양봉 + 240일선 우상향) 5일 이내 시동 확인, 또는 장기(주봉 유효 양봉 + 40주선 우상향) 2주 이내 시동 확인.\n"
            "- **시동 준비**: 유효 양봉 출현 후 K고가 돌파 또는 몸통 1/2 지지 반등을 대기 중(종가가 K저가 이탈 시 무효화).\n"
            "- **눌림목 매수**: 매수 타이밍 점수가 기준치를 넘고 하락 진정 관문을 통과한 종목(대만주 일괄 스캔 시에는 수급 필터를 생략하며, 관심종목 추가 시 정밀 수급 분석이 적용됩니다)."
        )
    return (
        "**三種分類說明**（台股與美股共用同一套規則）\n\n"
        "- **剛啟動**：中線（日線有效紅K + 年線向上）5 天內確認起漲，或長線（週線有效紅K + 40 週線向上）2 週內確認起漲。\n"
        "- **準備啟動**：有效紅K已出現，等待站上 K高 或回測實體 1/2 不破轉強；跌破 K低 即失效。\n"
        "- **拉回買點**：買進時機達門檻且已通過止跌閘門（台股掃描時未含籌碼濾網，加入名單後會完整補查）。"
    )


def help_markdown(
    lang: str,
    no_reversal_cap: int,
    chips_min: int,
    daily_min_ret: float,
    weekly_min_ret: float,
    threshold: int,
    rr_min: float,
    gemini_model: str,
) -> str:
    lg = norm_lang(lang)
    if lg == "en":
        return f"""
### Quick Start
1. **Add Stocks (TW & US Supported)**: Type any ticker or stock name (e.g., `2330`, `TSMC`, `NVDA`, `AAPL`, `SPY`) into the top search bar and press Enter, or click **"⚡ Quick Picks"** in the top right.
2. **Switch Stocks & Languages**: Click any pill button below the search bar (🇹🇼 Taiwan / 🇺🇸 US). Both your watchlist (`?s=...`) and UI language (`?lang=en`) are automatically saved in the URL for easy bookmarking.
3. **Chart-First & 30-Second Summary**: View the status card → main candlestick chart → 3-column summary at a glance, with detailed tabs below (**🤖 AI Analyst** is the first sub-tab).
4. **Discover New Setups**: Open **"🚀 Breakout Radar"** to scan **🇹🇼 Taiwan Top 100–300 by Turnover** or **🇺🇸 US Top 105 Leaders / 40 AI & Tech Stocks**.

### Two Independent Entry Signal Systems
| Signal System | Core Logic | Best For |
|---|---|---|
| 🎯 **Buy Timing (Pullback Buy)** | Long-term uptrend + Fibonacci pullback (32%–68%) + oversold within 10 days + stabilization gate (capped at {no_reversal_cap} before stabilizing); TW stocks also apply an institutional filter (≥ {chips_min}) | Buying dips near support in healthy uptrends |
| 🕯️ **Key Bar Breakout (Momentum)** | High-volume wide-range bullish bar in an uptrend (Daily ≥ {daily_min_ret:.0%}, Weekly ≥ {weekly_min_ret:.0%}), confirmed within the window by breaking K-High or holding 1/2 body retest | Trading confirmed breakouts with K-Low stop discipline |

- **Higher Buy Timing score doesn't guarantee higher certainty**: Treat the threshold (default **{threshold}**) as a qualifying bar alongside institutional/money flow, Risk/Reward ratio (≥ {rr_min}), and market weather. Confluence when both systems turn bullish carries stronger conviction.
- **Taiwan vs. US Market Differences**:
  - **Market Benchmark**: Taiwan stocks compare against `0050`; US stocks compare against `SPY` (S&P 500).
  - **Institutional / Money Flow**: Taiwan provides daily Foreign/Trust/Dealer net buys and margin balance (used as a filter); US markets display **Institutional %, Short % of Float, and OBV / Up-Volume flow** for reference.
  - **Fundamentals & Position Sizing**: Taiwan shows monthly revenue, quarterly EPS, PER bands, and TWD board lots (1,000 shares); US shows quarterly charts, Forward PE, Wall Street target prices, and USD share sizing.

### 🤖 AI Intraday Assistant (4 Personalities / 2-Stage Low-Token Design)
- **4 Modes**: `🔥 Enthusiastic (5m)`, `🙂 Normal (15m)`, `🧘 Calm (30m)`, `🔇 Off`.
- **Zero-Waste Token Design**: Stage 1 scans your watchlist + hot TW/US stocks in pure Python (0 tokens) and only invokes Gemini when volume ignition, 20-day breakout/near-breakout, or sharp watchlist drop is detected. Identical alerts share a 60-minute cache and auto-sleep when markets are closed.
- **Note**: Intraday full-day volume is estimated proportionally from elapsed trading minutes (a proxy signal, not raw broker-level order flow).

### 🤖 AI Analyst
Synthesizes Elliott Wave & Fibonacci levels, Key Bar radar, institutional/money flow, fundamentals, valuation, news, and ATR risk levels via Gemini (`{gemini_model}` with automatic Flash fallback) into a plain-language conclusion, Bull vs. Bear debate, and If-Then trading playbook.

⚠️ Historical backtests exclude fees, taxes, and slippage, and past performance does not guarantee future results. For educational and research purposes only—not investment advice.
"""
    if lg == "ko":
        return f"""
### 빠른 시작 가이드
1. **종목 추가 (대만·미국 주식 통합 지원)**: 상단 검색창에 종목 코드나 이름(예: `2330`, `TSMC`, `NVDA`, `엔비디아`, `SPY`)을 입력하고 Enter를 누르거나, 우측 상단 「**⚡ 인기 종목**」에서 원클릭으로 추가하세요.
2. **종목 및 언어 전환**: 검색창 아래 알약(Pill) 버튼으로 종목을 전환할 수 있으며(🇹🇼 대만 / 🇺🇸 미국), 관심종목(`?s=...`)과 인터페이스 언어(`?lang=ko`)가 URL에 자동 저장되어 북마크·공유가 간편합니다.
3. **차트 우선 & 30초 핵심 요약**: 상태 카드 → 메인 캔들 차트 → 3단 핵심 요약을 한눈에 확인하고, 하단 세부 탭(첫 번째 탭 **🤖 AI 분석 & 매수 레이더**)에서 심층 데이터를 살펴보세요.
4. **관심종목 외 유망주 발굴**: 「**🚀 급등 레이더**」에서 **🇹🇼 대만 거래대금 상위 100~300위** 또는 **🇺🇸 미국 핵심 대형주 105선 / AI·반도체 40선**을 스캔할 수 있습니다.

### 두 가지 독립 매수 신호 체계
| 신호 체계 | 핵심 로직 | 적합한 투자 스타일 |
|---|---|---|
| 🎯 **매수 타이밍 (눌림목 매수)** | 장기 상승 추세 + 피보나치 되돌림(32%~68%) + 최근 10일 내 과매도 + 하락 진정 관문(미진정 시 최대 {no_reversal_cap}점 제한) + 대만주 수급 필터(≥ {chips_min}점) | 상승 추세 중 지지선 부근 분할 매수 선호 |
| 🕯️ **유효 캔들 시동 (돌파 추세추종)** | 상승 추세에서 거래량 실린 장대양봉 출현(일봉 ≥ {daily_min_ret:.0%}, 주봉 ≥ {weekly_min_ret:.0%}) 후 기한 내 K고가 돌파 또는 몸통 1/2 지지 확인 | 추세 전환 확인 후 진입·K저가 손절 원칙 선호 |

- **매수 타이밍 점수는 높을수록 무조건 안전한 것이 아닙니다**: 기본 기준치(**{threshold}점**)를 통과 기준으로 삼고 수급·자금흐름, 손익비(≥ {rr_min}), 시장 기상도와 함께 종합 판단하세요. 두 신호가 동시에 강세일 때 신뢰도가 높아집니다.
- **대만 주식 vs. 미국 주식 차이점**:
  - **시장 벤치마크**: 대만주는 `0050`, 미국주는 `SPY`(S&P 500) 대비 상대강도(RS)를 비교합니다.
  - **수급·자금흐름**: 대만주는 일별 외국인·투신·자영 3대 법인 수급 및 신용잔고 필터를 제공하며, 미국주는 **기관 보유 비중, 공매도 비율(Short %), OBV 및 양봉 거래량 비중**을 참고 지표로 표시합니다.
  - **펀더멘털 & 포지션 계산기**: 대만주는 월매출·분기 EPS·PER 밴드 및 대만달러(TWD, 1장=1,000주) 기준, 미국주는 분기 실적 차트·선행 PER·월가 목표주가 및 달러(USD) 주수 기준으로 계산합니다.

### 🤖 AI 장중 인터랙티브 비서 (4단계 성향 / 저토큰 2단계 설계)
- **4가지 알림 모드**: `🔥 적극·열정 (5분)`, `🙂 보통 (15분)`, `🧘 침착 (30분)`, `🔇 자동 알림 끄기`.
- **토큰 절약 2단계 구조**: 1단계는 파이썬 규칙 엔진(0 토큰)이 관심종목과 대만·미국 인기주를 순찰하고, **대량 거래량 점화·20일 신고가 돌파/임박·관심종목 급락**이 포착될 때만 AI가 짧은 브리핑을 작성합니다(60분 캐시 공유, 휴장 시 자동 절전).
- **참고**: 장중 예상 거래량은 개장 경과 시간 비율로 추정한 대리 지표이며 실제 증권사 창구별 실시간 대량 주문 내역이 아닙니다.

### 🤖 AI 애널리스트
엘리엇 파동·피보나치, 유효 캔들 레이더, 수급·자금흐름, 실적·밸류에이션, 뉴스, ATR 손절가를 종합해 Gemini(`{gemini_model}`, 장애 시 Flash 모델 자동 폴백)가 핵심 결론, 강세 vs 약세 토론, If-Then 실전 시나리오를 한국어로 풀어드립니다.

⚠️ 과거 백테스트 결과는 수수료·세금·슬리피지를 포함하지 않으며 미래 수익을 보장하지 않습니다. 본 도구는 학습 및 참고용이며 투자 권유가 아닙니다.
"""
    return f"""
### 怎麼快速上手
1. **加入股票（台股＋美股通用）**：在最上方搜尋框輸入代號或中文名稱（如 `2330`、`台積電`、`NVDA`、`輝達`、`SPY`）按 Enter，或點右上角 **「⚡ 熱門快選」** 一鍵加入。
2. **切換股票與語系**：點搜尋框下方的藥丸按鈕切換標的（🇹🇼 台股／🇺🇸 美股），右上角可一鍵切換 **繁中／EN／한국어**，網址會自動記住名單與語系。
3. **先看圖、30 秒看懂結論**：一進入就是「狀態卡 → K 線主圖 → 3 欄重點結論」，細節分層收在下方子分頁；**🤖 AI 分析師**放在第一個子分頁。
4. **找名單外的機會**：到 **「🚀 起漲雷達」**，可切換掃描 **🇹🇼 台股（成交值前 100–300 大）** 或 **🇺🇸 美股（熱門權值 105 檔／AI 科技 40 檔）**。

### 兩套獨立買點訊號
| 訊號 | 邏輯 | 適合誰 |
|---|---|---|
| 🎯 **買進時機（拉回買）** | 長多趨勢 ＋ 黃金分割回檔（32%～68%）＋ 近 10 日曾超賣 ＋ 今天止跌（未止跌最高鎖 {no_reversal_cap} 分）；台股另加籌碼濾網（≥ {chips_min} 分） | 喜歡等拉回買在相對低檔 |
| 🕯️ **有效K起漲（突破追強）** | 多頭下出現放量飽滿紅K（日線 ≥ {daily_min_ret:.0%}、週線 ≥ {weekly_min_ret:.0%}），並在期限內確認（突破 K高 或回測實體 1/2 不破轉強） | 喜歡等轉強確認、守 K低 停損 |

- **買進時機分數不是愈高愈穩**：請把它當作及格門檻（預設 **{threshold} 分**），搭配籌碼／資金流、風險報酬比（≥ {rr_min}）與大盤環境綜合看；兩套訊號同時偏多時共振更有參考價值。
- **台股 vs. 美股差異**：
  - **大盤基準**：台股對比 `0050`，美股對比 `SPY`（S&P 500）。
  - **籌碼面**：台股有每日三大法人與融資（含籌碼濾網）；美股制度無此資料，改顯示**機構持股 %、空單比例與 OBV 資金流**（參考用）。
  - **基本面與部位計算機**：台股看月營收／季報／台幣張數；美股看季報圖表／預估本益比／華爾街目標價／美元股數。

### 🤖 AI 盤中互動助理（4 段頻率／個性，省 Token 兩段式設計）
- **4 種互動等級**：`🔥 積極熱情（5 分鐘）`、`🙂 普通（15 分鐘）`、`🧘 沉穩（30 分鐘）`、`🔇 不主動提示（關閉）`。
- **低 Token 消耗設計**：第一關先由程式（0 Token）掃描觀察名單＋台美熱門股，只在發現**疑似大資金放量點火、突破／逼近 20 日高、或觀察名單急跌**時，才由 AI 寫 2–3 句口語互動；同一組異動 60 分鐘內共用快取、休市時段自動休眠。
- **提醒**：盤中量能放大是依據開盤進度估算全天預估量（代理訊號），並非真實券商分點即時大戶明細；不會發聲、也不會在關掉網頁後推送手機通知。

### 🤖 AI 分析師
整合所有技術波浪、有效K、籌碼／資金流、財報估值、新聞與風控價位交給 Gemini（目前 `{gemini_model}`，失敗自動退回其他 Flash 模型），產出白話結論、多空辯論與 If-Then 操作劇本。

⚠️ 過去回測表現不代表未來，且不計手續費、稅與滑價。本工具僅供學習參考，不構成投資建議。
"""


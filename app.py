"""股票分析小幫手 v3.5（台股 × 美股通用版・看圖優先介面・繁中 / EN / 한국어 三語系）

版面：最上方「語系切換／搜尋／快選／觀察名單」→ 個股狀態卡與 K 線主圖 → 30 秒看懂結論 → 細節分頁；另有「🚀 起漲雷達（台股／美股）」。
啟動方式：uv run streamlit run app.py
"""

from __future__ import annotations

import hmac
import json
import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from ai import BEST_MODEL, analyst_comment, chat_reply, classify_news, news_to_score, pulse_comment, rule_based_comment
from analysis import (
    CHIPS_MIN,
    RR_MIN,
    analyze_raw,
    build_composite,
    build_context,
    chips_ok_series,
    factor_summary,
    final_label,
    keybar_summary_row,
    localize_analysis,
    timing_series,
)
from data import parse_inputs, short_stock_label
from factors import WEIGHTS, explain_chips, explain_fund, explain_us_flow, explain_value
from i18n import (
    LANG_FULL,
    LANG_PILL,
    LANGS,
    PERIOD_KEYS,
    PERIOD_LABELS,
    PERIOD_MONTHS,
    col_label,
    factor_names,
    help_markdown,
    localize_col_cfg,
    localize_df,
    norm_lang,
    pick,
    research_callout,
    scan_rules_callout,
)
from keybar import DAILY, WEEKLY
from live_pulse import PROFILES, market_status_now, profile_info, scan_live_pulse
from model import HORIZONS, NO_REVERSAL_CAP, backtest, explain, performance
from scanner import fetch_quotes, load_last_scan, scan, scan_us
from sources import is_taiwan

# ---------------------------------------------------------------------------
# 語系初始化（優先讀取 session_state，其次讀取網址 ?lang=zh|en|ko）
# ---------------------------------------------------------------------------
ss = st.session_state
if "lang" not in ss:
    ss.lang = norm_lang(st.query_params.get("lang", "zh"))
lang = norm_lang(ss.lang)
if ss.get("lang_ctrl") not in LANGS:
    ss.lang_ctrl = lang
if ss.get("lang_set") not in LANGS:
    ss.lang_set = lang


def _set_lang(new_lang: str | None) -> None:
    lg = norm_lang(new_lang or ss.get("lang", "zh"))
    ss.lang = lg
    ss.lang_ctrl = lg
    ss.lang_set = lg


def on_lang_bar() -> None:
    _set_lang(ss.get("lang_ctrl") or ss.get("lang", "zh"))


def on_lang_set() -> None:
    _set_lang(ss.get("lang_set") or ss.get("lang", "zh"))


st.set_page_config(
    page_title=pick(lang, "股票分析小幫手", "Stock Dash · TW & US", "주식 분석 도우미"),
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.markdown(
    """<style>
    .block-container{padding-top:2.6rem;padding-bottom:2.2rem;max-width:1360px}
    div[data-testid='stPills'] button{font-size:0.92rem;border-radius:999px}
    div[data-testid='stMetricValue']{font-size:1.55rem}
    .stTabs [data-baseweb="tab-list"]{gap:0.35rem}
    .stTabs [data-baseweb="tab"]{padding:0.45rem 0.9rem;border-radius:8px 8px 0 0}
    @media (max-width:640px){
        .block-container{padding-left:0.65rem;padding-right:0.65rem;padding-top:2.2rem}
        div[data-testid='stMetricValue']{font-size:1.25rem}
    }
    </style>""",
    unsafe_allow_html=True,
)


def secret(name: str) -> str:
    v = ""
    try:
        v = str(st.secrets.get(name, "")).strip()
    except Exception:
        pass
    if not v:
        v = os.environ.get(name, "").strip()
    return "" if (not v or "請把" in v or "請填入" in v) else v


APP_PASSWORD = secret("APP_PASSWORD")
if APP_PASSWORD and not ss.get("cloud_authed"):
    pw_l, pw_r = st.columns([4, 1.4], vertical_alignment="bottom")
    pw_l.markdown(pick(lang, "## 🔒 股票分析小幫手", "## 🔒 Stock Dash", "## 🔒 주식 분석 도우미"))
    pw_r.segmented_control(
        "Language",
        options=list(LANGS),
        format_func=lambda k: LANG_PILL[k],
        key="lang_ctrl",
        on_change=on_lang_bar,
        label_visibility="collapsed",
    )
    pwd = st.text_input(
        pick(lang, "請輸入存取密碼", "Enter Access Password", "접속 비밀번호를 입력하세요"),
        type="password",
        placeholder=pick(lang, "輸入密碼後按 Enter", "Type password and press Enter", "비밀번호 입력 후 Enter"),
    )
    if pwd:
        if hmac.compare_digest(pwd, APP_PASSWORD):
            ss["cloud_authed"] = True
            st.rerun()
        else:
            st.error(pick(lang, "密碼不正確，請重新輸入。", "Incorrect password. Please try again.", "비밀번호가 올바르지 않습니다. 다시 입력해 주세요."))
    st.stop()

DEFAULT_GEMINI_KEY = secret("GEMINI_API_KEY")
GEMINI_MODEL = secret("GEMINI_MODEL") or BEST_MODEL
FINMIND_TOKEN = secret("FINMIND_TOKEN")
DEFAULT_LIST = ["0050", "2330", "NVDA", "AAPL"]
PRESET_ITEMS = [
    ("mix", ("🌐 台美精選", "🌐 TW & US Picks", "🌐 대만·미국 대표"), ["0050", "2330", "NVDA", "AAPL"]),
    ("tw", ("🇹🇼 台股預設", "🇹🇼 Taiwan Core", "🇹🇼 대만 핵심주"), ["0050", "00981A", "2330", "2327"]),
    ("us", ("🇺🇸 美股科技", "🇺🇸 US Tech", "🇺🇸 미국 빅테크"), ["NVDA", "AAPL", "MSFT", "TSLA", "SPY"]),
]
QUICK_TW_CODES = ["0050", "2330", "2317", "2454", "2308", "2327", "00981A", "2603"]
QUICK_US_CODES = ["NVDA", "AAPL", "MSFT", "GOOGL", "AMZN", "META", "AVGO", "TSLA", "TSM", "PLTR", "SPY", "QQQ"]


# ---------------------------------------------------------------------------
# 資料載入（快取：原始股價／籌碼／財報跨語系共用，切換語言零延遲）
# ---------------------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def load_raw(user_input: str, _token: str, version: str = "v3.5"):
    return analyze_raw(user_input, _token)


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def news_sentiment(_key: str, ticker: str, name: str, news_json: str, model: str, lg: str):
    return classify_news(_key, name, json.loads(news_json), model, lang=lg)


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def ai_comment(_key: str, ticker: str, date: str, threshold: int, context_json: str, model: str, lg: str):
    return analyst_comment(_key, json.loads(context_json), model, lang=lg)


@st.cache_data(ttl=12 * 3600, show_spinner=False)
def ensure_names() -> bool:
    """下載全部上市櫃股票清單（讓中文名稱搜尋、名稱顯示涵蓋所有台股）。"""
    try:
        return not fetch_quotes(max_age_hours=12).empty
    except Exception:
        return False


@st.cache_data(ttl=240, show_spinner=False)
def cached_pulse(watch_tickers: tuple[str, ...], profile_key: str, scope: str = "auto", lg: str = "zh") -> dict:
    """0-Token 盤中／最新盤面異動巡邏（雲端多人共用 4 分鐘快取）。"""
    return scan_live_pulse(list(watch_tickers), profile_key=profile_key, scope=scope, lang=lg)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_pulse_ai(_key: str, sig: str, events_json: str, profile_key: str, session_label: str, model: str, lg: str = "zh") -> tuple[str, str]:
    """相同異動指紋 60 分鐘內共用同一段 AI 播報，避免重複消耗 Token。"""
    tone = profile_info(profile_key, lang=lg)["tone"]
    return pulse_comment(_key, json.loads(events_json), profile_key, tone, session_label, model, lang=lg)


def model_note(used: str) -> str:
    if used == GEMINI_MODEL:
        tier = pick(lang, "（免費層級）", " (Free Tier)", " (무료 티어)") if used != BEST_MODEL else ""
        return pick(lang, f"🧠 使用模型：`{used}`{tier}", f"🧠 Model: `{used}`{tier}", f"🧠 사용 모델: `{used}`{tier}")
    return pick(
        lang,
        f"⚠️ 使用模型：`{used}`（備援）。設定的 `{GEMINI_MODEL}` 目前無法使用，可能是暫時忙碌，或 API 金鑰還沒啟用付費層級。",
        f"⚠️ Using fallback model `{used}`. Configured `{GEMINI_MODEL}` is temporarily busy or requires a paid API tier.",
        f"⚠️ 폴백 모델 `{used}` 사용 중. 설정된 `{GEMINI_MODEL}`이 일시 혼잡하거나 유료 API 티어가 필요합니다.",
    )


# ---------------------------------------------------------------------------
# 狀態管理（名單與語系存在網址裡，加入書籤可保留）
# ---------------------------------------------------------------------------
ensure_names()
if "watchlist" not in ss:
    qp = st.query_params.get("s", "")
    ss.watchlist = parse_inputs(qp) if qp else DEFAULT_LIST.copy()
ss.setdefault("threshold", 70)
ss.setdefault("period_key", "1Y")
if ss.get("period_key") not in PERIOD_KEYS:
    ss.period_key = "1Y"
ss.setdefault("color_scheme", "tw")
ss.setdefault("ai_profile", "normal")
ss.setdefault("pulse_chat", [])
ss.setdefault("pulse_manual", False)


def on_period_change() -> None:
    if ss.get("period_ctrl") in PERIOD_KEYS:
        ss.period_key = ss.period_ctrl
    else:
        ss.period_ctrl = ss.get("period_key", "1Y")


if ss.get("period_ctrl") not in PERIOD_KEYS:
    ss.period_ctrl = ss.period_key


def add_items(items: list[str]) -> None:
    for it in items:
        if it not in ss.watchlist:
            ss.watchlist.append(it)
    if items:
        ss.focus_pill = items[-1]


def apply_preset(items: list[str]) -> None:
    ss.watchlist = items.copy()
    ss.focus_pill = items[0]


def on_add_box() -> None:
    add_items(parse_inputs(ss.get("add_box", "")))
    ss.add_box = ""


def remove_item(item: str) -> None:
    if item in ss.watchlist and len(ss.watchlist) > 1:
        ss.watchlist.remove(item)
        ss.focus_pill = ss.watchlist[0]


def on_manage(key: str) -> None:
    keep = ss.get(key) or ss.watchlist[:1]
    ss.watchlist = [x for x in ss.watchlist if x in keep]


# ---------------------------------------------------------------------------
# 頂部導覽列：標題 + 語系切換（繁中 / EN / 한국어）+ 熱門快選 + 設定
# ---------------------------------------------------------------------------
h_left, h_lang, h_quick, h_set = st.columns([4.4, 1.35, 1.15, 0.95], vertical_alignment="center")
_hdr_badge = pick(lang, "🇹🇼 台股 × 🇺🇸 美股", "🇹🇼 Taiwan × 🇺🇸 US", "🇹🇼 대만 × 🇺🇸 미국")
_hdr_title = pick(lang, "📈 股票分析小幫手", "📈 Stock Dash", "📈 주식 분석 도우미")
h_left.markdown(
    f"<h2 style='margin:0;padding:0;line-height:1.3'>{_hdr_title} "
    f"<span style='white-space:nowrap;font-size:0.95rem;font-weight:500;background:rgba(128,128,128,0.13);"
    f"padding:0.18rem 0.55rem;border-radius:6px;vertical-align:middle'>{_hdr_badge}</span></h2>",
    unsafe_allow_html=True,
)

h_lang.segmented_control(
    "Language",
    options=list(LANGS),
    format_func=lambda k: LANG_PILL[k],
    key="lang_ctrl",
    on_change=on_lang_bar,
    label_visibility="collapsed",
)

with h_quick.popover(pick(lang, "⚡ 熱門快選", "⚡ Quick Picks", "⚡ 인기 종목"), width="stretch"):
    st.markdown(pick(lang, "**一鍵切換預設組合**", "**One-Click Preset Watchlists**", "**원클릭 추천 관심종목 세트**"))
    pc = st.columns(len(PRESET_ITEMS))
    for col, (pkey, pnames, plist) in zip(pc, PRESET_ITEMS):
        plabel = pick(lang, *pnames)
        col.button(plabel, key=f"preset_{pkey}", on_click=apply_preset, args=(plist,), width="stretch")
    st.divider()
    st.markdown(pick(lang, "**🇹🇼 點一下加入台股**", "**🇹🇼 Click to Add Taiwan Stocks**", "**🇹🇼 클릭하여 대만 주식 추가**"))
    qc_tw = st.columns(2)
    for idx, code in enumerate(QUICK_TW_CODES):
        qlab = f"{code} {short_stock_label(code, lang=lang)}"
        qc_tw[idx % 2].button(qlab, key=f"q_tw_{code}", on_click=add_items, args=([code],), width="stretch")
    st.markdown(pick(lang, "**🇺🇸 點一下加入美股**", "**🇺🇸 Click to Add US Stocks**", "**🇺🇸 클릭하여 미국 주식 추가**"))
    qc_us = st.columns(2)
    for idx, code in enumerate(QUICK_US_CODES):
        qlab = f"{code} {short_stock_label(code, lang=lang)}"
        qc_us[idx % 2].button(qlab, key=f"q_us_{code}", on_click=add_items, args=([code],), width="stretch")

with h_set.popover(pick(lang, "⚙️ 設定", "⚙️ Settings", "⚙️ 설정"), width="stretch"):
    st.selectbox(
        pick(lang, "🌐 介面語系", "🌐 UI Language", "🌐 인터페이스 언어"),
        options=list(LANGS),
        format_func=lambda k: LANG_FULL[k],
        key="lang_set",
        on_change=on_lang_set,
    )
    st.slider(
        pick(lang, "買進門檻分數", "Buy Timing Threshold", "매수 타이밍 기준 점수"),
        min_value=65,
        max_value=90,
        step=5,
        key="threshold",
        help=pick(
            lang,
            "「買進時機」（技術與波浪 + 籌碼濾網）達到門檻才算「符合買進條件」。",
            "Buy Timing score (Tech & Waves + TW Institutional Filter) must reach this threshold to qualify as 'Buy Criteria Met'.",
            "매수 타이밍 점수(기술·파동 + 대만주 수급 필터)가 이 기준 이상이어야 '매수 조건 충족'으로 판정됩니다.",
        ),
    )
    st.radio(
        pick(lang, "漲跌配色習慣", "Candle Color Convention", "상승·하락 색상 설정"),
        options=["tw", "us"],
        format_func=lambda x: (
            pick(lang, "🔴 紅漲綠跌（台股習慣）", "🔴 Red Up / Green Down (TW/Asia)", "🔴 상승 빨강 / 하락 초록 (대만·한국식)")
            if x == "tw"
            else pick(lang, "🟢 綠漲紅跌（美股習慣）", "🟢 Green Up / Red Down (US)", "🟢 상승 초록 / 하락 빨강 (미국식)")
        ),
        key="color_scheme",
    )
    mkey = "manage_" + "_".join(ss.watchlist)
    st.multiselect(
        pick(lang, "管理觀察名單（點 ✕ 移除）", "Manage Watchlist (click ✕ to remove)", "관심종목 관리 (✕ 클릭하여 제거)"),
        options=ss.watchlist,
        default=ss.watchlist,
        key=mkey,
        on_change=on_manage,
        args=(mkey,),
    )
    if st.button(pick(lang, "🔄 重新抓取最新資料", "🔄 Refresh Market Data", "🔄 최신 데이터 새로고침"), width="stretch"):
        st.cache_data.clear()
    st.text_input(
        pick(lang, "🔑 自備 Gemini 金鑰（選填）", "🔑 Custom Gemini API Key (Optional)", "🔑 개인 Gemini API 키 (선택)"),
        type="password",
        key="user_gemini_key",
        placeholder=pick(lang, "留空則使用系統預設金鑰", "Leave blank to use server default key", "비워두면 시스템 기본 키 사용"),
        help=pick(
            lang,
            "雲端多人共用導致免費額度暫時滿載時，可貼上自己的 Gemini API Key（只存在本次瀏覽器連線）。",
            "If shared free quota is busy, paste your own Gemini API Key (stored only in this browser session).",
            "공유 무료 할당량이 소진된 경우 본인의 Gemini API 키를 입력하세요(현재 브라우저 세션에만 유지).",
        ),
    )
    GEMINI_KEY = ss.get("user_gemini_key", "").strip() or DEFAULT_GEMINI_KEY
    st.caption(
        pick(
            lang,
            f"🤖 AI 分析：{'✅ 已啟用（' + GEMINI_MODEL + '）' if GEMINI_KEY else '⚠️ 未設定金鑰（改用制式摘要）'}",
            f"🤖 AI Analyst: {'✅ Enabled (' + GEMINI_MODEL + ')' if GEMINI_KEY else '⚠️ No API key (using rule-based summary)'}",
            f"🤖 AI 분석: {'✅ 활성화됨 (' + GEMINI_MODEL + ')' if GEMINI_KEY else '⚠️ API 키 미설정 (규칙 기반 요약 사용)'}",
        )
    )
    st.caption(
        pick(
            lang,
            "資料來源：Yahoo Finance（台美股價、美股季報與新聞）、證交所／櫃買、FinMind（台股籌碼與財報）。",
            "Data sources: Yahoo Finance (TW/US prices, US earnings & news), TWSE/TPEx, FinMind (TW institutional & financials).",
            "데이터 출처: Yahoo Finance(대만·미국 주가, 미국 실적·뉴스), TWSE/TPEx, FinMind(대만 수급·재무).",
        )
    )

# 依配色設定決定漲跌顏色
if ss.color_scheme == "us":
    UP, DOWN, DELTA_COLOR = "#16a34a", "#dc2626", "normal"
    POS_ICON = pick(lang, "🟩 偏多", "🟩 Bullish", "🟩 긍정")
    NEG_ICON = pick(lang, "🟥 偏空", "🟥 Bearish", "🟥 부정")
else:
    UP, DOWN, DELTA_COLOR = "#e5484d", "#30a46c", "inverse"
    POS_ICON = pick(lang, "🟥 偏多", "🟥 Bullish", "🟥 긍정")
    NEG_ICON = pick(lang, "🟩 偏空", "🟩 Bearish", "🟩 부정")
NEU_ICON = pick(lang, "⬜ 中性", "⬜ Neutral", "⬜ 중립")

st.text_input(
    pick(lang, "新增股票", "Add Stocks", "종목 추가"),
    key="add_box",
    on_change=on_add_box,
    placeholder=pick(
        lang,
        "🔍 輸入台股或美股代號／中文名稱，按 Enter 加入（例：2330、台積電、NVDA、輝達、AAPL、SPY；可空白分隔多檔）",
        "🔍 Enter Taiwan or US tickers / names & press Enter (e.g., 2330, TSMC, NVDA, AAPL, SPY; space or comma separated)",
        "🔍 대만·미국 종목 코드 또는 종목명 입력 후 Enter (예: 2330, TSMC, NVDA, 엔비디아, AAPL, SPY; 공백·쉼표 구분)",
    ),
    label_visibility="collapsed",
)

threshold = int(ss.threshold)
st.query_params["s"] = ",".join(ss.watchlist)
st.query_params["lang"] = lang

# ---------------------------------------------------------------------------
# 載入觀察名單
# ---------------------------------------------------------------------------
stocks: dict[str, dict] = {}
errors: list[str] = []
seen_tickers: dict[str, str] = {}
progress = st.progress(0.0, text=pick(lang, "正在抓取資料…", "Loading market data…", "시장 데이터를 불러오는 중…"))
for i, item in enumerate(list(ss.watchlist)):
    progress.progress(
        i / max(len(ss.watchlist), 1),
        text=pick(
            lang,
            f"正在分析 {item}（股價、波浪、有效K、籌碼／財報與新聞）…",
            f"Analyzing {item} (price, Elliott Wave, Key Bar, flow/financials & news)…",
            f"{item} 분석 중 (주가·파동·유효캔들·수급/실적·뉴스)…",
        ),
    )
    try:
        raw_r = load_raw(item, FINMIND_TOKEN)
        r = localize_analysis(raw_r, lang=lang)
    except Exception as e:
        errors.append(
            pick(
                lang,
                f"找不到「{item}」或暫時抓不到資料（{str(e)[:60]}），已從名單移除。",
                f"Could not find or load '{item}' ({str(e)[:60]}); removed from watchlist.",
                f"'{item}' 종목을 찾을 수 없거나 데이터를 불러오지 못해 목록에서 제외했습니다 ({str(e)[:60]}).",
            )
        )
        ss.watchlist.remove(item)
        continue
    if r["ticker"] in seen_tickers:
        ss.watchlist.remove(item)
        if ss.get("focus_pill") == item:
            ss.focus_pill = seen_tickers[r["ticker"]]
        continue
    seen_tickers[r["ticker"]] = item
    stocks[item] = r
progress.progress(
    0.9,
    text=(
        pick(lang, "AI 正在判讀新聞情緒…", "AI scoring news sentiment…", "AI가 뉴스 심리를 분석 중…")
        if GEMINI_KEY
        else pick(lang, "整理中…", "Finalizing…", "정리 중…")
    ),
)

news_models: set[str] = set()
for item, res in stocks.items():
    news_json = json.dumps(res["news"], ensure_ascii=False)
    try:
        news, overall, status = news_sentiment(GEMINI_KEY, res["ticker"], res["name"], news_json, GEMINI_MODEL, lang)
    except Exception as e:
        news, overall, status = (
            res["news"],
            None,
            pick(lang, f"新聞情緒判讀失敗：{e}", f"News sentiment failed: {e}", f"뉴스 심리 분석 실패: {e}"),
        )
    if overall is not None:
        news_models.add(status)
        status = model_note(status)
    res["news_scored"], res["news_overall"], res["news_status"] = news, overall, status
    res["comp"] = build_composite(res, news_to_score(overall))
    res["timing"] = timing_series(res, threshold)
    res["bt_stats"], res["bt_sigs"] = backtest(res["d"], res["timing"], threshold)
progress.empty()
st.query_params["s"] = ",".join(ss.watchlist)
st.query_params["lang"] = lang

for msg in errors:
    st.warning(msg)
limited = [r["name"] for r in stocks.values() if r.get("finmind_limited")]
if limited:
    sep_lim = pick(lang, "、", ", ", ", ")
    st.warning(
        pick(
            lang,
            f"⚠️ FinMind 免費查詢次數已達每小時上限，{sep_lim.join(limited)} 的部分籌碼／財報／新聞改用快取或暫缺。可稍後至「⚙️ 設定」重新抓取，或填入免費的 FINMIND_TOKEN。",
            f"⚠️ FinMind hourly free quota reached; some institutional/financial data for {sep_lim.join(limited)} are using cache or temporarily unavailable. Refresh later in ⚙️ Settings or set FINMIND_TOKEN.",
            f"⚠️ FinMind 시간당 무료 조회 한도에 도달하여 {sep_lim.join(limited)}의 일부 수급·재무 데이터는 캐시를 사용합니다. 잠시 후 ⚙️ 설정에서 새로고침하세요.",
        )
    )
if news_models and news_models != {GEMINI_MODEL}:
    m_joined = ", ".join(sorted(news_models))
    st.caption(
        pick(
            lang,
            f"⚠️ AI 目前用備援模型（{m_joined}），設定的 {GEMINI_MODEL} 暫時無法使用。",
            f"⚠️ AI is currently using fallback model ({m_joined}); configured {GEMINI_MODEL} is temporarily unavailable.",
            f"⚠️ 현재 AI 폴백 모델({m_joined})을 사용 중입니다(설정된 {GEMINI_MODEL} 일시 사용 불가).",
        )
    )
if not stocks:
    st.info(
        pick(
            lang,
            "👆 請在上面的搜尋框輸入股票代號，或點右上角「⚡ 熱門快選」加入股票。",
            "👆 Type a ticker in the search bar above or click '⚡ Quick Picks' in the top right to add stocks.",
            "👆 상단 검색창에 종목 코드를 입력하거나 우측 상단 「⚡ 인기 종목」을 눌러 종목을 추가하세요.",
        )
    )
    st.stop()


def current(res: dict):
    """回傳（買進時機分數、建議、備註、綜合評估分數）。"""
    timing = res["tech"]["score"].iloc[-1]
    overall = res["comp"]["score"].iloc[-1]
    if pd.isna(timing):
        return timing, None, [], overall
    label, notes = final_label(res, threshold, lang=lang)
    return timing, label, notes, overall


def flag_of(ticker: str) -> str:
    return "🇹🇼" if is_taiwan(ticker) else "🇺🇸"


def cur_unit(ticker: str) -> str:
    if is_taiwan(ticker):
        return pick(lang, "元", "TWD", "TWD")
    return pick(lang, "美元", "USD", "USD")


def pill_label(item: str) -> str:
    r = stocks[item]
    _, lab, _, _ = current(r)
    emoji = lab[1].split(" ")[0] if lab else "▫️"
    c = r["d"]["Close"]
    chg = (c.iloc[-1] / c.iloc[-2] - 1) * 100
    kb = r["keybar"]
    fire = " 🕯️" if "confirmed" in (kb["mid"]["code"], kb["long"]["code"]) else ""
    return f"{flag_of(r['ticker'])}{emoji} {r['name']} {chg:+.1f}%{fire}"


# ---------------------------------------------------------------------------
# 觀察名單藥丸列（點一下即切換）
# ---------------------------------------------------------------------------
opts = list(stocks)
if ss.get("focus_pill") not in opts:
    ss.focus_pill = ss.get("focus_last") if ss.get("focus_last") in opts else opts[0]
picked = st.pills(
    "Watchlist", opts, format_func=pill_label, key="focus_pill", selection_mode="single", label_visibility="collapsed",
)
focus = picked if picked in opts else ss.get("focus_last") if ss.get("focus_last") in opts else opts[0]
ss.focus_last = focus
st.caption(
    pick(
        lang,
        "燈號：✅ 符合買進　🟡 小量分批　👀 觀察等止跌　⏸️ 中性　⛔ 暫不建議　🕯️ 有效K已確認起漲　｜　網址會自動記住你的名單與語系",
        "Legend: ✅ Buy Met  🟡 Scale Lightly  👀 Wait for Turn  ⏸️ Neutral  ⛔ Avoid  🕯️ Key Bar Confirmed  |  URL saves watchlist & language",
        "범례: ✅ 매수충족  🟡 소량분할  👀 진정대기  ⏸️ 중립  ⛔ 보류  🕯️ 유효캔들 시동확인  |  URL에 관심종목·언어가 자동 저장됩니다",
    )
)


def window(df: pd.DataFrame) -> pd.DataFrame:
    months = PERIOD_MONTHS.get(ss.get("period_key") or "1Y", 12)
    return df[df.index >= df.index.max() - pd.DateOffset(months=months)]


def radar(fs: dict, height: int = 200) -> go.Figure:
    fnames = factor_names(lang)
    keys = [k for k in WEIGHTS if fs[k] is not None]
    vals = [fs[k] * 100 for k in keys]
    labels = [fnames[k].split(" ", 1)[1] for k in keys]
    fig = go.Figure(
        go.Scatterpolar(r=vals + vals[:1], theta=labels + labels[:1], fill="toself", line_color="#ff8c00")
    )
    fig.update_layout(
        height=height, margin=dict(t=18, b=18, l=28, r=28), showlegend=False,
        polar=dict(radialaxis=dict(range=[0, 100], showticklabels=False)),
    )
    return fig


res = stocks[focus]
d, tech, comp = res["d"], res["tech"], res["comp"]
timing, label, notes, overall = current(res)
fs = factor_summary(comp)
fnames_cur = factor_names(lang)
wv = res["waves"]
mkt = res["market"]
pat = res["patterns"]
kb = res["keybar"]
sr = res["sr"]
is_tw = is_taiwan(res["ticker"])
unit = cur_unit(res["ticker"])

# ---------------------------------------------------------------------------
# 🤖 AI 盤中互動戰情助理（@st.fragment 局部自動巡邏，不打斷看圖；兩段式省 Token）
# ---------------------------------------------------------------------------
_watch_tickers = tuple(sorted(r["ticker"] for r in stocks.values()))
_ticker_to_key = {r["ticker"]: k for k, r in stocks.items()}
_mkt_now = market_status_now(lang=lang)
_prof_key = ss.get("ai_profile") if ss.get("ai_profile") in PROFILES else "normal"
_run_every = PROFILES[_prof_key]["interval_sec"] if (_prof_key != "off" and _mkt_now["any_open"]) else None


def _render_live_assistant():
    st_now = market_status_now(lang=lang)
    cur_prof = ss.get("ai_profile") if ss.get("ai_profile") in PROFILES else "normal"
    cur_pinfo = profile_info(cur_prof, lang=lang)
    with st.container(border=True):
        c_title, c_prof, c_btn = st.columns([2.2, 2.8, 1.1], vertical_alignment="center")
        c_title.markdown(
            f"**{pick(lang, '🤖 AI 盤中互動助理', '🤖 AI Intraday Assistant', '🤖 AI 장중 인터랙티브 비서')}**　"
            f"<span style='font-size:0.86rem;color:#666'>{st_now['label']}</span>",
            unsafe_allow_html=True,
        )
        picked_prof = c_prof.segmented_control(
            "Alert Mode",
            options=list(PROFILES),
            default=cur_prof,
            format_func=lambda k: profile_info(k, lang=lang)["label"],
            key="ai_profile_ctrl",
            label_visibility="collapsed",
        )
        if picked_prof and picked_prof != cur_prof:
            ss["ai_profile"] = picked_prof
            st.rerun(scope="app")

        manual_hit = c_btn.button(
            pick(lang, "⚡ 立即巡邏", "⚡ Scan Now", "⚡ 즉시 순찰"),
            key="btn_pulse_now",
            width="stretch",
            help=pick(
                lang,
                "馬上掃描觀察名單＋台美熱門股的最新量價異動",
                "Scan watchlist + popular TW/US stocks for latest price & volume action now",
                "관심종목과 대만·미국 인기주의 최신 거래량·가격 특이 동향을 즉시 스캔합니다",
            ),
        )
        if manual_hit:
            cached_pulse.clear()
            ss["pulse_manual"] = True

        if cur_prof == "off" and not manual_hit and not ss.get("pulse_manual"):
            st.caption(
                pick(
                    lang,
                    "已設為「🔇 不主動提示」，背景自動巡邏已關閉（0 Token 消耗）；想看最新異動可隨時按右邊「⚡ 立即巡邏」。",
                    "Set to '🔇 Off'—background auto-patrol disabled (0 tokens). Click '⚡ Scan Now' anytime to check latest movers.",
                    "「🔇 알림 끄기」 상태입니다(백그라운드 자동 순찰 중지, 0 토큰). 우측 「⚡ 즉시 순찰」을 누르면 언제든 확인할 수 있습니다.",
                )
            )
            return

        should_run = st_now["any_open"] or ss.get("pulse_manual") or manual_hit
        if not should_run:
            st.caption(
                pick(
                    lang,
                    f"{cur_pinfo['desc']}。休市期間自動休眠（0 Token）；點右邊 **「⚡ 立即巡邏」** 可立刻體驗最新交易日的互動快報！",
                    f"{cur_pinfo['desc']}. Auto-sleeping while markets are closed (0 tokens); click **'⚡ Scan Now'** to inspect the latest session's movers!",
                    f"{cur_pinfo['desc']}. 휴장 시간에는 자동 절전(0 토큰)되며, 우측 「**⚡ 즉시 순찰**」을 누르면 최근 거래일 브리핑을 바로 볼 수 있습니다!",
                )
            )
            return

        active_prof = "normal" if cur_prof == "off" else cur_prof
        act_pinfo = profile_info(active_prof, lang=lang)
        with st.spinner(
            pick(
                lang,
                "🤖 正在巡邏觀察名單與台美熱門股量價異動…",
                "🤖 Patrolling watchlist & popular TW/US movers…",
                "🤖 관심종목 및 대만·미국 인기주 수급·가격 순찰 중…",
            )
        ):
            pulse = cached_pulse(_watch_tickers, active_prof, "auto", lang)
        ss["last_pulse"] = pulse
        evs = pulse["events"]
        ev_json = json.dumps(evs, ensure_ascii=False)
        ai_msg, ai_src = cached_pulse_ai(GEMINI_KEY, pulse["signature"], ev_json, active_prof, pulse["status"]["label"], GEMINI_MODEL, lang)

        if evs and pulse["signature"] != ss.get("toasted_pulse_sig"):
            ss["toasted_pulse_sig"] = pulse["signature"]
            top0 = evs[0]
            vol_lbl = pick(lang, "量比", "Vol", "거래량")
            st.toast(
                f"🤖 {top0['flag']} {top0['name']}: {top0['tag_str']} ({top0['ret_pct']:+.1f}%, {vol_lbl} {top0['vol_ratio']:.1f}x)",
                icon="⚡",
            )

        with st.chat_message("assistant"):
            st.markdown(ai_msg)
            src_note = (
                pick(lang, "0-Token 規則", "0-Token Rule", "0-토큰 규칙")
                if ai_src in ("0-token", "rule", "fallback")
                else pick(lang, f"AI `{ai_src}`（60 分鐘共用快取省額度）", f"AI `{ai_src}` (60m shared cache)", f"AI `{ai_src}` (60분 캐시 공유)")
            )
            st.caption(
                pick(
                    lang,
                    f"巡邏時間 {pulse['checked_at']}｜已掃 {pulse['scanned']} 檔｜{act_pinfo['label']}｜{src_note}",
                    f"Checked {pulse['checked_at']} | Scanned {pulse['scanned']} stocks | {act_pinfo['label']} | {src_note}",
                    f"순찰 시각 {pulse['checked_at']} | {pulse['scanned']}종목 스캔 | {act_pinfo['label']} | {src_note}",
                )
            )

        if evs:
            ecols = st.columns(min(len(evs), 4))
            for idx, e in enumerate(evs[:4]):
                with ecols[idx].container(border=True):
                    badge = (
                        pick(lang, "📌 名單內", "📌 In Watchlist", "📌 관심종목")
                        if e["in_watch"]
                        else pick(lang, "✨ 熱門發現", "✨ Hot Mover", "✨ 인기 포착")
                    )
                    st.markdown(f"**{e['flag']} {e['name']}**  \n<span style='font-size:0.82rem;color:#666'>{badge}</span>", unsafe_allow_html=True)
                    st.caption(e["tag_str"])
                    v_word = pick(lang, "量", "Vol", "거래량")
                    st.markdown(f"`{e['close']:,.2f}` (**{e['ret_pct']:+.1f}%**) | {v_word} **{e['vol_ratio']:.1f}x**")
                    btn_txt = (
                        pick(lang, "📈 切去看圖", "📈 View Chart", "📈 차트 보기")
                        if e["in_watch"]
                        else pick(lang, "➕ 加入看圖", "➕ Add & Chart", "➕ 추가 후 차트")
                    )
                    if st.button(btn_txt, key=f"pulse_go_{e['ticker']}_{idx}", width="stretch"):
                        if e["in_watch"] and e["ticker"] in _ticker_to_key:
                            ss.focus_pill = _ticker_to_key[e["ticker"]]
                        else:
                            add_items([e["code"]])
                        st.rerun(scope="app")

        # 輕量接話互動區
        with st.expander(
            pick(
                lang,
                "💬 跟 AI 助理接話互動（點快捷問題或直接發問）",
                "💬 Chat with AI Assistant (quick prompts or ask anything)",
                "💬 AI 비서와 대화하기 (빠른 질문 또는 직접 질문)",
            ),
            expanded=bool(ss.get("pulse_chat")),
        ):
            q1, q2, q3, q4 = st.columns([1.4, 1.4, 1.4, 0.7])
            quick_q = None
            if q1.button(pick(lang, "🤔 剛報的這幾檔現在追安全嗎？", "🤔 Safe to chase these movers?", "🤔 방금 포착된 종목들 지금 진입해도 될까?"), key="pq_1", width="stretch"):
                quick_q = pick(
                    lang,
                    "剛巡邏報出來的這幾檔，哪一檔比較接近健康起漲、哪一檔追高風險比較大？",
                    "Among the movers just detected, which looks closest to a healthy breakout and which has higher chase risk?",
                    "방금 순찰에서 포착된 종목 중 건강한 초기 상승에 가까운 종목과 추격 매수 위험이 큰 종목을 비교해 주세요.",
                )
            if q2.button(pick(lang, f"🛡️ {res['name']} 現在怎麼設停損？", f"🛡️ Where to set stop for {res['name']}?", f"🛡️ {res['name']} 손절선은 어디가 좋을까?"), key="pq_2", width="stretch"):
                quick_q = pick(
                    lang,
                    f"以目前我正在看的 {res['name']} 來說，波浪位置和停損防線應該怎麼設比較穩？",
                    f"For {res['name']} that I'm viewing now, what is its wave position and where should a prudent stop-loss be placed?",
                    f"현재 보고 있는 {res['name']}의 파동 위치와 안전한 손절 방어선 설정 기준을 알려주세요.",
                )
            if q3.button(pick(lang, "🌦️ 今天盤面適合積極還是觀望？", "🌦️ Be aggressive or patient today?", "🌦️ 오늘 장세는 적극 매수 vs 관망?"), key="pq_3", width="stretch"):
                quick_q = pick(
                    lang,
                    "結合現在的大盤氣象跟剛巡邏到的盤面異動，今天比較適合積極找買點還是保守觀望？",
                    "Given current market weather and the latest patrol alerts, is it better to actively hunt setups or stay defensive today?",
                    "현재 시장 기상도와 방금 포착된 장중 흐름을 종합할 때 적극적인 매수 탐색과 보수적 관망 중 어느 쪽이 유리할까요?",
                )
            if q4.button(pick(lang, "🧹 清空", "🧹 Clear", "🧹 비우기"), key="pq_clear", width="stretch"):
                ss["pulse_chat"] = []

            for m in ss.get("pulse_chat", [])[-6:]:
                with st.chat_message(m["role"]):
                    st.markdown(m["content"])

            with st.form("pulse_chat_form", clear_on_submit=True):
                fc1, fc2 = st.columns([5, 1], vertical_alignment="center")
                typed_q = fc1.text_input(
                    "Ask AI",
                    placeholder=pick(
                        lang,
                        "輸入問題，例如：這檔跟台積電比哪個風報比較好？",
                        "Ask a question, e.g.: How does this stock's risk/reward compare to TSMC?",
                        "질문을 입력하세요 (예: 이 종목의 현재 지지선과 손익비는 어떤가요?)",
                    ),
                    label_visibility="collapsed",
                )
                sent = fc2.form_submit_button(pick(lang, "送出", "Send", "전송"), width="stretch")

            ask_q = quick_q or (typed_q.strip() if sent and typed_q.strip() else None)
            if ask_q:
                ss.setdefault("pulse_chat", []).append({"role": "user", "content": ask_q})
                cur_ctx = (
                    build_context(res, comp, label[1], notes, res["news_scored"], res["bt_stats"], lang=lang)
                    if not pd.isna(timing)
                    else {"股票": res["name"], "幣別": unit, "收盤價": float(d["Close"].iloc[-1])}
                )
                with st.spinner(pick(lang, "🤖 AI 思考中…", "🤖 AI thinking…", "🤖 AI가 답변을 작성 중…")):
                    try:
                        ans, _ = chat_reply(
                            GEMINI_KEY, ask_q, cur_ctx, evs, ss["pulse_chat"][:-1],
                            act_pinfo["tone"], GEMINI_MODEL, lang=lang,
                        )
                    except Exception as err:
                        ans = pick(
                            lang,
                            f"AI 暫時忙碌中（{str(err)[:80]}），請稍後再試。",
                            f"AI is temporarily busy ({str(err)[:80]}). Please try again shortly.",
                            f"AI가 일시적으로 혼잡합니다 ({str(err)[:80]}). 잠시 후 다시 시도해 주세요.",
                        )
                ss["pulse_chat"].append({"role": "assistant", "content": ans})
                st.rerun()


st.fragment(run_every=_run_every)(_render_live_assistant)()

main_tabs = st.tabs([
    pick(lang, "🔍 個股分析", "🔍 Stock Analysis", "🔍 종목 분석"),
    pick(lang, "🚀 起漲雷達（台股／美股）", "🚀 Breakout Radar (TW / US)", "🚀 급등 레이더 (대만 / 미국)"),
    pick(lang, "🏠 名單總覽與比較", "🏠 Watchlist & Compare", "🏠 관심종목 종합·비교"),
    pick(lang, "📖 使用說明", "📖 User Guide", "📖 사용 안내"),
])
tab_stock, tab_scan, tab_home, tab_help = main_tabs

# ===========================================================================
# 🔍 個股分析：先看狀態卡與 K 線主圖，再看 30 秒結論與分層細節
# ===========================================================================
with tab_stock:
    close, prev = float(d["Close"].iloc[-1]), float(d["Close"].iloc[-2])
    chg_pct = (close / prev - 1) * 100

    # ---- 1. 精簡清爽的個股標題與 4 張重點卡 ----
    with st.container(border=True):
        top_l, top_r = st.columns([6, 1], vertical_alignment="center")
        mkt_tag = (
            pick(lang, "🇹🇼 台股", "🇹🇼 Taiwan", "🇹🇼 대만주")
            if is_tw
            else pick(lang, "🇺🇸 美股", "🇺🇸 US", "🇺🇸 미국주")
        )
        meta_line = pick(
            lang,
            f"{mkt_tag}・幣別：{unit}・資料日 {d.index[-1]:%Y/%m/%d}",
            f"{mkt_tag} · Currency: {unit} · Data: {d.index[-1]:%Y/%m/%d}",
            f"{mkt_tag} · 통화: {unit} · 기준일 {d.index[-1]:%Y/%m/%d}",
        )
        top_l.markdown(
            f"### {flag_of(res['ticker'])} {res['name']}　<span style='font-size:0.9rem;color:#666'>{meta_line}</span>",
            unsafe_allow_html=True,
        )
        if len(ss.watchlist) > 1:
            top_r.button(pick(lang, "🗑️ 移除", "🗑️ Remove", "🗑️ 삭제"), key=f"rm_{focus}", on_click=remove_item, args=(focus,), width="stretch")

        m1, m2, m3, m4 = st.columns([1.1, 1.25, 1.55, 1.45])
        m1.metric(pick(lang, "最新收盤", "Latest Close", "최근 종가"), f"{close:,.2f} {unit}", f"{chg_pct:+.2f}%", delta_color=DELTA_COLOR)
        if pd.isna(timing):
            m2.info(pick(lang, "上市太短，尚無法評分", "Listing too short to score", "상장 기간이 짧아 점수 산출 불가"))
        else:
            m2.metric(pick(lang, "🎯 拉回買（買進時機）", "🎯 Pullback Buy (Timing)", "🎯 눌림목 매수 (타이밍)"), f"{timing:.0f} / 100", label[1], delta_color="off")
        m3.markdown(
            pick(
                lang,
                f"**🕯️ 有效K（突破型）**  \n中線：{kb['mid']['title']}  \n長線：{kb['long']['title']}",
                f"**🕯️ Key Bar (Breakout)**  \nMid: {kb['mid']['title']}  \nLong: {kb['long']['title']}",
                f"**🕯️ 유효 캔들 (돌파형)**  \n중기: {kb['mid']['title']}  \n장기: {kb['long']['title']}",
            )
        )
        fib_mini = (
            pick(
                lang,
                f"（回吐 {wv['fib']['retrace_pct']:.0f}%）",
                f" (Retraced {wv['fib']['retrace_pct']:.0f}%)",
                f" (되돌림 {wv['fib']['retrace_pct']:.0f}%)",
            )
            if wv.get("fib")
            else ""
        )
        m4.markdown(
            f"**{pick(lang, '🌊 波浪 & 大盤', '🌊 Elliott Wave & Market', '🌊 파동 & 시장 기상도')}**  \n"
            f"{wv['wave_stage']}  \n{mkt['regime']} | RS {mkt['rs_score']}{fib_mini}"
        )

    # ---- 2. K 線主圖（最明顯、看圖優先） ----
    g0, g1, g2, g3, g4 = st.columns([2.4, 1, 1, 1, 1.2], vertical_alignment="center")
    g0.segmented_control(
        "Period",
        list(PERIOD_KEYS),
        format_func=lambda k: PERIOD_LABELS[lang][k],
        key="period_ctrl",
        on_change=on_period_change,
        label_visibility="collapsed",
    )
    show_wave = g1.checkbox(pick(lang, "🌊 波浪標記", "🌊 Waves", "🌊 파동 표시"), value=True)
    show_fib = g2.checkbox(pick(lang, "📐 黃金分割", "📐 Fibonacci", "📐 피보나치"), value=True)
    show_kb = g3.checkbox(pick(lang, "🕯️ 有效K棒", "🕯️ Key Bars", "🕯️ 유효 캔들"), value=True)
    show_sr = g4.checkbox(pick(lang, "🧱 支撐壓力線", "🧱 S/R Lines", "🧱 지지·저항선"), value=False)

    w = window(d)
    wc = comp.loc[w.index]
    sigs = res["bt_sigs"]
    sigs = sigs[sigs["日期"] >= w.index[0]]
    fig = make_subplots(
        rows=3, cols=2, column_widths=[0.88, 0.12], row_heights=[0.66, 0.13, 0.21],
        specs=[[{}, {}], [{"colspan": 2}, None], [{"colspan": 2}, None]],
        horizontal_spacing=0.01, vertical_spacing=0.04,
        subplot_titles=(
            "",
            pick(lang, "分價量", "Vol Profile", "매물대"),
            pick(lang, "成交量", "Volume", "거래량"),
            pick(lang, "買進時機分數", "Buy Timing Score", "매수 타이밍 점수"),
        ),
    )
    fig.add_trace(go.Candlestick(
        x=w.index, open=w["Open"], high=w["High"], low=w["Low"], close=w["Close"],
        name=pick(lang, "K 線", "Price", "캔들"),
        increasing_line_color=UP, decreasing_line_color=DOWN, increasing_fillcolor=UP, decreasing_fillcolor=DOWN,
    ), row=1, col=1)
    for ma, color, lab in [
        ("MA20", "#f5a623", pick(lang, "月線", "20MA", "20일선")),
        ("MA60", "#4a90e2", pick(lang, "季線", "60MA", "60일선")),
        ("MA240", "#9b59b6", pick(lang, "年線", "240MA", "240일선")),
    ]:
        fig.add_trace(go.Scatter(x=w.index, y=w[ma], name=lab, line=dict(width=1.3, color=color)), row=1, col=1)

    if show_wave and wv.get("pivots"):
        vis = [p for p in wv["pivots"] if p["date"] >= w.index[0]]
        if vis:
            fig.add_trace(go.Scatter(
                x=[p["date"] for p in vis] + [w.index[-1]], y=[p["price"] for p in vis] + [float(w["Close"].iloc[-1])],
                mode="lines", name=pick(lang, "波浪折線", "Wave ZigZag", "파동 추세선"),
                line=dict(color="#6366f1", width=2.0, dash="dashdot"),
            ), row=1, col=1)
            hi_fb = pick(lang, "高", "H", "고")
            lo_fb = pick(lang, "低", "L", "저")
            for p in vis:
                is_high = p["kind"] == "H"
                fig.add_annotation(
                    x=p["date"], y=p["price"], text=f"<b>{p.get('label') or (hi_fb if is_high else lo_fb)}</b><br>{p['price']:,.1f}",
                    showarrow=True, arrowhead=2, arrowsize=0.85, arrowwidth=1.4,
                    arrowcolor="#db2777" if is_high else "#4f46e5", ax=0, ay=-30 if is_high else 30,
                    bgcolor="rgba(255,255,255,0.88)", bordercolor="#db2777" if is_high else "#4f46e5", borderwidth=1.1,
                    font=dict(size=10.5, color="#1e1b4b"), row=1, col=1,
                )

    if show_fib and wv.get("fib"):
        fib = wv["fib"]
        fib_prefix = pick(lang, "黃金", "Fib", "피보나치")
        ext_prefix = pick(lang, "延伸", "Ext", "확장")
        for f_price, f_name, f_col in [
            (fib["zone_382"], f"{fib_prefix} 38.2%", "#0284c7"),
            (fib["zone_500"], f"{fib_prefix} 50%", "#d97706"),
            (fib["zone_618"], f"{fib_prefix} 61.8%", "#059669"),
            (fib["target_1272"], f"{ext_prefix} 127.2%", "#7c3aed"),
        ]:
            fig.add_hline(y=f_price, line_dash="dash", line_color=f_col, line_width=1.1, opacity=0.78, row=1, col=1,
                          annotation_text=f"{f_name} ({f_price:,.1f})", annotation_position="top right",
                          annotation_font_color=f_col)

    if show_sr:
        res_lbl = pick(lang, "壓力", "Res", "저항")
        sup_lbl = pick(lang, "支撐", "Sup", "지지")
        for x in sr["resistance"]:
            fig.add_hline(y=x["price"], line_dash="dot", line_color=UP, opacity=0.65, row=1, col=1,
                          annotation_text=f"{res_lbl} {x['price']:,.1f}", annotation_position="top left", annotation_font_color=UP)
        for x in sr["support"]:
            fig.add_hline(y=x["price"], line_dash="dot", line_color=DOWN, opacity=0.65, row=1, col=1,
                          annotation_text=f"{sup_lbl} {x['price']:,.1f}", annotation_position="bottom left",
                          annotation_font_color=DOWN)

    if not sigs.empty:
        fig.add_trace(go.Scatter(
            x=sigs["日期"], y=d.loc[sigs["日期"], "Low"] * 0.97, mode="markers",
            name=pick(lang, "拉回買進訊號", "Pullback Buy Signal", "눌림목 매수 신호"),
            marker=dict(symbol="triangle-up", size=11, color="#ff8c00"),
        ), row=1, col=1)

    if show_kb:
        w0 = w.index[0]

        def add_marks(dates, ys, name, symbol, color, size=11, text=None):
            if len(dates):
                fig.add_trace(go.Scatter(
                    x=dates, y=ys, mode="markers", name=name, hovertext=text,
                    marker=dict(symbol=symbol, size=size, color=color, line=dict(width=1, color="#333")),
                ), row=1, col=1)

        ek = [e for e in kb["events_short"] if e["date"] >= w0]
        add_marks(
            [e["date"] for e in ek],
            [e["high"] * 1.02 for e in ek],
            pick(lang, "有效紅K", "Bullish Key Bar", "유효 양봉"),
            "star",
            "#facc15",
            12,
            [
                pick(
                    lang,
                    f"有效紅K {e['ret'] * 100:+.1f}%、量 {e['vol_ratio']:.1f} 倍",
                    f"Bullish Key Bar {e['ret'] * 100:+.1f}%, vol {e['vol_ratio']:.1f}x",
                    f"유효 양봉 {e['ret'] * 100:+.1f}%, 거래량 {e['vol_ratio']:.1f}배",
                )
                for e in ek
            ],
        )
        fails = [e for e in ek if e["status"] == "failed"]
        add_marks(
            [d.index[e["end_idx"]] for e in fails],
            [d["Close"].iloc[e["end_idx"]] for e in fails],
            pick(lang, "有效K失效", "Key Bar Invalidated", "유효 캔들 무효화"),
            "x",
            "#6b7280",
            9,
        )
        conf = [e for e in kb["events_mid"] if e["status"] == "confirmed" and e["confirm_date"] >= w0]
        add_marks(
            [e["confirm_date"] for e in conf],
            [d.loc[e["confirm_date"], "Low"] * 0.95 for e in conf],
            pick(lang, "中線起漲確認", "Mid-Term Confirm", "중기 시동 확인"),
            "diamond",
            "#9333ea",
            11,
        )
        lconf = []
        for e in kb["events_long"]:
            if e["status"] == "confirmed":
                dd_ = d.index[d.index <= e["confirm_date"]]
                if len(dd_) and dd_[-1] >= w0:
                    lconf.append(dd_[-1])
        add_marks(
            lconf,
            [d.loc[x, "Low"] * 0.92 for x in lconf],
            pick(lang, "長線週K起漲確認", "Long-Term Weekly Confirm", "장기 주봉 시동 확인"),
            "hexagram",
            "#b91c1c",
            14,
        )
        bk = [x for x in kb["black_dates"] if x >= w0]
        add_marks(
            bk,
            [d.loc[x, "High"] * 1.03 for x in bk],
            pick(lang, "有效黑K", "Bearish Key Bar", "유효 음봉"),
            "triangle-down",
            DOWN,
            9,
        )
        act = next((s_ for s_ in (kb["mid"], kb["short"]) if s_["code"] in ("waiting", "confirmed", "running")), None)
        if act:
            for price, nm, colr in [
                (act["high"], pick(lang, "K高", "K-High", "K고가"), "#ea580c"),
                (act["mid"], pick(lang, "K實體1/2", "1/2 Body", "몸통 1/2"), "#a3a3a3"),
                (act["low"], pick(lang, "K低", "K-Low", "K저가"), "#1f2937"),
            ]:
                fig.add_hline(y=price, line_dash="longdash", line_color=colr, line_width=1.1, opacity=0.85, row=1, col=1,
                              annotation_text=f"{nm} {price:,.1f}", annotation_position="bottom right",
                              annotation_font_color=colr)

    prof = sr["profile"]
    fig.add_trace(go.Bar(x=prof["volume"], y=prof["price"], orientation="h", name="VP",
                         marker_color="rgba(120,120,120,0.45)", showlegend=False), row=1, col=2)
    vol_colors = np.where(w["Close"] >= w["Open"], UP, DOWN)
    fig.add_trace(go.Bar(x=w.index, y=w["Volume"], marker_color=vol_colors, name="Vol", showlegend=False), row=2, col=1)
    fig.add_trace(go.Scatter(x=w.index, y=res["timing"].reindex(w.index),
                             name=pick(lang, "買進時機", "Buy Timing", "매수 타이밍"),
                             line=dict(color="#ff8c00")), row=3, col=1)
    fig.add_trace(go.Scatter(x=w.index, y=wc["score_bt"],
                             name=pick(lang, "綜合評估", "Composite", "종합 평가"),
                             line=dict(color="#999", width=1, dash="dot")),
                  row=3, col=1)
    fig.add_hline(y=threshold, line_dash="dash", line_color="#ff8c00", row=3, col=1,
                  annotation_text=f"{pick(lang, '門檻', 'Threshold', '기준')} {threshold}", annotation_position="top left")
    fig.update_layout(height=690, xaxis_rangeslider_visible=False, hovermode="x unified",
                      legend=dict(orientation="h", y=1.05, font=dict(size=11)), margin=dict(t=36, b=8, l=8, r=8),
                      bargap=0.05)
    fig.layout.yaxis2.matches = "y"
    fig.layout.yaxis2.showticklabels = False
    fig.layout.xaxis.showticklabels = False
    fig.layout.xaxis2.showticklabels = False
    fig.layout.xaxis3.matches = "x"
    fig.layout.xaxis3.showticklabels = False
    fig.layout.xaxis4.matches = "x"
    lo, hi = w["Low"].min(), w["High"].max()
    if show_fib and wv.get("fib"):
        hi = max(hi, min(wv["fib"]["target_1272"], hi * 1.25) * 0.98)
    fig.layout.yaxis.range = [lo * (0.91 if show_kb else 0.94), hi * 1.05]
    fig.layout.yaxis4.range = [0, 100]
    for ax in ("xaxis", "xaxis3", "xaxis4"):
        fig.layout[ax].rangebreaks = [dict(bounds=["sat", "mon"])]
    st.plotly_chart(fig, width="stretch")

    # ---- 3. 30 秒看懂結論（3 欄卡片，一眼掃完） ----
    s1, s2, s3 = st.columns(3)
    with s1.container(border=True):
        st.markdown(pick(lang, "**🎯 訊號與位置**", "**🎯 Signal & Position**", "**🎯 신호 및 파동 위치**"))
        if not pd.isna(timing):
            st.caption(f"• {explain(d, tech, lang=lang)['scenario']}")
        if wv.get("fib"):
            fb = wv["fib"]
            st.caption(
                pick(
                    lang,
                    f"• 前波 {fb['low_price']:,.1f} → {fb['high_price']:,.1f}（已回吐 **{fb['retrace_pct']:.0f}%**）",
                    f"• Swing {fb['low_price']:,.1f} → {fb['high_price']:,.1f} (retraced **{fb['retrace_pct']:.0f}%**)",
                    f"• 기준 파동 {fb['low_price']:,.1f} → {fb['high_price']:,.1f} (**{fb['retrace_pct']:.0f}%** 되돌림)",
                )
            )
            st.caption(
                pick(
                    lang,
                    f"• 黃金支撐 38.2% `{fb['zone_382']:,.1f}` ／ 61.8% `{fb['zone_618']:,.1f}`",
                    f"• Fib Support 38.2% `{fb['zone_382']:,.1f}` / 61.8% `{fb['zone_618']:,.1f}`",
                    f"• 피보나치 지지 38.2% `{fb['zone_382']:,.1f}` / 61.8% `{fb['zone_618']:,.1f}`",
                )
            )
        if kb["mid"]["code"] != "none":
            st.caption(
                pick(
                    lang,
                    f"• 中線有效K：{kb['mid']['title']}",
                    f"• Mid-Term Key Bar: {kb['mid']['title']}",
                    f"• 중기 유효 캔들: {kb['mid']['title']}",
                )
            )
    with s2.container(border=True):
        st.markdown(pick(lang, "**🧱 關鍵價位與停損**", "**🧱 Key Levels & Stops**", "**🧱 핵심 가격 및 손절선**"))
        sup = f"{sr['support'][0]['price']:,.2f}" if sr["support"] else pick(lang, "無明顯支撐", "None nearby", "없음")
        resi = f"{sr['resistance'][0]['price']:,.2f}" if sr["resistance"] else pick(lang, "無明顯壓力", "None nearby", "없음")
        rr_txt = f"{sr['rr']:.2f}" if sr["rr"] is not None else "-"
        st.caption(
            pick(
                lang,
                f"• 最近支撐：**{sup}**　｜　最近壓力：**{resi}**（風報比 `{rr_txt}`）",
                f"• Support: **{sup}** | Resistance: **{resi}** (R/R `{rr_txt}`)",
                f"• 최근 지지: **{sup}** | 최근 저항: **{resi}** (손익비 `{rr_txt}`)",
            )
        )
        st.caption(
            pick(
                lang,
                f"• ATR 初始停損：**{sr['suggest_stop']:,.2f} {unit}**（{sr['stop_pct']:+.1f}%）",
                f"• ATR Initial Stop: **{sr['suggest_stop']:,.2f} {unit}** ({sr['stop_pct']:+.1f}%)",
                f"• ATR 초기 손절가: **{sr['suggest_stop']:,.2f} {unit}** ({sr['stop_pct']:+.1f}%)",
            )
        )
        st.caption(
            pick(
                lang,
                f"• Chandelier 移動停利：**{sr['chandelier']:,.2f} {unit}**",
                f"• Chandelier Trailing Stop: **{sr['chandelier']:,.2f} {unit}**",
                f"• Chandelier 트레일링 스탑: **{sr['chandelier']:,.2f} {unit}**",
            )
        )
    with s3.container(border=True):
        st.markdown(pick(lang, "**🌦️ 大盤環境與風險提醒**", "**🌦️ Market Regime & Risks**", "**🌦️ 시장 환경 및 리스크 알림**"))
        st.caption(f"• {mkt['regime']} | {mkt['rs_desc']}")
        warns = (explain(d, tech, lang=lang)["penalty"] if not pd.isna(timing) else []) + notes
        if kb["black"]:
            warns.append(
                pick(
                    lang,
                    f"{kb['black']['date']:%m/%d} 有效黑K（{kb['black']['ret']:+.1f}%），短線風險提示",
                    f"{kb['black']['date']:%m/%d} Bearish Key Bar ({kb['black']['ret']:+.1f}%) — short-term risk alert",
                    f"{kb['black']['date']:%m/%d} 유효 음봉({kb['black']['ret']:+.1f}%) — 단기 리스크 주의",
                )
            )
        if wv.get("divergence"):
            warns.append(wv["divergence"]["title"])
        for w_ in warns[:3]:
            st.caption(f"• {w_}")
        if not warns:
            st.caption(pick(lang, "• 目前無特殊扣分或過熱警訊", "• No active penalties or overheating alerts", "• 현재 특별한 감점 요인이나 과열 경고 없음"))

    st.caption(
        pick(
            lang,
            "圖例：🔺 拉回買進訊號　⭐ 有效紅K　◆ 中線起漲確認　✡ 長線週K起漲確認　✕ 失效　▼ 有效黑K　｜　①②③④⑤／ⓐⓑⓒ 波浪轉折",
            "Chart Legend: 🔺 Pullback Buy  ⭐ Bullish Key Bar  ◆ Mid Confirm  ✡ Weekly Confirm  ✕ Invalidated  ▼ Bearish Key Bar  |  ①②③④⑤ / ⓐⓑⓒ Wave Pivots",
            "차트 범례: 🔺 눌림목 매수  ⭐ 유효 양봉  ◆ 중기 확인  ✡ 주봉 확인  ✕ 무효화  ▼ 유효 음봉  |  ①②③④⑤ / ⓐⓑⓒ 파동 변곡점",
        )
    )

    # ---- 4. 分層細節分頁（最受歡迎的 AI 與三週期雷達放第一頁） ----
    sub = st.tabs([
        pick(lang, "🤖 AI 分析 & 買點雷達", "🤖 AI Analyst & Radar", "🤖 AI 분석 & 매수 레이더"),
        pick(lang, "📊 五面向 & 支撐壓力", "📊 5-Factor & S/R", "📊 5대 팩터 & 지지·저항"),
        pick(lang, "🌊 波浪與相似K線", "🌊 Waves & Patterns", "🌊 파동 & 유사 캔들"),
        pick(lang, "🏦 籌碼與資金流", "🏦 Institutional & Flow", "🏦 수급 & 자금흐름"),
        pick(lang, "📑 基本面與估值", "📑 Fundamentals & Value", "📑 실적 & 밸류에이션"),
        pick(lang, "📰 近期新聞", "📰 Recent News", "📰 최근 뉴스"),
        pick(lang, "🧪 歷史回測", "🧪 Backtest", "🧪 백테스트"),
    ])
    tab_ai, tab_score, tab_wave, tab_chip, tab_fund, tab_news, tab_bt = sub

    # -----------------------------------------------------------------------
    # 子頁 1：AI 分析師 + 三週期買點雷達 + 風險部位計算機
    # -----------------------------------------------------------------------
    with tab_ai:
        if pd.isna(timing):
            st.info(
                pick(
                    lang,
                    "這檔上市時間太短（少於約半年），暫時無法啟用 AI 完整評分分析。",
                    "This ticker has less than ~6 months of trading history; full AI scoring is unavailable.",
                    "이 종목은 상장 기간이 약 6개월 미만으로 전체 AI 점수 분석을 지원하지 않습니다.",
                )
            )
        else:
            with st.container(border=True):
                st.markdown(
                    pick(
                        lang,
                        "### 🤖 AI 分析師（波浪解讀 × 有效K × 多空辯論 × 實戰劇本）",
                        "### 🤖 AI Analyst (Elliott Wave × Key Bar × Bull/Bear Debate × Playbook)",
                        "### 🤖 AI 애널리스트 (파동 해설 × 유효 캔들 × 강약세 토론 × 실전 시나리오)",
                    )
                )
                ctx = build_context(res, comp, label[1], notes, res["news_scored"], res["bt_stats"], lang=lang)
                ctx_json = json.dumps(ctx, ensure_ascii=False, default=str)
                state_key = f"ai_v35_{lang}_{res['ticker']}_{d.index[-1]:%Y%m%d}_{threshold}"
                if GEMINI_KEY:
                    bcol, _ = st.columns([2.4, 5])
                    again = state_key in ss
                    btn_lbl = (
                        pick(lang, "🔄 重新請 AI 分析", "🔄 Regenerate AI Analysis", "🔄 AI 분석 다시 요청")
                        if again
                        else pick(lang, "✨ 請 AI 用白話解讀這檔股票", "✨ Generate AI Stock Analysis", "✨ AI 종목 심층 해설 보기")
                    )
                    if bcol.button(btn_lbl, type="secondary" if again else "primary", width="stretch"):
                        if again:
                            ai_comment.clear()
                        with st.spinner(
                            pick(
                                lang,
                                "AI 正在整理波浪位置、有效K、籌碼／基本面與多空觀點…（約 5–30 秒）",
                                "AI is synthesizing Elliott Wave, Key Bar, flow/fundamentals & Bull/Bear thesis… (~5–30s)",
                                "AI가 파동 위치·유효캔들·수급/실적·강약세 관점을 종합 분석 중… (약 5~30초)",
                            )
                        ):
                            try:
                                ss[state_key] = ai_comment(
                                    GEMINI_KEY, res["ticker"], f"{d.index[-1]:%Y%m%d}", threshold, ctx_json, GEMINI_MODEL, lang
                                )
                            except Exception as e:
                                st.error(
                                    pick(
                                        lang,
                                        f"AI 暫時無法回應，請稍後再試：{str(e)[:150]}",
                                        f"AI temporarily unavailable; please retry shortly: {str(e)[:150]}",
                                        f"AI 응답이 지연되고 있습니다. 잠시 후 다시 시도해 주세요: {str(e)[:150]}",
                                    )
                                )
                    if state_key in ss:
                        text, used = ss[state_key]
                        st.markdown(text)
                        st.caption(model_note(used))
                        st.caption(
                            pick(
                                lang,
                                "AI 只根據系統數據整理，可能有誤解，請自行判斷。",
                                "AI commentary is generated strictly from system metrics and may contain errors; use independent judgment.",
                                "AI 해설은 시스템 데이터를 바탕으로 생성되며 오해석이 있을 수 있으니 투자 판단에 유의하세요.",
                            )
                        )
                    else:
                        st.caption(
                            pick(
                                lang,
                                "按一下按鈕，AI 會幫你白話拆解：目前走第幾波、黃金分割防線、短中長線有效K、多空辯論與明日操作劇本。",
                                "Click above to have Gemini break down current wave count, Fibonacci levels, 3-timeframe Key Bar status, Bull vs. Bear debate, and an If-Then trading plan.",
                                "버튼을 누르면 현재 파동 단계, 피보나치 방어선, 단·중·장기 유효 캔들, 강세·약세 토론 및 내일의 If-Then 대응 시나리오를 한국어로 해설합니다.",
                            )
                        )
                else:
                    st.markdown(rule_based_comment(ctx, lang=lang))

            st.markdown(
                pick(
                    lang,
                    "##### 🎯 三週期買點雷達（有效K棒・第二套獨立訊號：突破追強型）",
                    "##### 🎯 3-Timeframe Breakout Radar (Key Bar · Independent Momentum System)",
                    "##### 🎯 3주기 매수 레이더 (유효 캔들 · 제2 독립 신호: 돌파 추세추종형)",
                )
            )
            mid_c, long_c = kb["mid"]["code"], kb["long"]["code"]
            if label[0] in ("buy", "light") and "confirmed" in (mid_c, long_c):
                st.success(
                    pick(
                        lang,
                        "🔥 **兩套訊號同時偏多**：「拉回買」與「突破追強」的有效K起漲確認同時出現，共振可信度較高。",
                        "🔥 **Dual-System Bullish Confluence**: Both Pullback Buy and Key Bar Breakout Confirmation are active simultaneously.",
                        "🔥 **두 신호 동시 강세 공명**: 「눌림목 매수」와 「유효 캔들 돌파 시동 확인」이 동시에 포착되어 신뢰도가 높습니다.",
                    )
                )
            elif label[0] == "avoid" and "confirmed" in (mid_c, long_c):
                st.info(
                    pick(
                        lang,
                        "⚖️ **兩套訊號看法不同**：拉回買模型偏保守，但有效K已確認起漲。若想追強，建議縮小部位並嚴守 K低停損。",
                        "⚖️ **Mixed Signals**: Pullback model is cautious, while Key Bar confirmed a breakout. Keep position small and honor the K-Low stop if trading momentum.",
                        "⚖️ **두 신호 의견 상충**: 눌림목 모델은 보수적이나 유효 캔들은 상승 시동을 확인했습니다. 추세 추종 시 비중을 줄이고 K저가 손절을 엄수하세요.",
                    )
                )

            def keybar_card(col, title: str, note: str, stt: dict, extra: list[str]):
                with col.container(border=True):
                    st.markdown(f"**{title}**")
                    st.caption(note)
                    st.markdown(f"#### {stt['title']}")
                    if stt.get("desc"):
                        st.markdown(stt["desc"])
                    if stt.get("wave"):
                        st.markdown(f"🌊 {stt['wave']}")
                    for x in extra:
                        st.caption(x)

            k1, k2, k3 = st.columns(3)
            short_extra = [
                pick(
                    lang,
                    "📌 回測顯示短線（1 週）沒有統計優勢，僅提供價位當停損停利參考，不給買進建議。",
                    "📌 Backtests show no 1-week statistical edge; levels are for stop/target reference only, not a buy signal.",
                    "📌 백테스트상 단기(1주)는 통계적 우위가 없어 손절·익절 가격 참고용으로만 제공합니다.",
                )
            ]
            if kb["black"]:
                b = kb["black"]
                short_extra.insert(
                    0,
                    pick(
                        lang,
                        f"⚠️ {b['date']:%m/%d} 有效黑K（{b['ret']:+.1f}%{'，收月線下' if b['below_ma20'] else ''}）：短線風險提示（非賣出訊號）。",
                        f"⚠️ {b['date']:%m/%d} Bearish Key Bar ({b['ret']:+.1f}%{', below 20MA' if b['below_ma20'] else ''}): short-term risk alert (not a sell signal).",
                        f"⚠️ {b['date']:%m/%d} 유효 음봉({b['ret']:+.1f}%{', 20일선 하회' if b['below_ma20'] else ''}): 단기 주의 알림(매도 신호 아님).",
                    ),
                )
            keybar_card(
                k1,
                pick(lang, "🏃 短線（幾天～2週）", "🏃 Short-Term (Days–2W)", "🏃 단기 (수일~2주)"),
                pick(lang, "日線有效紅K（不限趨勢）", "Daily Bullish Key Bar (any trend)", "일봉 유효 양봉 (추세 무관)"),
                kb["short"],
                short_extra,
            )
            keybar_card(
                k2,
                pick(lang, "🚶 中線（1～3個月）", "🚶 Mid-Term (1–3 Months)", "🚶 중기 (1~3개월)"),
                pick(lang, "日線有效紅K + 年線向上 → 確認為買點，停損 K低", "Daily Key Bar + Rising 240MA → Buy on confirm, stop at K-Low", "일봉 유효 양봉 + 240일선 우상향 → 확인 시 매수, 손절 K저가"),
                kb["mid"],
                [
                    pick(
                        lang,
                        f"📊 這檔歷史（持有3個月）：{keybar_summary_row(kb['bt_mid'][0], 1, lang=lang)}",
                        f"📊 Stock Backtest (3M hold): {keybar_summary_row(kb['bt_mid'][0], 1, lang=lang)}",
                        f"📊 이 종목 과거 성과(3개월 보유): {keybar_summary_row(kb['bt_mid'][0], 1, lang=lang)}",
                    )
                ],
            )
            long_extra = [
                pick(
                    lang,
                    f"📊 這檔歷史（持有1季）：{keybar_summary_row(kb['bt_long'][0], 1, lang=lang)}",
                    f"📊 Stock Backtest (1Q hold): {keybar_summary_row(kb['bt_long'][0], 1, lang=lang)}",
                    f"📊 이 종목 과거 성과(1분기 보유): {keybar_summary_row(kb['bt_long'][0], 1, lang=lang)}",
                )
            ]
            if kb["weekly_partial"]:
                long_extra.insert(
                    0,
                    pick(
                        lang,
                        "⏱️ 本週K棒尚未收完，以目前價格暫估，週五收盤後才算數。",
                        "⏱️ Current weekly bar is still forming; preliminary until Friday's close.",
                        "⏱️ 이번 주 주봉이 아직 마감되지 않았습니다(금요일 종가 기준 확정).",
                    ),
                )
            keybar_card(
                k3,
                pick(lang, "🧘 長線（1季～半年）", "🧘 Long-Term (1Q–6M)", "🧘 장기 (1분기~6개월)"),
                pick(lang, "週線有效紅K + 40週線向上", "Weekly Key Bar + Rising 40W MA", "주봉 유효 양봉 + 40주선 우상향"),
                kb["long"],
                long_extra,
            )

        with st.container(border=True):
            st.markdown(
                pick(
                    lang,
                    "##### 🧮 單筆風險部位計算機（如果現在買，該買多少才不會受重傷？）",
                    "##### 🧮 Position Sizing Calculator (Risk-Controlled Share Count)",
                    "##### 🧮 1회 리스크 기반 포지션 계산기 (손절 시 계좌 타격 최소화)",
                )
            )
            rc1, rc2, rc3 = st.columns([1, 1, 2.2])
            if is_tw:
                cap_wan = rc1.number_input(
                    pick(lang, "預計投資總資金（萬台幣）", "Total Capital (10k TWD units)", "총 투자자금 (만 TWD 단위)"),
                    min_value=10.0, max_value=10000.0, value=100.0, step=10.0,
                )
                cap_amt = cap_wan * 10000
            else:
                cap_amt = rc1.number_input(
                    pick(lang, "預計投資總資金（美元 USD）", "Total Capital (USD)", "총 투자자금 (USD 달러)"),
                    min_value=1000.0, max_value=10000000.0, value=30000.0, step=1000.0,
                )
            risk_pct = rc2.slider(
                pick(lang, "單筆最大可承受虧損（%）", "Max Risk per Trade (%)", "1회 최대 허용 손실률 (%)"),
                min_value=0.5, max_value=5.0, value=2.0, step=0.5,
            )
            max_loss_amt = cap_amt * (risk_pct / 100)
            risk_per_share = max(sr["close"] - sr["suggest_stop"], sr["close"] * 0.01)
            rec_shares = min(int(max_loss_amt // risk_per_share), int(cap_amt // sr["close"]))
            rec_cost = rec_shares * sr["close"]
            alloc_pct = rec_cost / cap_amt * 100
            est_loss = rec_shares * risk_per_share
            if is_tw:
                rc3.markdown(
                    pick(
                        lang,
                        (
                            f"- 現價 **{sr['close']:,.2f} 元**進場、跌破 **{sr['suggest_stop']:,.2f} 元**停損（每股風險 {risk_per_share:,.2f} 元）：\n"
                            f"- 建議最多買 **{rec_shares:,} 股**（約 **{rec_shares / 1000:.2f} 張**，投入 **{rec_cost / 10000:,.1f} 萬元**，占資金 {alloc_pct:.0f}%）。\n"
                            f"- 觸及停損時最大虧損約 **{est_loss:,.0f} 元**（≤ 總資金 {risk_pct:.1f}%）。"
                        ),
                        (
                            f"- Entry at **NT\\${sr['close']:,.2f}**, stop below **NT\\${sr['suggest_stop']:,.2f}** (risk per share: NT\\${risk_per_share:,.2f}):\n"
                            f"- Max position: **{rec_shares:,} shares** (~**{rec_shares / 1000:.2f} lots**, cost **NT\\${rec_cost:,.0f}**, {alloc_pct:.0f}% of capital).\n"
                            f"- Max loss if stopped out: **NT\\${est_loss:,.0f}** (≤ {risk_pct:.1f}% of capital)."
                        ),
                        (
                            f"- 현재가 **{sr['close']:,.2f} TWD** 진입, **{sr['suggest_stop']:,.2f} TWD** 이탈 시 손절 (주당 리스크 {risk_per_share:,.2f} TWD):\n"
                            f"- 권장 최대 수량: **{rec_shares:,}주** (약 **{rec_shares / 1000:.2f}장**, 투입금 **{rec_cost / 10000:,.1f}만 TWD**, 비중 {alloc_pct:.0f}%).\n"
                            f"- 손절 도달 시 예상 최대 손실: 약 **{est_loss:,.0f} TWD** (총자금의 {risk_pct:.1f}% 이내)."
                        ),
                    )
                )
            else:
                rc3.markdown(
                    pick(
                        lang,
                        (
                            f"- 現價 **\\${sr['close']:,.2f}** 進場、跌破 **\\${sr['suggest_stop']:,.2f}** 停損（每股風險 \\${risk_per_share:,.2f}）：\n"
                            f"- 建議最多買 **{rec_shares:,} 股**（投入約 **\\${rec_cost:,.0f} USD**，占資金 {alloc_pct:.0f}%）。\n"
                            f"- 觸及停損時最大虧損約 **\\${est_loss:,.0f} USD**（≤ 總資金 {risk_pct:.1f}%）。"
                        ),
                        (
                            f"- Entry at **\\${sr['close']:,.2f}**, stop below **\\${sr['suggest_stop']:,.2f}** (risk per share: \\${risk_per_share:,.2f}):\n"
                            f"- Max position: **{rec_shares:,} shares** (total cost **\\${rec_cost:,.0f} USD**, {alloc_pct:.0f}% of capital).\n"
                            f"- Max loss if stopped out: **\\${est_loss:,.0f} USD** (≤ {risk_pct:.1f}% of capital)."
                        ),
                        (
                            f"- 현재가 **\\${sr['close']:,.2f}** 진입, **\\${sr['suggest_stop']:,.2f}** 이탈 시 손절 (주당 리스크 \\${risk_per_share:,.2f}):\n"
                            f"- 권장 최대 수량: **{rec_shares:,}주** (투입 금액 약 **\\${rec_cost:,.0f} USD**, 비중 {alloc_pct:.0f}%).\n"
                            f"- 손절 도달 시 예상 최대 손실: 약 **\\${est_loss:,.0f} USD** (총자금의 {risk_pct:.1f}% 이내)."
                        ),
                    )
                )

    # -----------------------------------------------------------------------
    # 子頁 2：五面向體質評分 & 壓力支撐
    # -----------------------------------------------------------------------
    with tab_score:
        if not pd.isna(timing):
            info = explain(d, tech, lang=lang)
            ok = chips_ok_series(res)
            st.markdown(
                pick(
                    lang,
                    f"##### 🏅 綜合評估：{overall:.0f} / 100（五面向體質參考）",
                    f"##### 🏅 Composite Score: {overall:.0f} / 100 (5-Factor Quality & Risk Reference)",
                    f"##### 🏅 종합 평가: {overall:.0f} / 100 (5대 팩터 기업 체질 참고)",
                )
            )
            if ok is not None:
                ok_flag = bool(ok.iloc[-1])
                st.caption(
                    pick(
                        lang,
                        f"台股籌碼濾網：{'✅ 通過' if ok_flag else '❌ 未通過'}（籌碼分數 ≥ {CHIPS_MIN}）",
                        f"TW Institutional Filter: {'✅ Passed' if ok_flag else '❌ Failed'} (score ≥ {CHIPS_MIN})",
                        f"대만주 수급 필터: {'✅ 통과' if ok_flag else '❌ 미통과'} (수급 점수 ≥ {CHIPS_MIN})",
                    )
                )
            else:
                st.caption(
                    pick(
                        lang,
                        "美股沒有每日三大法人資料，籌碼濾網不適用，五面向將依可用項目自動按比例配分。",
                        "Daily TW-style institutional data N/A for US stocks; composite score scales proportionally across available factors.",
                        "미국 주식은 일별 3대 법인 수급 필터가 적용되지 않으며, 가용한 팩터 비중으로 자동 환산됩니다.",
                    )
                )
            explain_map = {
                "tech": sum(info["parts"].values(), []),
                "chips": (
                    explain_chips(res["chips"], res["chips_raw"], lang=lang)
                    if is_tw
                    else explain_us_flow(res.get("us_flow", pd.DataFrame()), res.get("us"), lang=lang)
                ),
                "fund": explain_fund(res["fund"], res["us"], lang=lang),
                "value": explain_value(res["value"], res["us"], lang=lang),
                "news": [
                    pick(
                        lang,
                        f"近期 {len(res['news_scored'])} 則新聞，整體情緒 {res['news_overall']:+.2f}（−1 偏負面 ～ +1 偏正面）",
                        f"{len(res['news_scored'])} recent articles, overall sentiment {res['news_overall']:+.2f} (−1 bearish to +1 bullish)",
                        f"최근 뉴스 {len(res['news_scored'])}건, 종합 심리 {res['news_overall']:+.2f} (−1 부정 ~ +1 긍정)",
                    )
                    if res["news_overall"] is not None
                    else res["news_status"]
                ],
            }
            pcols = st.columns(5)
            for col, k in zip(pcols, WEIGHTS):
                with col.container(border=True):
                    st.markdown(f"**{fnames_cur[k]}**")
                    v = comp[k].iloc[-1]
                    if pd.isna(v):
                        st.caption(pick(lang, "不計入評分（下方供參考）", "Excluded from score (reference below)", "점수 미반영 (하단 참고)"))
                    else:
                        st.progress(float(v) / WEIGHTS[k], text=f"{v:.1f} / {WEIGHTS[k]}")
                    for line in explain_map[k]:
                        st.caption(f"• {line}")

        st.markdown(
            pick(
                lang,
                "##### 🧱 壓力支撐 & 🛡️ ATR 動態風控明細",
                "##### 🧱 Support / Resistance & 🛡️ ATR Dynamic Risk Control",
                "##### 🧱 지지·저항선 & 🛡️ ATR 동적 리스크 관리 상세",
            )
        )
        c1, c2, c3, c4 = st.columns(4)
        with c1.container(border=True):
            st.markdown(pick(lang, "**上方壓力**（由近到遠）", "**Overhead Resistance** (nearest first)", "**상단 저항선** (가까운 순)"))
            for x in sr["resistance"] or []:
                st.write(f"🔺 **{x['price']:,.2f}** ({x['price'] / sr['close'] - 1:+.1%}) — {x['sources']}")
            if not sr["resistance"]:
                st.write(pick(lang, "上方沒有明顯壓力（接近高點）", "No clear overhead resistance (near highs)", "뚜렷한 상단 저항 없음 (고점 부근)"))
        with c2.container(border=True):
            st.markdown(pick(lang, "**下方支撐**（由近到遠）", "**Underlying Support** (nearest first)", "**하단 지지선** (가까운 순)"))
            for x in sr["support"] or []:
                st.write(f"🔻 **{x['price']:,.2f}** ({x['price'] / sr['close'] - 1:+.1%}) — {x['sources']}")
            if not sr["support"]:
                st.write(pick(lang, "下方沒有明顯支撐", "No clear nearby support", "뚜렷한 하단 지지 없음"))
        with c3.container(border=True):
            st.markdown(pick(lang, "**風險報酬比**", "**Risk / Reward Ratio**", "**손익비 (Risk / Reward)**"))
            if sr["rr"] is not None:
                st.metric(pick(lang, "到壓力漲幅 ÷ 到支撐跌幅", "Upside to Res ÷ Risk to Sup", "저항까지 상승폭 ÷ 지지까지 하락폭"), f"{sr['rr']:.2f}")
                st.caption(pick(lang, "大於 1.3～1.5 較划算；小於 1 代表上檔空間比風險小。", "> 1.3–1.5 is favorable; < 1 means upside is smaller than downside to support.", "1.3~1.5 이상이 유리하며, 1 미만은 상단 여력보다 하방 위험이 큽니다."))
            else:
                st.write(pick(lang, "無法計算", "N/A", "계산 불가"))
        with c4.container(border=True):
            st.markdown(pick(lang, "**🛡️ ATR 動態風控**", "**🛡️ ATR Risk Control**", "**🛡️ ATR 동적 손절·익절**"))
            st.write(
                pick(
                    lang,
                    f"• 建議初始停損：**{sr['suggest_stop']:,.2f} {unit}**（{sr['stop_pct']:+.1f}%）",
                    f"• Initial Stop: **{sr['suggest_stop']:,.2f} {unit}** ({sr['stop_pct']:+.1f}%)",
                    f"• 권장 초기 손절가: **{sr['suggest_stop']:,.2f} {unit}** ({sr['stop_pct']:+.1f}%)",
                )
            )
            st.write(
                pick(
                    lang,
                    f"• Chandelier 移動停利：**{sr['chandelier']:,.2f} {unit}**",
                    f"• Chandelier Trailing: **{sr['chandelier']:,.2f} {unit}**",
                    f"• Chandelier 트레일링: **{sr['chandelier']:,.2f} {unit}**",
                )
            )
            st.caption(
                pick(
                    lang,
                    f"14 日 ATR = {sr['atr']:,.2f}（日波動約 {sr['atr_pct']:.1f}%）",
                    f"14-day ATR = {sr['atr']:,.2f} (~{sr['atr_pct']:.1f}% daily range)",
                    f"14일 ATR = {sr['atr']:,.2f} (일평균 변동폭 약 {sr['atr_pct']:.1f}%)",
                )
            )

    # -----------------------------------------------------------------------
    # 子頁 3：波浪與相似K線
    # -----------------------------------------------------------------------
    with tab_wave:
        with st.container(border=True):
            st.markdown(
                pick(
                    lang,
                    f"#### 📐 目前波浪階段：{wv['wave_stage']}",
                    f"#### 📐 Current Wave Stage: {wv['wave_stage']}",
                    f"#### 📐 현재 파동 단계: {wv['wave_stage']}",
                )
            )
            st.markdown(pick(lang, f"- **近期波段轉折路徑**：{wv['path_str']}", f"- **Recent Swing Pivot Path**: {wv['path_str']}", f"- **최근 파동 변곡점 경로**: {wv['path_str']}"))
            st.markdown(pick(lang, f"- **費波那契黃金分割解析**：{wv['fib_str']}", f"- **Fibonacci Analysis**: {wv['fib_str']}", f"- **피보나치 비율 해설**: {wv['fib_str']}"))
            if wv.get("divergence"):
                div = wv["divergence"]
                (st.warning if div["type"] == "bearish" else st.success)(f"**{div['title']}**: {div['desc']}")
            else:
                st.caption(pick(lang, "• 目前無明顯 RSI 頂背離或底背離訊號。", "• No clear bullish or bearish RSI divergence at present.", "• 현재 뚜렷한 RSI 상승/하락 다이버전스 신호가 없습니다."))

        if wv.get("fib"):
            fib = wv["fib"]
            fc1, fc2 = st.columns([1.3, 1])
            with fc1.container(border=True):
                st.markdown(
                    pick(
                        lang,
                        f"**📉 黃金分割回撤位**（{fib['low_date']} 低點 `{fib['low_price']:,.2f}` → {fib['high_date']} 高點 `{fib['high_price']:,.2f}`，已回吐 **{fib['retrace_pct']:.1f}%**）",
                        f"**📉 Fibonacci Retracements** (Low `{fib['low_price']:,.2f}` on {fib['low_date']} → High `{fib['high_price']:,.2f}` on {fib['high_date']}, retraced **{fib['retrace_pct']:.1f}%**)",
                        f"**📉 피보나치 되돌림 가격** ({fib['low_date']} 저점 `{fib['low_price']:,.2f}` → {fib['high_date']} 고점 `{fib['high_price']:,.2f}`, **{fib['retrace_pct']:.1f}%** 되돌림)",
                    )
                )
                c_ratio = pick(lang, "黃金分割比例", "Fibonacci Level", "피보나치 비율")
                c_px = pick(lang, "對應價位", "Price", "해당 가격")
                c_dist = pick(lang, "距現價幅度", "From Close", "현재가 대비")
                c_stat = pick(lang, "目前狀態", "Status", "현재 상태")
                st.dataframe(
                    pd.DataFrame([{
                        c_ratio: lv["name"],
                        c_px: lv["price"],
                        c_dist: (lv["price"] / close - 1) * 100,
                        c_stat: (
                            pick(lang, "✅ 守穩其上", "✅ Holding Above", "✅ 지지 유지")
                            if close >= lv["price"]
                            else pick(lang, "⚠️ 已跌破（轉壓力）", "⚠️ Broken (Now Resistance)", "⚠️ 이탈 (저항 전환)")
                        ),
                    } for lv in fib["retrace_levels"]]),
                    hide_index=True, width="stretch",
                    column_config={c_px: st.column_config.NumberColumn(format="%.2f"),
                                   c_dist: st.column_config.NumberColumn(format="%+.1f%%")},
                )
            with fc2.container(border=True):
                st.markdown(
                    pick(
                        lang,
                        "**🚀 波段延伸目標價**（守穩支撐再創高後的測幅目標）",
                        "**🚀 Fibonacci Extension Targets** (Projected upside after reclaiming highs)",
                        "**🚀 파동 확장 목표가** (지지 안착 후 신고가 돌파 시 목표치)",
                    )
                )
                e_ratio = pick(lang, "延伸比例", "Extension Level", "확장 비율")
                e_px = pick(lang, "目標價位", "Target Price", "목표 가격")
                e_up = pick(lang, "潛在空間", "Upside %", "상승 여력")
                st.dataframe(
                    pd.DataFrame([{e_ratio: lv["name"], e_px: lv["price"],
                                   e_up: (lv["price"] / close - 1) * 100} for lv in fib["extend_levels"]]),
                    hide_index=True, width="stretch",
                    column_config={e_px: st.column_config.NumberColumn(format="%.2f"),
                                   e_up: st.column_config.NumberColumn(format="%+.1f%%")},
                )
                st.caption(
                    pick(
                        lang,
                        "💡 第 2 波常回吐 **50%～61.8%**；第 4 波常在 **23.6%～38.2%** 止穩；第 3 波目標常達 **127.2%～161.8%**。",
                        "💡 Wave 2 typically retraces **50%–61.8%**; Wave 4 often holds **23.6%–38.2%**; Wave 3 targets often reach **127.2%–161.8%**.",
                        "💡 2파는 보통 **50%~61.8%** 되돌림, 4파는 **23.6%~38.2%** 지지, 3파 목표치는 주로 **127.2%~161.8%**까지 확장됩니다.",
                    )
                )

        if wv.get("pivots"):
            with st.expander(pick(lang, "📋 近一年波段高低轉折點明細", "📋 Past 1-Year Swing Pivot Details", "📋 최근 1년 스윙 고점·저점 변곡점 상세")):
                p_dt = pick(lang, "日期", "Date", "날짜")
                p_tp = pick(lang, "類型", "Type", "유형")
                p_lb = pick(lang, "波浪標記", "Wave Label", "파동 표시")
                p_px = pick(lang, "轉折價位", "Pivot Price", "변곡점 가격")
                p_rs = pick(lang, "當時 RSI", "RSI Then", "당시 RSI")
                st.dataframe(
                    pd.DataFrame([{
                        p_dt: p["date"],
                        p_tp: pick(lang, "🔺 高點", "🔺 High", "🔺 고점") if p["kind"] == "H" else pick(lang, "🔻 低點", "🔻 Low", "🔻 저점"),
                        p_lb: p.get("label") or "-",
                        p_px: p["price"],
                        p_rs: p.get("rsi"),
                    } for p in reversed(wv["pivots"])]),
                    hide_index=True, width="stretch",
                    column_config={p_dt: st.column_config.DateColumn(format="YYYY/MM/DD"),
                                   p_px: st.column_config.NumberColumn(format="%.2f"),
                                   p_rs: st.column_config.NumberColumn(format="%.1f")},
                )

        st.divider()
        st.markdown(pick(lang, "#### 🔍 歷史最相似 10 次 K 線走勢比對", "#### 🔍 Top 10 Most Similar Historical K-Line Patterns", "#### 🔍 과거 가장 유사했던 10회 캔들 패턴 비교"))
        st.caption(
            pick(
                lang,
                "在過去 15 年中，找出與最近 20 個交易日「走勢形狀 + RSI + 季線乖離」最相似的 10 個時期，統計之後的真實表現。",
                "Searches the past 15 years for the 10 periods most similar to the latest 20 trading days (curve shape + RSI + 60MA bias) and tracks forward outcomes.",
                "과거 15년 데이터 중 최근 20거래일과 「차트 형태 + RSI + 60일선 이격도」가 가장 유사했던 10개 구간을 찾아 이후 실제 수익률을 집계합니다.",
            )
        )
        if not pat or pat.get("summary") is None:
            st.info(pick(lang, "這檔股票歷史資料不足，無法比對。", "Insufficient historical data for pattern matching.", "과거 데이터가 부족하여 유사 패턴을 비교할 수 없습니다."))
        else:
            ps = pat["summary"]
            avg_word = pick(lang, "平均", "Avg", "평균")
            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.metric(pick(lang, "1 個月後勝率", "1-Month Win Rate", "1개월 후 승률"), f"{ps['win_20d']:.0f}%", f"{avg_word} {ps['avg_20d']:+.1f}%", delta_color=DELTA_COLOR)
            mc2.metric(pick(lang, "3 個月後勝率", "3-Month Win Rate", "3개월 후 승률"), f"{ps['win_60d']:.0f}%", f"{avg_word} {ps['avg_60d']:+.1f}%", delta_color=DELTA_COLOR)
            mc3.metric(pick(lang, "1 個月內最深再跌（中位數）", "1M Median Max Drawdown", "1개월내 최대하락 (중앙값)"), f"{ps['worst_20d_mae']:+.1f}%")
            mc4.metric(pick(lang, "3 個月內最高漲幅（中位數）", "3M Median Max Gain", "3개월내 최대상승 (중앙값)"), f"{ps['best_60d_mfe']:+.1f}%")
            paths = pat["paths"]
            fig_p = go.Figure()
            fig_p.add_trace(go.Scatter(x=paths.index, y=paths["樂觀前25%"], mode="lines", line=dict(width=0),
                                       showlegend=False, hoverinfo="skip"))
            fig_p.add_trace(go.Scatter(x=paths.index, y=paths["保守後25%"], mode="lines", line=dict(width=0), fill="tonexty",
                                       fillcolor="rgba(255,140,0,0.18)",
                                       name=pick(lang, "25%～75% 常態區間", "25th–75th Percentile Band", "25%~75% 일반 범위")))
            fig_p.add_trace(go.Scatter(x=paths.index, y=paths["平均路徑"], mode="lines",
                                       name=pick(lang, "平均路徑", "Mean Path", "평균 경로"),
                                       line=dict(color=UP, width=2.5)))
            fig_p.add_trace(go.Scatter(x=paths.index, y=paths["中位數路徑"], mode="lines",
                                       name=pick(lang, "中位數路徑", "Median Path", "중앙값 경로"),
                                       line=dict(color="#4a90e2", width=2, dash="dash")))
            fig_p.add_hline(y=0, line_dash="dot", line_color="#888")
            fig_p.update_layout(
                title=pick(lang, "前 10 次相似走勢在之後 60 個交易日的表現", "Forward 60-Trading-Day Trajectory Across Top 10 Matches", "유사 패턴 상위 10회의 이후 60거래일 주가 경로"),
                xaxis_title=pick(lang, "往後交易日數", "Forward Trading Days", "이후 거래일수"),
                yaxis_title=pick(lang, "累積漲跌幅 (%)", "Cumulative Return (%)", "누적 수익률 (%)"),
                height=350, hovermode="x unified", legend=dict(orientation="h", y=1.12),
            )
            st.plotly_chart(fig_p, width="stretch")
            pct_col = st.column_config.NumberColumn(format="%+.1f%%")
            m_cfg = localize_col_cfg({
                "歷史日期": st.column_config.DateColumn(format="YYYY/MM/DD"),
                "相似度": st.column_config.NumberColumn(format="%.0f%%"),
                "當時RSI": st.column_config.NumberColumn(format="%.0f"),
                "1個月後報酬": pct_col, "3個月後報酬": pct_col, "1個月內最深再跌": pct_col, "3個月內最高漲幅": pct_col,
            }, lang=lang)
            st.dataframe(localize_df(pat["matches"], lang=lang), hide_index=True, width="stretch", column_config=m_cfg)

    # -----------------------------------------------------------------------
    # 子頁 4：籌碼與資金流（台股：三大法人＋融資；美股：機構持股＋空單比例＋OBV資金流）
    # -----------------------------------------------------------------------
    with tab_chip:
        if is_tw:
            chips = res["chips_raw"]
            if chips.empty:
                st.info(pick(lang, "目前抓不到這檔台股的法人與融資資料。", "Institutional and margin data are unavailable for this Taiwan ticker.", "이 대만 종목의 법인 수급 및 신용잔고 데이터를 불러올 수 없습니다."))
            else:
                for line in explain_chips(res["chips"], chips, lang=lang):
                    st.write(f"• {line}")
                cw = window(chips.reindex(d.index)).dropna(how="all")
                fig = make_subplots(
                    rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.6, 0.4],
                    subplot_titles=(
                        pick(lang, "三大法人每日買賣超（張）", "Daily Institutional Net Buy/Sell (Lots)", "3대 법인 일별 순매수 (장, 1천주)"),
                        pick(lang, "融資餘額（張）", "Margin Balance (Lots)", "신용융자 잔고 (장)"),
                    ),
                )
                for col, name, color in [
                    ("foreign", pick(lang, "外資", "Foreign", "외국인"), "#4a90e2"),
                    ("trust", pick(lang, "投信", "Inv. Trust", "투신(기관)"), "#ff8c00"),
                    ("dealer", pick(lang, "自營商", "Dealer", "자영(증권)"), "#9b59b6"),
                ]:
                    fig.add_trace(go.Bar(x=cw.index, y=cw[col] / 1000, name=name, marker_color=color), row=1, col=1)
                fig.add_trace(go.Scatter(x=cw.index, y=cw["margin_balance"],
                                         name=pick(lang, "融資餘額", "Margin Balance", "신용잔고"),
                                         line=dict(color=UP)), row=2, col=1)
                fig.update_layout(height=500, barmode="relative", hovermode="x unified", legend=dict(orientation="h", y=1.1))
                fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
                st.plotly_chart(fig, width="stretch")
                st.caption(
                    pick(
                        lang,
                        "怎麼看：投信連買或近 3 日法人由賣轉買、同時近 5 日融資大減，代表籌碼沉澱到法人手中；反之散戶融資暴增時籌碼較亂。",
                        "How to read: Consecutive Trust buying or 3-day institutional turn to net buy alongside falling 5-day retail margin signals strong hands accumulating.",
                        "해석 팁: 투신 연속 매수 또는 최근 3일 법인 매수 전환과 동시에 5일간 개인 신용잔고가 감소하면 수급이 기관으로 안정화됨을 뜻합니다.",
                    )
                )
                st.info(
                    pick(
                        lang,
                        "💡 券商分點（主力大戶）資料需要 FinMind 付費方案，目前用「三大法人 + 投信轉折 + 融資」代替。",
                        "💡 Broker-branch whale data requires a paid FinMind plan; using '3 Institutional Groups + Trust Turn + Margin Balance' instead.",
                        "💡 증권사 창구별 상세 수급은 FinMind 유료 플랜 항목이므로 현재 「3대 법인 + 투신 전환 + 신용잔고」 지표로 대체합니다.",
                    )
                )
        else:
            us = res.get("us") or {}
            flow = res.get("us_flow", pd.DataFrame())
            st.markdown(
                pick(
                    lang,
                    "##### 🇺🇸 美股機構籌碼與價量資金流（替代三大法人）",
                    "##### 🇺🇸 US Institutional Ownership, Short Interest & Money Flow",
                    "##### 🇺🇸 미국 기관 보유·공매도 비중 및 OBV 자금흐름",
                )
            )
            uc1, uc2, uc3, uc4 = st.columns(4)
            uc1.metric(pick(lang, "機構持股比例", "Institutional %", "기관 보유 비중"), f"{us['inst_pct']:.1%}" if us.get("inst_pct") is not None else "-")
            uc2.metric(pick(lang, "內部人持股比例", "Insider %", "내부자 보유 비중"), f"{us['insider_pct']:.1%}" if us.get("insider_pct") is not None else "-")
            uc3.metric(pick(lang, "空單佔流通股", "Short % of Float", "유통주식 공매도%"), f"{us['short_float']:.1%}" if us.get("short_float") is not None else "-")
            d_unit = pick(lang, "天", "d", "일")
            uc4.metric(pick(lang, "空單回補天數", "Days to Cover", "숏커버 소요일"), f"{us['short_ratio']:.1f} {d_unit}" if us.get("short_ratio") is not None else "-")
            for line in explain_us_flow(flow, us, lang=lang):
                st.write(f"• {line}")
            if not flow.empty:
                fw = window(flow)
                fig = make_subplots(
                    rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.6, 0.4],
                    subplot_titles=(
                        pick(lang, "OBV 能量潮（累積資金動能）vs 20 日均線", "On-Balance Volume (OBV) vs. 20MA", "OBV 에너지(누적 자금 모멘텀) vs 20일선"),
                        pick(lang, "近 20 日紅K成交量佔比（>55% 偏買盤）", "20-Day Up-Volume Share (>55% Accumulation)", "최근 20일 양봉 거래량 비중 (>55% 매수 우위)"),
                    ),
                )
                fig.add_trace(go.Scatter(x=fw.index, y=fw["obv"], name=pick(lang, "OBV 能量潮", "OBV", "OBV"), line=dict(color="#4a90e2", width=2)), row=1, col=1)
                fig.add_trace(go.Scatter(x=fw.index, y=fw["obv_ma20"], name=pick(lang, "OBV 20日線", "OBV 20MA", "OBV 20일선"), line=dict(color="#ff8c00", dash="dash")), row=1, col=1)
                fig.add_trace(go.Scatter(x=fw.index, y=fw["up_vol_ratio"] * 100, name=pick(lang, "紅K量佔比 %", "Up-Vol %", "양봉 거래량 %"), line=dict(color=UP)), row=2, col=1)
                fig.add_hline(y=50, line_dash="dot", line_color="#888", row=2, col=1)
                fig.update_layout(height=480, hovermode="x unified", legend=dict(orientation="h", y=1.1))
                fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
                st.plotly_chart(fig, width="stretch")
            st.info(
                pick(
                    lang,
                    "💡 美股制度不公布每日三大法人買賣超與融資，改以「機構／空單比例（定期揭露）＋ OBV 價量能量潮」作為籌碼參考，不作為強制濾網。",
                    "💡 US markets do not report daily institutional net buys or retail margin; periodic Institutional/Short % plus daily OBV & Up-Volume % are shown for reference.",
                    "💡 미국 시장은 일별 기관 순매수·신용잔고를 공시하지 않으므로 「기관·공매도 비중(정기 공시) + OBV 가격·거래량 흐름」을 참고 지표로 제공합니다.",
                )
            )

    # -----------------------------------------------------------------------
    # 子頁 5：基本面與估值（台股月營收/季報/PE；美股季報圖表＋華爾街估值目標價）
    # -----------------------------------------------------------------------
    with tab_fund:
        for line in explain_fund(res["fund"], res["us"], lang=lang) + explain_value(res["value"], res["us"], lang=lang):
            st.write(f"• {line}")
        if is_tw:
            rev, fin, val = res["revenue"], res["fin"], res["value"]
            if not rev.empty:
                r = rev.copy()
                r["yoy"] = (r["revenue"] / r["revenue"].shift(12) - 1) * 100
                r = r.iloc[-36:]
                fig = make_subplots(specs=[[{"secondary_y": True}]])
                fig.add_trace(go.Bar(x=r["period"], y=r["revenue"] / 1e8, name=pick(lang, "月營收（億元）", "Monthly Rev (100M TWD)", "월매출 (억 TWD)"), marker_color="#4a90e2"))
                fig.add_trace(go.Scatter(x=r["period"], y=r["yoy"], name=pick(lang, "年增率 %", "YoY %", "전년동기비 %"), line=dict(color="#ff8c00")), secondary_y=True)
                fig.update_layout(title=pick(lang, "月營收與年增率（近 3 年）", "Monthly Revenue & YoY % (Past 3 Years)", "월매출 및 전년동기비 성장률 (최근 3년)"), height=350, hovermode="x unified", legend=dict(orientation="h", y=1.12))
                st.plotly_chart(fig, width="stretch")
            if not fin.empty and "EPS" in fin:
                q = fin.iloc[-12:]
                fig = make_subplots(specs=[[{"secondary_y": True}]])
                fig.add_trace(go.Bar(x=q.index, y=q["EPS"], name=pick(lang, "單季 EPS（元）", "Quarterly EPS (TWD)", "분기 EPS (TWD)"), marker_color="#30a46c"))
                if "gross_margin" in q:
                    fig.add_trace(go.Scatter(x=q.index, y=q["gross_margin"] * 100, name=pick(lang, "毛利率 %", "Gross Margin %", "매출총이익률 %"), line=dict(color="#9b59b6")),
                                  secondary_y=True)
                fig.update_layout(title=pick(lang, "單季 EPS 與毛利率（近 3 年）", "Quarterly EPS & Gross Margin (Past 3 Years)", "분기 EPS 및 매출총이익률 (최근 3년)"), height=330, hovermode="x unified", legend=dict(orientation="h", y=1.12))
                st.plotly_chart(fig, width="stretch")
            if not val.empty and "per" in val and val["per"].notna().any():
                v = val.dropna(subset=["per"]).iloc[-1250:]
                fig = go.Figure(go.Scatter(x=v.index, y=v["per"], name=pick(lang, "本益比", "PE Ratio", "PER"), line=dict(color="#333")))
                for q_, color in [(0.2, DOWN), (0.5, "#999"), (0.8, UP)]:
                    lvl = v["per"].quantile(q_)
                    ann = pick(lang, f"{int(q_ * 100)}% 分位 {lvl:.1f} 倍", f"{int(q_ * 100)}th pct {lvl:.1f}x", f"{int(q_ * 100)}% 분위 {lvl:.1f}배")
                    fig.add_hline(y=lvl, line_dash="dot", line_color=color, annotation_text=ann)
                fig.update_layout(title=pick(lang, "本益比走勢（近 5 年）：靠近下緣代表相對便宜", "5-Year PE Ratio Band (Lower band = cheaper valuation)", "최근 5년 PER 추이 (하단 근접 시 상대적 저평가)"), height=310)
                st.plotly_chart(fig, width="stretch")
            if rev.empty and fin.empty:
                st.info(pick(lang, "ETF 沒有營收、財報與本益比，基本面和估值不列入評分。", "ETFs do not report corporate revenue, EPS, or PE; fundamentals & valuation are excluded from scoring.", "ETF는 매출·재무제표·PER 항목이 없으므로 펀더멘털과 밸류에이션 점수에서 제외됩니다."))
        else:
            us = res.get("us") or {}
            vc1, vc2, vc3, vc4 = st.columns(4)
            vc1.metric(pick(lang, "過去本益比 (Trailing PE)", "Trailing PE", "후행 PER (Trailing)"), f"{us['pe']:.1f}x" if us.get("pe") else "-")
            vc2.metric(pick(lang, "預估本益比 (Forward PE)", "Forward PE", "선행 PER (Forward)"), f"{us['forward_pe']:.1f}x" if us.get("forward_pe") else "-")
            vc3.metric(pick(lang, "PEG 本益成長比", "PEG Ratio", "PEG 비율"), f"{us['peg']:.2f}" if us.get("peg") else "-")
            tgt_lbl = pick(lang, "華爾街平均目標價", "Wall St. Mean Target", "월가 평균 목표주가")
            if us.get("target_mean"):
                upside = (us["target_mean"] / close - 1) * 100
                vc4.metric(tgt_lbl, f"${us['target_mean']:,.2f}", f"{upside:+.1f}%", delta_color=DELTA_COLOR)
            else:
                vc4.metric(tgt_lbl, "-")

            quarters = us.get("quarters") or []
            if quarters:
                qdf = pd.DataFrame(quarters)
                if qdf["revenue"].notna().any():
                    fig = make_subplots(specs=[[{"secondary_y": True}]])
                    rev_scale = 1e9 if lang != "zh" else 1e8
                    rev_name = pick(lang, "單季營收（億美元）", "Quarterly Rev ($B)", "분기 매출 ($B, 십억달러)")
                    fig.add_trace(go.Bar(x=qdf["date"], y=qdf["revenue"] / rev_scale, name=rev_name, marker_color="#4a90e2"))
                    if qdf["rev_yoy"].notna().any():
                        fig.add_trace(go.Scatter(x=qdf["date"], y=qdf["rev_yoy"] * 100, name=pick(lang, "年增率 %", "YoY %", "전년동기비 %"), line=dict(color="#ff8c00")), secondary_y=True)
                    fig.update_layout(title=pick(lang, "美股單季營收與年增率", "US Quarterly Revenue & YoY %", "미국 분기 매출 및 전년동기비 성장률"), height=340, hovermode="x unified", legend=dict(orientation="h", y=1.12))
                    st.plotly_chart(fig, width="stretch")
                if qdf["eps"].notna().any() or qdf["gross_margin"].notna().any():
                    fig = make_subplots(specs=[[{"secondary_y": True}]])
                    if qdf["eps"].notna().any():
                        fig.add_trace(go.Bar(x=qdf["date"], y=qdf["eps"], name=pick(lang, "單季稀釋 EPS（美元）", "Diluted EPS (USD)", "분기 희석 EPS (USD)"), marker_color="#30a46c"))
                    if qdf["gross_margin"].notna().any():
                        fig.add_trace(go.Scatter(x=qdf["date"], y=qdf["gross_margin"] * 100, name=pick(lang, "毛利率 %", "Gross Margin %", "매출총이익률 %"), line=dict(color="#9b59b6")), secondary_y=True)
                    fig.update_layout(title=pick(lang, "美股單季 EPS 與毛利率", "US Quarterly EPS & Gross Margin", "미국 분기 EPS 및 매출총이익률"), height=330, hovermode="x unified", legend=dict(orientation="h", y=1.12))
                    st.plotly_chart(fig, width="stretch")
            elif not us.get("pe"):
                st.info(pick(lang, "這檔美股（或 ETF）沒有公開季度財報圖表資料。", "Quarterly financial chart data is unavailable for this US ticker / ETF.", "이 미국 종목(또는 ETF)은 분기 재무 차트 데이터가 제공되지 않습니다."))

    # -----------------------------------------------------------------------
    # 子頁 6：近期新聞
    # -----------------------------------------------------------------------
    with tab_news:
        news = res["news_scored"]
        if res["news_overall"] is not None:
            pos = sum(1 for n in news if n.get("sentiment") == 1)
            neg = sum(1 for n in news if n.get("sentiment") == -1)
            st.metric(
                pick(lang, "AI 判讀的整體情緒", "AI News Sentiment Score", "AI 뉴스 종합 심리"),
                f"{res['news_overall']:+.2f}",
                pick(lang, f"正面 {pos} 則 / 負面 {neg} 則", f"Bullish {pos} / Bearish {neg}", f"긍정 {pos}건 / 부정 {neg}건"),
                delta_color="off",
            )
        else:
            st.caption(res["news_status"])
        for n in news:
            emo = {1: POS_ICON, -1: NEG_ICON, 0: NEU_ICON}.get(n.get("sentiment"), "")
            reason = f"　_{n['reason']}_" if n.get("reason") else ""
            title = f"[{n['title']}]({n['link']})" if n.get("link") else n["title"]
            st.markdown(f"{emo} `{n['date'][:10]}` {title}{reason}")
        if not news:
            st.info(pick(lang, "近幾天沒有找到相關新聞。", "No relevant news found in recent days.", "최근 며칠간 관련 뉴스가 없습니다."))
        st.caption(pick(lang, "AI 只看標題判斷，可能誤判；消息面不列入回測。", "AI classifies headlines only and may misjudge; news sentiment is excluded from historical backtests.", "AI는 뉴스 제목만으로 판단하므로 오차가 있을 수 있으며 백테스트 점수에는 포함되지 않습니다."))

    # -----------------------------------------------------------------------
    # 子頁 7：歷史回測（自動對應台股／美股實測研究）
    # -----------------------------------------------------------------------
    with tab_bt:
        st.markdown(pick(lang, "#### 🎯 第一套：拉回買（買進時機分數）", "#### 🎯 System 1: Pullback Buy (Buy Timing Score)", "#### 🎯 모델 1: 눌림목 매수 (매수 타이밍 점수)"))
        st.caption(
            pick(
                lang,
                "統計過去每次分數**突破門檻**後，持有 1／3／6 個月的報酬，並和「隨便哪天買」比較。",
                "Measures 1 / 3 / 6-month forward returns whenever score crosses above threshold, benchmarked against buying on any random day.",
                "과거 점수가 **기준치를 상향 돌파**할 때마다 1·3·6개월 보유 수익률을 집계하여 「임의일 매수」와 비교합니다.",
            )
        )
        timing_s = res["timing"]
        span = comp["score_bt"].dropna()
        if not timing_s.dropna().empty:
            span = span[span.index >= timing_s.dropna().index[0]]
        pct = st.column_config.NumberColumn(format="%.1f%%")
        if span.empty:
            st.info(pick(lang, "資料不足，無法回測。", "Insufficient data for backtesting.", "데이터가 부족하여 백테스트를 수행할 수 없습니다."))
        else:
            start = span.index[0]
            stats_t, _ = backtest(d, tech["score"].where(tech.index >= start), threshold)
            stats_m, sigs_m = res["bt_stats"], res["bt_sigs"]
            stats_c, _ = backtest(d, comp["score_bt"].where(comp.index >= start), threshold)
            st.caption(
                pick(
                    lang,
                    f"回測期間：{start:%Y/%m/%d} ～ {span.index[-1]:%Y/%m/%d}（約 {len(span) / 252:.1f} 年），門檻 {threshold} 分",
                    f"Backtest Period: {start:%Y/%m/%d} – {span.index[-1]:%Y/%m/%d} (~{len(span) / 252:.1f} yrs), Threshold {threshold}",
                    f"백테스트 기간: {start:%Y/%m/%d} ~ {span.index[-1]:%Y/%m/%d} (약 {len(span) / 252:.1f}년), 기준 {threshold}점",
                )
            )
            cfg = localize_col_cfg({k: pct for k in ["訊號勝率", "訊號平均報酬", "訊號報酬中位數", "隨便哪天買的勝率", "隨便哪天買的平均報酬"]}, lang=lang)
            cols3 = ["持有期間", "訊號次數", "訊號勝率", "訊號平均報酬", "隨便哪天買的勝率", "隨便哪天買的平均報酬"]
            has_chips = chips_ok_series(res) is not None
            st.markdown(
                pick(lang, "**⭐ 目前使用：技術與波浪 + 籌碼濾網**", "**⭐ Active Rule: Tech & Waves + Institutional Filter**", "**⭐ 현재 적용 규칙: 기술·파동 + 수급 필터**")
                if has_chips
                else pick(lang, "**⭐ 目前使用：技術與波浪**（美股／無籌碼資料）", "**⭐ Active Rule: Tech & Waves** (US / No daily chip filter)", "**⭐ 현재 적용 규칙: 기술·파동** (미국주 / 수급 필터 미적용)")
            )
            st.dataframe(localize_df(stats_m[cols3], lang=lang), hide_index=True, width="stretch", column_config=cfg)
            if has_chips:
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown(pick(lang, "**對照 ①：只看技術與波浪**", "**Benchmark ①: Tech & Waves Only**", "**비교 ①: 기술·파동만 적용**"))
                    st.dataframe(localize_df(stats_t[cols3], lang=lang), hide_index=True, width="stretch", column_config=cfg)
                with c2:
                    st.markdown(pick(lang, "**對照 ②：五面向加權合併（綜合評估）**", "**Benchmark ②: 5-Factor Weighted Composite**", "**비교 ②: 5대 팩터 가중 합산 (종합 평가)**"))
                    st.dataframe(localize_df(stats_c[cols3], lang=lang), hide_index=True, width="stretch", column_config=cfg)

            if not sigs_m.empty and "動態停損停利報酬(60日內)" in sigs_m:
                dyn_s = sigs_m["動態停損停利報酬(60日內)"].dropna()
                if len(dyn_s):
                    st.caption(
                        pick(
                            lang,
                            f"🛡️ 若搭配 ATR 動態風控出場（初始 2.2×ATR 停損 + 獲利後 2.8×ATR 移動停利，最長 60 日）：共 {len(dyn_s)} 次，勝率 **{(dyn_s > 0).mean() * 100:.1f}%**、平均報酬 **{dyn_s.mean():+.1f}%**。",
                            f"🛡️ With ATR Dynamic Exit (2.2×ATR initial stop + 2.8×ATR trailing stop after +1.5×ATR, max 60d): {len(dyn_s)} signals, Win Rate **{(dyn_s > 0).mean() * 100:.1f}%**, Avg Return **{dyn_s.mean():+.1f}%**.",
                            f"🛡️ ATR 동적 손절·익절 병행 시 (초기 2.2×ATR 손절 + 수익 구간 2.8×ATR 트레일링, 최대 60일): 총 {len(dyn_s)}회, 승률 **{(dyn_s > 0).mean() * 100:.1f}%**, 평균 수익률 **{dyn_s.mean():+.1f}%**.",
                        )
                    )
            with st.expander(
                pick(
                    lang,
                    f"📋 歷次拉回買進訊號明細（共 {len(sigs_m)} 次）",
                    f"📋 Historical Pullback Buy Signals ({len(sigs_m)} total)",
                    f"📋 역대 눌림목 매수 신호 내역 (총 {len(sigs_m)}회)",
                )
            ):
                sig_cfg = localize_col_cfg({
                    "日期": st.column_config.DateColumn(format="YYYY/MM/DD"),
                    "買進價": st.column_config.NumberColumn(format="%.2f"),
                    "分數": st.column_config.NumberColumn(format="%.0f"),
                    **{f"{n}後報酬": pct for n in HORIZONS.values()},
                    "動態停損停利報酬(60日內)": pct,
                }, lang=lang)
                st.dataframe(localize_df(sigs_m.sort_values("日期", ascending=False), lang=lang), hide_index=True, width="stretch", column_config=sig_cfg)

        st.divider()
        st.markdown(pick(lang, "#### 🕯️ 第二套：有效K棒起漲確認（2016 年起）", "#### 🕯️ System 2: Key Bar Breakout Confirmation (Since 2016)", "#### 🕯️ 모델 2: 유효 캔들 상승 시동 확인 (2016년 이후)"))
        st.caption(
            pick(
                lang,
                "進場日 = 起漲確認那天（突破K高，或回測實體1/2不破再轉強）的收盤價；和同一段期間「隨便哪天買」比較。",
                "Entry = close on confirmation day (break above K-High or successful 1/2 body retest), compared against random-day entry over the same period.",
                "진입가 = 시동 확인일(K고가 돌파 또는 몸통 1/2 지지 후 반등) 종가 기준이며 동일 구간 「임의일 매수」와 비교합니다.",
            )
        )
        kcfg = localize_col_cfg({k: pct for k in ["訊號勝率", "訊號平均報酬", "隨便哪天買的勝率", "隨便哪天買的平均報酬", "停損距離"]}, lang=lang)
        for title, (k_stats, k_per, k_sigs), win_name in [
            (
                pick(lang, "🚶 中線：日線有效紅K + 年線向上", "🚶 Mid-Term: Daily Key Bar + Rising 240MA", "🚶 중기: 일봉 유효 양봉 + 240일선 우상향"),
                kb["bt_mid"],
                pick(lang, "20 日內跌破K低", "breaking K-Low within 20d", "20일 내 K저가 이탈"),
            ),
            (
                pick(lang, "🧘 長線：週線有效紅K + 40週線向上", "🧘 Long-Term: Weekly Key Bar + Rising 40W MA", "🧘 장기: 주봉 유효 양봉 + 40주선 우상향"),
                kb["bt_long"],
                pick(lang, "4 週內跌破K低", "breaking K-Low within 4W", "4주 내 K저가 이탈"),
            ),
        ]:
            st.markdown(f"**{title}**")
            bc1, bc2 = st.columns([3, 2])
            bc1.dataframe(localize_df(k_stats, lang=lang), hide_index=True, width="stretch", column_config=kcfg)
            bc2.dataframe(
                localize_df(k_per[["期間", "持有期間", "訊號次數", "訊號平均報酬", "隨便哪天買的平均報酬"]], lang=lang),
                hide_index=True, width="stretch", column_config=kcfg,
            )
            if len(k_sigs):
                hit = k_sigs["期間內跌破K低"].dropna()
                st.caption(
                    pick(
                        lang,
                        f"確認後 {win_name} 的比例：{hit.mean() * 100:.0f}%；平均停損距離（進場價到 K低）：{k_sigs['停損距離'].mean():.1f}%",
                        f"Rate of {win_name} post-confirm: {hit.mean() * 100:.0f}% | Avg stop distance (entry to K-Low): {k_sigs['停損距離'].mean():.1f}%",
                        f"확인 후 {win_name} 비율: {hit.mean() * 100:.0f}% | 평균 손절 거리(진입가→K저가): {k_sigs['停損距離'].mean():.1f}%",
                    )
                )
                with st.expander(
                    pick(
                        lang,
                        f"📋 有效K起漲確認明細（共 {len(k_sigs)} 次）",
                        f"📋 Key Bar Confirmed Signals ({len(k_sigs)} total)",
                        f"📋 유효 캔들 시동 확인 내역 (총 {len(k_sigs)}회)",
                    )
                ):
                    ks_cfg = localize_col_cfg({
                        "有效K日期": st.column_config.DateColumn(format="YYYY/MM/DD"),
                        "確認日期": st.column_config.DateColumn(format="YYYY/MM/DD"),
                        "進場價": st.column_config.NumberColumn(format="%.2f"),
                        "K低停損": st.column_config.NumberColumn(format="%.2f"),
                        **{c_: pct for c_ in k_sigs.columns if c_.endswith("後報酬") or c_ == "停損距離"},
                    }, lang=lang)
                    st.dataframe(localize_df(k_sigs.sort_values("確認日期", ascending=False), lang=lang), hide_index=True, width="stretch", column_config=ks_cfg)
        st.info(research_callout(is_tw=is_tw, lang=lang))

# ===========================================================================
# 🚀 起漲雷達（同時支援 🇹🇼 台股 & 🇺🇸 美股）
# ===========================================================================
with tab_scan:
    st.markdown(
        pick(
            lang,
            "#### 🚀 起漲雷達：掃描名單外「剛啟動」「準備啟動」「拉回買點」的股票",
            "#### 🚀 Breakout Radar: Scan TW & US Markets for Triggered, Setting-Up & Pullback Setups",
            "#### 🚀 급등 레이더: 관심종목 외 「막 시동」「시동 준비」「눌림목 매수」 종목 일괄 스캔",
        )
    )
    lp = ss.get("last_pulse")
    if lp and lp.get("events"):
        v_short = pick(lang, "量", "Vol", "거래량")
        lp_txt = "　｜　".join(
            f"**{e['flag']} {e['name']}** {e['tag_str']} ({e['ret_pct']:+.1f}% / {v_short} {e['vol_ratio']:.1f}x)"
            for e in lp["events"][:3]
        )
        st.success(
            pick(
                lang,
                f"⚡ **盤中即時異動快訊（{lp['checked_at']}）**：{lp_txt}",
                f"⚡ **Latest Market Movers ({lp['checked_at']})**: {lp_txt}",
                f"⚡ **실시간 장중 특이종목 속보 ({lp['checked_at']})**: {lp_txt}",
            )
        )
    m_col, s_col, b_col = st.columns([1.8, 1.8, 1.2], vertical_alignment="bottom")
    radar_mkt = m_col.segmented_control(
        "Market",
        options=["tw", "us"],
        default="tw",
        format_func=lambda x: (
            pick(lang, "🇹🇼 台股雷達", "🇹🇼 Taiwan Radar", "🇹🇼 대만주 레이더")
            if x == "tw"
            else pick(lang, "🇺🇸 美股雷達", "🇺🇸 US Radar", "🇺🇸 미국주 레이더")
        ),
        key="radar_mkt",
        label_visibility="collapsed",
    ) or "tw"

    if radar_mkt == "tw":
        scan_opt = s_col.selectbox(
            pick(lang, "掃描範圍", "Scan Universe", "스캔 범위"),
            [100, 200, 300],
            index=1,
            format_func=lambda n: pick(lang, f"成交值前 {n} 大台股", f"Top {n} TW Stocks by Turnover", f"거래대금 상위 {n}대 대만주"),
            key="scan_n_tw",
        )
        val_col_name = "成交值(億台幣)"
    else:
        scan_opt = s_col.selectbox(
            pick(lang, "掃描範圍", "Scan Universe", "스캔 범위"),
            ["hot100", "ai40"],
            index=0,
            format_func=lambda x: (
                pick(lang, "🔥 美股熱門權值（約 105 檔）", "🔥 US Popular Leaders (~105)", "🔥 미국 핵심 대형주 (약 105종목)")
                if x == "hot100"
                else pick(lang, "🤖 AI／半導體／科技精選（40 檔）", "🤖 AI, Semis & Tech (40)", "🤖 AI·반도체·테크 엄선 (40종목)")
            ),
            key="scan_n_us",
        )
        val_col_name = "成交值(億美元)"

    scan_df, meta = load_last_scan(market=radar_mkt, lang=lang)
    btn_scan_lbl = (
        pick(lang, "🔄 重新掃描", "🔄 Rescan", "🔄 다시 스캔")
        if scan_df is not None
        else pick(lang, "🔍 開始掃描", "🔍 Start Scan", "🔍 스캔 시작")
    )
    run = b_col.button(btn_scan_lbl, type="primary", width="stretch", key=f"run_scan_{radar_mkt}")
    if run:
        bar = st.progress(0.0, text=pick(lang, "準備掃描…", "Preparing scan…", "스캔 준비 중…"))
        try:
            if radar_mkt == "tw":
                scan_df, meta = scan(scan_opt, threshold, progress=lambda p, m: bar.progress(min(float(p), 1.0), text=m), lang=lang)
            else:
                scan_df, meta = scan_us(scan_opt, threshold, progress=lambda p, m: bar.progress(min(float(p), 1.0), text=m), lang=lang)
        except Exception as e:
            st.error(pick(lang, f"掃描失敗：{str(e)[:150]}", f"Scan failed: {str(e)[:150]}", f"스캔 실패: {str(e)[:150]}"))
        bar.empty()

    if scan_df is None or meta is None:
        mkt_word = pick(lang, "台股" if radar_mkt == "tw" else "美股", "Taiwan" if radar_mkt == "tw" else "US", "대만주" if radar_mkt == "tw" else "미국주")
        st.info(
            pick(
                lang,
                f"還沒有今天的{mkt_word}掃描結果。按右上角「🔍 開始掃描」，約 15–45 秒即可完成。",
                f"No {mkt_word} scan cached yet today. Click '🔍 Start Scan' on the right (~15–45 seconds).",
                f"오늘 저장된 {mkt_word} 스캔 결과가 없습니다. 우측 「🔍 스캔 시작」을 누르면 약 15~45초 내에 완료됩니다.",
            )
        )
    else:
        lbl = meta.get("label") or f"Top {meta['universe']}"
        st.caption(
            pick(
                lang,
                f"上次掃描：{meta['time']}｜資料日 {meta['data_date']}｜範圍：{lbl}｜找到 **{len(scan_df)}** 檔｜拉回買門檻 {meta['threshold']} 分",
                f"Last Scan: {meta['time']} | Data Date: {meta['data_date']} | Scope: {lbl} | Found **{len(scan_df)}** setups | Threshold: {meta['threshold']}",
                f"최근 스캔: {meta['time']} | 기준일 {meta['data_date']} | 범위: {lbl} | **{len(scan_df)}**종목 포착 | 매수 기준 {meta['threshold']}점",
            )
        )
        if len(scan_df) == 0:
            st.info(pick(lang, "目前沒有股票符合條件（大盤急跌時很常見）。", "No stocks currently meet the criteria (common during broad market selloffs).", "현재 조건을 충족하는 종목이 없습니다 (시장 급락기에 흔히 발생)."))
        else:
            filt_labels = {
                "all": pick(lang, "全部", "All", "전체"),
                "剛啟動": pick(lang, "剛啟動", "Just Triggered", "막 시동"),
                "準備啟動": pick(lang, "準備啟動", "Setting Up", "시동 준비"),
                "拉回買點": pick(lang, "拉回買點", "Pullback Buy", "눌림목 매수"),
            }
            filt = st.segmented_control(
                "Filter",
                list(filt_labels),
                default="all",
                format_func=lambda k: filt_labels[k],
                key=f"scan_filter_{radar_mkt}",
                label_visibility="collapsed",
            )
            view = scan_df if filt in (None, "all") else scan_df[scan_df["類型"] == filt]
            view = view.copy()
            in_list = {stocks[k]["ticker"].split(".")[0] for k in stocks} | set(ss.watchlist)
            view.insert(0, "名單", np.where(view["代號"].isin(in_list), "✓", ""))
            view = view.rename(columns={"成交值(億)": val_col_name})
            show_cols = ["名單", "代號", "名稱", "類型", "訊號", "收盤", "漲跌%", val_col_name, "K高", "K低(停損)", "距K低%",
                         "買進時機", "波浪階段", "波浪情境"]
            raw_codes = view["代號"].tolist()
            scan_cfg = localize_col_cfg({
                "收盤": st.column_config.NumberColumn(format="%.2f"),
                "漲跌%": st.column_config.NumberColumn(format="%+.2f%%"),
                val_col_name: st.column_config.NumberColumn(format="%.1f"),
                "K高": st.column_config.NumberColumn(format="%.2f"),
                "K低(停損)": st.column_config.NumberColumn(format="%.2f"),
                "距K低%": st.column_config.NumberColumn(format="%+.1f%%"),
                "買進時機": st.column_config.ProgressColumn(format="%.0f", min_value=0, max_value=100),
            }, lang=lang)
            event = st.dataframe(
                localize_df(view[show_cols], lang=lang),
                hide_index=True, width="stretch", on_select="rerun", selection_mode="multi-row",
                key=f"scan_table_{radar_mkt}",
                column_config=scan_cfg,
            )
            rows_sel = event.selection.rows if event and event.selection else []
            codes = [raw_codes[r_idx] for r_idx in rows_sel] if rows_sel else []

            def add_from_scan(cs: list[str]) -> None:
                add_items(cs)
                sep_c = pick(lang, "、", ", ", ", ")
                st.toast(
                    pick(
                        lang,
                        f"已加入 {sep_c.join(cs)}，切回「🔍 個股分析」就能看圖",
                        f"Added {sep_c.join(cs)}! Switch to '🔍 Stock Analysis' to inspect charts.",
                        f"{sep_c.join(cs)} 추가 완료! 「🔍 종목 분석」 탭에서 차트를 확인하세요.",
                    )
                )

            st.button(
                (
                    pick(lang, f"➕ 把勾選的 {len(codes)} 檔加入觀察名單", f"➕ Add {len(codes)} Selected Stocks to Watchlist", f"➕ 선택한 {len(codes)}종목을 관심종목에 추가")
                    if codes
                    else pick(lang, "👆 先勾選表格左側的方框，再按這裡加入觀察名單", "👆 Select checkboxes on the left of the table to add stocks to Watchlist", "👆 표 왼쪽 체크박스를 선택한 뒤 여기를 눌러 관심종목에 추가하세요")
                ),
                disabled=not codes, type="primary", on_click=add_from_scan, args=(codes,), key=f"add_scan_{radar_mkt}",
            )
    st.info(scan_rules_callout(lang=lang))

# ===========================================================================
# 🏠 名單總覽與比較
# ===========================================================================
with tab_home:
    shown_regimes: set[str] = set()
    for r in stocks.values():
        key_m = "tw" if is_taiwan(r["ticker"]) else "us"
        if key_m not in shown_regimes and r["market"].get("regime_desc"):
            shown_regimes.add(key_m)
            m_title = (
                pick(lang, "🇹🇼 台股大盤氣象站", "🇹🇼 Taiwan Market Weather", "🇹🇼 대만 시장 기상도")
                if key_m == "tw"
                else pick(lang, "🇺🇸 美股大盤氣象站", "🇺🇸 US Market Weather", "🇺🇸 미국 시장 기상도")
            )
            st.info(f"**🌦️ {m_title} — {r['market']['regime']}**: {r['market']['regime_desc']}")

    cols = st.columns(min(len(stocks), 4))
    for i, (item, r) in enumerate(stocks.items()):
        dd = r["d"]
        t_, lab, nts, ov = current(r)
        with cols[i % len(cols)].container(border=True):
            st.markdown(f"#### {flag_of(r['ticker'])} {r['name']}")
            c_, p_ = dd["Close"].iloc[-1], dd["Close"].iloc[-2]
            st.metric(
                pick(lang, f"收盤（{dd.index[-1]:%m/%d}）", f"Close ({dd.index[-1]:%m/%d})", f"종가 ({dd.index[-1]:%m/%d})"),
                f"{c_:,.2f} {cur_unit(r['ticker'])}",
                f"{(c_ / p_ - 1) * 100:+.2f}%",
                delta_color=DELTA_COLOR,
            )
            if pd.isna(t_):
                st.info(pick(lang, "上市時間太短，資料不足以評分", "Listing history too short to score", "상장 기간이 짧아 점수 산출 불가"))
                continue
            st.progress(t_ / 100, text=pick(lang, f"🎯 買進時機 **{t_:.0f}** / 100", f"🎯 Buy Timing **{t_:.0f}** / 100", f"🎯 매수 타이밍 **{t_:.0f}** / 100"))
            st.markdown(f"**{lab[1]}**")
            for n in nts:
                st.caption(f"↳ {n}")
            st.caption(f"🌊 {r['waves']['wave_stage']}")
            st.caption(
                pick(
                    lang,
                    f"🕯️ 中線：{r['keybar']['mid']['title']}｜長線：{r['keybar']['long']['title']}",
                    f"🕯️ Mid: {r['keybar']['mid']['title']} | Long: {r['keybar']['long']['title']}",
                    f"🕯️ 중기: {r['keybar']['mid']['title']} | 장기: {r['keybar']['long']['title']}",
                )
            )
            st.caption(r["market"]["rs_desc"])
            st.plotly_chart(radar(factor_summary(r["comp"])), width="stretch", key=f"radar_{item}")

    if len(stocks) >= 2:
        st.divider()
        st.markdown(pick(lang, "##### ⚖️ 各檔橫向比較", "##### ⚖️ Side-by-Side Watchlist Comparison", "##### ⚖️ 관심종목 횡단 비교"))
        c_timing = pick(lang, "買進時機", "Buy Timing", "매수 타이밍")
        c_rec = pick(lang, "建議", "Action", "추천")
        c_wave = pick(lang, "波浪階段", "Wave Stage", "파동 단계")
        c_midk = pick(lang, "中線有效K", "Mid Key Bar", "중기 유효캔들")
        c_lngk = pick(lang, "長線有效K", "Long Key Bar", "장기 유효캔들")
        c_rs = pick(lang, "相對強弱RS", "RS Score", "상대강도 RS")
        c_comp = pick(lang, "綜合評估", "Composite", "종합 평가")
        rows = {}
        for item, r in stocks.items():
            f = factor_summary(r["comp"])
            t_, lab, _, ov = current(r)
            rows[f"{flag_of(r['ticker'])} {r['name']}"] = {
                c_timing: t_, c_rec: lab[1] if lab else "-", c_wave: r["waves"]["wave_stage"],
                c_midk: r["keybar"]["mid"]["title"], c_lngk: r["keybar"]["long"]["title"],
                c_rs: r["market"]["rs_score"], c_comp: ov,
                **{fnames_cur[k]: (None if v is None else v * 100) for k, v in f.items()},
            }
        st.dataframe(pd.DataFrame(rows).T, width="stretch", column_config={
            c_timing: st.column_config.ProgressColumn(format="%.0f", min_value=0, max_value=100),
            c_rs: st.column_config.NumberColumn(format="%d"),
            c_comp: st.column_config.ProgressColumn(format="%.0f", min_value=0, max_value=100),
            **{fnames_cur[k]: st.column_config.NumberColumn(format="%.0f%%") for k in WEIGHTS},
        })
        closes = pd.DataFrame({f"{flag_of(r['ticker'])} {r['name']}": window(r["d"])["Close"] for r in stocks.values()})
        norm = closes.ffill().apply(lambda s: s / s.dropna().iloc[0] * 100)
        fig = px.line(norm, labels={"value": pick(lang, "累積走勢（起點 = 100）", "Normalized Price (Base = 100)", "누적 추이 (시작점 = 100)"), "index": "", "variable": ""})
        fig.update_layout(height=380, hovermode="x unified", legend=dict(orientation="h", y=1.1))
        per_disp = PERIOD_LABELS[lang][ss.get("period_key") or "1Y"]
        st.markdown(
            pick(
                lang,
                f"##### 近 {per_disp} 走勢比較（起點都換算成 100）",
                f"##### {per_disp} Normalized Performance (Rebased to 100)",
                f"##### 최근 {per_disp} 주가 추이 비교 (시작점 = 100 환산)",
            )
        )
        st.plotly_chart(fig, width="stretch")
        perf = pd.DataFrame({n: performance(closes[n]) for n in closes}).T
        pct = st.column_config.NumberColumn(format="%.1f%%")
        perf_cfg = localize_col_cfg({
            "總報酬": pct, "年化報酬": pct, "年化波動度": pct, "最大回撤": pct,
            "報酬/風險比": st.column_config.NumberColumn(format="%.2f"),
        }, lang=lang)
        st.dataframe(localize_df(perf, lang=lang), width="stretch", column_config=perf_cfg)
        corr = closes.ffill().pct_change().corr()
        fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
        fig.update_layout(
            height=120 + 60 * len(corr),
            title=pick(
                lang,
                "相關性（越接近 1，漲跌越同步，分散風險效果越差）",
                "Return Correlation (Closer to 1 = moves together, less diversification benefit)",
                "수익률 상관관계 (1에 가까울수록 동조화가 강해 분산투자 효과 감소)",
            ),
        )
        st.plotly_chart(fig, width="stretch")

# ===========================================================================
# 📖 使用說明
# ===========================================================================
with tab_help:
    st.markdown(
        help_markdown(
            lang=lang,
            no_reversal_cap=NO_REVERSAL_CAP,
            chips_min=CHIPS_MIN,
            daily_min_ret=DAILY["min_ret"],
            weekly_min_ret=WEEKLY["min_ret"],
            threshold=threshold,
            rr_min=RR_MIN,
            gemini_model=GEMINI_MODEL,
        )
    )

"""AI 功能（Gemini）：新聞情緒判讀、AI 分析師口語化建議（含波浪理論解讀、多空辯論、If-Then 劇本）。

沒有 API 金鑰或呼叫失敗時，改用規則產生的摘要，不會讓程式中斷。支援繁體中文（zh）、英文（en）、韓文（ko）。
"""

from __future__ import annotations

import json
import re

from i18n import norm_lang, pick

BEST_MODEL = "gemini-4-argon"
FALLBACK_MODELS = ["gemini-3.6-flash", "gemini-3.5-flash", "gemini-3.5-flash-lite"]
TIMEOUT_MS = 35_000
_dead_models: set[str] = set()

SYSTEM_PROMPT = """你是一位說話親切、務實、精通「艾略特波浪理論與黃金分割」與「多因子量化風控」的台股與美股分析師，用繁體中文、口語化的方式向一般投資人解說。
規則：
1. 只能根據使用者提供的數據說話，不可以編造任何數字、新聞或事件。數據裡沒有的就說「資料沒有顯示」。注意台股用台幣、美股用美元，美股沒有三大法人與融資，改引用機構持股、空單比例與 OBV 資金流。
2. 必須清楚解讀「波浪理論與黃金分割」數據：用白話告訴使用者目前股價處於第幾波（例如第 2 波或第 4 波黃金分割回檔、第 3 波主升段、第 5 波末升段或 A-B-C 修正浪），前一波從哪裡漲到哪裡、目前回吐了幾 %，以及黃金分割 38.2%、50%、61.8% 防線與 127.2%、161.8% 目標價在哪裡。
3. 採用「多空辯論（Bull vs. Bear）」視角：同時呈現多方加分理由與空方風險挑刺，幫助投資人客觀判斷，不要一面倒。
4. 不要保證獲利，也不要說「一定會漲 / 跌」。
5. 價位建議只能引用提供的支撐、壓力、黃金分割價位與 ATR 停損價位。
6. 「買進建議」來自經過回測驗證的規則（技術與波浪時機 + 籌碼濾網），請以它為主軸；「綜合評估」和基本面、估值、新聞是幫助判斷公司體質與風險的背景資訊。
7. 「有效K棒起漲訊號」是另一套獨立的「突破追強」訊號（和「拉回買」的買進時機分數邏輯不同），請分開說明，不要混為一談：
   - 短線只提供 K高／實體1/2／K低 價位當停損停利參考，回測沒有統計優勢，不可以據此建議短線買進。
   - 中線、長線在「起漲確認」後才算買點，停損參考 K低；長線（週線）是回測最穩定的。
   - 有效黑K只是短線風險提示，回測顯示 1–3 個月並沒有明顯轉弱，不可以說成賣出訊號。
   - 引用個股回測時要一起說出訊號次數；次數少於 5 次的勝率不具參考性，要明講。
8. 結尾加一句簡短提醒：這是根據數據整理的參考意見，不是投資建議。"""

SYSTEM_PROMPT_EN = """You are an approachable, pragmatic Taiwan & US stock market analyst specializing in Elliott Wave Theory, Fibonacci Retracements/Extensions, and multi-factor quantitative risk management. Write in clear, natural **English** for retail investors.
Rules:
1. Rely strictly on the provided JSON data. Never fabricate numbers, news, or events. If data is absent, state "not shown in data". Note currency & market structure: Taiwan stocks trade in TWD (with daily Foreign/Trust/Dealer institutional & margin data), while US stocks trade in USD (reference Institutional Ownership %, Short % of Float, and OBV money flow instead).
2. Clearly interpret the Elliott Wave & Fibonacci data: state which wave stage the stock is in (e.g., Wave 2/4 Fibonacci pullback, Wave 3 impulse, late Wave 5, or A-B-C correction), the prior swing low-to-high range, current retracement %, key 38.2%/50%/61.8% Fibonacci supports, and 127.2%/161.8% extension targets.
3. Present a balanced **Bull vs. Bear** debate—highlight both constructive catalysts and downside risks without one-sided hype.
4. Never guarantee profits or predict certainty.
5. Price levels must strictly cite the provided support, resistance, Fibonacci, K-Low, and ATR stop/trailing levels.
6. Anchor your stance on the backtest-validated **Buy Timing (Pullback Buy)** recommendation; treat Composite Score, fundamentals, valuation, and news as supporting context.
7. Explain the **Key Bar Breakout Radar** as a separate, independent momentum system (distinct from Pullback Buy):
   - Short-term (Daily) provides K-High / 1/2 Body / K-Low reference levels only (no statistical edge in 1-week backtests—do not recommend short-term buys from it).
   - Mid-term and Long-term count as buy signals only after confirmation, with K-Low as stop reference; Long-term (Weekly) has the strongest historical edge.
   - Bearish Key Bars are short-term risk alerts only, NOT sell signals.
   - Always cite signal count when referencing stock-specific backtests; explicitly warn if sample count < 5.
8. End with a brief disclaimer that this is data-driven research commentary, not investment advice."""

SYSTEM_PROMPT_KO = """당신은 친절하고 실용적이며 「엘리엇 파동 이론·피보나치 비율」과 「다중 팩터 퀀트 리스크 관리」에 정통한 대만 및 미국 주식 전문 애널리스트입니다. 일반 투자자가 이해하기 쉬운 자연스러운 **한국어(해요체/합쇼체)**로 설명하세요.
규칙:
1. 반드시 제공된 JSON 데이터에만 근거해 설명하고, 수치·뉴스·이벤트를 절대 지어내지 마세요. 없는 데이터는 "데이터에 표시되지 않음"이라고 밝히세요. 대만 주식은 대만달러(TWD) 및 3대 법인·신용잔고를, 미국 주식은 미국달러(USD) 및 기관 보유 비중·공매도 비율·OBV 자금흐름을 인용하세요.
2. 「파동 이론 및 피보나치」 데이터를 명확히 해석하세요: 현재 몇 파 단계인지(예: 2파/4파 피보나치 눌림목, 3파 주상승, 5파 말기, A-B-C 조정파), 직전 파동 저점~고점 구간과 현재 되돌림 %, 피보나치 38.2%·50%·61.8% 지지선 및 127.2%·161.8% 확장 목표가를 짚어주세요.
3. **강세(Bull) vs. 약세(Bear)** 균형 잡힌 시각으로 긍정 요인과 리스크 요인을 모두 제시하세요.
4. 수익을 보장하거나 단정적인 상승·하락 표현을 쓰지 마세요.
5. 가격 전략은 제공된 지지·저항선, 피보나치 가격, K저가, ATR 손절/트레일링 가격만 인용하세요.
6. 백테스트로 검증된 **매수 추천(눌림목 매수 타이밍 + 수급 필터)**을 중심축으로 삼고, 종합 평가·펀더멘털·밸류에이션·뉴스는 기업 체질과 리스크 배경으로 활용하세요.
7. **유효 캔들(Key Bar) 시동 신호**는 눌림목 매수와 별개인 독립 「돌파 추세추종」 시스템이므로 분리해서 설명하세요:
   - 단기(일봉)는 K고가/몸통 1/2/K저가 참고용일 뿐 통계적 우위가 없으므로 단기 매수 근거로 삼지 마세요.
   - 중기·장기는 「시동 확인」 이후에만 매수 타점이며 손절 기준은 K저가입니다(장기 주봉 신호가 백테스트상 가장 안정적).
   - 유효 음봉은 단기 리스크 주의 신호일 뿐 매도 신호가 아닙니다.
   - 개별 종목 백테스트 인용 시 신호 횟수를 함께 밝히고, 5회 미만이면 표본이 적어 참고 가치가 낮다고 명시하세요.
8. 마지막에 데이터 기반 참고 의견일 뿐 투자 권유가 아니라는 짧은 안내를 덧붙이세요."""

ANALYST_FORMAT = """請用以下格式回答（Markdown，總長約 450–700 字）：

**💡 一句話結論**：（用一句話說目前適不適合買、處於什麼波浪階段、為什麼）

**🌊 波浪理論與黃金分割解讀**
- （用白話說明：目前走在第幾波或修正浪？前波起漲低點與高點在哪、目前已回吐幾 %？離 38.2%／50%／61.8% 黃金分割支撐或 127.2%／161.8% 延伸目標價有多近？有無頂底背離？並順帶提一下大盤氣象與歷史相似 K 線的勝率）

**🕯️ 有效K棒：短／中／長線買點雷達**
- （分別用一句話說明短線、中線、長線目前的有效K狀態與關鍵價位；如果有波浪位置標註，說明這根有效K可能代表第幾波起漲；若與「買進時機」同時偏多或互相矛盾，要點出來）

**🐂 多方觀點（有利訊號）**
- （最多 3 點，結合技術止跌、波浪位置、有效K、籌碼法人/融資、相對強弱 RS 或基本面）

**🐻 空方觀點（風險與反方挑刺）**
- （最多 3 點，指出目前最需要注意的扣分項、籌碼破口、波浪破壞風險、有效K失效或估值/消息面隱憂）

**🎯 實戰操作劇本（If-Then）**
- **進場與加碼**：（拉回買的人看哪些支撐或黃金分割價位；突破買的人看站上哪個 K高 才算確認）
- **停損與退場**：（引用 ATR 初始停損價、K低 或黃金分割防線，跌破哪裡代表結構轉弱應退場觀望？）
- **壓力與停利**：（上方最近壓力、Chandelier 移動停利價或波段延伸目標價在哪裡？）

**（提醒）**"""

ANALYST_FORMAT_EN = """Respond in English using this exact Markdown structure (~350–550 words total):

**💡 Bottom Line**: (One concise sentence on whether entry is favorable now, current wave stage, and why)

**🌊 Elliott Wave & Fibonacci Breakdown**
- (Explain current wave stage, reference swing low → high, current retracement %, proximity to 38.2% / 50% / 61.8% Fib supports or 127.2% / 161.8% extension targets, any RSI divergence, plus market weather & historical top-10 pattern win rate)

**🕯️ Key Bar Radar (Short / Mid / Long-Term)**
- (One sentence each for Short-, Mid-, and Long-term Key Bar status & levels; note wave context and whether Key Bar agrees or conflicts with Pullback Buy Timing)

**🐂 Bull Case (Constructive Signals)**
- (Up to 3 bullets combining stabilization, wave position, Key Bar, institutional/money flow, RS, or fundamentals)

**🐻 Bear Case (Risks & Pushbacks)**
- (Up to 3 bullets highlighting active penalties, flow weakness, wave invalidation risk, Key Bar failure, or valuation/news headwinds)

**🎯 Actionable If-Then Playbook**
- **Entry & Scaling**: (Support / Fibonacci zones for pullback buyers; K-High confirmation level for breakout buyers)
- **Stop-Loss & Exit**: (Cite ATR initial stop, K-Low, or Fibonacci defense line where structure breaks)
- **Resistance & Profit Targets**: (Nearest overhead resistance, Chandelier trailing stop, and Fibonacci extension targets)

*(Disclaimer)*"""

ANALYST_FORMAT_KO = """다음 Markdown 형식으로 **한국어**로 답변해 주세요 (총 450~700자 내외):

**💡 한줄 결론**: (현재 매수 적합 여부, 현재 파동 단계와 핵심 이유를 한 문장으로 요약)

**🌊 엘리엇 파동 & 피보나치 분석**
- (현재 몇 파 또는 조정파 진행 중인지, 기준 파동 저점→고점 및 되돌림 %, 피보나치 38.2%/50%/61.8% 지지선 및 127.2%/161.8% 확장 목표가와의 거리, RSI 다이버전스 유무, 시장 기상도와 과거 유사 패턴 승률 요약)

**🕯️ 유효 캔들 레이더 (단기 / 중기 / 장기)**
- (단기·중기·장기 유효 캔들 상태와 핵심 가격을 각각 한 문장으로 설명하고, 파동 위치 및 눌림목 매수 타이밍 신호와의 일치·상충 여부 언급)

**🐂 강세 관점 (긍정 신호)**
- (최대 3가지: 기술적 진정, 파동 위치, 유효 캔들, 수급/자금흐름, 상대강도 RS, 펀더멘털 결합)

**🐻 약세 관점 (리스크 점검)**
- (최대 3가지: 감점 요인, 수급 약점, 파동 훼손 위험, 유효 캔들 무효화 또는 밸류에이션·뉴스 우려)

**🎯 실전 대응 시나리오 (If-Then)**
- **진입 및 분할매수**: (눌림목 매수자가 볼 지지선·피보나치 가격 / 돌파 매수자가 확인할 K고가 가격)
- **손절 및 이탈 기준**: (ATR 초기 손절가, K저가 또는 피보나치 방어선 인용)
- **저항 및 목표가**: (단기 저항선, Chandelier 트레일링 스탑, 피보나치 확장 목표가)

*(투자 유의 안내)*"""

SYSTEM_PROMPTS = {"zh": SYSTEM_PROMPT, "en": SYSTEM_PROMPT_EN, "ko": SYSTEM_PROMPT_KO}
ANALYST_FORMATS = {"zh": ANALYST_FORMAT, "en": ANALYST_FORMAT_EN, "ko": ANALYST_FORMAT_KO}


def _client(api_key: str, timeout_ms: int = TIMEOUT_MS):
    from google import genai
    from google.genai import types

    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=timeout_ms, retry_options=types.HttpRetryOptions(attempts=1)),
    )


def _generate(
    api_key: str,
    prompt: str,
    json_mode: bool = False,
    model: str = "",
    system: str | None = SYSTEM_PROMPT,
    temperature: float = 0.3,
    timeout_ms: int = TIMEOUT_MS,
) -> tuple[str, str]:
    """依序嘗試模型，成功就回傳（文字、實際使用的模型）。"""
    from google.genai import types

    client = _client(api_key, timeout_ms=timeout_ms)
    config = types.GenerateContentConfig(
        system_instruction=None if json_mode else system,
        response_mime_type="application/json" if json_mode else None,
        temperature=temperature,
    )
    models = [model or BEST_MODEL] + [m for m in FALLBACK_MODELS if m != model]
    candidates = [m for m in models if m not in _dead_models] or models
    last_err: Exception | None = None
    for m in candidates:
        try:
            r = client.models.generate_content(model=m, contents=prompt, config=config)
            if r.text:
                return r.text, m
        except Exception as e:
            last_err = e
            msg = f"{type(e).__name__}: {e}".lower()
            if "api key" in msg or "permission_denied" in msg:
                break
            if any(k in msg for k in ("not_found", "deadline", "timed out", "timeout", "resource_exhausted", "429")):
                _dead_models.add(m)
    raise RuntimeError(f"Gemini API error: {last_err}")


# ---------------------------------------------------------------------------
# 新聞情緒
# ---------------------------------------------------------------------------
def classify_news(
    api_key: str,
    stock_name: str,
    news: list[dict],
    model: str = "",
    lang: str = "zh",
) -> tuple[list[dict], float | None, str]:
    """回傳（加上 sentiment / reason 的新聞、整體情緒 −1~+1、狀態訊息或使用的模型）。"""
    lg = norm_lang(lang)
    if not news:
        return news, None, pick(lg, "近期沒有新聞", "No recent news", "최근 관련 뉴스 없음")
    if not api_key:
        return (
            news,
            None,
            pick(
                lg,
                "沒有設定 Gemini 金鑰，無法判讀新聞情緒",
                "Gemini API key not configured; news sentiment scoring disabled",
                "Gemini API 키가 설정되지 않아 뉴스 심리 분석을 생략합니다",
            ),
        )
    titles = "\n".join(f"{i}. {n['title']}" for i, n in enumerate(news))
    lang_rule = pick(
        lg,
        "reason 用 15 字以內的繁體中文說明。",
        "reason must be a brief English phrase (max 8 words).",
        "reason은 20자 이내의 한국어로 간결히 작성하세요.",
    )
    prompt = f"""以下是關於「{stock_name}」的近期新聞標題。請判斷每則新聞對這檔股票股價的影響：
1 = 偏正面、0 = 中性或無關、-1 = 偏負面。{lang_rule}
只回傳 JSON 陣列，格式：[{{"i": 0, "s": 1, "reason": "..."}}, ...]

{titles}"""
    try:
        text, used = _generate(api_key, prompt, json_mode=True, model=model, timeout_ms=15_000)
        text = re.sub(r"^```(json)?|```$", "", text.strip()).strip()
        result = {int(x["i"]): x for x in json.loads(text)}
    except Exception as e:
        err_msg = pick(
            lg,
            f"新聞情緒判讀失敗（{str(e)[:80]}）",
            f"News sentiment analysis failed ({str(e)[:80]})",
            f"뉴스 심리 분석 실패 ({str(e)[:80]})",
        )
        return news, None, err_msg
    out = []
    for i, n in enumerate(news):
        r = result.get(i, {})
        out.append({**n, "sentiment": int(r.get("s", 0)), "reason": r.get("reason", "")})
    vals = [n["sentiment"] for n in out]
    overall = sum(vals) / len(vals) if vals else None
    return out, overall, used


def news_to_score(overall: float | None) -> float | None:
    """整體情緒 −1~+1 → 0~10 分。"""
    if overall is None:
        return None
    return round(5 + 5 * max(-1.0, min(1.0, overall * 1.5)), 1)


# ---------------------------------------------------------------------------
# AI 分析師
# ---------------------------------------------------------------------------
def analyst_comment(api_key: str, context: dict, model: str = "", lang: str = "zh") -> tuple[str, str]:
    """回傳（分析內容、使用的模型）。"""
    lg = norm_lang(lang)
    intro = pick(
        lg,
        "以下是這檔股票的完整分析數據（JSON）：\n\n",
        "Here is the complete quantitative analysis data for this stock (JSON):\n\n",
        "다음은 이 종목의 전체 정량 분석 데이터(JSON)입니다:\n\n",
    )
    prompt = (
        intro
        + json.dumps(context, ensure_ascii=False, indent=1, default=str)
        + "\n\n"
        + ANALYST_FORMATS[lg]
    )
    return _generate(api_key, prompt, model=model, system=SYSTEM_PROMPTS[lg])


def rule_based_comment(context: dict, lang: str = "zh") -> str:
    """沒有 AI 時的制式摘要。"""
    lg = norm_lang(lang)
    timing = context.get("買進時機分數（技術與波浪，0-100）", 0)
    wv = context.get("波浪理論與黃金分割", {})
    mkt = context.get("大盤環境與相對強弱", {})
    no_div = pick(lg, "無明顯背離", "No clear divergence", "뚜렷한 다이버전스 없음")
    lines = [
        pick(
            lg,
            f"**💡 一句話結論**：買進時機 **{timing:.0f}** 分，建議「{context['買進建議']}」；目前處於「{wv.get('目前波浪階段', '-')}」。",
            f"**💡 Bottom Line**: Buy Timing **{timing:.0f}**/100 → **{context['買進建議']}**; current wave stage: **{wv.get('目前波浪階段', '-')}**.",
            f"**💡 한줄 결론**: 매수 타이밍 **{timing:.0f}**점 → **{context['買進建議']}**; 현재 파동 단계: **{wv.get('目前波浪階段', '-')}**.",
        ),
        "",
        pick(lg, "**🌊 波浪理論與黃金分割解讀**", "**🌊 Elliott Wave & Fibonacci Summary**", "**🌊 엘리엇 파동 & 피보나치 요약**"),
        pick(lg, f"- **波段轉折**：{wv.get('近期波段轉折序列', '-')}", f"- **Swing Path**: {wv.get('近期波段轉折序列', '-')}", f"- **스윙 경로**: {wv.get('近期波段轉折序列', '-')}"),
        pick(lg, f"- **黃金分割**：{wv.get('黃金分割分析', '-')}", f"- **Fibonacci**: {wv.get('黃金分割分析', '-')}", f"- **피보나치**: {wv.get('黃金分割分析', '-')}"),
        pick(lg, f"- **背離訊號**：{wv.get('頂底背離訊號', no_div)}", f"- **Divergence**: {wv.get('頂底背離訊號', no_div)}", f"- **다이버전스**: {wv.get('頂底背離訊號', no_div)}"),
        pick(
            lg,
            f"- **大盤與強弱**：{mkt.get('大盤氣象', '')}（{mkt.get('個股相對強弱RS', '')}）",
            f"- **Market & RS**: {mkt.get('大盤氣象', '')} ({mkt.get('個股相對強弱RS', '')})",
            f"- **시장 & 상대강도**: {mkt.get('大盤氣象', '')} ({mkt.get('個股相對強弱RS', '')})",
        ),
        "",
        pick(
            lg,
            f"**📊 技術面情境**：{context['技術面']['情境']}",
            f"**📊 Technical Scenario**: {context['技術面']['情境']}",
            f"**📊 기술적 국면**: {context['技術面']['情境']}",
        ),
    ]
    good, bad = [], []
    p_l, p_r = ("（", "）") if lg == "zh" else (" (", ")")
    for k, v in context["各面向得分率"].items():
        if v is None:
            continue
        rate = float(v.rstrip("%")) / 100
        if rate >= 0.6:
            good.append(f"{k}{p_l}{v}{p_r}")
        elif rate < 0.4:
            bad.append(f"{k}{p_l}{v}{p_r}")
    sep = pick(lg, "、", ", ", ", ")
    if good:
        lines += ["", pick(lg, "**🐂 多方加分面向**：", "**🐂 Strong Factors**: ", "**🐂 강점 팩터**: ") + sep.join(good)]
    if bad:
        lines += ["", pick(lg, "**🐻 需留意面向**：", "**🐻 Factors to Watch**: ", "**🐻 유의 팩터**: ") + sep.join(bad)]
    kb = next((v for k, v in context.items() if k.startswith("有效K棒")), None)
    if kb:
        lines += ["", pick(lg, "**🕯️ 有效K棒：短／中／長線買點雷達**", "**🕯️ Key Bar Radar (Short / Mid / Long-Term)**", "**🕯️ 유효 캔들 레이더 (단기 / 중기 / 장기)**")]
        for k, v in kb.items():
            if isinstance(v, dict):
                short_k = k.split("（")[0].split(" (")[0]
                lines.append(f"- **{short_k}**: {v.get('狀態', '')}" + (f" — {v['說明']}" if v.get("說明") else ""))
            elif k.startswith("近10日有效黑K") and v != "無":
                lines.append(
                    pick(
                        lg,
                        f"- **有效黑K**：{v}（短線風險提示，不是賣出訊號）",
                        f"- **Bearish Key Bar**: {v} (short-term risk alert, not a sell signal)",
                        f"- **유효 음봉**: {v} (단기 리스크 주의 신호이며 매도 신호 아님)",
                    )
                )
    sr = context.get("壓力支撐與ATR風控", {})
    no_sup = pick(lg, "無明顯支撐", "None nearby", "뚜렷한 지지 없음")
    no_res = pick(lg, "無明顯壓力", "None nearby", "뚜렷한 저항 없음")
    sup = sr.get("最近支撐", [no_sup])[0] if sr.get("最近支撐") else no_sup
    res_lv = sr.get("最近壓力", [no_res])[0] if sr.get("最近壓力") else no_res
    stop = sr.get("建議初始停損價", "-")
    chand = sr.get("Chandelier移動停利價", "-")
    lines += [
        "",
        pick(
            lg,
            f"**🎯 實戰操作參考**：下方支撐 {sup}；上方壓力 {res_lv}；ATR 初始停損價 **{stop}**；移動停利線 **{chand}**。",
            f"**🎯 Key Levels**: Support {sup} | Resistance {res_lv} | ATR Initial Stop **{stop}** | Chandelier Trailing Exit **{chand}**.",
            f"**🎯 실전 대응 기준가**: 하단 지지 {sup} | 상단 저항 {res_lv} | ATR 초기 손절가 **{stop}** | 트레일링 스탑 **{chand}**.",
        ),
        "",
        pick(
            lg,
            "_（設定 Gemini 金鑰後，這裡會改由 AI 用口語化方式解讀波浪位置、多空辯論與 If-Then 劇本）_",
            "_(Configure a Gemini API key in ⚙️ Settings to unlock full AI wave commentary, Bull vs. Bear debate, and If-Then playbook.)_",
            "_(우측 상단 ⚙️ 설정에서 Gemini API 키를 입력하면 AI 파동 해설·강약세 토론·If-Then 시나리오가 활성화됩니다.)_",
        ),
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 盤中主動互動播報 & 輕量戰情聊天（極低 Token 設計）
# ---------------------------------------------------------------------------
def rule_based_pulse_comment(events: list[dict], profile_key: str, session_label: str, lang: str = "zh") -> str:
    """沒有 AI 或額度暫滿時的規則式盤中播報（0 Token）。"""
    lg = norm_lang(lang)
    if not events:
        if profile_key == "enthusiastic":
            return pick(
                lg,
                f"👀 剛巡邏完一輪（{session_label}），目前熱門股跟名單都還在整理蓄力中，還沒看到明顯放量點火。等有風吹草動我馬上喊你！",
                f"👀 Just finished a patrol ({session_label})—watchlist and hot movers are consolidating quietly with no major volume ignition yet. I'll ping you as soon as action picks up!",
                f"👀 방금 순찰을 마쳤어요({session_label}). 현재 관심종목과 인기주 모두 숨고르기 중이며 뚜렷한 거래량 점화는 아직 없습니다. 움직임이 포착되면 바로 알려드릴게요!",
            )
        if profile_key == "calm":
            return pick(
                lg,
                f"目前（{session_label}）無重大突破或風險警訊，維持紀律觀望即可。",
                f"No major breakouts or risk alerts at this time ({session_label}). Stay disciplined and hold steady.",
                f"현재({session_label}) 주요 돌파나 리스크 경고 신호가 없습니다. 원칙대로 차분히 관망하세요.",
            )
        return pick(
            lg,
            f"剛巡邏完最新盤面（{session_label}），暫時沒有符合門檻的量價異動，有訊號會再提醒你。",
            f"Patrol complete ({session_label})—no price/volume anomalies met the alert threshold yet.",
            f"최신 장세 순찰 완료({session_label}) — 현재 기준치를 충족하는 거래량·가격 특이 동향이 없습니다.",
        )
    top = events[0]
    sep = pick(lg, "、", ", ", ", ")
    others = sep.join(f"{e['flag']}{e['name']}" for e in events[1:3])
    extra = (
        pick(lg, f"；另外 {others} 也有異動", f"; {others} also active", f"; {others} 역시 움직임 포착")
        if others
        else ""
    )
    if profile_key == "enthusiastic":
        return pick(
            lg,
            (
                f"🔥 發現亮點！**{top['flag']} {top['name']}**（{top['tag_str']}），{top['detail']}{extra}！"
                "要直接點下方按鈕切過去看 K 線圖，還是讓我幫你評估追高風險？"
            ),
            (
                f"🔥 Action spotted! **{top['flag']} {top['name']}** ({top['tag_str']}) — {top['detail']}{extra}! "
                "Want to jump to its candlestick chart below or have me check chase risk?"
            ),
            (
                f"🔥 포착 완료! **{top['flag']} {top['name']}** ({top['tag_str']}) — {top['detail']}{extra}! "
                "아래 버튼으로 바로 차트를 확인해 볼까요, 아니면 추격 매수 리스크를 점검해 드릴까요?"
            ),
        )
    if profile_key == "calm":
        return pick(
            lg,
            f"重點提醒：**{top['flag']} {top['name']}** 出現「{top['tag_str']}」（{top['detail']}）{extra}。建議先確認支撐與停損位置。",
            f"Key Alert: **{top['flag']} {top['name']}** triggered '{top['tag_str']}' ({top['detail']}){extra}. Verify support and stop levels first.",
            f"핵심 알림: **{top['flag']} {top['name']}** 「{top['tag_str']}」 발생 ({top['detail']}){extra}. 지지선과 손절 기준을 먼저 확인하세요.",
        )
    return pick(
        lg,
        f"盤面快報：**{top['flag']} {top['name']}** 出現「{top['tag_str']}」— {top['detail']}{extra}。點下方卡片可直接切換看圖。",
        f"Market Pulse: **{top['flag']} {top['name']}** showed '{top['tag_str']}' — {top['detail']}{extra}. Click a card below to view its chart.",
        f"장중 속보: **{top['flag']} {top['name']}** 「{top['tag_str']}」 포착 — {top['detail']}{extra}. 아래 카드를 눌러 차트로 이동할 수 있습니다.",
    )


def pulse_comment(
    api_key: str,
    events: list[dict],
    profile_key: str,
    tone_desc: str,
    session_label: str,
    model: str = "",
    lang: str = "zh",
) -> tuple[str, str]:
    """把 Python 篩出的 1–3 檔異動重點交給 AI 寫成 2–3 句有趣口語播報（約 500–700 tokens）。"""
    lg = norm_lang(lang)
    if not events:
        return rule_based_pulse_comment(events, profile_key, session_label, lang=lg), "0-token"
    if not api_key:
        return rule_based_pulse_comment(events, profile_key, session_label, lang=lg), "rule"

    brief = [
        {
            "stock": f"{e['flag']}{e['name']}",
            "in_watchlist": e["in_watch"],
            "signal": e["tag_str"],
            "close": e["close"],
            "change": f"{e['ret_pct']:+.1f}%",
            "vol_ratio": f"{e['vol_ratio']:.1f}x",
            "detail": e["detail"],
        }
        for e in events[:3]
    ]
    sys_msg = pick(
        lg,
        (
            "你是股票分析小幫手的盤中互動助理，用繁體中文口語跟使用者聊天播報。"
            f"說話風格：{tone_desc}\n"
            "嚴格規則：只能引用提供的數據；量能放大只能說是「量能異常放大／疑似大資金點火」，"
            "不可宣稱看到實際券商大戶明細；不可保證漲跌；總字數控制在 80–160 字（2–3 句話，不要列長清單）。"
        ),
        (
            "You are Stock Dash's intraday market assistant. Speak in natural, conversational English. "
            f"Tone: {tone_desc}\n"
            "Strict rules: Only cite provided numbers; describe volume spikes as 'unusual volume expansion / potential institutional ignition' "
            "(never claim broker-level order-book visibility); never guarantee gains; keep it to 2–3 sentences (~50–95 words, no long bullet lists)."
        ),
        (
            "당신은 주식 분석 도우미의 장중 인터랙티브 비서입니다. 자연스러운 한국어로 브리핑하세요. "
            f"말투/성향: {tone_desc}\n"
            "엄격 규칙: 제공된 수치만 인용하고, 거래량 급증은 '비정상적 거래량 확대/대량 자금 유입 추정'으로만 표현하며 "
            "실제 증권사 창구 내역을 본 것처럼 말하지 마세요. 수익 보장 금지, 2~3문장(90~180자 내외)으로 간결히 작성하세요."
        ),
    )
    prompt = pick(
        lg,
        f"目前市場狀態：{session_label}\n剛偵測到的異動：\n{json.dumps(brief, ensure_ascii=False)}\n請寫一段簡短自然的互動提示。",
        f"Market status: {session_label}\nDetected movers:\n{json.dumps(brief, ensure_ascii=False)}\nWrite a brief, engaging market update.",
        f"현재 시장 상태: {session_label}\n방금 포착된 특이 종목:\n{json.dumps(brief, ensure_ascii=False)}\n짧고 자연스러운 장중 브리핑을 작성해 주세요.",
    )
    try:
        return _generate(api_key, prompt, model=model or "gemini-3.6-flash", system=sys_msg, temperature=0.55, timeout_ms=15_000)
    except Exception:
        return rule_based_pulse_comment(events, profile_key, session_label, lang=lg), "fallback"


def chat_reply(
    api_key: str,
    question: str,
    focus_ctx: dict,
    pulse_events: list[dict],
    history: list[dict],
    tone_desc: str,
    model: str = "",
    lang: str = "zh",
) -> tuple[str, str]:
    """盤中互動助理對話回覆（精簡 Context，控制 Token 消耗）。"""
    lg = norm_lang(lang)
    if not api_key:
        return (
            pick(
                lg,
                "目前沒有設定 Gemini API 金鑰，請先到右上角「⚙️ 設定」填入自己的金鑰，或設定 secrets.toml 後就能開始對話。",
                "No Gemini API key configured yet. Open '⚙️ Settings' in the top right to paste your own key (or set secrets.toml) to start chatting.",
                "현재 Gemini API 키가 설정되지 않았습니다. 우측 상단 「⚙️ 설정」에서 개인 API 키를 입력하거나 secrets.toml을 설정하면 대화를 시작할 수 있습니다.",
            ),
            "none",
        )

    compact_focus = {
        "stock": focus_ctx.get("股票"),
        "currency": focus_ctx.get("幣別"),
        "close": focus_ctx.get("收盤價"),
        "buy_timing_score": focus_ctx.get("買進時機分數（技術與波浪，0-100）"),
        "recommendation": focus_ctx.get("買進建議"),
        "waves": focus_ctx.get("波浪理論與黃金分割"),
        "keybar": focus_ctx.get("有效K棒起漲訊號（第二套獨立訊號，和買進時機分數分開）"),
        "sr_atr": focus_ctx.get("壓力支撐與ATR風控"),
        "flow": focus_ctx.get("籌碼面"),
        "market_rs": focus_ctx.get("大盤環境與相對強弱"),
    }
    compact_pulse = [
        {"stock": f"{e['flag']}{e['name']}", "signal": e["tag_str"], "close": e["close"], "chg": f"{e['ret_pct']:+.1f}%", "vol": f"{e['vol_ratio']:.1f}x"}
        for e in (pulse_events or [])[:5]
    ]
    u_lbl = pick(lg, "使用者", "User", "사용자")
    a_lbl = pick(lg, "助理", "Assistant", "비서")
    recent_hist = "\n".join(f"{u_lbl if m['role'] == 'user' else a_lbl}: {m['content']}" for m in history[-6:])
    sys_msg = pick(
        lg,
        (
            "你是股票分析小幫手的盤中互動助理，用繁體中文回答使用者提問。"
            f"說話風格：{tone_desc}\n"
            "規則：只能依據提供的數據回答，不可編造數字或新聞；若問到清單以外的股票，請提醒使用者先在上方搜尋框加入觀察名單；"
            "回答精簡務實（150–280 字內），結尾提醒僅供參考、非投資建議。"
        ),
        (
            "You are Stock Dash's interactive trading assistant. Answer in clear, practical English. "
            f"Tone: {tone_desc}\n"
            "Rules: Rely strictly on provided data—never invent numbers or news; if asked about a ticker not in the context, remind the user to add it via the top search box first; "
            "keep answers concise (100–200 words) and end with a brief not-investment-advice note."
        ),
        (
            "당신은 주식 분석 도우미의 장중 인터랙티브 비서입니다. 명확하고 실용적인 한국어로 답변하세요. "
            f"말투/성향: {tone_desc}\n"
            "규칙: 제공된 데이터에만 근거해 답변하고 수치나 뉴스를 지어내지 마세요. 목록 외 종목을 질문하면 상단 검색창에서 먼저 관심종목에 추가해 달라고 안내하세요. "
            "150~280자 내외로 핵심만 답하고 끝에 참고용이며 투자 권유가 아님을 짧게 덧붙이세요."
        ),
    )
    prompt = (
        f"[Current Stock Summary]\n{json.dumps(compact_focus, ensure_ascii=False, default=str)}\n\n"
        f"[Latest Patrol Alerts]\n{json.dumps(compact_pulse, ensure_ascii=False)}\n\n"
        + (f"[Recent Chat]\n{recent_hist}\n\n" if recent_hist else "")
        + f"[User Question]\n{question}"
    )
    return _generate(api_key, prompt, model=model or "gemini-3.6-flash", system=sys_msg, temperature=0.4, timeout_ms=25_000)

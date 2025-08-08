# bot.py
"""
بوت تحليل عملات رقميّة - نصّي (عربي كامل)
أوامر رئيسية:
 - /start
 - /help
 - /price SYMBOL
 - /analyze SYMBOL [INTERVAL]    مثال: /analyze BTCUSDT 4h
 - /ask <سؤال طبيعي يحتوي الرمز أو المعطى>  مثال: /ask حلل XRP 4h
ملاحظة: ضع المتغير TELEGRAM_TOKEN في إعدادات البيئة على السيرفر (أو في .env محليًا أثناء الاختبار).
"""
import os
import re
import json
import logging
from typing import Dict, Any, List, Optional
from datetime import datetime

import requests
import numpy as np
import pandas as pd
from dotenv import load_dotenv

from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, ContextTypes

# OpenAI اختياري - إن أردت تشرحًا أقوى فعّل المفتاح كـ env var
try:
    import openai
    OPENAI_IMPORTED = True
except Exception:
    OPENAI_IMPORTED = False

# تحميل متغيرات البيئة محليًا (في السيرفر عادة ليس مطلوبًا لأن البيئة مُعرفة عبر لوحة التحكم)
load_dotenv()

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "").strip()
if not TELEGRAM_TOKEN:
    raise RuntimeError("ضع TELEGRAM_TOKEN كمتغير بيئة قبل تشغيل البوت.")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
OPENAI_TIMEOUT = float(os.getenv("OPENAI_TIMEOUT", "12.0"))

if OPENAI_API_KEY and OPENAI_IMPORTED:
    openai.api_key = OPENAI_API_KEY

# ثوابت
BINANCE_KLINES = "https://api.binance.com/api/v3/klines"
BINANCE_TICKER = "https://api.binance.com/api/v3/ticker/price"
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.65"))

# تسجيل
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("crypto_bot_ar")

# خريطة بسيطة لبعض الرموز
COMMON = {
    "BTC": "BTCUSDT", "ETH": "ETHUSDT", "XRP": "XRPUSDT", "BNB": "BNBUSDT",
    "SOL": "SOLUSDT", "ADA": "ADAUSDT", "DOGE": "DOGEUSDT", "LTC": "LTCUSDT"
}

INTERVAL_RE = re.compile(r"^\d+[mhdw]$")  # أمثلة: 1m, 5m, 15m, 1h, 4h, 1d

# ---------- دوال مساعدة ----------
def normalize_symbol(token: str) -> str:
    t = token.strip().upper()
    if t in COMMON:
        return COMMON[t]
    if t.endswith("USDT") or t.endswith("BUSD") or t.endswith("BTC") or t.endswith("ETH"):
        return t
    if re.fullmatch(r"[A-Z]{2,6}", t):
        return t + "USDT"
    return t

def fetch_klines(symbol: str, interval: str = "4h", limit: int = 500) -> pd.DataFrame:
    params = {"symbol": symbol.upper(), "interval": interval, "limit": limit}
    r = requests.get(BINANCE_KLINES, params=params, timeout=12)
    r.raise_for_status()
    data = r.json()
    df = pd.DataFrame(data, columns=[
        "open_time","open","high","low","close","volume",
        "close_time","qav","num_trades","taker_base","taker_quote","ignore"
    ])
    for c in ["open","high","low","close","volume"]:
        df[c] = df[c].astype(float)
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms")
    return df

def fetch_price(symbol: str) -> Optional[float]:
    try:
        r = requests.get(BINANCE_TICKER, params={"symbol": symbol.upper()}, timeout=6)
        r.raise_for_status()
        return float(r.json().get("price"))
    except Exception:
        return None

# ---------- مؤشرات ----------
def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()

def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)
    ma_up = up.ewm(com=(period-1), adjust=False).mean()
    ma_down = down.ewm(com=(period-1), adjust=False).mean()
    rs = ma_up / (ma_down + 1e-9)
    return 100 - (100 / (1 + rs))

def macd(series: pd.Series):
    e12 = ema(series, 12)
    e26 = ema(series, 26)
    macd_line = e12 - e26
    signal = macd_line.ewm(span=9, adjust=False).mean()
    hist = macd_line - signal
    return macd_line, signal, hist

def bollinger(series: pd.Series, window: int = 20, dev: float = 2.0):
    ma = series.rolling(window).mean()
    std = series.rolling(window).std()
    upper = ma + std * dev
    lower = ma - std * dev
    return upper, ma, lower

# ---------- دعم/مقاومة (swing + clustering) ----------
def compute_support_resistance(df: pd.DataFrame, window: int = 3, top_n: int = 6) -> Dict[str, List[float]]:
    highs = df["high"].tolist()
    lows = df["low"].tolist()
    n = len(df)
    swing_highs = []
    swing_lows = []
    for i in range(window, n - window):
        if highs[i] == max(highs[i-window:i+window+1]):
            swing_highs.append(highs[i])
        if lows[i] == min(lows[i-window:i+window+1]):
            swing_lows.append(lows[i])
    def cluster(vals):
        if not vals:
            return []
        med = np.median(vals)
        step = max(0.0005 * med, 0.5)
        groups = {}
        for v in vals:
            key = round(v / step) * step
            groups.setdefault(key, []).append(v)
        centers = sorted([float(np.mean(vs)) for vs in groups.values()], reverse=True)
        return centers[:top_n]
    resistances = cluster(swing_highs)
    supports = sorted(cluster(swing_lows))
    return {"resistances": resistances, "supports": supports}

# ---------- التحليل ----------
def analyze_symbol(symbol: str, interval: str = "4h", history: int = 500) -> Dict[str, Any]:
    sym = normalize_symbol(symbol)
    try:
        df = fetch_klines(sym, interval=interval, limit=history)
    except Exception as e:
        logger.exception("فشل جلب الشموع")
        return {"error": f"فشل جلب بيانات السوق: {e}"}
    close = df["close"]
    price = float(close.iloc[-1])
    ema_s = float(ema(close, 12).iloc[-1])
    ema_l = float(ema(close, 26).iloc[-1])
    macd_line, macd_signal, macd_hist = macd(close)
    macd_h = float(macd_hist.iloc[-1])
    r = float(rsi(close, 14).iloc[-1])
    upper, ma, lower = bollinger(close, 20)
    upper_last = float(upper.iloc[-1]) if not np.isnan(upper.iloc[-1]) else None
    lower_last = float(lower.iloc[-1]) if not np.isnan(lower.iloc[-1]) else None

    # قواعد تقييم بسيطة
    score = 0.0
    reasons: List[str] = []
    if ema_s > ema_l:
        score += 0.25; reasons.append("EMA12 أعلى من EMA26 (اتجاه صاعد)")
    else:
        score -= 0.25; reasons.append("EMA12 أقل من EMA26 (اتجاه هابط)")
    if macd_h > 0:
        score += 0.2; reasons.append("MACD histogram موجب")
    else:
        score -= 0.2; reasons.append("MACD histogram سالب")
    if r < 30:
        score += 0.25; reasons.append(f"RSI منخفض ({r:.1f}) — تشبع بيع احتمال")
    elif r > 70:
        score -= 0.25; reasons.append(f"RSI مرتفع ({r:.1f}) — تشبع شراء احتمال")
    else:
        reasons.append(f"RSI متوازن ({r:.1f})")
    if lower_last and price < lower_last:
        score += 0.15; reasons.append("السعر أدنى الحد السفلي لبولينجر — احتمال ارتداد")
    elif upper_last and price > upper_last:
        score -= 0.15; reasons.append("السعر أعلى الحد العلوي لبولينجر — احتمال تصحيح")
    if len(close) >= 7:
        ret = (close.iloc[-1] - close.iloc[-7]) / close.iloc[-7]
        if ret > 0.002:
            score += 0.05; reasons.append("زخم قصير إيجابي")
        elif ret < -0.002:
            score -= 0.05; reasons.append("زخم قصير سلبي")

    confidence = max(0.0, min(1.0, (score + 1) / 2))
    if confidence >= CONFIDENCE_THRESHOLD and score > 0:
        action = "BUY"
    elif confidence >= CONFIDENCE_THRESHOLD and score < 0:
        action = "SELL"
    else:
        action = "HOLD"

    sr = compute_support_resistance(df, window=3, top_n=8)
    supports = sr.get("supports", [])
    resistances = sr.get("resistances", [])

    # خطة سريعة
    if action == "BUY":
        entry = price
        stop = supports[0] if supports else round(price * 0.985, 8)
        tp1 = round(price * 1.01, 8); tp2 = round(price * 1.03, 8)
    elif action == "SELL":
        entry = price
        stop = resistances[0] if resistances else round(price * 1.015, 8)
        tp1 = round(price * 0.99, 8); tp2 = round(price * 0.97, 8)
    else:
        entry = price
        stop = supports[0] if supports else round(price * 0.99, 8)
        tp1 = round(price * 1.01, 8); tp2 = round(price * 0.99, 8)

    return {
        "symbol": sym, "interval": interval, "price": price, "action": action,
        "confidence": round(confidence, 3), "score": round(score, 3),
        "rsi": round(r, 2), "ema_short": round(ema_s, 8), "ema_long": round(ema_l, 8),
        "macd_hist": round(macd_h, 8), "upper_boll": upper_last, "lower_boll": lower_last,
        "supports": supports, "resistances": resistances,
        "entry": entry, "stop": stop, "tp1": tp1, "tp2": tp2,
        "notes": reasons, "timestamp": datetime.utcnow().isoformat() + "Z"
    }

# ---------- تنسيق التقرير بالعربية ----------
def format_report_ar(analysis: Dict[str, Any]) -> str:
    if "error" in analysis:
        return f"❌ خطأ: {analysis['error']}"
    s = analysis
    lines = []
    lines.append(f"📊 تحليل {s['symbol']} — فريم {s['interval']}  ({datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')})")
    lines.append(f"السعر الحالي: {s['price']:,}")
    if s['supports']:
        lines.append("🛟 مستويات دعم (من الأقوى): " + ", ".join([f"{x:,}" for x in s['supports'][:3]]))
    else:
        lines.append("🛟 مستويات دعم: غير متاحة")
    if s['resistances']:
        lines.append("🔺 مستويات مقاومة (من الأقوى): " + ", ".join([f"{x:,}" for x in s['resistances'][:3]]))
    else:
        lines.append("🔺 مستويات مقاومة: غير متاحة")
    lines.append(f"💡 التوصية الآن: *{s['action']}*  (ثقة تقريبية: {int(s['confidence']*100)}%)")
    lines.append(f"📝 خطة سريعة: مدخل ≈ {s['entry']:,}  وقف خسارة ≈ {s['stop']:,}  أهداف: {s['tp1']:,} ، {s['tp2']:,}")
    lines.append("🔍 سيناريوهات سريعة:")
    if s['resistances']:
        lines.append(f"- صعود: ثبات وكسر المقاومة {s['resistances'][0]:,} مع زيادة الحجم => متابعة للصعود.")
    if s['supports']:
        lines.append(f"- هبوط: كسر واضح دون الدعم {s['supports'][0]:,} مع زيادة العرض => اختبار دعوم أدنى.")
    lines.append("⚠️ ملاحظة: هذا تحليل تقني آلي فقط وليس نصيحة استثمارية. ضع وقف خسارة وادارة مخاطرة.")
    return "\n".join(lines)

# ---------- OpenAI اختياري لشرح مختصر ----------
def openai_explain_short(analysis: Dict[str, Any]) -> Optional[str]:
    if not OPENAI_API_KEY or not OPENAI_IMPORTED:
        return None
    try:
        prompt = "أنت محلل فني مختصر. اقرأ البيانات التالية ثم قدم شرحا بالعربية لا يتجاوز 6 سطور:\n\n" + json.dumps(analysis, ensure_ascii=False, indent=2)
        resp = openai.ChatCompletion.create(
            model=OPENAI_MODEL or "gpt-3.5-turbo",
            messages=[{"role":"user","content":prompt}],
            max_tokens=220, temperature=0.2, timeout=OPENAI_TIMEOUT
        )
        return resp["choices"][0]["message"]["content"].strip()
    except Exception:
        logger.exception("OpenAI explain failed")
        return None

# ---------- أوامر تيليجرام (عربي) ----------
async def start_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("مرحبًا — بوت تحليل العملات (نصي، عربي). استعمل /analyze أو /ask أو /price. اكتب /help للمزيد.")

async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "/analyze SYMBOL [INTERVAL]  مثال: /analyze BTCUSDT 4h\n"
        "/ask <سؤال> مثال: /ask حلل XRP 4h وأعطني الدعوم والمقاومات\n"
        "/price SYMBOL  مثال: /price BTCUSDT"
    )

async def price_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not context.args:
        await update.message.reply_text("استخدم: /price SYMBOL (مثال: /price BTCUSDT)")
        return
    sym = normalize_symbol(context.args[0])
    p = fetch_price(sym)
    if p is None:
        await update.message.reply_text("تعذّر جلب السعر. تأكد من الرمز.")
    else:
        await update.message.reply_text(f"{sym} السعر الحالي: {p:,}")

async def analyze_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not context.args:
        await update.message.reply_text("استخدم: /analyze SYMBOL [INTERVAL]  مثال: /analyze BTCUSDT 4h")
        return
    sym = normalize_symbol(context.args[0])
    interval = "4h"
    if len(context.args) >= 2 and INTERVAL_RE.match(context.args[1]):
        interval = context.args[1]
    loading = await update.message.reply_text(f"🔎 أقوم بتحليل {sym} على فريم {interval} ...")
    analysis = analyze_symbol(sym, interval=interval)
    if "error" in analysis:
        await loading.edit_text(f"❌ خطأ: {analysis['error']}")
        return
    ai_text = openai_explain_short(analysis)
    report = format_report_ar(analysis)
    reply = (report + "\n\n📌 شرح موجز:\n" + ai_text) if ai_text else report
    try:
        await loading.edit_text(reply)
    except Exception:
        await update.message.reply_text(reply)

async def ask_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = " ".join(context.args) if context.args else ""
    if not text:
        await update.message.reply_text("استخدم: /ask <سؤال> مثال: /ask حلل BTC 4h وأعطني الدعم والمقاومة")
        return
    m = re.search(r"\b([A-Za-z]{2,6}USDT|[A-Za-z]{2,6})\b", text, re.IGNORECASE)
    if not m:
        await update.message.reply_text("لم أتعرف على رمز عملة واضح؛ ضع الرمز مثل BTC أو BTCUSDT في سؤالك.")
        return
    token = m.group(1).upper()
    sym = normalize_symbol(token)
    im = re.search(r"\b(\d+[mhdw])\b", text, re.IGNORECASE)
    interval = im.group(1) if im else "4h"
    loading = await update.message.reply_text(f"🔎 أحلل {sym} على فريم {interval} ...")
    analysis = analyze_symbol(sym, interval=interval)
    if "error" in analysis:
        await loading.edit_text(f"❌ خطأ: {analysis['error']}")
        return
    ai_text = openai_explain_short(analysis)
    report = format_report_ar(analysis)
    reply = (ai_text + "\n\n" + report) if ai_text else report
    await loading.edit_text(reply)

# ---------- نقطة البداية ----------
def main():
    app = ApplicationBuilder().token(TELEGRAM_TOKEN).build()
    app.add_handler(CommandHandler("start", start_cmd))
    app.add_handler(CommandHandler("help", help_cmd))
    app.add_handler(CommandHandler("price", price_cmd))
    app.add_handler(CommandHandler("analyze", analyze_cmd))
    app.add_handler(CommandHandler("ask", ask_cmd))
    app.add_handler(CommandHandler("تحليل", ask_cmd))
    logger.info("البوت يبدأ الآن (polling)...")
    app.run_polling()

if __name__ == "__main__":
    main()
"""
Holly's Gold Signals - XAUUSD Telegram bot.

Signals: 9/21 EMA crossover on 15m candles, filtered by RSI(14).
         Stop loss = 1.5 x ATR, take profit = 3 x ATR (1:2 risk/reward).
Updates: a chart with the current price every check (default 15 min).
Alerts:  early warnings for possible rises and drops (overbought, oversold,
         sharp moves, breakouts, breakdowns).

Setup:
    pip install "python-telegram-bot[job-queue]" yfinance pandas matplotlib
    Put your token in TOKEN below (or set TELEGRAM_BOT_TOKEN).
    python xauusd_bot_v5.py

Commands: /start /subscribe /unsubscribe /signal /chart /alerts /updates /status /about

Not financial advice. Signals and alerts are automated and can be wrong.
"""
import asyncio
import io
import json
import logging
import os
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw charts without a screen
import matplotlib.pyplot as plt
import pandas as pd
import yfinance as yf
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes

TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN") or "PASTE_TOKEN_HERE"

# ---------- Branding (edit these) ----------
BOT_NAME = "Holly's Gold Signals"
TAGLINE = "Gold (XAUUSD) signals and alerts, straight to your phone."
CONTACT = ""  # e.g. "@yourusername" or a channel link. Leave "" to hide.
# -------------------------------------------

# ---------- Settings (edit these) ----------
SYMBOL = "GC=F"            # gold futures (free data). Slightly different from spot XAUUSD.
INTERVAL = "15m"
CHECK_EVERY_SECONDS = 900  # how often it checks AND sends the price/chart update (900 = 15 min)
CANDLES_ON_CHART = 60

RSI_OVERBOUGHT = 70
RSI_OVERSOLD = 30
SHARP_MOVE_USD = 15.0      # alert if price moves this much within ~1 hour (4 candles)
BREAKOUT_LOOKBACK = 16     # candles (~4 hours) used for breakout / breakdown levels
ALERT_COOLDOWN_MIN = 60    # don't repeat the same alert type within this many minutes
# -------------------------------------------

SUBS_FILE = Path("subscribers.json")
LOGO_FILE = Path("hs_logo.png")  # put hs_logo.png in the same folder as this file

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("xauusd")

DISCLAIMER = "Not financial advice. Trade at your own risk."


def footer() -> str:
    lines = [DISCLAIMER, f"- {BOT_NAME}"]
    if CONTACT:
        lines.append(CONTACT)
    return "\n".join(lines)


# ---------- Subscribers: {chat_id: {"signals": bool, "alerts": bool}} ----------
def load_subs() -> dict:
    if not SUBS_FILE.exists():
        return {}
    data = json.loads(SUBS_FILE.read_text())
    if isinstance(data, list):  # older version stored a plain list
        return {str(c): {"signals": True, "alerts": True, "updates": True} for c in data}
    return data


def save_subs(subs: dict) -> None:
    SUBS_FILE.write_text(json.dumps(subs))


# ---------- Market analysis ----------
def compute_signal():
    """Latest closed-candle state: trade signal (if any) plus early-warning alerts."""
    df = yf.download(SYMBOL, period="5d", interval=INTERVAL, progress=False, auto_adjust=True)
    if df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna().copy()

    close = df["Close"]
    df["ema_fast"] = close.ewm(span=9, adjust=False).mean()
    df["ema_slow"] = close.ewm(span=21, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rsi = 100 - 100 / (1 + gain / loss)

    tr = pd.concat(
        [df["High"] - df["Low"],
         (df["High"] - close.shift()).abs(),
         (df["Low"] - close.shift()).abs()],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()

    # Use the last CLOSED candle (-2); the final row is still forming.
    i, p = -2, -3
    entry = float(close.iloc[i])
    a = float(atr.iloc[i])
    r = float(rsi.iloc[i])
    r_prev = float(rsi.iloc[p])
    f, s_ = df["ema_fast"], df["ema_slow"]

    crossed_up = f.iloc[p] <= s_.iloc[p] and f.iloc[i] > s_.iloc[i]
    crossed_down = f.iloc[p] >= s_.iloc[p] and f.iloc[i] < s_.iloc[i]

    side = None
    if crossed_up and r < RSI_OVERBOUGHT:
        side = "BUY"
    elif crossed_down and r > RSI_OVERSOLD:
        side = "SELL"

    sl = entry - 1.5 * a if side == "BUY" else entry + 1.5 * a
    tp = entry + 3.0 * a if side == "BUY" else entry - 3.0 * a

    # ----- early-warning alerts -----
    alerts = []  # (key, emoji, title, detail)

    if r_prev <= RSI_OVERBOUGHT < r:
        alerts.append(("overbought", "🟠", "Overbought warning",
                       f"RSI just rose above {RSI_OVERBOUGHT} (now {r:.1f}). Gold looks stretched, "
                       "a pullback is more likely."))
    if r_prev >= RSI_OVERSOLD > r:
        alerts.append(("oversold", "🟡", "Oversold bounce watch",
                       f"RSI just fell below {RSI_OVERSOLD} (now {r:.1f}). Gold fell hard, "
                       "a bounce is more likely."))

    move = entry - float(close.iloc[i - 4])
    if move >= SHARP_MOVE_USD:
        alerts.append(("sharp_up", "🚀", "Sharp rise",
                       f"Gold is up ${move:.2f} in about the last hour."))
    elif move <= -SHARP_MOVE_USD:
        alerts.append(("sharp_down", "⚠️", "Sharp drop",
                       f"Gold is down ${abs(move):.2f} in about the last hour."))

    window = df.iloc[i - BREAKOUT_LOOKBACK:i]
    if len(window) == BREAKOUT_LOOKBACK:
        hi, lo = float(window["High"].max()), float(window["Low"].min())
        if entry > hi:
            alerts.append(("breakout", "📈", "Breakout",
                           f"Price closed above the recent high ({hi:.2f})."))
        elif entry < lo:
            alerts.append(("breakdown", "📉", "Breakdown",
                           f"Price closed below the recent low ({lo:.2f})."))

    return {
        "side": side,
        "time": str(df.index[i]),
        "entry": entry,
        "sl": sl,
        "tp": tp,
        "rsi": r,
        "atr": a,
        "trend": "up" if f.iloc[i] > s_.iloc[i] else "down",
        "alerts": alerts,
        "price": float(close.iloc[-1]),            # live price (current forming candle)
        "price_time": str(df.index[-1]),
        "change_1h": float(close.iloc[-1] - close.iloc[-5]),
        "df": df,
    }


# ---------- Chart ----------
def make_chart(s: dict) -> bytes:
    """Candlestick chart with EMAs. Adds entry/SL/TP lines when there is a signal."""
    d = s["df"].tail(CANDLES_ON_CHART)
    times = list(d.index)
    d = d.reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(8, 5), dpi=120)
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#0e1117")

    for x, row in d.iterrows():
        color = "#26a69a" if row["Close"] >= row["Open"] else "#ef5350"
        ax.vlines(x, row["Low"], row["High"], color=color, linewidth=1)
        body = max(abs(row["Close"] - row["Open"]), 0.05)
        ax.bar(x, body, bottom=min(row["Open"], row["Close"]), color=color, width=0.7)

    ax.plot(d["ema_fast"], color="#2962ff", linewidth=1.3, label="EMA 9")
    ax.plot(d["ema_slow"], color="#ff9800", linewidth=1.3, label="EMA 21")

    if s["side"]:
        ax.axhline(s["entry"], color="#ffffff", linestyle="-", linewidth=1, label=f"Entry {s['entry']:.2f}")
        ax.axhline(s["sl"], color="#ef5350", linestyle="--", linewidth=1, label=f"SL {s['sl']:.2f}")
        ax.axhline(s["tp"], color="#26a69a", linestyle="--", linewidth=1, label=f"TP {s['tp']:.2f}")

    ticks = list(range(0, len(d), 10))
    ax.set_xticks(ticks)
    ax.set_xticklabels([times[t].strftime("%d %H:%M") for t in ticks], color="#aaaaaa", fontsize=8)
    ax.tick_params(axis="y", colors="#aaaaaa", labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#333333")
    ax.grid(color="#1f2430", linewidth=0.6)

    ax.legend(facecolor="#161b22", edgecolor="#333333", labelcolor="#dddddd", fontsize=8, loc="upper left")

    title = f"XAUUSD {INTERVAL}" + (f"  |  {s['side']} SIGNAL" if s["side"] else "")
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    if LOGO_FILE.exists():
        # logo in the top-left, brand name and title right beside it
        logo_ax = fig.add_axes([0.015, 0.885, 0.0625, 0.1])
        logo_ax.imshow(plt.imread(str(LOGO_FILE)))
        logo_ax.axis("off")
        fig.text(0.092, 0.955, BOT_NAME, color="#ffd54f", fontsize=14, fontweight="bold", va="center", ha="left")
        fig.text(0.092, 0.912, title, color="#cccccc", fontsize=9, va="center", ha="left")
    else:
        fig.text(0.02, 0.955, BOT_NAME, color="#ffd54f", fontsize=14, fontweight="bold", va="center", ha="left")
        fig.text(0.02, 0.912, title, color="#cccccc", fontsize=9, va="center", ha="left")

    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    return buf.getvalue()


# ---------- Message formatting ----------
def format_signal(s: dict) -> str:
    emoji = "🟢" if s["side"] == "BUY" else "🔴"
    return (
        f"🏆 {BOT_NAME.upper()}\n\n"
        f"{emoji} XAUUSD {s['side']}\n"
        f"Entry: {s['entry']:.2f}\n"
        f"Stop loss: {s['sl']:.2f}\n"
        f"Take profit: {s['tp']:.2f}\n"
        f"RSI: {s['rsi']:.1f} | ATR: {s['atr']:.2f}\n"
        f"Candle: {s['time']}\n\n"
        f"{footer()}"
    )


def format_alerts(s: dict, alerts: list) -> str:
    body = "\n\n".join(f"{emoji} {title}\n{detail}" for _, emoji, title, detail in alerts)
    return (
        f"🏆 {BOT_NAME.upper()} - ALERT\n\n"
        f"{body}\n\n"
        f"Price: {s['entry']:.2f} | Trend: {s['trend']} | RSI: {s['rsi']:.1f}\n\n"
        f"{footer()}"
    )


def format_update(s: dict) -> str:
    arrow = "▲" if s["change_1h"] >= 0 else "▼"
    text = (
        f"🏆 {BOT_NAME} - {INTERVAL} UPDATE\n\n"
        f"💰 XAUUSD: {s['price']:.2f}\n"
        f"{arrow} 1h change: {s['change_1h']:+.2f}\n"
        f"Trend: {s['trend']} | RSI: {s['rsi']:.1f}\n"
        f"Time: {s['price_time']}"
    )
    if s["alerts"]:
        text += "\n\nActive warnings:\n" + "\n".join(f"{e} {t}" for _, e, t, _ in s["alerts"])
    return text + f"\n\n{footer()}"


def format_state(s: dict) -> str:
    text = (
        f"🏆 {BOT_NAME}\n\n"
        f"No fresh signal.\n"
        f"Trend: {s['trend']} | Price: {s['entry']:.2f} | RSI: {s['rsi']:.1f}"
    )
    if s["alerts"]:
        text += "\n\nActive warnings:\n" + "\n".join(f"{e} {t}" for _, e, t, _ in s["alerts"])
    return text + f"\n\n{footer()}"


async def send_branded(update: Update, text: str):
    """Send text with the logo attached (falls back to plain text if no logo file)."""
    if LOGO_FILE.exists() and len(text) <= 1024:
        with open(LOGO_FILE, "rb") as f:
            await update.message.reply_photo(photo=f, caption=text)
    else:
        await update.message.reply_text(text)


# ---------- Commands ----------
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await send_branded(update,
        f"🏆 Welcome to {BOT_NAME}!\n"
        f"{TAGLINE}\n\n"
        "/subscribe - get signals and alerts\n"
        "/unsubscribe - stop everything\n"
        "/signal - current state with chart\n"
        "/chart - chart only\n"
        "/alerts on|off - early-warning alerts\n"
        "/updates on|off - 15-min price and chart\n"
        "/status - bot info\n"
        "/about - how it works\n\n"
        f"{footer()}"
    )


async def about(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await send_branded(update,
        f"🏆 About {BOT_NAME}\n\n"
        "Trade signals: a BUY or SELL appears when the 9 EMA crosses the 21 EMA on the "
        f"{INTERVAL} chart, with RSI as a filter. Each signal includes entry, stop loss, and take profit.\n\n"
        "Alerts: early warnings for possible rises and drops (overbought, oversold, "
        "sharp moves, breakouts, breakdowns). They are warnings, not predictions, "
        "and can be wrong.\n\n"
        f"{footer()}"
    )


async def subscribe(update: Update, context: ContextTypes.DEFAULT_TYPE):
    subs = load_subs()
    subs[str(update.effective_chat.id)] = {"signals": True, "alerts": True, "updates": True}
    save_subs(subs)
    await update.message.reply_text(
        f"✅ Subscribed to {BOT_NAME}.\n"
        "You'll get a price and chart update every 15 minutes, plus trade signals and alerts.\n"
        "Use /updates off or /alerts off to mute them."
    )


async def unsubscribe(update: Update, context: ContextTypes.DEFAULT_TYPE):
    subs = load_subs()
    subs.pop(str(update.effective_chat.id), None)
    save_subs(subs)
    await update.message.reply_text("Unsubscribed. Send /subscribe any time to come back.")


async def alerts_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    subs = load_subs()
    key = str(update.effective_chat.id)
    if key not in subs:
        await update.message.reply_text("Send /subscribe first.")
        return
    arg = (context.args[0].lower() if context.args else "")
    if arg == "on":
        subs[key]["alerts"] = True
    elif arg == "off":
        subs[key]["alerts"] = False
    else:
        state = "ON" if subs[key].get("alerts", True) else "OFF"
        await update.message.reply_text(f"Alerts are {state}. Use /alerts on or /alerts off.")
        return
    save_subs(subs)
    await update.message.reply_text(f"Alerts turned {arg.upper()}.")


async def updates_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    subs = load_subs()
    key = str(update.effective_chat.id)
    if key not in subs:
        await update.message.reply_text("Send /subscribe first.")
        return
    arg = (context.args[0].lower() if context.args else "")
    if arg == "on":
        subs[key]["updates"] = True
    elif arg == "off":
        subs[key]["updates"] = False
    else:
        state = "ON" if subs[key].get("updates", True) else "OFF"
        await update.message.reply_text(f"Price updates are {state}. Use /updates on or /updates off.")
        return
    save_subs(subs)
    await update.message.reply_text(f"Price updates turned {arg.upper()}.")


async def signal_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    s = await asyncio.to_thread(compute_signal)
    if not s:
        await update.message.reply_text("No market data right now (market may be closed).")
        return
    chart = await asyncio.to_thread(make_chart, s)
    caption = format_signal(s) if s["side"] else format_state(s)
    await update.message.reply_photo(photo=chart, caption=caption)


async def chart_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    s = await asyncio.to_thread(compute_signal)
    if not s:
        await update.message.reply_text("No market data right now (market may be closed).")
        return
    chart = await asyncio.to_thread(make_chart, s)
    await update.message.reply_photo(photo=chart, caption=format_state(s))


async def status(update: Update, context: ContextTypes.DEFAULT_TYPE):
    subs = load_subs()
    n_alerts = sum(1 for v in subs.values() if v.get("alerts", True))
    n_updates = sum(1 for v in subs.values() if v.get("updates", True))
    await update.message.reply_text(
        f"{BOT_NAME}\n"
        f"Symbol: {SYMBOL} | Timeframe: {INTERVAL}\n"
        f"Subscribers: {len(subs)} ({n_alerts} alerts on, {n_updates} updates on)\n"
        f"Checks every {CHECK_EVERY_SECONDS // 60} min."
    )


# ---------- Scheduled job ----------
async def scheduled_check(context: ContextTypes.DEFAULT_TYPE):
    try:
        s = await asyncio.to_thread(compute_signal)
        if not s:
            return

        now = datetime.now()
        last_alerts = context.bot_data.setdefault("alert_times", {})
        due = [
            a for a in s["alerts"]
            if now - last_alerts.get(a[0], datetime.min) > timedelta(minutes=ALERT_COOLDOWN_MIN)
        ]
        send_signal = bool(s["side"]) and context.bot_data.get("last_sent") != s["time"]
        # Skip the regular update when the market is closed (same candle as last update).
        send_update = context.bot_data.get("last_update_candle") != s["price_time"]

        if not (send_signal or due or send_update):
            return

        chart = await asyncio.to_thread(make_chart, s)
        if send_signal:
            context.bot_data["last_sent"] = s["time"]
        if send_update:
            context.bot_data["last_update_candle"] = s["price_time"]
        for a in due:
            last_alerts[a[0]] = now
    except Exception:
        log.exception("Check failed")
        return

    subs = load_subs()
    for chat_id, prefs in subs.items():
        try:
            sent_something = False
            if send_signal and prefs.get("signals", True):
                await context.bot.send_photo(int(chat_id), photo=chart, caption=format_signal(s))
                sent_something = True
            if due and prefs.get("alerts", True):
                await context.bot.send_photo(int(chat_id), photo=chart, caption=format_alerts(s, due))
                sent_something = True
            # The regular update is skipped if a signal/alert just went out (it has the price + chart).
            if send_update and prefs.get("updates", True) and not sent_something:
                await context.bot.send_photo(int(chat_id), photo=chart, caption=format_update(s))
        except Exception:
            log.exception("Failed to send to %s", chat_id)


def main():
    if TOKEN == "PASTE_TOKEN_HERE":
        raise SystemExit("Put your bot token in the TOKEN line first.")
    app = Application.builder().token(TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("about", about))
    app.add_handler(CommandHandler("subscribe", subscribe))
    app.add_handler(CommandHandler("unsubscribe", unsubscribe))
    app.add_handler(CommandHandler("alerts", alerts_cmd))
    app.add_handler(CommandHandler("updates", updates_cmd))
    app.add_handler(CommandHandler("signal", signal_cmd))
    app.add_handler(CommandHandler("chart", chart_cmd))
    app.add_handler(CommandHandler("status", status))
    app.job_queue.run_repeating(scheduled_check, interval=CHECK_EVERY_SECONDS, first=10)
    log.info("%s running", BOT_NAME)
    app.run_polling()


if __name__ == "__main__":
    main()

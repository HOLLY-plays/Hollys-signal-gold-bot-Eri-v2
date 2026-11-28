"""
XAUUSD signal bot for Telegram, with charts.

Strategy: 9/21 EMA crossover on 15m candles, filtered by RSI(14).
Stop loss = 1.5 x ATR, take profit = 3 x ATR (1:2 risk/reward).

Setup:
    pip install "python-telegram-bot[job-queue]" yfinance pandas matplotlib
    Put your token in TOKEN below (or set TELEGRAM_BOT_TOKEN).
    python xauusd_bot_v2.py

Commands: /start  /subscribe  /unsubscribe  /signal  /chart  /status

Not financial advice. Signals are automated and can be wrong.
"""
import asyncio
import io
import json
import logging
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw charts without a screen
import matplotlib.pyplot as plt
import pandas as pd
import yfinance as yf
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes

TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN") or "PASTE_TOKEN_HERE"
SYMBOL = "GC=F"          # gold futures (free data). Slightly different from spot XAUUSD.
INTERVAL = "15m"
CHECK_EVERY_SECONDS = 900
CANDLES_ON_CHART = 60
SUBS_FILE = Path("subscribers.json")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("xauusd")


def load_subs() -> set:
    if SUBS_FILE.exists():
        return set(json.loads(SUBS_FILE.read_text()))
    return set()


def save_subs(subs: set) -> None:
    SUBS_FILE.write_text(json.dumps(sorted(subs)))


def compute_signal():
    """Latest closed-candle state. 'side' is set only on a fresh EMA crossover."""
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
    f, s_ = df["ema_fast"], df["ema_slow"]
    crossed_up = f.iloc[p] <= s_.iloc[p] and f.iloc[i] > s_.iloc[i]
    crossed_down = f.iloc[p] >= s_.iloc[p] and f.iloc[i] < s_.iloc[i]

    side = None
    if crossed_up and r < 70:
        side = "BUY"
    elif crossed_down and r > 30:
        side = "SELL"

    sl = entry - 1.5 * a if side == "BUY" else entry + 1.5 * a
    tp = entry + 3.0 * a if side == "BUY" else entry - 3.0 * a

    return {
        "side": side,
        "time": str(df.index[i]),
        "entry": entry,
        "sl": sl,
        "tp": tp,
        "rsi": r,
        "atr": a,
        "trend": "up" if f.iloc[i] > s_.iloc[i] else "down",
        "df": df,
    }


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

    title = f"XAUUSD {INTERVAL}" + (f" - {s['side']} signal" if s["side"] else "")
    ax.set_title(title, color="#ffffff", fontsize=12)
    ax.legend(facecolor="#161b22", edgecolor="#333333", labelcolor="#dddddd", fontsize=8, loc="upper left")

    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    return buf.getvalue()


def format_signal(s: dict) -> str:
    emoji = "🟢" if s["side"] == "BUY" else "🔴"
    return (
        f"{emoji} XAUUSD {s['side']}\n"
        f"Entry: {s['entry']:.2f}\n"
        f"Stop loss: {s['sl']:.2f}\n"
        f"Take profit: {s['tp']:.2f}\n"
        f"RSI: {s['rsi']:.1f} | ATR: {s['atr']:.2f}\n"
        f"Candle: {s['time']}\n\n"
        "Not financial advice. Manage your risk."
    )


def format_state(s: dict) -> str:
    return f"No fresh signal. Trend: {s['trend']}, price {s['entry']:.2f}, RSI {s['rsi']:.1f}."


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "XAUUSD signal bot.\n"
        "/subscribe - get signals automatically\n"
        "/unsubscribe - stop signals\n"
        "/signal - current market state with chart\n"
        "/chart - chart only\n"
        "/status - bot info\n\n"
        "Signals are automated, not financial advice."
    )


async def subscribe(update: Update, context: ContextTypes.DEFAULT_TYPE):
    subs = load_subs()
    subs.add(update.effective_chat.id)
    save_subs(subs)
    await update.message.reply_text("Subscribed. You'll get a message with a chart on each new signal.")


async def unsubscribe(update: Update, context: ContextTypes.DEFAULT_TYPE):
    subs = load_subs()
    subs.discard(update.effective_chat.id)
    save_subs(subs)
    await update.message.reply_text("Unsubscribed.")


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
    await update.message.reply_text(
        f"Symbol: {SYMBOL}\nTimeframe: {INTERVAL}\n"
        f"Subscribers: {len(load_subs())}\nChecks every {CHECK_EVERY_SECONDS // 60} min."
    )


async def scheduled_check(context: ContextTypes.DEFAULT_TYPE):
    try:
        s = await asyncio.to_thread(compute_signal)
        if not s or not s["side"]:
            return
        if context.bot_data.get("last_sent") == s["time"]:
            return  # already sent for this candle
        context.bot_data["last_sent"] = s["time"]
        chart = await asyncio.to_thread(make_chart, s)
    except Exception:
        log.exception("Signal check failed")
        return
    caption = format_signal(s)
    for chat_id in load_subs():
        try:
            await context.bot.send_photo(chat_id, photo=chart, caption=caption)
        except Exception:
            log.exception("Failed to send to %s", chat_id)


def main():
    if TOKEN == "PASTE_TOKEN_HERE":
        raise SystemExit("Put your bot token in the TOKEN line first.")
    app = Application.builder().token(TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("subscribe", subscribe))
    app.add_handler(CommandHandler("unsubscribe", unsubscribe))
    app.add_handler(CommandHandler("signal", signal_cmd))
    app.add_handler(CommandHandler("chart", chart_cmd))
    app.add_handler(CommandHandler("status", status))
    app.job_queue.run_repeating(scheduled_check, interval=CHECK_EVERY_SECONDS, first=10)
    log.info("Bot running")
    app.run_polling()


if __name__ == "__main__":
    main()

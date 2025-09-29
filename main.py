# LuxAlgo + LazyBear Python Scanner with TradingView-Accurate Logic
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf
from matplotlib import gridspec
from mplfinance.original_flavor import candlestick_ohlc
from datetime import datetime
import requests
import os
import time

# === CONFIGURATION ===
PERIOD = "6mo"
TELEGRAM_BOT_TOKEN = "7949205716:AAHM4hgSNsvcSlSI_CL9wsnKVDciPEmvApk"
CHAT_ID = "1445879997"

# === LOAD NSE 500 STOCKS ===
try:
    df_list = pd.read_csv("nse500.csv")
    STOCK_LIST = [symbol.strip().upper() + ".NS" for symbol in df_list["Symbol"].unique()]
except Exception as e:
    print("\u274c Failed to load nse500.csv:", e)
    STOCK_LIST = []

# === FETCH STOCK DATA ===
def get_stock_data(ticker, period):
    stock = yf.Ticker(ticker)
    df = stock.history(period=period)
    return df.dropna()

# === FIXED LUXALGO INDICATOR ===
def calculate_luxalgo(df, length=14, mult=1, slope_method="atr", backpaint=True):
    if df.empty or len(df) < length * 3:
        return pd.Series(np.nan, index=df.index), pd.Series(np.nan, index=df.index), pd.Series(0, index=df.index), pd.Series(0, index=df.index)

    high, low, close = df['High'].values, df['Low'].values, df['Close'].values
    n = len(df)
    bar_index = np.arange(n)

    # === Pivot Detection ===
    pivot_highs = np.full(n, np.nan)
    pivot_lows = np.full(n, np.nan)
    for i in range(length, n - length):
        if high[i] == np.max(high[i - length:i + length + 1]):
            pivot_highs[i] = high[i]
        if low[i] == np.min(low[i - length:i + length + 1]):
            pivot_lows[i] = low[i]

    # === Slope Calculation ===
    slope = np.zeros(n)
    if slope_method == "atr":
        tr = np.zeros(n)
        tr[0] = high[0] - low[0]
        for i in range(1, n):
            tr[i] = max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1]))
        rma = np.zeros(n)
        alpha = 1 / length
        rma[0] = tr[0]
        for i in range(1, n):
            rma[i] = alpha * tr[i] + (1 - alpha) * rma[i - 1]
        slope = rma / length * mult
    elif slope_method == "stdev":
        std = pd.Series(close).rolling(length).std().fillna(0).values
        slope = std / length * mult
    elif slope_method == "linreg":
        src = pd.Series(close)
        sma_src = src.rolling(length).mean()
        sma_index = pd.Series(bar_index).rolling(length).mean()
        sma_src_x_index = (src * bar_index).rolling(length).mean()
        var_index = pd.Series(bar_index).rolling(length).var()
        linreg_slope = (sma_src_x_index - sma_src * sma_index).abs() / var_index
        slope = linreg_slope.fillna(0).values * mult

    # === Trendline Calculation with PIVOT SLOPE LOCKING ===
    upper = np.full(n, np.nan)
    lower = np.full(n, np.nan)
    slope_lock_upper = np.full(n, np.nan)
    slope_lock_lower = np.full(n, np.nan)
    upos, dnos = np.zeros(n), np.zeros(n)
    state_up, state_dn = 0, 0

    for i in range(n):
        # Pivot High found: lock the slope
        if not np.isnan(pivot_highs[i]):
            upper[i] = pivot_highs[i]
            slope_lock_upper[i] = slope[i]
        elif i > 0 and not np.isnan(upper[i - 1]) and not np.isnan(slope_lock_upper[i - 1]):
            upper[i] = upper[i - 1] - slope_lock_upper[i - 1]
            slope_lock_upper[i] = slope_lock_upper[i - 1]

        # Pivot Low found: lock the slope
        if not np.isnan(pivot_lows[i]):
            lower[i] = pivot_lows[i]
            slope_lock_lower[i] = slope[i]
        elif i > 0 and not np.isnan(lower[i - 1]) and not np.isnan(slope_lock_lower[i - 1]):
            lower[i] = lower[i - 1] + slope_lock_lower[i - 1]
            slope_lock_lower[i] = slope_lock_lower[i - 1]

        # === Breakout Detection ===
        if i > 0:
            slp_up = slope_lock_upper[i - 1] if not np.isnan(slope_lock_upper[i - 1]) else 0
            slp_dn = slope_lock_lower[i - 1] if not np.isnan(slope_lock_lower[i - 1]) else 0

            upcmp = upper[i] if backpaint else upper[i] - slp_up * length
            dncmp = lower[i] if backpaint else lower[i] + slp_dn * length

            prev_up, prev_dn = state_up, state_dn
            state_up = 1 if not np.isnan(upcmp) and close[i - 1] <= upcmp and close[i] > upcmp else 0
            state_dn = 1 if not np.isnan(dncmp) and close[i - 1] >= dncmp and close[i] < dncmp else 0

            if state_up > prev_up:
                upos[i] = 1
            if state_dn > prev_dn:
                dnos[i] = 1

    # Apply offset for plot (same as PineScript's `offset` behavior)
    upper_plot = upper.copy()
    lower_plot = lower.copy()
    if not backpaint:
        for i in range(n):
            if not np.isnan(upper[i]) and not np.isnan(slope_lock_upper[i]):
                upper_plot[i] = upper[i] - slope_lock_upper[i] * length
            if not np.isnan(lower[i]) and not np.isnan(slope_lock_lower[i]):
                lower_plot[i] = lower[i] + slope_lock_lower[i] * length

    return (
        pd.Series(upper_plot, index=df.index),
        pd.Series(lower_plot, index=df.index),
        pd.Series(upos, index=df.index),
        pd.Series(dnos, index=df.index),
    )

# === LAZYBEAR INDICATOR ===
def calculate_lazybear(df, bb_length=20, bb_mult=2.0, kc_length=20, kc_mult=1.5):
    if df.empty or len(df) < max(bb_length, kc_length) * 2:
        return pd.Series(np.zeros(len(df))), pd.Series(np.zeros(len(df))), pd.Series(np.zeros(len(df))), pd.Series(np.zeros(len(df)))
    close, high, low = df['Close'], df['High'], df['Low']
    basis = close.rolling(bb_length).mean()
    dev = close.rolling(bb_length).std()
    upper_bb = basis + dev * bb_mult
    lower_bb = basis - dev * bb_mult
    tr = np.maximum(high - low, np.maximum(abs(high - close.shift(1)), abs(low - close.shift(1))))
    rangema = tr.rolling(kc_length).mean()
    upper_kc = basis + rangema * kc_mult
    lower_kc = basis - rangema * kc_mult
    sqz_on = (lower_bb > lower_kc) & (upper_bb < upper_kc)
    sqz_off = (lower_bb < lower_kc) & (upper_bb > upper_kc)
    hl_avg = (high.rolling(kc_length).max() + low.rolling(kc_length).min()) / 2
    source = close - (hl_avg + close.rolling(kc_length).mean()) / 2
    momentum = source.rolling(kc_length).apply(lambda x: np.polyfit(np.arange(len(x)), x, 1)[0] * (len(x) - 1) + np.polyfit(np.arange(len(x)), x, 1)[1], raw=False)
    first_green = (momentum > 0) & (momentum.shift(1) <= 0)
    return momentum, sqz_on.astype(int), sqz_off.astype(int), first_green.astype(int)

# === CHART GENERATION ===
def create_tradingview_chart(df, ticker):
    df['lux_upper'], df['lux_lower'], df['lux_upbreak'], df['lux_downbreak'] = calculate_luxalgo(df)
    df['lb_momentum'], df['sqz_on'], df['sqz_off'], df['first_green'] = calculate_lazybear(df)
    df = df.reset_index()
    df['Index'] = np.arange(len(df))
    ohlc = df[['Index', 'Open', 'High', 'Low', 'Close']].values
    plt.figure(figsize=(14, 10), facecolor='#131722')
    gs = gridspec.GridSpec(4, 1, height_ratios=[3, 1, 1, 1])
    ax1 = plt.subplot(gs[0])
    ax1.set_facecolor('#131722')
    candlestick_ohlc(ax1, ohlc, width=0.6, colorup='lime', colordown='red', alpha=0.9)
    ax1.plot(df['Index'], df['lux_upper'], color='cyan', linewidth=1.5, label='Upper Trendline')
    ax1.plot(df['Index'], df['lux_lower'], color='magenta', linewidth=1.5, label='Lower Trendline')
    breakouts_up = df[df['lux_upbreak'] == 1]
    breakouts_down = df[df['lux_downbreak'] == 1]
    ax1.scatter(breakouts_up['Index'], breakouts_up['Low'] * 0.99, marker='^', s=120, color='lime', edgecolors='black', zorder=9, label='Up Breakout')
    ax1.scatter(breakouts_down['Index'], breakouts_down['High'] * 1.01, marker='v', s=120, color='red', edgecolors='black', zorder=9, label='Down Breakout')
    bullish_signals = df[(df['lux_upbreak'] == 1) & (df['first_green'] == 1)]
    for idx in bullish_signals['Index']:
        ax1.axvline(idx, color='gold', alpha=0.8, linestyle='--', linewidth=1.5)
    ax2 = plt.subplot(gs[1], sharex=ax1)
    ax2.set_facecolor('#131722')
    colors = ['#4CAF50' if m > 0 else '#F44336' for m in df['lb_momentum']]
    ax2.bar(df['Index'], df['lb_momentum'], color=colors, width=0.8, alpha=0.8)
    ax2.axhline(0, color='white', alpha=0.5)
    first_greens = df[df['first_green'] == 1]
    ax2.scatter(first_greens['Index'], first_greens['lb_momentum'], s=100, color='gold', edgecolor='black', zorder=9)
    ax3 = plt.subplot(gs[2], sharex=ax1)
    ax3.set_facecolor('#131722')
    ax3.set_ylim(-0.5, 0.5)
    ax3.axhline(0, color='white', alpha=0.5)
    ax3.scatter(df[df['sqz_on'] == 1]['Index'], [0]*df['sqz_on'].sum(), s=80, color='dodgerblue', marker='o')
    ax3.scatter(df[df['sqz_off'] == 1]['Index'], [0]*df['sqz_off'].sum(), s=80, color='tomato', marker='o')
    ax4 = plt.subplot(gs[3], sharex=ax1)
    ax4.set_facecolor('#131722')
    colors = ['#4CAF50' if c > o else '#F44336' for o, c in zip(df['Open'], df['Close'])]
    ax4.bar(df['Index'], df['Volume'], color=colors, alpha=0.7)
    for ax in [ax1, ax2, ax3, ax4]:
        ax.grid(color='#2A2E39')
        ax.tick_params(axis='both', colors='#D1D4DC')
        for spine in ax.spines.values():
            spine.set_color('#2A2E39')
    ax1.set_title(f'{ticker.replace(".NS", "")} - Technical Analysis', color='white', fontsize=16)
    plt.tight_layout()
    plt.subplots_adjust(hspace=0.1, top=0.95)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    image_path = f"{ticker.replace('.NS', '')}_{timestamp}.png"
    plt.savefig(image_path, facecolor='#131722', dpi=100)
    plt.close()
    return image_path, not bullish_signals.empty

# === TELEGRAM ALERT ===
def send_to_telegram(image_path, caption):
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendPhoto"
    with open(image_path, 'rb') as image_file:
        files = {"photo": image_file}
        data = {"chat_id": CHAT_ID, "caption": caption}
        response = requests.post(url, data=data, files=files)
        if response.ok:
            print("✅ Sent to Telegram.")
        else:
            print("❌ Telegram Error:", response.text)

# === MAIN ===
if __name__ == "__main__":
    for ticker in STOCK_LIST:
        try:
            print(f"\n📥 Processing {ticker}...")
            df = get_stock_data(ticker, PERIOD)
            if df.empty:
                print("❌ No data.")
                continue
            image_path, is_bullish = create_tradingview_chart(df, ticker)
            if is_bullish:
                caption = f"📈 {ticker} Chart\n✅ Bullish Signal Found!"
                send_to_telegram(image_path, caption)
            else:
                print("🔍 No bullish signal found.")
            if os.path.exists(image_path):
                os.remove(image_path)
            time.sleep(1.5)
        except Exception as e:
            print(f"⚠️ Error with {ticker}: {e}")
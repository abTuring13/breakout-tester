"""
Breakout Strategy Backtester
Strategy: S/R breakout → retest → break of breakout candle high
Timeframe: 15-minute charts
"""

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import warnings
warnings.filterwarnings('ignore')

# ──────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────
SYMBOLS = {
    "EUR/USD": "EURUSD=X",
    "GBP/USD": "GBPUSD=X",
    "USD/JPY": "USDJPY=X",
    "AUD/USD": "AUDUSD=X",
    "S&P 500": "SPY",
    "NASDAQ":  "QQQ",
    "DAX":     "EWG",
    "Gold":    "GC=F",
}

SWING_LOOKBACK   = 7       # bars each side to confirm a swing high/low
LEVEL_TOLERANCE  = 0.0008  # 0.08% — how close a price must be to a level to "touch" it
MIN_TOUCHES      = 2       # minimum prior touches to qualify a level as S/R
RETEST_BARS      = 5       # max bars after breakout to expect the retest
BREAKOUT_LOOKBACK= 80      # bars of history needed before a level can form
RR_RATIO         = 1.0     # take-profit at 1:1 risk-to-reward

# ──────────────────────────────────────────────
# DATA
# ──────────────────────────────────────────────
def fetch_data(ticker: str, period: str = "60d", interval: str = "15m") -> pd.DataFrame:
    df = yf.download(ticker, period=period, interval=interval,
                     auto_adjust=True, progress=False)
    df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
    df = df[["Open", "High", "Low", "Close"]].dropna()
    return df


# ──────────────────────────────────────────────
# SWING HIGHS / LOWS
# ──────────────────────────────────────────────
def find_swings(df: pd.DataFrame, n: int = SWING_LOOKBACK):
    highs, lows = [], []
    for i in range(n, len(df) - n):
        window_h = df["High"].iloc[i - n: i + n + 1]
        window_l = df["Low"].iloc[i - n: i + n + 1]
        if df["High"].iloc[i] == window_h.max():
            highs.append(i)
        if df["Low"].iloc[i] == window_l.min():
            lows.append(i)
    return highs, lows


# ──────────────────────────────────────────────
# S/R LEVEL DETECTION
# ──────────────────────────────────────────────
def build_levels(df: pd.DataFrame, swing_highs: list, swing_lows: list,
                 tol: float = LEVEL_TOLERANCE, min_touches: int = MIN_TOUCHES):
    """
    Cluster swing pivots into S/R zones.
    Returns list of dicts: {price, type('resistance'/'support'), formed_at(bar idx), touches}
    """
    candidates = (
        [(df["High"].iloc[i], i, "resistance") for i in swing_highs] +
        [(df["Low"].iloc[i],  i, "support")    for i in swing_lows]
    )
    candidates.sort(key=lambda x: x[0])

    levels = []
    used = [False] * len(candidates)
    for i, (price_i, bar_i, type_i) in enumerate(candidates):
        if used[i]:
            continue
        cluster = [candidates[i]]
        used[i] = True
        for j in range(i + 1, len(candidates)):
            price_j = candidates[j][0]
            if abs(price_j - price_i) / price_i <= tol:
                cluster.append(candidates[j])
                used[j] = True
        if len(cluster) >= min_touches:
            avg_price  = np.mean([c[0] for c in cluster])
            formed_at  = min(c[1] for c in cluster)
            last_touch = max(c[1] for c in cluster)
            # majority vote for type
            res_votes = sum(1 for c in cluster if c[2] == "resistance")
            sup_votes = len(cluster) - res_votes
            lvl_type  = "resistance" if res_votes >= sup_votes else "support"
            levels.append({
                "price":      avg_price,
                "type":       lvl_type,
                "formed_at":  formed_at,
                "last_touch": last_touch,
                "touches":    len(cluster),
            })
    return levels


# ──────────────────────────────────────────────
# STRATEGY: scan for setups
# ──────────────────────────────────────────────
def scan_setups(df: pd.DataFrame, levels: list, tol: float = LEVEL_TOLERANCE):
    """
    For each resistance level, find:
      1. Breakout candle: closes above resistance
      2. Retest candle: pulls back into zone within RETEST_BARS
      3. Entry: buy-stop triggered when price breaks above breakout candle high
    Returns list of trade dicts.
    """
    trades = []
    df = df.reset_index(drop=True)

    for lvl in levels:
        if lvl["type"] != "resistance":
            continue

        R     = lvl["price"]
        start = lvl["last_touch"] + 1  # don't look for breakout before level is formed

        i = max(start, BREAKOUT_LOOKBACK)
        while i < len(df) - RETEST_BARS - 2:
            close = df["Close"].iloc[i]
            open_ = df["Open"].iloc[i]
            high  = df["High"].iloc[i]
            low   = df["Low"].iloc[i]

            # ── Step 1: candle CLOSES above resistance (open was below or at it)
            if close > R and open_ <= R * (1 + tol):
                breakout_bar  = i
                breakout_high = df["High"].iloc[i]
                breakout_low  = df["Low"].iloc[i]

                # ── Step 2: retest — next candle(s) dip back to zone
                retested = False
                retest_bar = None
                for j in range(breakout_bar + 1, breakout_bar + RETEST_BARS + 1):
                    if j >= len(df):
                        break
                    # retest: candle low touches the broken resistance zone
                    if df["Low"].iloc[j] <= R * (1 + tol):
                        retested   = True
                        retest_bar = j
                        break

                if not retested:
                    i += 1
                    continue

                # ── Step 3: entry — buy-stop at breakout candle high
                entry_price = breakout_high
                # stop below retest candle wick (inside old range)
                stop_price  = min(df["Low"].iloc[retest_bar], R) * (1 - tol)
                risk        = entry_price - stop_price
                if risk <= 0:
                    i += 1
                    continue
                tp_price    = entry_price + RR_RATIO * risk

                # ── Step 4: simulate — scan forward for entry trigger
                entry_bar = None
                for k in range(retest_bar + 1, retest_bar + RETEST_BARS + 5):
                    if k >= len(df):
                        break
                    if df["High"].iloc[k] >= entry_price:
                        entry_bar = k
                        break

                if entry_bar is None:
                    i += 1
                    continue

                # ── Step 5: walk forward to outcome
                outcome = None
                exit_bar = None
                exit_price = None
                for m in range(entry_bar + 1, len(df)):
                    bar_low  = df["Low"].iloc[m]
                    bar_high = df["High"].iloc[m]
                    # Check stop first (conservative)
                    if bar_low <= stop_price:
                        outcome    = "loss"
                        exit_bar   = m
                        exit_price = stop_price
                        break
                    if bar_high >= tp_price:
                        outcome    = "win"
                        exit_bar   = m
                        exit_price = tp_price
                        break

                if outcome is None:
                    i = breakout_bar + 1
                    continue

                trades.append({
                    "level":         R,
                    "breakout_bar":  breakout_bar,
                    "breakout_high": breakout_high,
                    "retest_bar":    retest_bar,
                    "entry_bar":     entry_bar,
                    "entry_price":   entry_price,
                    "stop_price":    stop_price,
                    "tp_price":      tp_price,
                    "risk_pips":     risk,
                    "exit_bar":      exit_bar,
                    "exit_price":    exit_price,
                    "outcome":       outcome,
                    "entry_time":    df.index[entry_bar] if hasattr(df.index[entry_bar], 'strftime') else entry_bar,
                })

                # advance past this trade
                i = exit_bar + 1
                continue

            i += 1

    return trades


# ──────────────────────────────────────────────
# ALSO SCAN FOR SHORT (SUPPORT BREAK) SETUPS
# ──────────────────────────────────────────────
def scan_short_setups(df: pd.DataFrame, levels: list, tol: float = LEVEL_TOLERANCE):
    trades = []
    df = df.reset_index(drop=True)

    for lvl in levels:
        if lvl["type"] != "support":
            continue

        S     = lvl["price"]
        start = lvl["last_touch"] + 1

        i = max(start, BREAKOUT_LOOKBACK)
        while i < len(df) - RETEST_BARS - 2:
            close = df["Close"].iloc[i]
            open_ = df["Open"].iloc[i]

            # candle closes BELOW support (open was above or at it)
            if close < S and open_ >= S * (1 - tol):
                breakout_bar  = i
                breakout_low  = df["Low"].iloc[i]

                retested  = False
                retest_bar = None
                for j in range(breakout_bar + 1, breakout_bar + RETEST_BARS + 1):
                    if j >= len(df):
                        break
                    if df["High"].iloc[j] >= S * (1 - tol):
                        retested   = True
                        retest_bar = j
                        break

                if not retested:
                    i += 1
                    continue

                entry_price = breakout_low
                stop_price  = max(df["High"].iloc[retest_bar], S) * (1 + tol)
                risk        = stop_price - entry_price
                if risk <= 0:
                    i += 1
                    continue
                tp_price = entry_price - RR_RATIO * risk

                entry_bar = None
                for k in range(retest_bar + 1, retest_bar + RETEST_BARS + 5):
                    if k >= len(df):
                        break
                    if df["Low"].iloc[k] <= entry_price:
                        entry_bar = k
                        break

                if entry_bar is None:
                    i += 1
                    continue

                outcome = None
                exit_bar = None
                exit_price = None
                for m in range(entry_bar + 1, len(df)):
                    bar_high = df["High"].iloc[m]
                    bar_low  = df["Low"].iloc[m]
                    if bar_high >= stop_price:
                        outcome    = "loss"
                        exit_bar   = m
                        exit_price = stop_price
                        break
                    if bar_low <= tp_price:
                        outcome    = "win"
                        exit_bar   = m
                        exit_price = tp_price
                        break

                if outcome is None:
                    i = breakout_bar + 1
                    continue

                trades.append({
                    "level":         S,
                    "direction":     "short",
                    "breakout_bar":  breakout_bar,
                    "breakout_low":  breakout_low,
                    "retest_bar":    retest_bar,
                    "entry_bar":     entry_bar,
                    "entry_price":   entry_price,
                    "stop_price":    stop_price,
                    "tp_price":      tp_price,
                    "risk_pips":     risk,
                    "exit_bar":      exit_bar,
                    "exit_price":    exit_price,
                    "outcome":       outcome,
                })

                i = exit_bar + 1
                continue

            i += 1

    return trades


# ──────────────────────────────────────────────
# CHART: show last N setups on one symbol
# ──────────────────────────────────────────────
def plot_symbol_chart(name: str, df: pd.DataFrame, levels: list, trades: list,
                      n_trades: int = 6, out_path: str = None):
    if not trades:
        return

    df = df.reset_index(drop=True)
    recent = trades[-n_trades:]
    if not recent:
        return

    first_bar = recent[0]["breakout_bar"] - 40
    last_bar  = recent[-1]["exit_bar"]    + 20
    first_bar = max(0, first_bar)
    last_bar  = min(len(df) - 1, last_bar)

    sub = df.iloc[first_bar: last_bar + 1].copy()
    sub_idx = np.arange(len(sub))

    fig, ax = plt.subplots(figsize=(18, 8))
    fig.patch.set_facecolor("#0d0d0d")
    ax.set_facecolor("#0d0d0d")

    # ── candlestick bars
    for k, (_, row) in enumerate(sub.iterrows()):
        color = "#26a69a" if row["Close"] >= row["Open"] else "#ef5350"
        ax.plot([k, k], [row["Low"], row["High"]], color=color, linewidth=0.8)
        ax.add_patch(mpatches.Rectangle(
            (k - 0.3, min(row["Open"], row["Close"])),
            0.6, abs(row["Close"] - row["Open"]),
            color=color, zorder=3
        ))

    # ── S/R levels visible in window
    price_range = (sub["Low"].min(), sub["High"].max())
    for lvl in levels:
        p = lvl["price"]
        if price_range[0] * 0.998 <= p <= price_range[1] * 1.002:
            col = "#ffeb3b" if lvl["type"] == "resistance" else "#03a9f4"
            ax.axhline(p, color=col, linewidth=0.7, linestyle="--", alpha=0.6)

    # ── trade annotations
    for t in recent:
        ob = t["breakout_bar"] - first_bar
        eb = t["entry_bar"]    - first_bar
        xb = t["exit_bar"]     - first_bar
        if ob < 0 or xb >= len(sub):
            continue

        color = "#26a69a" if t["outcome"] == "win" else "#ef5350"

        # entry / stop / TP lines
        ax.hlines(t["entry_price"], ob, xb, colors="#ffffff", linewidth=1.0, linestyles="-")
        ax.hlines(t["stop_price"],  ob, xb, colors="#ef5350", linewidth=0.8, linestyles=":")
        ax.hlines(t["tp_price"],    ob, xb, colors="#26a69a", linewidth=0.8, linestyles=":")

        # shaded trade zone
        ax.fill_between(range(eb, xb + 1),
                        t["stop_price"], t["tp_price"],
                        alpha=0.08, color=color)

        # outcome marker
        ax.scatter(xb, t["exit_price"],
                   color=color, s=120, zorder=5,
                   marker="*" if t["outcome"] == "win" else "X")

        # label
        lbl = "W" if t["outcome"] == "win" else "L"
        ax.annotate(lbl, (xb, t["exit_price"]),
                    textcoords="offset points", xytext=(6, 0),
                    color=color, fontsize=9, fontweight="bold")

    ax.set_title(f"{name} — 15-min  |  last {len(recent)} setups shown",
                 color="white", fontsize=13, pad=10)
    ax.tick_params(colors="gray")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333333")

    # legend
    handles = [
        mpatches.Patch(color="#ffeb3b", label="Resistance level"),
        mpatches.Patch(color="#03a9f4", label="Support level"),
        mpatches.Patch(color="#26a69a", label="Win (TP hit)"),
        mpatches.Patch(color="#ef5350", label="Loss (SL hit)"),
    ]
    ax.legend(handles=handles, loc="upper left", framealpha=0.3, fontsize=9)

    plt.tight_layout()
    path = out_path or f"/Users/antoniborys/Downloads/breakout/{name.replace('/', '_').replace(' ', '_')}_chart.png"
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"  Chart saved → {path}")


# ──────────────────────────────────────────────
# SUMMARY CHART
# ──────────────────────────────────────────────
def plot_summary(results: dict, out_path: str = "/Users/antoniborys/Downloads/breakout/summary.png"):
    names   = list(results.keys())
    wins    = [results[n]["wins"]   for n in names]
    losses  = [results[n]["losses"] for n in names]
    totals  = [results[n]["total"]  for n in names]
    wr      = [results[n]["win_rate"] for n in names]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    fig.patch.set_facecolor("#0d0d0d")
    for ax in (ax1, ax2):
        ax.set_facecolor("#111111")
        ax.tick_params(colors="gray")
        for sp in ax.spines.values():
            sp.set_edgecolor("#333")

    x = np.arange(len(names))
    w = 0.35
    ax1.bar(x - w/2, wins,   w, label="Wins",   color="#26a69a")
    ax1.bar(x + w/2, losses, w, label="Losses", color="#ef5350")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=30, ha="right", color="white", fontsize=9)
    ax1.set_title("Wins vs Losses per Instrument", color="white")
    ax1.legend(framealpha=0.3)
    for i, (wn, ln, tot) in enumerate(zip(wins, losses, totals)):
        ax1.text(i, max(wn, ln) + 0.3, f"n={tot}", ha="center", color="gray", fontsize=8)

    colors = ["#26a69a" if r >= 0.5 else "#ef5350" for r in wr]
    bars = ax2.bar(x, [r * 100 for r in wr], color=colors)
    ax2.axhline(50, color="white", linewidth=0.8, linestyle="--", alpha=0.5, label="50% breakeven")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=30, ha="right", color="white", fontsize=9)
    ax2.set_ylabel("Win Rate %", color="gray")
    ax2.set_title("Win Rate @ 1:1 R:R", color="white")
    ax2.set_ylim(0, 100)
    ax2.legend(framealpha=0.3)
    for bar, r in zip(bars, wr):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                 f"{r*100:.0f}%", ha="center", va="bottom", color="white", fontsize=10, fontweight="bold")

    overall_wr = sum(wins) / max(sum(totals), 1) * 100
    total_t    = sum(totals)
    fig.suptitle(
        f"Breakout Strategy Backtest  |  {total_t} trades  |  Overall win rate: {overall_wr:.1f}%  |  1:1 R:R",
        color="white", fontsize=13, y=1.01
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"\nSummary chart saved → {out_path}")


# ──────────────────────────────────────────────
# EQUITY CURVE
# ──────────────────────────────────────────────
def plot_equity(all_trades: list, out_path: str = "/Users/antoniborys/Downloads/breakout/equity_curve.png"):
    if not all_trades:
        return
    pnl = [1 if t["outcome"] == "win" else -1 for t in all_trades]
    cumulative = np.cumsum(pnl)

    fig, ax = plt.subplots(figsize=(14, 5))
    fig.patch.set_facecolor("#0d0d0d")
    ax.set_facecolor("#111111")

    color = "#26a69a" if cumulative[-1] >= 0 else "#ef5350"
    ax.plot(cumulative, color=color, linewidth=1.5)
    ax.fill_between(range(len(cumulative)), 0, cumulative,
                    where=(cumulative >= 0), alpha=0.15, color="#26a69a")
    ax.fill_between(range(len(cumulative)), 0, cumulative,
                    where=(cumulative < 0),  alpha=0.15, color="#ef5350")
    ax.axhline(0, color="white", linewidth=0.6, linestyle="--", alpha=0.4)

    ax.set_title("Cumulative P&L (in R — 1 unit = 1× risk)", color="white", fontsize=12)
    ax.set_xlabel("Trade #", color="gray")
    ax.set_ylabel("Cumulative R", color="gray")
    ax.tick_params(colors="gray")
    for sp in ax.spines.values():
        sp.set_edgecolor("#333")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"Equity curve saved → {out_path}")


# ──────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────
def main():
    results   = {}
    all_trades = []

    print("=" * 60)
    print("  BREAKOUT STRATEGY BACKTESTER — 15-min charts")
    print("=" * 60)

    for name, ticker in SYMBOLS.items():
        print(f"\n[{name}]  downloading {ticker} …")
        try:
            df = fetch_data(ticker, period="60d", interval="15m")
        except Exception as e:
            print(f"  ✗ Download failed: {e}")
            continue

        if len(df) < BREAKOUT_LOOKBACK + 50:
            print(f"  ✗ Not enough data ({len(df)} bars)")
            continue

        print(f"  {len(df)} bars from {df.index[0]} to {df.index[-1]}")

        swing_highs, swing_lows = find_swings(df)
        levels = build_levels(df, swing_highs, swing_lows)
        print(f"  Found {len(levels)} S/R levels "
              f"({sum(1 for l in levels if l['type']=='resistance')} res, "
              f"{sum(1 for l in levels if l['type']=='support')} sup)")

        long_trades  = scan_setups(df, levels)
        short_trades = scan_short_setups(df, levels)
        for t in long_trades:
            t["direction"] = "long"
        trades = long_trades + short_trades
        trades.sort(key=lambda t: t["entry_bar"])

        if not trades:
            print("  No valid setups found.")
            results[name] = {"wins": 0, "losses": 0, "total": 0, "win_rate": 0}
            continue

        wins   = sum(1 for t in trades if t["outcome"] == "win")
        losses = sum(1 for t in trades if t["outcome"] == "loss")
        total  = len(trades)
        wr     = wins / total if total else 0

        results[name] = {
            "wins":     wins,
            "losses":   losses,
            "total":    total,
            "win_rate": wr,
        }
        all_trades.extend(trades)

        print(f"  Setups: {total}  |  Wins: {wins}  |  Losses: {losses}  |  WR: {wr*100:.1f}%")

        plot_symbol_chart(name, df, levels, trades)

    # ── summary stats
    print("\n" + "=" * 60)
    print("  OVERALL RESULTS")
    print("=" * 60)
    total_all = sum(r["total"] for r in results.values())
    wins_all  = sum(r["wins"]  for r in results.values())
    if total_all:
        overall_wr = wins_all / total_all
        print(f"  Total trades : {total_all}")
        print(f"  Total wins   : {wins_all}")
        print(f"  Total losses : {total_all - wins_all}")
        print(f"  Win rate     : {overall_wr*100:.1f}%")
        print(f"  Net R        : {2 * wins_all - total_all:+d}  (at 1:1 R:R)")
        print(f"\n  {'Symbol':<12} {'Trades':>7} {'Wins':>6} {'Losses':>7} {'WR':>7}")
        print("  " + "-" * 45)
        for n, r in results.items():
            print(f"  {n:<12} {r['total']:>7} {r['wins']:>6} {r['losses']:>7} {r['win_rate']*100:>6.1f}%")

    plot_summary(results)
    plot_equity(all_trades)
    print("\nDone. Open the PNG files in Downloads/breakout/")


if __name__ == "__main__":
    main()

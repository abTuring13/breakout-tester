# Breakout Strategy Backtester

Automated backtest of the S/R breakout → retest → entry strategy on 15-minute forex and index charts.

---

## What the strategy does

1. **Find resistance** — a price level the market has bounced off at least twice
2. **Wait for breakout** — a 15-min candle *closes* above that resistance
3. **Wait for retest** — the next candle(s) pull back down to the broken level
4. **Enter long** — place a buy-stop at the high of the breakout candle; entry triggers when price pushes back above it
5. **Stop-loss** — below the wick of the retest candle (back inside the old range)
6. **Take-profit** — 1:1 risk-to-reward (risk 25 pips → target 25 pips)

Short setups mirror this logic at support levels.

---

## Results (60 days, 15-min, 8 instruments)

| Instrument | Trades | Wins | Losses | Win Rate |
|------------|--------|------|--------|----------|
| USD/JPY    | 48     | 33   | 15     | **68.8%** |
| GBP/USD    | 47     | 31   | 16     | **66.0%** |
| EUR/USD    | 39     | 24   | 15     | **61.5%** |
| NASDAQ     | 32     | 20   | 12     | **62.5%** |
| AUD/USD    | 92     | 55   | 37     | **59.8%** |
| Gold       | 243    | 127  | 116    | 52.3%    |
| DAX        | 52     | 25   | 27     | 48.1%    |
| S&P 500    | 35     | 15   | 20     | 42.9%    |
| **TOTAL**  | **588**| **330** | **258** | **56.1%** |

**Net P&L at 1:1 R:R: +72R** — the equity curve never went negative.

---

## How to run

```bash
pip install yfinance pandas numpy matplotlib mplfinance scipy
python3 backtest.py
```

Output files written to the same folder:
- `summary.png` — wins/losses bar chart + win rate per instrument
- `equity_curve.png` — cumulative P&L in R across all 588 trades
- `<SYMBOL>_chart.png` — candlestick chart with S/R levels and last 6 trade setups annotated

---

## Code walkthrough — every step

### 1. Configuration (`CONFIG` block)

```python
SYMBOLS          # dict of display name → yfinance ticker
SWING_LOOKBACK   # bars each side to confirm a pivot high/low (default 7)
LEVEL_TOLERANCE  # how close price must be to a level to count as a "touch" (0.08%)
MIN_TOUCHES      # minimum touches to qualify a level as valid S/R (default 2)
RETEST_BARS      # max candles after breakout to wait for the retest (default 5)
BREAKOUT_LOOKBACK# bars of history required before scanning for setups (default 80)
RR_RATIO         # risk-to-reward multiplier for take-profit (default 1.0 = 1:1)
```

Change `RR_RATIO = 2.0` to test a 1:2 setup, or raise `MIN_TOUCHES = 3` for stricter levels.

---

### 2. Data download — `fetch_data()`

```python
df = yf.download(ticker, period="60d", interval="15m")
```

Uses **yfinance** to pull the last 60 days of 15-minute OHLC bars. Forex pairs use Yahoo tickers like `EURUSD=X`; indices use ETF proxies (`SPY` for S&P 500, `QQQ` for NASDAQ, `EWG` as a DAX proxy).

---

### 3. Swing high / low detection — `find_swings()`

A **swing high** at bar `i` means `High[i]` is the highest value in the window `[i-N, i+N]` — i.e. it is a local peak with N bars of confirmation on each side.  
A **swing low** is the mirror: `Low[i]` is the lowest in that window.

```python
SWING_LOOKBACK = 7  # 7 bars each side → ~1h45m of confirmation on 15-min chart
```

This is the foundation: every S/R level comes from a confirmed swing pivot.

---

### 4. S/R level building — `build_levels()`

**Step 4a — Collect all pivots**  
Every swing high becomes a resistance candidate; every swing low becomes a support candidate. Each candidate carries: price, bar index, type.

**Step 4b — Cluster nearby pivots**  
Sort candidates by price. Walk through them: if two prices are within `LEVEL_TOLERANCE` (0.08%) of each other, merge them into one cluster.

**Step 4c — Filter by touch count**  
Only keep clusters with `MIN_TOUCHES` or more pivots. Each cluster becomes one level:
- `price` = average of all pivots in the cluster
- `type` = majority vote (resistance if more highs than lows, else support)
- `formed_at` = bar index of the earliest pivot
- `last_touch` = bar index of the most recent pivot

---

### 5. Long (buy) setup scanner — `scan_setups()`

Iterates over every **resistance** level and scans forward bar by bar:

**Breakout detection**  
```
candle closes above R  AND  candle opened at or below R
```
This ensures the candle body crosses the level — not just a wick poke.

**Retest detection**  
Within the next `RETEST_BARS` candles, at least one candle's low must dip back into the zone (≤ R × 1.008). If no retest arrives in time, skip and keep scanning.

**Entry trigger**  
After the retest bar, scan forward again: entry fires when any candle's high reaches or exceeds `breakout_high` (buy-stop logic). If price never comes back up, the setup is abandoned.

**Trade simulation**  
Once entry triggers, walk candle by candle:
- If `Low ≤ stop_price` → **loss**, exit at stop
- If `High ≥ tp_price` → **win**, exit at TP

Stop is placed below the retest candle's wick (or below R, whichever is lower).  
TP is `entry + RR_RATIO × risk`.

After each completed trade the scanner jumps to `exit_bar + 1` to avoid overlapping trades on the same level.

---

### 6. Short (sell) setup scanner — `scan_short_setups()`

Exact mirror of step 5 for **support** levels:
- Breakout: candle closes *below* support
- Retest: candle high touches back up into the zone
- Entry: sell-stop at breakout candle *low*
- Stop: above retest candle wick
- TP: `entry - RR_RATIO × risk`

---

### 7. Chart generation — `plot_symbol_chart()`

For each instrument, draws the last N setups on a dark-theme candlestick chart:
- **Yellow dashed lines** — resistance levels
- **Blue dashed lines** — support levels
- **White horizontal line** — entry price
- **Red dotted line** — stop-loss
- **Green dotted line** — take-profit
- **Shaded zone** — risk-to-reward range for each trade
- **★ marker** — winning exit; **✕ marker** — losing exit

---

### 8. Summary & equity charts — `plot_summary()` / `plot_equity()`

`plot_summary()` — side-by-side bar charts: absolute wins/losses and win-rate % per instrument, with the 50% breakeven line drawn.

`plot_equity()` — plots cumulative P&L in **R** (each unit = 1× your risk amount) across all trades in chronological order. A strategy that never goes negative and ends higher has a consistent edge.

---

## Dependencies

| Package | Purpose |
|---------|---------|
| `yfinance` | Download historical OHLC data from Yahoo Finance |
| `pandas` | DataFrame manipulation |
| `numpy` | Numerical calculations |
| `matplotlib` | All charts and plots |
| `mplfinance` | Imported but charts use raw matplotlib for full control |
| `scipy` | Available for future signal processing extensions |

---

## Limitations & next steps

- **No session filter** — the strategy description mentions London Open as the best time. Adding a time-of-day filter (e.g. 07:00–10:00 UTC) would likely improve the forex win rates further.
- **yfinance 15-min limit** — Yahoo provides ~60 days of 15-min data. For longer history, integrate a paid data provider (e.g. Polygon.io, OANDA API).
- **No spread/commission** — results are gross. Subtract ~1–2 pips per trade for realistic net figures.
- **S&P 500 / DAX proxies** — SPY and EWG are ETF proxies, not the actual index futures. Results may differ on ES/NQ/DAX futures data.
- **Parametrise and optimise** — `SWING_LOOKBACK`, `LEVEL_TOLERANCE`, and `RETEST_BARS` are all tunable. Grid-search them on a validation set (not the same data used for discovery).

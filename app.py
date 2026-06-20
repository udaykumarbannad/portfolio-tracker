import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

from utils.data_fetcher import fetch_stock_data, extract_fundamentals
from models.dcf import run_dcf_monte_carlo
from models.monte_carlo import simulate_price_paths
from models.binomial import binomial_price_tree

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Stock Valuation & Prediction",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .big-number { font-size: 2rem; font-weight: 700; }
    .verdict-box { padding: 1rem 1.5rem; border-radius: 8px; margin-bottom: 1rem; font-size: 1.1rem; font-weight: 600; }
    .bull  { background:#0d3b1e; border-left:4px solid #00cc66; color:#00ff88; }
    .bear  { background:#3b0d0d; border-left:4px solid #cc0000; color:#ff5555; }
    .fair  { background:#2b2b00; border-left:4px solid #ccaa00; color:#ffdd44; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("📈 Stock Analyser")

    ticker_input = st.text_input("Ticker Symbol", value="AAPL",
                                  help="NYSE / NASDAQ ticker, e.g. AAPL, MSFT, TSLA, RELIANCE.NS")

    st.subheader("⏱ Prediction Horizon")
    horizon_days = st.select_slider("Trading Days", options=[30, 90, 180, 252, 365], value=252,
                                     help="252 ≈ 1 trading year")

    st.subheader("🎲 Simulations")
    n_sims = st.select_slider("Monte Carlo Paths", options=[1_000, 5_000, 10_000, 50_000], value=10_000)

    st.subheader("💰 DCF Assumptions")
    st.caption("Leave FCF at 0 to auto-fetch from Yahoo Finance.")
    custom_fcf_m = st.number_input("Free Cash Flow ($M)", value=0.0, step=100.0,
                                    help="In millions — set to 0 to auto-detect")
    growth_rate = st.slider("Revenue / FCF Growth Rate (%)", -20, 80, 12) / 100
    terminal_growth = st.slider("Terminal Growth Rate (%)", 0, 5, 3) / 100
    wacc = st.slider("Discount Rate / WACC (%)", 5, 25, 10) / 100
    growth_uncertainty = st.slider("Growth Uncertainty ± (%)", 1, 20, 5) / 100
    proj_years = st.slider("Projection Years", 5, 15, 10)

    st.subheader("🌲 Binomial Tree")
    bin_steps = st.slider("Steps", 10, 104, 52, help="52 = weekly steps for 1 year")

    st.subheader("📊 Market Rates")
    risk_free = st.slider("Risk-Free Rate (%)", 1, 8, 4) / 100

    run_btn = st.button("🚀 Analyse", type="primary", use_container_width=True)

# ── Helpers ────────────────────────────────────────────────────────────────────

def fmt(val, prefix="$", pct=False, decimals=2):
    if val is None:
        return "N/A"
    if pct:
        return f"{val * 100:.{decimals}f}%"
    return f"{prefix}{val:,.{decimals}f}"


def pct_delta(new, base):
    if base == 0:
        return 0.0
    return (new / base - 1) * 100


def valuation_verdict(margin_pct: float):
    if margin_pct > 20:
        return "bull", f"UNDERVALUED  ↓ {abs(margin_pct):.1f}% below intrinsic value"
    if margin_pct > 5:
        return "bull", f"SLIGHTLY UNDERVALUED  ↓ {abs(margin_pct):.1f}% below intrinsic value"
    if margin_pct < -20:
        return "bear", f"OVERVALUED  ↑ {abs(margin_pct):.1f}% above intrinsic value"
    if margin_pct < -5:
        return "bear", f"SLIGHTLY OVERVALUED  ↑ {abs(margin_pct):.1f}% above intrinsic value"
    return "fair", f"FAIRLY VALUED  ≈ {abs(margin_pct):.1f}% from intrinsic value"


def direction_verdict(prob_up: float, horizon_days: int):
    horizon_str = f"{horizon_days}d"
    if prob_up > 0.62:
        return "bull", f"BULLISH  {prob_up*100:.1f}% probability price rises over {horizon_str}"
    if prob_up > 0.52:
        return "bull", f"SLIGHTLY BULLISH  {prob_up*100:.1f}% probability of gain over {horizon_str}"
    if prob_up > 0.45:
        return "fair", f"NEUTRAL  {prob_up*100:.1f}% up / {(1-prob_up)*100:.1f}% down over {horizon_str}"
    return "bear", f"BEARISH  Only {prob_up*100:.1f}% probability of price rise over {horizon_str}"


def verdict_html(css_class: str, text: str) -> str:
    return f'<div class="verdict-box {css_class}">{text}</div>'


def dark_fig():
    return dict(template="plotly_dark", paper_bgcolor="#0e1117", plot_bgcolor="#0e1117")


# ── Main UI ────────────────────────────────────────────────────────────────────

st.title("📈 Stock Valuation & Price Prediction")
st.caption("Monte Carlo Simulation  ·  Binomial Tree (CRR)  ·  Discounted Cash Flow")

if not run_btn and "result" not in st.session_state:
    st.info("Enter a ticker in the sidebar and click **Analyse** to begin.")
    col1, col2, col3 = st.columns(3)
    col1.markdown("### 💰 DCF + Monte Carlo\nEstimates intrinsic value range and flags over/undervaluation.")
    col2.markdown("### 🎲 GBM Simulation\nSimulates 10 000+ future price paths; shows probability distribution.")
    col3.markdown("### 🌲 Binomial Tree\nCRR step-by-step model with risk-neutral up/down probabilities.")
    st.stop()

if run_btn:
    st.session_state.ticker = ticker_input.strip().upper()
    st.session_state.params = dict(
        custom_fcf_m=custom_fcf_m,
        growth_rate=growth_rate,
        terminal_growth=terminal_growth,
        wacc=wacc,
        growth_uncertainty=growth_uncertainty,
        proj_years=proj_years,
        n_sims=n_sims,
        horizon_days=horizon_days,
        bin_steps=bin_steps,
        risk_free=risk_free,
    )
    # Clear cached result so we re-run
    st.session_state.pop("result", None)

ticker = st.session_state.get("ticker", ticker_input.strip().upper())
p = st.session_state.get("params", dict(
    custom_fcf_m=custom_fcf_m,
    growth_rate=growth_rate,
    terminal_growth=terminal_growth,
    wacc=wacc,
    growth_uncertainty=growth_uncertainty,
    proj_years=proj_years,
    n_sims=n_sims,
    horizon_days=horizon_days,
    bin_steps=bin_steps,
    risk_free=risk_free,
))

# ── Fetch & Compute (cached in session) ───────────────────────────────────────
if "result" not in st.session_state:
    with st.spinner(f"Fetching data for **{ticker}** …"):
        try:
            raw = fetch_stock_data(ticker)
            fund = extract_fundamentals(raw)
        except Exception as exc:
            st.error(f"Data fetch failed: {exc}")
            st.stop()

    cur = fund["current_price"]
    vol = fund["annual_volatility"]
    mu = fund["annual_return"]
    shares = fund["shares_outstanding"]

    # Resolve FCF
    fcf = (p["custom_fcf_m"] * 1e6) if p["custom_fcf_m"] != 0 else fund["free_cash_flow"]

    with st.spinner("Running Monte Carlo & Binomial models …"):
        mc = simulate_price_paths(
            current_price=cur,
            annual_return=mu,
            annual_volatility=vol,
            days=p["horizon_days"],
            n_simulations=p["n_sims"],
            risk_free_rate=p["risk_free"],
        )
        bt = binomial_price_tree(
            current_price=cur,
            annual_volatility=vol,
            risk_free_rate=p["risk_free"],
            steps=p["bin_steps"],
            time_horizon=p["horizon_days"] / 252,
        )

    dcf = None
    if fcf and shares and fcf > 0:
        with st.spinner("Running DCF Monte Carlo …"):
            dcf = run_dcf_monte_carlo(
                free_cash_flow=fcf,
                growth_rate=p["growth_rate"],
                terminal_growth_rate=p["terminal_growth"],
                discount_rate=p["wacc"],
                shares_outstanding=shares,
                projection_years=p["proj_years"],
                n_simulations=p["n_sims"],
                growth_std=p["growth_uncertainty"],
            )

    st.session_state.result = dict(raw=raw, fund=fund, mc=mc, bt=bt, dcf=dcf, fcf=fcf)

res = st.session_state.result
raw, fund, mc, bt, dcf = res["raw"], res["fund"], res["mc"], res["bt"], res["dcf"]
cur = fund["current_price"]
info = raw["info"]

# ── Header row ────────────────────────────────────────────────────────────────
company = info.get("longName", ticker)
sector = info.get("sector", "")
industry = info.get("industry", "")

hcol1, hcol2, hcol3, hcol4 = st.columns([3, 1, 1, 1])
hcol1.markdown(f"## {company}  `{ticker}`")
hcol1.caption(f"{sector}  ·  {industry}" if sector else "")
hcol2.metric("Price", fmt(cur))
day_chg = info.get("regularMarketChangePercent")
hcol3.metric("Today", f"{day_chg:.2f}%" if day_chg else "N/A",
             delta=f"{day_chg:.2f}%" if day_chg else None)
hcol4.metric("Volatility (ann.)", f"{fund['annual_volatility']*100:.1f}%")

st.divider()

# ── Tabs ───────────────────────────────────────────────────────────────────────
tab_fund, tab_dcf, tab_mc, tab_bt, tab_sum = st.tabs([
    "📊 Fundamentals",
    "💰 DCF Valuation",
    "🎲 Monte Carlo",
    "🌲 Binomial Tree",
    "📋 Summary",
])

# ════════════════════════════════════════════════════════════════════
# TAB 1 — Fundamentals
# ════════════════════════════════════════════════════════════════════
with tab_fund:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("P/E (trailing)", fmt(fund["pe_ratio"], prefix="", decimals=1))
    c1.metric("P/B", fmt(fund["pb_ratio"], prefix="", decimals=2))
    c2.metric("P/S", fmt(fund["ps_ratio"], prefix="", decimals=2))
    c2.metric("EV/EBITDA", fmt(fund["ev_ebitda"], prefix="", decimals=1))
    c3.metric("Revenue Growth", fmt(fund["revenue_growth"], prefix="", pct=True))
    c3.metric("Profit Margin", fmt(fund["profit_margin"], prefix="", pct=True))
    c4.metric("Beta", fmt(fund["beta"], prefix="", decimals=2))
    c4.metric("ROE", fmt(fund["roe"], prefix="", pct=True))

    st.divider()

    # Candlestick price chart
    hist = raw["history"].copy()
    hist["MA50"] = hist["Close"].rolling(50).mean()
    hist["MA200"] = hist["Close"].rolling(200).mean()

    fig_price = go.Figure()
    fig_price.add_trace(go.Candlestick(
        x=hist.index, open=hist["Open"], high=hist["High"],
        low=hist["Low"], close=hist["Close"], name="OHLC",
    ))
    fig_price.add_trace(go.Scatter(x=hist.index, y=hist["MA50"],
                                    name="MA 50", line=dict(color="orange", width=1.2)))
    fig_price.add_trace(go.Scatter(x=hist.index, y=hist["MA200"],
                                    name="MA 200", line=dict(color="#ff5555", width=1.2)))
    fig_price.update_layout(
        title=f"{ticker} — 2-Year Price History",
        xaxis_title="Date", yaxis_title="Price ($)",
        height=420, xaxis_rangeslider_visible=False,
        **dark_fig(),
    )
    st.plotly_chart(fig_price, use_container_width=True)

    # Returns distribution + risk metrics side-by-side
    rc1, rc2 = st.columns(2)
    with rc1:
        dr = fund["daily_returns"] * 100
        fig_ret = px.histogram(x=dr, nbins=80, title="Daily Returns Distribution (%)",
                               labels={"x": "Daily Return (%)"}, color_discrete_sequence=["#4da6ff"])
        fig_ret.update_layout(showlegend=False, height=280, **dark_fig())
        st.plotly_chart(fig_ret, use_container_width=True)

    with rc2:
        st.subheader("Risk Metrics")
        ann_ret = fund["annual_return"]
        ann_vol = fund["annual_volatility"]
        sharpe = (ann_ret - p["risk_free"]) / ann_vol if ann_vol else 0.0
        var95 = float(np.percentile(fund["daily_returns"], 5)) * 100
        st.metric("Annual Return (hist.)", f"{ann_ret*100:.1f}%")
        st.metric("Annual Volatility", f"{ann_vol*100:.1f}%")
        st.metric("Sharpe Ratio", f"{sharpe:.2f}")
        st.metric("Daily VaR (95%)", f"{var95:.2f}%")

# ════════════════════════════════════════════════════════════════════
# TAB 2 — DCF Valuation
# ════════════════════════════════════════════════════════════════════
with tab_dcf:
    st.subheader("Discounted Cash Flow — Monte Carlo Valuation")

    if dcf is None:
        if res["fcf"] is None or res["fcf"] == 0:
            st.warning(
                "Free Cash Flow could not be fetched automatically for this ticker.  \n"
                "Enter a value in **Free Cash Flow ($M)** in the sidebar and click Analyse again."
            )
        elif res["fcf"] < 0:
            st.warning(
                f"FCF is negative (${res['fcf']/1e6:,.0f}M). "
                "DCF is not meaningful for companies with negative cash flow.  \n"
                "Override the FCF in the sidebar with a forward estimate to proceed."
            )
        st.stop()

    mean_iv = dcf["mean"]
    margin = pct_delta(mean_iv, cur)

    v1, v2, v3, v4 = st.columns(4)
    v1.metric("Intrinsic Value (mean)", fmt(mean_iv))
    v2.metric("Intrinsic Value (median)", fmt(dcf["median"]))
    v3.metric("Margin of Safety", f"{margin:.1f}%")
    v4.metric("Std Dev of IV", fmt(dcf["std"]))

    css, txt = valuation_verdict(margin)
    st.markdown(verdict_html(css, txt), unsafe_allow_html=True)

    # Distribution histogram
    dist = dcf["distribution"]
    fig_dcf = go.Figure()
    fig_dcf.add_trace(go.Histogram(
        x=dist, nbinsx=100, name="Simulated IV",
        marker_color="#4da6ff", opacity=0.75,
    ))
    fig_dcf.add_vrect(x0=dcf["p25"], x1=dcf["p75"],
                      fillcolor="#4da6ff", opacity=0.12, line_width=0,
                      annotation_text="IQR", annotation_position="top left")
    fig_dcf.add_vline(x=cur, line_color="#ff5555", line_width=2,
                      annotation_text=f"Market ${cur:.2f}", annotation_position="top right")
    fig_dcf.add_vline(x=mean_iv, line_color="#00ff88", line_width=2,
                      annotation_text=f"Mean IV ${mean_iv:.2f}", annotation_position="top left")
    fig_dcf.update_layout(
        title=f"Intrinsic Value Distribution — {p['n_sims']:,} Monte Carlo Runs",
        xaxis_title="Intrinsic Value per Share ($)", yaxis_title="Frequency",
        height=380, **dark_fig(),
    )
    st.plotly_chart(fig_dcf, use_container_width=True)

    # Summary table
    rows = [
        ("Bear case (5th %ile)",    dcf["p5"]),
        ("Below avg (10th %ile)",   dcf["p10"]),
        ("Lower bound (25th %ile)", dcf["p25"]),
        ("Median",                  dcf["median"]),
        ("Mean",                    dcf["mean"]),
        ("Upper bound (75th %ile)", dcf["p75"]),
        ("Above avg (90th %ile)",   dcf["p90"]),
        ("Bull case (95th %ile)",   dcf["p95"]),
        ("Current Market Price",    cur),
    ]
    df_dcf = pd.DataFrame(rows, columns=["Scenario", "Price"])
    df_dcf["vs. Current"] = df_dcf["Price"].apply(lambda x: f"{pct_delta(x, cur):+.1f}%")
    df_dcf["Price"] = df_dcf["Price"].apply(lambda x: f"${x:.2f}")
    st.dataframe(df_dcf, use_container_width=True, hide_index=True)

# ════════════════════════════════════════════════════════════════════
# TAB 3 — Monte Carlo GBM
# ════════════════════════════════════════════════════════════════════
with tab_mc:
    st.subheader(f"Monte Carlo Price Simulation — {p['horizon_days']} Trading Days")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Expected Price", fmt(mc["mean_final"]),
              delta=f"{pct_delta(mc['mean_final'], cur):+.1f}%")
    m2.metric("Prob. Price Rises", f"{mc['prob_above_current']*100:.1f}%")
    m3.metric("Prob. ≥ +10%", f"{mc['prob_gain_10pct']*100:.1f}%")
    m4.metric("Prob. ≤ −10%", f"{mc['prob_loss_10pct']*100:.1f}%")

    css, txt = direction_verdict(mc["prob_above_current"], p["horizon_days"])
    st.markdown(verdict_html(css, txt), unsafe_allow_html=True)

    # Price paths chart
    paths = mc["paths"]
    x_ax = list(range(p["horizon_days"] + 1))
    fig_paths = go.Figure()

    # Show up to 300 faint individual paths
    n_show = min(300, p["n_sims"])
    step = max(1, p["n_sims"] // n_show)
    for i in range(0, p["n_sims"], step):
        fig_paths.add_trace(go.Scatter(
            x=x_ax, y=paths[i].tolist(),
            mode="lines",
            line=dict(width=0.4, color="rgba(77,166,255,0.12)"),
            showlegend=False, hoverinfo="skip",
        ))

    pcts = {k: np.percentile(paths, k, axis=0) for k in [5, 25, 50, 75, 95]}
    colours = {5: "#cc4444", 25: "#ff8844", 50: "#ffffff", 75: "#44cc88", 95: "#44ff44"}
    labels  = {5: "5th %ile (bear)", 25: "25th %ile", 50: "Median", 75: "75th %ile", 95: "95th %ile (bull)"}

    for k in [5, 25, 50, 75, 95]:
        fig_paths.add_trace(go.Scatter(
            x=x_ax, y=pcts[k].tolist(),
            mode="lines", name=labels[k],
            line=dict(width=1.8 if k == 50 else 1.2, color=colours[k]),
        ))

    fig_paths.add_hline(y=cur, line_color="#ffdd00", line_width=1.5,
                        annotation_text=f"Current ${cur:.2f}", annotation_position="bottom right")
    fig_paths.update_layout(
        title=f"{p['n_sims']:,} Simulated Price Paths (GBM) — {p['horizon_days']} Days",
        xaxis_title="Trading Day", yaxis_title="Simulated Price ($)",
        height=450, legend=dict(x=0.01, y=0.99),
        **dark_fig(),
    )
    st.plotly_chart(fig_paths, use_container_width=True)

    # Final price distribution + scenario table
    fc1, fc2 = st.columns(2)
    with fc1:
        fig_fdist = go.Figure()
        fig_fdist.add_trace(go.Histogram(
            x=mc["final_prices"], nbinsx=100,
            marker_color="#4da6ff", opacity=0.75, name="Final Price",
        ))
        fig_fdist.add_vline(x=cur, line_color="#ff5555", line_width=2,
                            annotation_text=f"${cur:.2f} now")
        fig_fdist.add_vline(x=mc["mean_final"], line_color="#00ff88", line_width=2,
                            annotation_text=f"Mean ${mc['mean_final']:.2f}")
        fig_fdist.update_layout(
            title=f"Final Price Distribution (Day {p['horizon_days']})",
            xaxis_title="Price ($)", yaxis_title="Frequency",
            height=320, showlegend=False, **dark_fig(),
        )
        st.plotly_chart(fig_fdist, use_container_width=True)

    with fc2:
        rows_mc = [
            ("Bear (5th %ile)",         mc["p5"]),
            ("Below avg (25th %ile)",   mc["p25"]),
            ("Median",                  mc["median_final"]),
            ("Mean (expected)",         mc["mean_final"]),
            ("Above avg (75th %ile)",   mc["p75"]),
            ("Bull (95th %ile)",        mc["p95"]),
        ]
        df_mc = pd.DataFrame(rows_mc, columns=["Scenario", "Price"])
        df_mc["Change"] = df_mc["Price"].apply(lambda x: f"{pct_delta(x, cur):+.1f}%")
        df_mc["Price"] = df_mc["Price"].apply(lambda x: f"${x:.2f}")
        st.subheader("Scenario Prices")
        st.dataframe(df_mc, use_container_width=True, hide_index=True)

        st.subheader("Probability Table")
        prob_rows = [
            ("Price increases", f"{mc['prob_above_current']*100:.1f}%"),
            ("Gain > 10%",      f"{mc['prob_gain_10pct']*100:.1f}%"),
            ("Gain > 20%",      f"{mc['prob_gain_20pct']*100:.1f}%"),
            ("Loss > 10%",      f"{mc['prob_loss_10pct']*100:.1f}%"),
            ("Loss > 20%",      f"{mc['prob_loss_20pct']*100:.1f}%"),
        ]
        st.dataframe(pd.DataFrame(prob_rows, columns=["Outcome", "Probability"]),
                     use_container_width=True, hide_index=True)

# ════════════════════════════════════════════════════════════════════
# TAB 4 — Binomial Tree
# ════════════════════════════════════════════════════════════════════
with tab_bt:
    st.subheader("Cox-Ross-Rubinstein Binomial Tree")

    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Up Factor (u)", f"{bt['up_factor']:.4f}")
    b2.metric("Down Factor (d)", f"{bt['down_factor']:.4f}")
    b3.metric("Risk-Neutral P(↑)", f"{bt['risk_neutral_prob']*100:.2f}%")
    b4.metric("Expected Terminal Price", fmt(bt["expected_final"]),
              delta=f"{pct_delta(bt['expected_final'], cur):+.1f}%")

    b5, b6, b7, b8 = st.columns(4)
    b5.metric("Worst Case", fmt(bt["min_final"]),
              delta=f"{pct_delta(bt['min_final'], cur):+.1f}%")
    b6.metric("Best Case", fmt(bt["max_final"]),
              delta=f"{pct_delta(bt['max_final'], cur):+.1f}%")
    b7.metric("Prob. Price Rises", f"{bt['prob_above']*100:.1f}%")
    chg = pct_delta(bt["expected_final"], cur)
    b8.metric("Direction Signal", "BULLISH ↑" if chg > 0 else "BEARISH ↓",
              delta=f"{chg:+.1f}%")

    css_bt, txt_bt = direction_verdict(bt["prob_above"], p["horizon_days"])
    st.markdown(verdict_html(css_bt, txt_bt), unsafe_allow_html=True)

    # Expected price path
    ep = bt["expected_prices"]
    fig_ep = go.Figure()
    fig_ep.add_trace(go.Scatter(
        x=list(range(len(ep))), y=ep,
        mode="lines",
        line=dict(color="#4da6ff", width=2),
        name="Expected Price",
        fill="tozeroy", fillcolor="rgba(77,166,255,0.07)",
    ))
    fig_ep.add_hline(y=cur, line_color="#ffdd00", line_width=1.2,
                     annotation_text=f"Current ${cur:.2f}")
    fig_ep.update_layout(
        title=f"Expected Price Path — {bt['steps']}-Step Binomial Tree",
        xaxis_title="Step", yaxis_title="Expected Price ($)",
        height=320, **dark_fig(),
    )
    st.plotly_chart(fig_ep, use_container_width=True)

    # Terminal distribution
    fp = np.array(bt["final_prices"])
    prob = np.array(bt["final_probs"])
    colours_bt = ["#ff4444" if p_ < cur else "#00cc66" for p_ in fp]

    fig_bt_dist = go.Figure()
    fig_bt_dist.add_trace(go.Bar(
        x=fp.tolist(), y=prob.tolist(),
        marker_color=colours_bt, opacity=0.8, name="Prob.",
        width=(fp.max() - fp.min()) / (len(fp) * 1.2) if len(fp) > 1 else 5,
    ))
    fig_bt_dist.add_vline(x=cur, line_color="#ffdd00", line_width=2,
                          annotation_text=f"Current ${cur:.2f}")
    fig_bt_dist.update_layout(
        title=f"Terminal Price Distribution — {bt['steps']}-Step Tree  (red = below current, green = above)",
        xaxis_title="Terminal Price ($)", yaxis_title="Risk-Neutral Probability",
        height=360, **dark_fig(),
    )
    st.plotly_chart(fig_bt_dist, use_container_width=True)

# ════════════════════════════════════════════════════════════════════
# TAB 5 — Summary
# ════════════════════════════════════════════════════════════════════
with tab_sum:
    st.subheader(f"Combined Analysis Summary — {ticker}")

    # Valuation
    st.markdown("### Valuation (DCF)")
    if dcf:
        margin = pct_delta(dcf["mean"], cur)
        css, txt = valuation_verdict(margin)
        st.markdown(verdict_html(css, txt), unsafe_allow_html=True)
        sc1, sc2, sc3 = st.columns(3)
        sc1.metric("Intrinsic Value (mean)", fmt(dcf["mean"]))
        sc2.metric("Intrinsic Value (median)", fmt(dcf["median"]))
        sc3.metric("Margin of Safety", f"{margin:.1f}%")
    else:
        st.info("DCF analysis not available — provide FCF in the sidebar.")

    st.markdown("### Price Direction (Monte Carlo GBM)")
    css_mc, txt_mc = direction_verdict(mc["prob_above_current"], p["horizon_days"])
    st.markdown(verdict_html(css_mc, txt_mc), unsafe_allow_html=True)
    dc1, dc2, dc3, dc4 = st.columns(4)
    dc1.metric("Expected Price", fmt(mc["mean_final"]),
               delta=f"{pct_delta(mc['mean_final'], cur):+.1f}%")
    dc2.metric("Bear (5th %ile)", fmt(mc["p5"]))
    dc3.metric("Bull (95th %ile)", fmt(mc["p95"]))
    dc4.metric("Prob. Up", f"{mc['prob_above_current']*100:.1f}%")

    st.markdown("### Price Direction (Binomial Tree)")
    css_bt2, txt_bt2 = direction_verdict(bt["prob_above"], p["horizon_days"])
    st.markdown(verdict_html(css_bt2, txt_bt2), unsafe_allow_html=True)
    tb1, tb2, tb3, tb4 = st.columns(4)
    tb1.metric("Expected Terminal", fmt(bt["expected_final"]),
               delta=f"{pct_delta(bt['expected_final'], cur):+.1f}%")
    tb2.metric("Worst Case", fmt(bt["min_final"]))
    tb3.metric("Best Case", fmt(bt["max_final"]))
    tb4.metric("Prob. Up (risk-neutral)", f"{bt['prob_above']*100:.1f}%")

    # Overall signal
    st.markdown("---")
    st.markdown("### Overall Signal")

    signals = []
    if dcf:
        m = pct_delta(dcf["mean"], cur)
        signals.append("undervalued" if m > 5 else ("overvalued" if m < -5 else "neutral"))
    signals.append("bullish" if mc["prob_above_current"] > 0.52 else
                   ("bearish" if mc["prob_above_current"] < 0.48 else "neutral"))
    signals.append("bullish" if bt["prob_above"] > 0.52 else
                   ("bearish" if bt["prob_above"] < 0.48 else "neutral"))

    bull_count = sum(1 for s in signals if s in ("bullish", "undervalued"))
    bear_count = sum(1 for s in signals if s in ("bearish", "overvalued"))

    if bull_count > bear_count:
        st.markdown(verdict_html("bull",
            f"POSITIVE SIGNAL  ({bull_count}/{len(signals)} models agree) — "
            f"Models suggest the stock has upside potential."
        ), unsafe_allow_html=True)
    elif bear_count > bull_count:
        st.markdown(verdict_html("bear",
            f"NEGATIVE SIGNAL  ({bear_count}/{len(signals)} models agree) — "
            f"Models suggest caution; stock may face downside."
        ), unsafe_allow_html=True)
    else:
        st.markdown(verdict_html("fair",
            "MIXED SIGNAL — Models disagree. Exercise caution and do further research."
        ), unsafe_allow_html=True)

    st.caption(
        "⚠️ **Disclaimer**: This tool is for educational and research purposes only. "
        "Model outputs are not financial advice. Past performance does not guarantee "
        "future results. Always consult a qualified financial advisor before making "
        "investment decisions."
    )

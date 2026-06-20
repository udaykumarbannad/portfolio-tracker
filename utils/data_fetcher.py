import yfinance as yf
import numpy as np
import pandas as pd


def fetch_stock_data(ticker: str, period: str = "2y") -> dict:
    stock = yf.Ticker(ticker)
    hist = stock.history(period=period)
    if hist.empty:
        raise ValueError(f"No data found for ticker '{ticker}'. Check the symbol and try again.")
    info = stock.info
    try:
        cash_flow = stock.cash_flow
    except Exception:
        cash_flow = pd.DataFrame()
    return {"history": hist, "info": info, "cash_flow": cash_flow}


def extract_fundamentals(data: dict) -> dict:
    info = data["info"]
    hist = data["history"]

    current_price = (
        info.get("currentPrice")
        or info.get("regularMarketPrice")
        or float(hist["Close"].iloc[-1])
    )

    daily_returns = hist["Close"].pct_change().dropna()
    annual_return = float(daily_returns.mean() * 252)
    annual_volatility = float(daily_returns.std() * np.sqrt(252))

    fcf = info.get("freeCashflow") or info.get("operatingCashflow")

    # Try to pull FCF from cash flow statement if not in info
    if not fcf and not data["cash_flow"].empty:
        cf = data["cash_flow"]
        for label in ["Free Cash Flow", "FreeCashFlow"]:
            if label in cf.index:
                fcf_series = cf.loc[label].dropna()
                if not fcf_series.empty:
                    fcf = float(fcf_series.iloc[0])
                break

    return {
        "current_price": float(current_price),
        "market_cap": info.get("marketCap"),
        "shares_outstanding": info.get("sharesOutstanding"),
        "pe_ratio": info.get("trailingPE"),
        "pb_ratio": info.get("priceToBook"),
        "ps_ratio": info.get("priceToSalesTrailing12Months"),
        "ev_ebitda": info.get("enterpriseToEbitda"),
        "revenue_growth": info.get("revenueGrowth"),
        "earnings_growth": info.get("earningsGrowth"),
        "profit_margin": info.get("profitMargins"),
        "roe": info.get("returnOnEquity"),
        "free_cash_flow": fcf,
        "eps": info.get("trailingEps"),
        "forward_eps": info.get("forwardEps"),
        "beta": info.get("beta", 1.0),
        "annual_return": annual_return,
        "annual_volatility": annual_volatility,
        "daily_returns": daily_returns,
    }

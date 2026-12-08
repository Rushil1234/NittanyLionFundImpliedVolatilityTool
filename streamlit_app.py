"""
Nittany Lion Fund - Implied Volatility Tool
===========================================

A Streamlit app with two pages:

1. Implied Volatility Calculator (single stock)
   - Pulls the option chain for a ticker.
   - Solves Black-Scholes backwards for the implied volatility (IV) of the
     at-the-money option at four horizons: nearest, ~3 months, ~6 months, ~1 year.
   - Compares IV with historical (realized) volatility.
   - Runs a Monte Carlo simulation of the stock price over the next year.
   - Prints tab-separated blocks that paste straight into the fund's Excel model.

2. Portfolio Implied Volatility
   - Takes up to 12 tickers and weights.
   - Combines each stock's IV with the historical correlation matrix to get a
     portfolio-level volatility and expected dollar move.

How the file is organized (top to bottom):

    1. Constants ............ colors and tuning numbers
    2. Data access layer .... every network call lives here, and each is cached
    3. Math helpers ......... Black-Scholes price and the implied-vol solver
    4. ImpliedVolatilityAnalyzer .......... single-stock logic + display
    5. PortfolioImpliedVolatilityAnalyzer . portfolio logic + display
    6. UI ................... CSS, header, the two pages, and main()

Where the data comes from (tried in this order):

    a. Yahoo Finance, through the `yfinance` package. Free, no key.
    b. EOD Historical Data options API. Only used when an API token is supplied
       through the `EOD_API_TOKEN` Streamlit secret (or environment variable).
    c. Historical-volatility estimate. If no option prices can be found at all,
       the app says so clearly and shows realized volatility in place of IV.

Whenever a source fails, the reason is recorded and shown to the user. Nothing
is silently swallowed, so a broken data source is easy to diagnose.

The finance in one page (for readers who know markets better than Python):

    Volatility         How much a stock's return varies, quoted as an annualized
                       standard deviation. 0.25 means 25% a year.

    Historical (HV)    Volatility measured from past prices. It is a fact about
                       what already happened.

    Implied (IV)       Volatility backed out of today's option prices. An option
                       is worth more when the market expects bigger moves, so
                       its price reveals the volatility traders are pricing in.
                       It is a forecast, and it includes a risk premium.

    Why solve for it   Black-Scholes takes five inputs (stock price, strike,
                       time, interest rate, volatility) and gives a price. Four
                       inputs and the price are observable. Volatility is the
                       only unknown, so we search for the value that makes the
                       formula's price equal the market's price. It is the same
                       idea as solving for a bond's yield from its price.

    At the money       The option whose strike is closest to the stock price.
                       It is the most actively traded and the most sensitive to
                       volatility, so it gives the cleanest reading.

    Term structure     IV differs by expiration. Reading it at ~1 week, 3, 6 and
                       12 months shows whether the market expects near-term
                       turbulence (short IV above long IV) or calm.

    Expected move      price x IV x sqrt(years). A one-standard-deviation range:
                       under the model, the stock ends inside it about 68% of
                       the time. It says nothing about direction.

    IV versus HV       IV well above HV means options are expensive relative to
                       how the stock has actually moved. IV below HV means they
                       are cheap. IV usually sits a little above HV.

    Portfolio vol      Not the weighted average of the stocks' volatilities,
                       because stocks do not move in lockstep. Correlations
                       below 1 make the portfolio less volatile than its parts.
                       That reduction is diversification.

A note on reading Python: lines starting with # and text inside triple quotes
are explanations for humans. Python ignores them.

Run locally with:  streamlit run streamlit_app.py
"""

import base64
import html
import os
import re
from datetime import date, datetime, timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf
from scipy.stats import norm

# =============================================================================
# 1. CONSTANTS
# =============================================================================

# --- Brand colors -------------------------------------------------------------
# CSS wants "rgb(...)" strings.
CSS_PRIMARY_COLOR = "rgb(0, 51, 102)"        # Dark blue
CSS_BACKGROUND_COLOR = "rgb(189, 215, 238)"  # Light blue
CSS_ACCENT_COLOR = "rgb(5, 91, 73)"          # Green
CSS_TEXT_COLOR = "rgb(112, 121, 125)"        # Gray

# Matplotlib wants hex strings. Same colors as above.
PY_PRIMARY_COLOR = "#003366"     # Dark blue
PY_BACKGROUND_COLOR = "#BDD7EE"  # Light blue
PY_ACCENT_COLOR = "#055B49"      # Green
PY_TEXT_COLOR = "#70797D"        # Gray

# Line colors for the six Monte Carlo paths, best ending price first.
MONTE_CARLO_COLORS = ["#003366", "#BDD7EE", "#055B49", "#70797D", "#0070C0", "#BFBFBF"]

# --- Files --------------------------------------------------------------------
# The logo ships in the repo, so the app does not depend on anyone else's
# GitHub account staying online.
LOGO_PATH = Path(__file__).parent / "NLFLOGO.png"

# --- Data fetching ------------------------------------------------------------
# How long (seconds) a downloaded quote / option chain / price history is reused
# before asking the data provider again. Yahoo rate-limits shared cloud servers
# hard, so caching is what keeps the hosted app working. 10 minutes is fresh
# enough for a volatility estimate.
CACHE_TTL_SECONDS = 600

# Give up on a slow HTTP request after this many seconds instead of hanging.
HTTP_TIMEOUT_SECONDS = 15

# Name of the Streamlit secret / environment variable holding the optional
# EOD Historical Data API token. The token itself must never be in the code.
EOD_TOKEN_NAME = "EOD_API_TOKEN"

# Labels for the three possible data sources (see the module docstring).
SOURCE_YAHOO = "yahoo"
SOURCE_EOD = "eod"
SOURCE_HISTORICAL = "historical"

# --- Model settings -----------------------------------------------------------
TRADING_DAYS_PER_YEAR = 252    # Used to annualize daily historical volatility
CALENDAR_DAYS_PER_YEAR = 365   # Used for option time-to-expiry and Monte Carlo
FALLBACK_RISK_FREE_RATE = 0.025  # Used only if the T-bill yield cannot be fetched

# Options that expire within a few days have almost no time value left, so
# their implied volatility is very noisy. The "nearest" horizon therefore skips
# expirations closer than this many days whenever a later one exists.
MIN_DAYS_TO_EXPIRY = 5

# Search bounds for the implied-volatility solver: 0.01% to 500% annualized.
IV_LOWER_BOUND = 1e-4
IV_UPPER_BOUND = 5.0

# How many of the closest-to-the-money contracts to try before giving up on an
# expiration (some contracts have no usable price).
MAX_CONTRACTS_TO_TRY = 8

# Horizons shown in the app: internal key -> days from today.
TARGET_HORIZONS = {
    "nearest": 0,
    "three_months": 90,
    "six_months": 180,
    "one_year": 365,
}

# In historical-estimate mode there are no real expirations, so these
# stand-in horizons (days from today) are used instead.
SIMULATED_HORIZON_DAYS = [7, 90, 180, 365]

# A ticker is used inside URLs, so only allow the characters real symbols use:
# letters, digits, dot, dash, caret (indices such as ^IRX) and equals (futures).
TICKER_PATTERN = re.compile(r"^[A-Z0-9.\-^=]{1,12}$")


# =============================================================================
# 2. DATA ACCESS LAYER
# =============================================================================
# Every network call is in this section. Each function either returns usable
# data or raises an exception with a readable message. They never return an
# empty result, because Streamlit only caches successful return values: raising
# on "no data" means a temporary failure is retried instead of remembered.
#
# What "cached" means: the line `@st.cache_data(ttl=...)` above a function tells
# Streamlit to remember the function's answer. If two people analyze AAPL within
# ten minutes, Yahoo is only asked once and the second person gets the saved
# copy. Think of it as keeping yesterday's Bloomberg pull open instead of
# re-running it. It makes the app faster and keeps Yahoo from blocking us for
# asking too often.
#
# The three market inputs fetched here map directly onto Black-Scholes:
#   fetch_quote ............ S, the current stock price
#   fetch_option_chain ..... K (strikes) and the option prices to match
#   fetch_risk_free_rate ... r, the risk-free interest rate
# Time to expiry comes from the expiration dates, and volatility is what we
# solve for.


def get_secret(name):
    """Read a secret from Streamlit secrets, then from the environment.

    Returns None when the secret is not configured anywhere. `st.secrets`
    raises if there is no secrets file at all (the normal case on a laptop),
    so that is treated the same as "not set".
    """
    try:
        value = st.secrets[name]
        if value:
            return str(value)
    except Exception:
        pass  # No secrets file, or the key is missing. Fall through to env.
    return os.environ.get(name) or None


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def fetch_quote(ticker):
    """Return {"price": float, "name": str} for a ticker from Yahoo Finance.

    Tries three places for the price, most complete first:
      1. `.info`       - one request, also gives the company name.
      2. `.fast_info`  - lighter endpoint, price only.
      3. `.history`    - last daily close.
    Raises ValueError if none of them produce a positive price.
    """
    stock = yf.Ticker(ticker)
    price = None
    name = ticker  # Fall back to showing the symbol if no name is available.

    # 1) Full quote summary.
    try:
        info = stock.info or {}
        price = info.get("regularMarketPrice") or info.get("previousClose")
        name = info.get("longName") or info.get("shortName") or ticker
    except Exception:
        pass  # Try the lighter endpoints below.

    # 2) Lightweight quote.
    if not price:
        try:
            price = stock.fast_info["lastPrice"]
        except Exception:
            price = None

    # 3) Last daily close.
    if not price:
        try:
            history = stock.history(period="5d")
            if not history.empty:
                price = history["Close"].dropna().iloc[-1]
        except Exception:
            price = None

    if not price or not np.isfinite(price) or price <= 0:
        raise ValueError(f"Yahoo Finance returned no price for {ticker}")
    return {"price": float(price), "name": str(name)}


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def fetch_expirations(ticker):
    """Return the list of option expiration dates ('YYYY-MM-DD') from Yahoo."""
    expirations = list(yf.Ticker(ticker).options or [])
    if not expirations:
        raise ValueError(f"Yahoo Finance returned no option expirations for {ticker}")
    return expirations


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def fetch_option_chain(ticker, expiration):
    """Return one expiration's calls and puts from Yahoo as a single DataFrame.

    Adds a 'flag' column ('call' or 'put') and resets the index so every row
    has a unique label. (Without the reset, call row 12 and put row 12 share a
    label and a lookup by label returns both.)
    """
    chain = yf.Ticker(ticker).option_chain(expiration)
    calls = chain.calls.copy()
    calls["flag"] = "call"
    puts = chain.puts.copy()
    puts["flag"] = "put"
    combined = pd.concat([calls, puts], ignore_index=True)
    if combined.empty:
        raise ValueError(f"Yahoo Finance returned an empty option chain for {ticker} {expiration}")
    return combined


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def fetch_close_history(ticker, days):
    """Return the last `days` daily closing prices from Yahoo as a Series."""
    history = yf.Ticker(ticker).history(period=f"{int(days)}d")
    if history is None or history.empty or "Close" not in history:
        raise ValueError(f"Yahoo Finance returned no price history for {ticker}")
    closes = history["Close"].dropna()
    if closes.empty:
        raise ValueError(f"Yahoo Finance returned no closing prices for {ticker}")
    return closes


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def _fetch_treasury_yield():
    """Return the 13-week US Treasury bill yield as a decimal (0.045 = 4.5%).

    ^IRX is quoted in percent, so it is divided by 100. Raises on failure so
    that a failed lookup is not cached.

    Why T-bills: Black-Scholes needs the return on a riskless investment over
    the option's life. Short-dated US Treasury bills are the standard proxy
    because they have essentially no default risk. The 13-week bill is used
    for every horizon here, which is a simplification: a 1-year option would
    strictly call for the 1-year rate. The effect on IV is small.
    """
    closes = fetch_close_history("^IRX", 5)
    rate = float(closes.iloc[-1]) / 100.0
    if not np.isfinite(rate) or rate < 0:
        raise ValueError("Treasury yield lookup returned an invalid value")
    return rate


def fetch_risk_free_rate():
    """Return the current risk-free rate, or a fixed default if it is unavailable."""
    try:
        return _fetch_treasury_yield()
    except Exception:
        return FALLBACK_RISK_FREE_RATE


def _parse_eod_options(payload):
    """Turn an EOD Historical Data options response into (price, chains).

    `chains` maps 'YYYY-MM-DD' -> DataFrame with columns
    strike / lastPrice / bid / ask / flag, the same shape Yahoo chains have.

    Two response layouts are understood:
      * the documented one: {"lastTradePrice": ..., "data": [
            {"expirationDate": ..., "options": {"CALL": [...], "PUT": [...]}}]}
      * the older one this app was first written against:
            {"underlying_price": ..., "options": {date: {"calls": [...], "puts": [...]}}}
    """
    price = payload.get("lastTradePrice") or payload.get("underlying_price")
    raw_chains = {}  # expiration -> list of (flag, contract dict)

    # Documented layout: a list of blocks, one per expiration.
    for block in payload.get("data") or []:
        expiration = block.get("expirationDate")
        options = block.get("options") or {}
        rows = [("call", row) for row in options.get("CALL") or []]
        rows += [("put", row) for row in options.get("PUT") or []]
        if expiration and rows:
            raw_chains[expiration] = rows

    # Older layout: a dict keyed by expiration.
    legacy = payload.get("options")
    if isinstance(legacy, dict):
        for expiration, options in legacy.items():
            options = options or {}
            rows = [("call", row) for row in options.get("calls") or []]
            rows += [("put", row) for row in options.get("puts") or []]
            if rows:
                raw_chains[expiration] = rows

    # Convert each expiration's contracts into a tidy numeric DataFrame.
    chains = {}
    for expiration, rows in raw_chains.items():
        frame = pd.DataFrame(
            [
                {
                    "strike": row.get("strike"),
                    "lastPrice": row.get("lastPrice"),
                    "bid": row.get("bid"),
                    "ask": row.get("ask"),
                    "flag": flag,
                }
                for flag, row in rows
            ]
        )
        for column in ("strike", "lastPrice", "bid", "ask"):
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        frame = frame.dropna(subset=["strike"]).reset_index(drop=True)
        if not frame.empty:
            chains[expiration] = frame
    return price, chains


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def fetch_eod_options(ticker, api_token):
    """Return (price, chains) for a ticker from the EOD Historical Data API.

    The options endpoint needs a paid EOD plan. A free token gets an error
    here, which the caller records and then moves on to the next source.
    """
    response = requests.get(
        f"https://eodhistoricaldata.com/api/options/{ticker}",
        params={"api_token": api_token, "fmt": "json"},
        timeout=HTTP_TIMEOUT_SECONDS,
    )
    if response.status_code != 200:
        raise ValueError(f"EOD options request failed with HTTP {response.status_code}")
    price, chains = _parse_eod_options(response.json())
    if not chains:
        raise ValueError(f"EOD returned no options data for {ticker}")
    if not price or price <= 0:
        raise ValueError(f"EOD returned no underlying price for {ticker}")
    return float(price), chains


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def fetch_eod_close_history(ticker, api_token):
    """Return daily adjusted closing prices from EOD Historical Data as a Series."""
    response = requests.get(
        f"https://eodhistoricaldata.com/api/eod/{ticker}.US",
        params={"api_token": api_token, "fmt": "json", "period": "d"},
        timeout=HTTP_TIMEOUT_SECONDS,
    )
    if response.status_code != 200:
        raise ValueError(f"EOD price history request failed with HTTP {response.status_code}")
    frame = pd.DataFrame(response.json())
    if frame.empty or "adjusted_close" not in frame or "date" not in frame:
        raise ValueError(f"EOD returned no price history for {ticker}")
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame.set_index("date").sort_index()
    closes = pd.to_numeric(frame["adjusted_close"], errors="coerce").dropna()
    if closes.empty:
        raise ValueError(f"EOD returned no closing prices for {ticker}")
    return closes


@st.cache_data(show_spinner=False)
def load_logo_data_uri():
    """Return the logo as a base64 'data:' URI for CSS, or '' if the file is missing."""
    try:
        encoded = base64.b64encode(LOGO_PATH.read_bytes()).decode("ascii")
        return f"data:image/png;base64,{encoded}"
    except OSError:
        return ""


# =============================================================================
# 3. MATH HELPERS
# =============================================================================


def bs_price(S, K, t, r, sigma, option_type="call"):
    """Black-Scholes price of a European option.

    S     - current stock price
    K     - strike price
    t     - time to expiry, in years
    r     - risk-free rate, as a decimal
    sigma - annualized volatility, as a decimal

    The formula for a call is:   C = S * N(d1) - K * e^(-r*t) * N(d2)

    Reading it term by term:
      N(x)             The standard normal cumulative probability, the same as
                       Excel's NORM.S.DIST(x, TRUE).
      K * e^(-r*t)     The strike discounted to today: the present value of
                       what you would pay at expiry.
      N(d2)            The risk-neutral probability the option finishes in the
                       money, so K * e^(-r*t) * N(d2) is the expected cost of
                       exercising.
      S * N(d1)        The present value of the stock you expect to receive.
                       N(d1) is also the option's delta.
      sigma * sqrt(t)  Volatility over the option's life. Volatility grows
                       with the square root of time, not with time itself.

    A put is the mirror image: the right to sell instead of buy.

    Assumptions worth remembering: European exercise (only at expiry), no
    dividends, constant volatility and interest rate. Listed US stock options
    are American and many stocks pay dividends, so the result is a close
    approximation, which is the market convention for quoting IV.
    """
    # d1 and d2 measure how far the stock is from the strike, in units of
    # standard deviations over the option's life.
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * t) / (sigma * np.sqrt(t))
    d2 = d1 - sigma * np.sqrt(t)
    if option_type.lower() == "call":
        # Call: value of the stock received minus present value of the strike paid.
        return S * norm.cdf(d1) - K * np.exp(-r * t) * norm.cdf(d2)
    # Put: present value of the strike received minus value of the stock given up.
    return K * np.exp(-r * t) * norm.cdf(-d2) - S * norm.cdf(-d1)


def bs_vega(S, K, t, r, sigma):
    """Vega: how much the option price changes per unit change in volatility.

    It is the same for calls and puts, and it is the derivative Newton's
    method needs when solving for implied volatility.

    Vega is one of the "Greeks". A vega of 40 means that if volatility rises
    by one full point (from 0.25 to 1.25) the option gains about $40, or about
    $0.40 for a rise of one percentage point. Vega is largest at the money,
    which is why at-the-money options give the most reliable IV: a small
    pricing error barely moves the answer.
    """
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * t) / (sigma * np.sqrt(t))
    return S * np.sqrt(t) * norm.pdf(d1)


def implied_volatility(option_price, S, K, t, r, option_type="call",
                       max_iterations=100, precision=1e-8):
    """Find the volatility that makes Black-Scholes match a market price.

    Returns the annualized implied volatility as a decimal, or NaN when no
    volatility can explain the price (for example a stale quote that is below
    the option's intrinsic value).

    Method: Newton-Raphson first, because it converges in a handful of steps
    for normal quotes. If it wanders out of bounds or stalls (vega is tiny for
    deep in/out-of-the-money options), fall back to bisection, which is slower
    but cannot fail because the price always rises with volatility.

    Why a search is needed: Black-Scholes cannot be rearranged to give
    volatility on its own side of the equals sign, so we guess, check the
    price, and improve the guess. This is what Excel's Goal Seek does.

    Newton-Raphson in plain terms: if the model price at our guess is $0.50
    too high and vega says the price rises $40 per unit of volatility, then
    lower the guess by 0.50 / 40 = 0.0125 and try again. Each round roughly
    doubles the number of correct digits.

    Bisection in plain terms: the answer is somewhere between 0.01% and 500%.
    Try the midpoint. If the model price is too high the answer is in the
    lower half, otherwise the upper half. Halve the range and repeat.
    """
    values = (option_price, S, K, t, r)
    if any(v is None or not np.isfinite(v) for v in values) or min(option_price, S, K, t) <= 0:
        return np.nan

    # No-arbitrage bounds. A price outside them has no implied volatility.
    # A call can never be worth less than what you would make exercising it
    # (stock price minus the discounted strike), nor more than the stock
    # itself. If a quote breaks those limits it is stale or mistyped, and
    # there is no volatility that explains it, so we report "no answer".
    discounted_strike = K * np.exp(-r * t)
    if option_type.lower() == "call":
        lower_bound = max(S - discounted_strike, 0.0)
        upper_bound = S
    else:
        lower_bound = max(discounted_strike - S, 0.0)
        upper_bound = discounted_strike
    if option_price <= lower_bound + 1e-10 or option_price >= upper_bound:
        return np.nan

    # --- Newton-Raphson: sigma_next = sigma - (BS(sigma) - price) / vega -----
    sigma = 0.3  # A typical equity volatility makes a good starting guess.
    for _ in range(max_iterations):
        difference = bs_price(S, K, t, r, sigma, option_type) - option_price
        if abs(difference) < precision:
            return float(sigma)
        vega = bs_vega(S, K, t, r, sigma)
        if vega < 1e-8:
            break  # Too flat to take a reliable step.
        sigma -= difference / vega
        if not (IV_LOWER_BOUND < sigma < IV_UPPER_BOUND):
            break  # Stepped outside the sensible range.

    # --- Bisection fallback ---------------------------------------------------
    low, high = IV_LOWER_BOUND, IV_UPPER_BOUND
    if (bs_price(S, K, t, r, low, option_type) > option_price
            or bs_price(S, K, t, r, high, option_type) < option_price):
        return np.nan  # The answer is outside the search range.
    for _ in range(200):
        mid = 0.5 * (low + high)
        if bs_price(S, K, t, r, mid, option_type) > option_price:
            high = mid
        else:
            low = mid
        if high - low < 1e-9:
            break
    return float(0.5 * (low + high))


def time_to_expiry(expiration_date):
    """Return (years, days) from today until an expiration date string.

    At least one day is always assumed so that an option expiring today does
    not cause a division by zero in Black-Scholes.

    Calendar days divided by 365 are used because interest accrues every day,
    weekends included. (Historical volatility below uses 252 trading days
    instead, because prices only move on days the market is open.)
    """
    expiry = datetime.strptime(expiration_date, "%Y-%m-%d").date()
    days_to_expiry = (expiry - date.today()).days
    years = max(days_to_expiry, 1) / CALENDAR_DAYS_PER_YEAR
    return years, days_to_expiry


def annualized_volatility(closes):
    """Annualized volatility (decimal) of a Series of daily closing prices.

    Three steps:
      1. Daily log return = ln(today's close / yesterday's close). Log returns
         are used because they add up over time and match the lognormal price
         assumption behind Black-Scholes. For small moves they are almost
         identical to ordinary percentage returns.
      2. Take the standard deviation of those daily returns.
      3. Multiply by sqrt(252) to annualize. This is the square-root-of-time
         rule: if daily returns are independent, variance adds up day by day,
         so standard deviation grows with the square root of the number of
         days. A 1.5% daily standard deviation is about 24% a year.
    """
    # closes.shift(1) is the same column moved down one row, i.e. yesterday's
    # close lined up next to today's.
    log_returns = np.log(closes / closes.shift(1)).dropna()
    if len(log_returns) < 2:
        return np.nan  # A standard deviation needs at least two returns.
    return float(log_returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR))


def simulate_price_paths(start_price, annual_volatility, num_days, num_paths):
    """Simulate daily stock prices as a random walk in log space.

    Returns an array shaped (num_days, num_paths). Row 0 is today's price.

    Each step is one calendar day, so the annual volatility is scaled by
    sqrt(1/365). The model has no drift term: each day's log return is drawn
    from a normal distribution centered on zero, as in the fund's original
    spreadsheet model.

    What a Monte Carlo simulation is: instead of one forecast, generate many
    possible futures by rolling the dice every day, then look at the spread
    of outcomes. Each path here is one possible year for the stock.

    How one day is simulated:
        tomorrow's price = today's price * e^(random daily return)
    where the random return is drawn from a bell curve whose width is the
    daily volatility. Multiplying by e^(return) rather than adding keeps the
    price positive and makes returns compound, which is the geometric
    Brownian motion model that Black-Scholes itself assumes.

    How to read the result: the paths show the range of outcomes the option
    market is pricing in, not a prediction. With no drift the paths are not
    tilted up or down, so they say nothing about expected return.
    """
    # Scale annual volatility down to one day using the square-root-of-time
    # rule: a 30% annual volatility is about 30% / sqrt(365) = 1.57% a day.
    daily_volatility = annual_volatility / np.sqrt(CALENDAR_DAYS_PER_YEAR)
    paths = np.zeros((num_days, num_paths))
    paths[0, :] = start_price
    for day in range(1, num_days):
        random_returns = np.random.normal(loc=0, scale=daily_volatility, size=num_paths)
        paths[day, :] = paths[day - 1, :] * np.exp(random_returns)
    return paths


# =============================================================================
# 4. SINGLE-STOCK ANALYZER
# =============================================================================


class ImpliedVolatilityAnalyzer:
    """Loads market data for one ticker and computes its volatility metrics.

    After construction these attributes are set:
      ticker                 - upper-case symbol
      company_name           - display name (the symbol if no name was found)
      current_price          - latest stock price
      risk_free_rate         - rate used in Black-Scholes
      available_expirations  - list of 'YYYY-MM-DD' strings
      data_source            - SOURCE_YAHOO, SOURCE_EOD or SOURCE_HISTORICAL
      source_errors          - list of (source name, reason) for sources that failed
    """

    def __init__(self, ticker, risk_free_rate=None):
        self.ticker = (ticker or "").strip().upper()
        if not TICKER_PATTERN.match(self.ticker):
            raise ValueError(f"'{ticker}' is not a valid ticker symbol.")

        # Use the caller's rate if given, otherwise the live T-bill yield.
        self.risk_free_rate = risk_free_rate if risk_free_rate is not None else fetch_risk_free_rate()

        self.company_name = self.ticker
        self.current_price = None
        self.available_expirations = []
        self.data_source = None
        self.source_errors = []        # Why each failed source failed.
        self._eod_chains = {}          # EOD option chains, by expiration.
        self._fallback_closes = None   # Price history used in historical mode.
        self._fallback_volatility = None
        self._metrics = None           # Cached result of get_iv_by_timeframes().

        self._load_market_data()

    # ------------------------------------------------------------------
    # Loading data
    # ------------------------------------------------------------------

    def _load_market_data(self):
        """Try each data source in order and stop at the first that works.

        Every failure is recorded in `source_errors` so the UI can show it.
        If all sources fail, one error listing every reason is raised.
        """
        loaders = [
            ("Yahoo Finance options", self._load_from_yahoo),
            ("EOD Historical Data options", self._load_from_eod),
            ("Historical-volatility estimate", self._load_historical_estimate),
        ]
        for source_name, loader in loaders:
            try:
                loader()
                return
            except Exception as error:
                # Keep the exception type: "YFRateLimitError" tells you far
                # more than a bare message would.
                self.source_errors.append((source_name, f"{type(error).__name__}: {error}"))

        reasons = "; ".join(f"{name} -> {reason}" for name, reason in self.source_errors)
        raise RuntimeError(
            f"Could not load market data for {self.ticker}. Check that the ticker is spelled "
            f"correctly and has listed options. Details: {reasons}"
        )

    def _load_from_yahoo(self):
        """Source (a): live option chain and quote from Yahoo Finance."""
        self.available_expirations = fetch_expirations(self.ticker)
        quote = fetch_quote(self.ticker)
        self.current_price = quote["price"]
        self.company_name = quote["name"]
        self.data_source = SOURCE_YAHOO

    def _load_from_eod(self):
        """Source (b): option chain from EOD Historical Data. Needs a token."""
        token = get_secret(EOD_TOKEN_NAME)
        if not token:
            raise ValueError(f"skipped because no {EOD_TOKEN_NAME} secret is configured")
        self.current_price, self._eod_chains = fetch_eod_options(self.ticker, token)
        self.available_expirations = sorted(self._eod_chains.keys())
        self.data_source = SOURCE_EOD

    def _load_historical_estimate(self):
        """Source (c): no option prices at all, so estimate from price history.

        Realized volatility over the past year stands in for implied
        volatility. Price history comes from Yahoo if possible, otherwise from
        EOD when a token is configured.

        Treat these numbers with care. Historical volatility looks backward
        and implied volatility looks forward, so the estimate will miss
        anything the market is anticipating (earnings, a merger vote, a rate
        decision). It also shows the same value at every horizon, so there is
        no term structure. The app displays a warning whenever this mode is
        in use.
        """
        closes = None
        try:
            closes = fetch_close_history(self.ticker, TRADING_DAYS_PER_YEAR + 1)
        except Exception as yahoo_error:
            token = get_secret(EOD_TOKEN_NAME)
            if not token:
                raise ValueError(
                    f"Yahoo price history failed ({type(yahoo_error).__name__}: {yahoo_error}) "
                    f"and no {EOD_TOKEN_NAME} secret is configured"
                )
            closes = fetch_eod_close_history(self.ticker, token).tail(TRADING_DAYS_PER_YEAR + 1)

        volatility = annualized_volatility(closes)
        if not np.isfinite(volatility) or volatility <= 0:
            raise ValueError("not enough price history to estimate volatility")

        self._fallback_closes = closes
        self._fallback_volatility = volatility
        # .iloc[-1] is the last row by position. (Plain [-1] looks for a row
        # *labelled* -1 on a date index and raises KeyError in pandas 3.)
        self.current_price = float(closes.iloc[-1])

        # There are no real expirations, so invent the four horizons.
        today = datetime.today()
        self.available_expirations = [
            (today + timedelta(days=days)).strftime("%Y-%m-%d") for days in SIMULATED_HORIZON_DAYS
        ]
        self.data_source = SOURCE_HISTORICAL

    # ------------------------------------------------------------------
    # Implied volatility
    # ------------------------------------------------------------------

    def get_options_data(self, expiration_date=None):
        """Return (option chain DataFrame, expiration date) for one expiration.

        The DataFrame has strike / lastPrice / bid / ask / flag columns whatever
        the source. Not available in historical mode, which has no options.
        """
        if self.data_source == SOURCE_HISTORICAL:
            raise ValueError("No option chain is available in historical-estimate mode.")
        if expiration_date is None:
            expiration_date = self.available_expirations[0]
        if self.data_source == SOURCE_EOD:
            return self._eod_chains[expiration_date], expiration_date
        return fetch_option_chain(self.ticker, expiration_date), expiration_date

    @staticmethod
    def _market_price(option_row):
        """Best available market price for one contract.

        Prefers the midpoint of bid and ask, because it reflects the market
        right now. Falls back to the last traded price, which can be hours or
        days stale for thinly traded contracts.

        The bid is the highest price a buyer is offering and the ask is the
        lowest price a seller will accept. Fair value is taken to be halfway
        between. A last trade from this morning may have happened when the
        stock was at a different price, which would distort the IV.
        """
        bid = option_row.get("bid", np.nan)
        ask = option_row.get("ask", np.nan)
        if pd.notna(bid) and pd.notna(ask) and bid > 0 and ask >= bid:
            return (bid + ask) / 2.0
        return option_row.get("lastPrice", np.nan)

    def calculate_iv(self, options_chain, expiration_date):
        """Return (iv, strike, 'call'/'put') for the at-the-money option.

        Walks outward from the strike closest to the current price and uses
        the first contract whose price yields a valid implied volatility.

        Why at the money: every strike has its own IV (the "volatility smile"
        or "skew"), with far out-of-the-money puts usually the highest. The
        at-the-money IV is the standard single number quoted for a stock. Its
        options trade the most, so their prices are the most trustworthy.

        Calls and puts at the same strike should give nearly the same IV
        (put-call parity), so it does not matter much which one is used.
        """
        options = options_chain.reset_index(drop=True).copy()
        options["strike_diff"] = (options["strike"] - self.current_price).abs()
        # A stable sort keeps calls ahead of puts when two strikes tie.
        options = options.sort_values("strike_diff", kind="stable")

        years, _ = time_to_expiry(expiration_date)
        for _, option in options.head(MAX_CONTRACTS_TO_TRY).iterrows():
            iv = implied_volatility(
                option_price=self._market_price(option),
                S=self.current_price,
                K=option["strike"],
                t=years,
                r=self.risk_free_rate,
                option_type=option["flag"],
            )
            if np.isfinite(iv):
                return iv, float(option["strike"]), option["flag"]

        raise ValueError(
            f"No near-the-money option expiring {expiration_date} has a usable price for {self.ticker}"
        )

    def _select_expirations(self):
        """Pick the available expiration closest to each target horizon.

        Returns {"nearest": 'YYYY-MM-DD', "three_months": ..., ...}.

        Options only expire on set dates (weekly Fridays, the third Friday of
        each month, and a few long-dated ones), so there is rarely an option
        expiring exactly 90 days out. We take whichever listed date is
        closest. For a stock with few listed expirations, two horizons can
        land on the same date.
        """
        today = date.today()
        expirations = [datetime.strptime(exp, "%Y-%m-%d").date() for exp in self.available_expirations]

        # Skip expirations only days away (see MIN_DAYS_TO_EXPIRY) unless that
        # would leave nothing to choose from.
        usable = [exp for exp in expirations if (exp - today).days >= MIN_DAYS_TO_EXPIRY]
        candidates = usable or expirations

        selected = {}
        for key, days_ahead in TARGET_HORIZONS.items():
            target = today + timedelta(days=days_ahead)
            closest = min(candidates, key=lambda exp: abs(exp - target))
            selected[key] = closest.strftime("%Y-%m-%d")
        return selected

    def get_iv_by_timeframes(self):
        """Return volatility metrics for the four horizons as one 16-item tuple:

            (nearest_iv, three_month_iv, six_month_iv, one_year_iv,
             nearest_date, three_month_date, six_month_date, one_year_date,
             nearest_strike, three_month_strike, six_month_strike, one_year_strike,
             nearest_type, three_month_type, six_month_type, one_year_type)

        IVs are decimals (0.25 = 25%). The result is computed once and reused,
        because the overview, Monte Carlo and Excel tabs all need it and each
        computation downloads up to four option chains.
        """
        if self._metrics is not None:
            return self._metrics

        if self.data_source == SOURCE_HISTORICAL:
            # No option prices: every horizon shows realized volatility, with
            # the strike set to the nearest whole dollar (at the money).
            dates = list(self.available_expirations)
            ivs = [self._fallback_volatility] * len(dates)
            strikes = [float(round(self.current_price))] * len(dates)
            types = ["call"] * len(dates)
        else:
            selected = self._select_expirations()
            dates, ivs, strikes, types = [], [], [], []
            for key in TARGET_HORIZONS:
                expiration = selected[key]
                chain, _ = self.get_options_data(expiration)
                iv, strike, option_type = self.calculate_iv(chain, expiration)
                dates.append(expiration)
                ivs.append(iv)
                strikes.append(strike)
                types.append(option_type)

        self._metrics = (*ivs, *dates, *strikes, *types)
        return self._metrics

    # ------------------------------------------------------------------
    # Historical volatility
    # ------------------------------------------------------------------

    def _get_closes(self, days):
        """Return the last `days` daily closes, or an empty Series if unavailable."""
        try:
            return fetch_close_history(self.ticker, days)
        except Exception:
            # Yahoo history is unavailable. Reuse the history that was loaded
            # for the historical estimate, if there is one.
            if self._fallback_closes is not None:
                return self._fallback_closes.tail(days)
            return pd.Series(dtype=float)

    def get_historical_volatility(self, days=30):
        """Annualized realized volatility over the last `days` trading days, in percent.

        `days` returns need `days + 1` closing prices. Returns NaN if the
        price history is unavailable.
        """
        closes = self._get_closes(days + 1)
        if closes.empty:
            return np.nan
        return annualized_volatility(closes) * 100

    def get_historical_returns(self, days=252):
        """Daily log returns over the last `days` trading days (used for correlations)."""
        closes = self._get_closes(days)
        if closes.empty:
            return pd.Series(dtype=float)
        return np.log(closes / closes.shift(1)).dropna()

    # ------------------------------------------------------------------
    # Display: overview tab
    # ------------------------------------------------------------------

    def display_iv_metrics(self):
        """Render the Overview tab: IVs, expected moves and historical volatility."""
        (nearest_iv, three_month_iv, six_month_iv, one_year_iv,
         nearest_date, three_month_date, six_month_date, one_year_date,
         nearest_strike, three_month_strike, six_month_strike, one_year_strike,
         nearest_type, three_month_type, six_month_type, one_year_type) = self.get_iv_by_timeframes()

        hist_vol_30d = self.get_historical_volatility(days=30)
        hist_vol_1y = self.get_historical_volatility(days=TRADING_DAYS_PER_YEAR)

        # The company name comes from an outside API and is inserted into HTML,
        # so escape it first.
        safe_name = html.escape(self.company_name)
        st.markdown(f"<h3 style='color: {CSS_PRIMARY_COLOR};'>Implied Volatility Metrics for {safe_name} ({self.ticker})</h3>", unsafe_allow_html=True)
        st.markdown(f"<p style='color: {CSS_TEXT_COLOR};'><strong>Current Price:</strong> ${self.current_price:.2f}</p>", unsafe_allow_html=True)
        st.markdown(f"<hr style='border: 1px solid {CSS_TEXT_COLOR};'>", unsafe_allow_html=True)

        # --- Implied volatility at each horizon --------------------------
        st.markdown(f"<h4 style='color: {CSS_PRIMARY_COLOR};'>Implied Volatilities</h4>", unsafe_allow_html=True)
        st.markdown(f"<p style='color: {CSS_TEXT_COLOR};'>- <strong>Nearest (Exp: {nearest_date})</strong>: Strike: ${nearest_strike:.2f} ({nearest_type.upper()}), IV: {nearest_iv*100:.2f}%</p>", unsafe_allow_html=True)
        st.markdown(f"<p style='color: {CSS_TEXT_COLOR};'>- <strong>~3 Months (Exp: {three_month_date})</strong>: Strike: ${three_month_strike:.2f} ({three_month_type.upper()}), IV: {three_month_iv*100:.2f}%</p>", unsafe_allow_html=True)
        st.markdown(f"<p style='color: {CSS_TEXT_COLOR};'>- <strong>~6 Months (Exp: {six_month_date})</strong>: Strike: ${six_month_strike:.2f} ({six_month_type.upper()}), IV: {six_month_iv*100:.2f}%</p>", unsafe_allow_html=True)
        st.markdown(f"<p style='color: {CSS_TEXT_COLOR};'>- <strong>~1 Year (Exp: {one_year_date})</strong>: Strike: ${one_year_strike:.2f} ({one_year_type.upper()}), IV: {one_year_iv*100:.2f}%</p>", unsafe_allow_html=True)

        # --- Expected move by each expiration: price * IV * sqrt(time) ----
        # IV is an annual figure, so sqrt(years) scales it to the horizon.
        # Example: a $100 stock with 30% IV and three months to go has an
        # expected move of 100 * 0.30 * sqrt(0.25) = $15. That is one standard
        # deviation: roughly a 68% chance of finishing between $85 and $115.
        st.markdown(f"<h4 style='color: {CSS_PRIMARY_COLOR};'>Expected Price Movements (IV)</h4>", unsafe_allow_html=True)
        for iv, exp_date in zip([nearest_iv, three_month_iv, six_month_iv, one_year_iv],
                                [nearest_date, three_month_date, six_month_date, one_year_date]):
            if not np.isnan(iv):
                years, _ = time_to_expiry(exp_date)
                expected_move = self.current_price * iv * np.sqrt(years)
                st.markdown(f"<p style='color: {CSS_TEXT_COLOR};'>- By {exp_date}: ±${expected_move:.2f}</p>", unsafe_allow_html=True)

        # --- Historical (realized) volatility ------------------------------
        # Shown next to IV so the two can be compared. The 30-day figure
        # reacts quickly to recent news; the 1-year figure is the steadier
        # long-run level.
        st.markdown(f"<h4 style='color: {CSS_PRIMARY_COLOR};'>Historical Volatility</h4>", unsafe_allow_html=True)
        st.markdown(f"<p style='color: {CSS_TEXT_COLOR};'>- <strong>30-Day:</strong> {hist_vol_30d:.2f}%</p>", unsafe_allow_html=True)
        st.markdown(f"<p style='color: {CSS_TEXT_COLOR};'>- <strong>1-Year:</strong> {hist_vol_1y:.2f}%</p>", unsafe_allow_html=True)

        # --- Expected move implied by historical volatility ----------------
        st.markdown(f"<h4 style='color: {CSS_PRIMARY_COLOR};'>Expected Price Movements (HV)</h4>", unsafe_allow_html=True)
        for hv, days in zip([hist_vol_30d, hist_vol_1y], [30, TRADING_DAYS_PER_YEAR]):
            if not np.isnan(hv):
                years = days / TRADING_DAYS_PER_YEAR
                expected_move = self.current_price * (hv / 100) * np.sqrt(years)
                st.markdown(f"<p style='color: {CSS_TEXT_COLOR};'>- Over {days} days: ±${expected_move:.2f}</p>", unsafe_allow_html=True)

        st.markdown(f"<h4 style='color: {CSS_PRIMARY_COLOR};'>Explanation</h4>", unsafe_allow_html=True)
        st.markdown(
            f"<ul style='color: {CSS_TEXT_COLOR};'>"
            "<li><strong>Implied Volatility (IV)</strong>: Represents expected future price fluctuations.</li>"
            "<li><strong>Expected Price Movements (IV)</strong>: Shows potential stock price movement by expiration.</li>"
            "<li><strong>Historical Volatility (HV)</strong>: Reflects past price fluctuations.</li>"
            "<li><strong>IV vs. HV</strong>: Compare to assess if options are overpriced or underpriced.</li>"
            "</ul>",
            unsafe_allow_html=True,
        )

    # ------------------------------------------------------------------
    # Display: Excel data tab
    # ------------------------------------------------------------------

    def display_data_for_excel(self):
        """Render the Excel Data tab.

        Each block is tab-separated text. Streamlit's code blocks have a copy
        button, and pasting into Excel splits the tabs into columns.
        """
        (nearest_iv, three_month_iv, six_month_iv, one_year_iv,
         nearest_date, three_month_date, six_month_date, one_year_date,
         nearest_strike, three_month_strike, six_month_strike, one_year_strike,
         nearest_type, three_month_type, six_month_type, one_year_type) = self.get_iv_by_timeframes()

        hist_vol_30d = self.get_historical_volatility(days=30)
        hist_vol_1y = self.get_historical_volatility(days=TRADING_DAYS_PER_YEAR)

        st.markdown(f"<h2 style='color: {CSS_PRIMARY_COLOR};'>Data for Excel Integration</h2>", unsafe_allow_html=True)
        st.markdown(f"<p style='color: {CSS_TEXT_COLOR};'>For each output, copy the data below. (See output title on hover.)</p>", unsafe_allow_html=True)

        # --- Block 1: implied volatility table ------------------------------
        st.markdown(f"<p style='color: {CSS_TEXT_COLOR};'>Paste into cell C8 in \"Table\" Excel Sheet</p>", unsafe_allow_html=True)
        iv_chart = "Expiration Date\tStrike Price\tOption Type\tImplied Volatility (%)\n"
        iv_chart += f"{nearest_date}\t{nearest_strike:.2f}\t{nearest_type.upper()}\t{nearest_iv*100:.2f}\n"
        iv_chart += f"{three_month_date}\t{three_month_strike:.2f}\t{three_month_type.upper()}\t{three_month_iv*100:.2f}\n"
        iv_chart += f"{six_month_date}\t{six_month_strike:.2f}\t{six_month_type.upper()}\t{six_month_iv*100:.2f}\n"
        iv_chart += f"{one_year_date}\t{one_year_strike:.2f}\t{one_year_type.upper()}\t{one_year_iv*100:.2f}"
        st.code(iv_chart, language="text")

        # --- Block 2: expected price move by expiration ---------------------
        st.markdown(f"<p style='color: {CSS_TEXT_COLOR};'>Paste into cell C14 in \"Table\" Excel Sheet</p>", unsafe_allow_html=True)
        expected_moves_chart = "Expiration Date\tExpected Price Movement ($)\n"
        for iv, exp_date in zip([nearest_iv, three_month_iv, six_month_iv, one_year_iv],
                                [nearest_date, three_month_date, six_month_date, one_year_date]):
            if not np.isnan(iv):
                years, _ = time_to_expiry(exp_date)
                expected_move = self.current_price * iv * np.sqrt(years)
                expected_moves_chart += f"{exp_date}\t{expected_move:.2f}\n"
        st.code(expected_moves_chart.strip(), language="text")

        # --- Block 3: historical volatility ---------------------------------
        st.markdown(f"<p style='color: {CSS_TEXT_COLOR};'>Paste into cell C20 in \"Table\" Excel Sheet</p>", unsafe_allow_html=True)
        expected_move_30d = self.current_price * (hist_vol_30d / 100) * np.sqrt(30 / TRADING_DAYS_PER_YEAR) if not np.isnan(hist_vol_30d) else np.nan
        expected_move_1y = self.current_price * (hist_vol_1y / 100) if not np.isnan(hist_vol_1y) else np.nan
        hv_chart = "Period\tHistorical Volatility (%)\tExpected Price Movement ($)\n"
        hv_chart += f"30-Day\t{hist_vol_30d:.2f}\t{expected_move_30d:.2f}\n"
        hv_chart += f"1-Year\t{hist_vol_1y:.2f}\t{expected_move_1y:.2f}"
        st.code(hv_chart, language="text")

        # --- Block 4: Monte Carlo paths --------------------------------------
        st.markdown(f"<p style='color: {CSS_TEXT_COLOR};'>Paste into cell C5 in \"Monte Carlo\" Excel Sheet</p>", unsafe_allow_html=True)
        st.write("## Monte Carlo Simulation Data")

        num_paths = 6       # Columns written to Excel.
        sims_per_path = 5   # Simulations averaged into each column, to smooth it.
        num_days = 365
        if np.isnan(one_year_iv) or one_year_iv <= 0:
            st.error("Error: 1-year IV is invalid. Cannot run Monte Carlo simulation.")
            return

        # Each Excel column is the day-by-day average of `sims_per_path` runs.
        # Averaging makes the lines smoother for charting, but it also pulls
        # them toward the starting price: an average of five paths swings
        # less than half as much as a single path. Use these columns for
        # illustration, not to measure the range of outcomes. The expected
        # move figures above are the right numbers for that.
        averaged_price_paths = np.zeros((num_days, num_paths))
        for path in range(num_paths):
            simulations = simulate_price_paths(self.current_price, one_year_iv, num_days, sims_per_path)
            averaged_price_paths[:, path] = simulations.mean(axis=1)

        today = datetime.today()
        formatted_dates = [(today + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(num_days)]
        monte_carlo_chart = "Date\t" + "\t".join(f"Simulation {i+1}" for i in range(num_paths)) + "\n"
        for i in range(num_days):
            row = "\t".join(f"{averaged_price_paths[i, j]:.2f}" for j in range(num_paths))
            monte_carlo_chart += f"{formatted_dates[i]}\t{row}\n"
        st.code(monte_carlo_chart.strip(), language="text")

    # ------------------------------------------------------------------
    # Display: Monte Carlo tab
    # ------------------------------------------------------------------

    def monte_carlo_simulation(self, num_simulations=6, num_days=365):
        """Render the Monte Carlo tab: a chart of simulated price paths.

        The 1-year implied volatility drives the size of the daily moves.
        """
        one_year_iv = self.get_iv_by_timeframes()[3]
        if np.isnan(one_year_iv) or one_year_iv <= 0:
            st.error("Error: 1-year IV is invalid. Cannot run simulation.")
            return

        start_price = self.current_price
        price_paths = simulate_price_paths(start_price, one_year_iv, num_days, num_simulations)

        # Order the paths from highest to lowest ending price so that
        # "Path 1" is always the best outcome.
        sorted_indices = np.argsort(price_paths[-1, :])[::-1]
        sorted_paths = price_paths[:, sorted_indices]

        today = datetime.today()
        date_range = [today + timedelta(days=i) for i in range(num_days)]
        month_labels = [day.strftime("%b-%y") for day in date_range]

        fig, ax = plt.subplots(figsize=(10, 5))
        for i in range(num_simulations):
            color = MONTE_CARLO_COLORS[i % len(MONTE_CARLO_COLORS)]
            ax.plot(date_range, sorted_paths[:, i], color=color, linewidth=1.5, label=f"Path {i+1}")
        ax.axhline(y=start_price, color="black", linestyle="--", label="Current Price")

        # Seven evenly spaced month labels along the x-axis.
        tick_positions = np.linspace(0, num_days - 1, 7, dtype=int)
        ax.set_xticks([date_range[i] for i in tick_positions])
        ax.set_xticklabels([month_labels[i] for i in tick_positions], rotation=30)
        ax.set_title(f"Monte Carlo Simulated Stock Price Paths for {self.ticker}", color=PY_PRIMARY_COLOR)
        ax.set_xlabel("Date", color=PY_PRIMARY_COLOR)
        ax.set_ylabel("Stock Price ($)", color=PY_PRIMARY_COLOR)
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)  # Free the figure's memory; Streamlit keeps its own copy.

        st.markdown(f"<h4 style='color: {CSS_PRIMARY_COLOR};'>Simulation Summary</h4>", unsafe_allow_html=True)
        st.markdown(f"<p style='color: {CSS_TEXT_COLOR};'>- <strong>Starting Price</strong>: ${start_price:.2f}</p>", unsafe_allow_html=True)
        st.markdown(f"<p style='color: {CSS_TEXT_COLOR};'>- <strong>Ending Prices (1 Year)</strong>:</p>", unsafe_allow_html=True)
        for i, price in enumerate(sorted_paths[-1, :]):
            st.write(f"- Path {i+1}: ${price:.2f}")


# =============================================================================
# 5. PORTFOLIO ANALYZER
# =============================================================================


def portfolio_volatility(volatilities, weights, corr_matrix):
    """Volatility of a weighted portfolio.

    variance = sum over i,j of  w_i * w_j * vol_i * vol_j * corr_ij

    The i == j terms are each stock's own variance (correlation with itself
    is 1). The i != j terms are how much the stocks move together.

    This is the standard Markowitz portfolio variance formula. For two stocks
    it reduces to the version in every textbook:

        variance = wA^2 * volA^2 + wB^2 * volB^2 + 2 * wA * wB * volA * volB * corr

    Worked example: 60% in a stock with 20% volatility and 40% in one with
    50% volatility, correlation 0.3.
        Weighted average of the two volatilities:  0.6*20% + 0.4*50% = 32.0%
        Actual portfolio volatility from the formula:               = 26.2%
    The 5.8 point gap is the benefit of diversification. It disappears only
    when the correlation is exactly 1.

    Here the individual volatilities are implied (forward-looking) while the
    correlations are historical, because single-stock options do not reveal
    correlations. That mix is a common practical shortcut.
    """
    if not volatilities or not weights:
        return np.nan
    variance = 0.0
    for i in range(len(volatilities)):
        for j in range(len(volatilities)):
            correlation = 1.0 if i == j else corr_matrix[i, j]
            variance += weights[i] * weights[j] * volatilities[i] * volatilities[j] * correlation
    return float(np.sqrt(variance))


class PortfolioImpliedVolatilityAnalyzer:
    """Combines single-stock IVs into a portfolio-level implied volatility.

    `tickers` and `weights` are parallel lists straight from the form. Weights
    are in percent. Blank tickers and zero weights are ignored.

    After construction:
      tickers / weights / analyzers / current_prices - parallel lists, one entry
          per stock that loaded successfully (weights as decimals)
      failed_tickers - list of (ticker, reason) for stocks that did not load
    """

    def __init__(self, tickers, weights, total_portfolio_value, risk_free_rate=None):
        self.total_portfolio_value = total_portfolio_value
        self.risk_free_rate = risk_free_rate
        self.tickers = []
        self.weights = []
        self.analyzers = []
        self.current_prices = []
        self.failed_tickers = []

        for ticker, weight in zip(tickers, weights):
            if not ticker or weight <= 0:
                continue  # Unused row in the form.
            try:
                analyzer = ImpliedVolatilityAnalyzer(ticker, risk_free_rate)
            except Exception as error:
                self.failed_tickers.append((ticker, str(error)))
                continue
            # Append to all four lists together so they always stay aligned.
            # (A stock that fails to load must not leave its weight behind.)
            self.tickers.append(analyzer.ticker)
            self.weights.append(weight / 100)
            self.analyzers.append(analyzer)
            self.current_prices.append(analyzer.current_price)

    def calculate_correlations(self, days=252):
        """Correlation matrix of daily log returns over the last `days` trading days.

        Correlation runs from -1 to +1. At +1 two stocks always move together,
        at 0 they are unrelated, at -1 they move opposite. The matrix is a
        grid with one row and one column per stock; the cell where AAPL's row
        meets MSFT's column is their correlation. The diagonal is all 1s
        because every stock is perfectly correlated with itself.

        One year of daily returns (252 trading days) is used. Correlations
        tend to rise toward 1 in a market sell-off, so the diversification
        benefit measured in calm periods can overstate the protection you get
        in a crisis.
        """
        if len(self.analyzers) == 1:
            return np.array([[1.0]])  # One stock is perfectly correlated with itself.

        returns_by_ticker = {a.ticker: a.get_historical_returns(days=days) for a in self.analyzers}
        # Line the series up by date and keep only days where every stock traded.
        returns_df = pd.DataFrame(returns_by_ticker).dropna()
        if returns_df.empty or len(returns_df) < 2:
            st.warning("Not enough overlapping historical data to calculate correlations. Using default correlation of 0.5.")
            corr_matrix = np.full((len(self.analyzers), len(self.analyzers)), 0.5)
        else:
            # .copy() because pandas can hand back a read-only array.
            corr_matrix = returns_df.corr().to_numpy().copy()
        np.fill_diagonal(corr_matrix, 1.0)
        return corr_matrix

    def calculate_portfolio_iv(self):
        """Return a 9-item tuple:

            (nearest_iv, three_month_iv, six_month_iv, one_year_iv,
             nearest_date, three_month_date, six_month_date, one_year_date,
             corr_matrix)

        Raises ValueError if any stock's IV cannot be computed. The dates are
        those of the first stock; other stocks use their own closest
        expirations, which are normally the same standard monthly dates.
        """
        if not self.analyzers:
            raise ValueError("No stocks could be loaded.")
        corr_matrix = self.calculate_correlations()

        ivs_by_horizon = [[], [], [], []]  # nearest, 3 months, 6 months, 1 year
        dates = None
        for analyzer in self.analyzers:
            try:
                metrics = analyzer.get_iv_by_timeframes()
            except Exception as error:
                raise ValueError(f"Error calculating IV for {analyzer.ticker}: {error}")
            for horizon in range(4):
                ivs_by_horizon[horizon].append(metrics[horizon])
            if dates is None:
                dates = metrics[4:8]

        portfolio_ivs = [portfolio_volatility(ivs, self.weights, corr_matrix) for ivs in ivs_by_horizon]
        return (*portfolio_ivs, *dates, corr_matrix)

    def display_portfolio_iv(self):
        """Render the portfolio results, or an error explaining what is wrong."""
        # A stock that failed to load would silently distort every number
        # (the remaining weights would no longer add up to 100%), so stop.
        if self.failed_tickers:
            for ticker, reason in self.failed_tickers:
                st.error(f"Could not load data for {ticker}: {reason}")
            st.error("Fix or remove the tickers above and try again. Nothing was calculated.")
            return
        if not self.analyzers:
            st.error("Enter at least one ticker with a weight above zero.")
            return
        if len(set(self.tickers)) != len(self.tickers):
            st.error("Each ticker can only be entered once. Combine duplicate rows into one weight.")
            return

        try:
            (nearest_iv, three_month_iv, six_month_iv, one_year_iv,
             nearest_date, three_month_date, six_month_date, one_year_date,
             corr_matrix) = self.calculate_portfolio_iv()
        except Exception as error:
            st.error(f"Unable to calculate portfolio implied volatility. {error}")
            return

        # Tell the user if any stock is running on estimated numbers.
        estimated = [a.ticker for a in self.analyzers if a.data_source == SOURCE_HISTORICAL]
        if estimated:
            st.warning(
                "Live option prices were unavailable for: " + ", ".join(estimated) + ". "
                "Their figures are historical-volatility estimates, not option-implied."
            )

        st.markdown(f"<h3 style='color: {CSS_PRIMARY_COLOR};'>Portfolio Implied Volatility</h3>", unsafe_allow_html=True)
        st.markdown(f"<p style='color: {CSS_TEXT_COLOR};'><strong>Total Portfolio Value:</strong> ${self.total_portfolio_value:,.2f}</p>", unsafe_allow_html=True)

        # --- What is in the portfolio ---------------------------------------
        st.markdown(f"<h4 style='color: {CSS_PRIMARY_COLOR};'>Portfolio Composition</h4>", unsafe_allow_html=True)
        for ticker, weight, price in zip(self.tickers, self.weights, self.current_prices):
            position_value = self.total_portfolio_value * weight
            st.markdown(
                f"<p style='color: {CSS_TEXT_COLOR};'>- {ticker}: {weight*100:.2f}% "
                f"(${position_value:,.2f}, Current Price: ${price:.2f})</p>",
                unsafe_allow_html=True,
            )

        # --- How the stocks move together ------------------------------------
        st.markdown(f"<h4 style='color: {CSS_PRIMARY_COLOR};'>Correlation Matrix</h4>", unsafe_allow_html=True)
        if len(self.tickers) > 1:
            corr_df = pd.DataFrame(corr_matrix, index=self.tickers, columns=self.tickers)
            st.dataframe(corr_df.round(2))
        else:
            st.markdown(f"<p style='color: {CSS_TEXT_COLOR};'>Correlation matrix not available (less than 2 stocks).</p>", unsafe_allow_html=True)

        # --- Portfolio IV at each horizon ------------------------------------
        st.markdown(f"<h4 style='color: {CSS_PRIMARY_COLOR};'>Implied Volatilities</h4>", unsafe_allow_html=True)
        st.markdown(f"<p style='color: {CSS_TEXT_COLOR};'>- <strong>Nearest (Exp: {nearest_date})</strong>: IV: {nearest_iv*100:.2f}%</p>", unsafe_allow_html=True)
        st.markdown(f"<p style='color: {CSS_TEXT_COLOR};'>- <strong>~3 Months (Exp: {three_month_date})</strong>: IV: {three_month_iv*100:.2f}%</p>", unsafe_allow_html=True)
        st.markdown(f"<p style='color: {CSS_TEXT_COLOR};'>- <strong>~6 Months (Exp: {six_month_date})</strong>: IV: {six_month_iv*100:.2f}%</p>", unsafe_allow_html=True)
        st.markdown(f"<p style='color: {CSS_TEXT_COLOR};'>- <strong>~1 Year (Exp: {one_year_date})</strong>: IV: {one_year_iv*100:.2f}%</p>", unsafe_allow_html=True)

        # --- Expected portfolio move: value * IV * sqrt(time) ----------------
        # Same one-standard-deviation idea as for a single stock, applied to
        # the whole portfolio's dollar value. A $1,000,000 portfolio with 24%
        # IV has an expected one-year move of about $240,000 either way.
        st.markdown(f"<h4 style='color: {CSS_PRIMARY_COLOR};'>Expected Portfolio Movements (IV)</h4>", unsafe_allow_html=True)
        ivs = [nearest_iv, three_month_iv, six_month_iv, one_year_iv]
        dates_list = [nearest_date, three_month_date, six_month_date, one_year_date]
        iv_chart = "Expiration Date\tImplied Volatility (%)\tExpected Move ($)\tExpected Move (%)\n"
        for iv, exp_date in zip(ivs, dates_list):
            if not np.isnan(iv):
                years, _ = time_to_expiry(exp_date)
                move_dollars = self.total_portfolio_value * iv * np.sqrt(years)
                move_percent = iv * np.sqrt(years) * 100
                st.markdown(f"<p style='color: {CSS_TEXT_COLOR};'>- By {exp_date}: ±${move_dollars:,.2f} (±{move_percent:.2f}%)</p>", unsafe_allow_html=True)
                iv_chart += f"{exp_date}\t{iv*100:.2f}\t{move_dollars:,.2f}\t{move_percent:.2f}\n"

        # --- Same numbers as tab-separated text for Excel --------------------
        st.markdown(f"<h2 style='color: {CSS_PRIMARY_COLOR};'>Paste this output into cell F1 in Excel File</h2>", unsafe_allow_html=True)
        st.code(iv_chart.strip(), language="text")

        st.markdown(f"<h4 style='color: {CSS_PRIMARY_COLOR};'>Explanation</h4>", unsafe_allow_html=True)
        st.markdown(
            f"<ul style='color: {CSS_TEXT_COLOR};'>"
            "<li><strong>Portfolio IV</strong>: Calculated as a weighted average of individual stock IVs, adjusted for historical correlations (based on 252 days of data).</li>"
            "<li><strong>Expected Portfolio Movements</strong>: Represents the potential portfolio value fluctuation by expiration in dollars and percentages.</li>"
            "<li><strong>Time Frames</strong>: Same as used in the single stock analysis.</li>"
            "</ul>",
            unsafe_allow_html=True,
        )


# =============================================================================
# 6. USER INTERFACE
# =============================================================================


def inject_css():
    """Add the app's custom styling to the page."""
    logo_uri = load_logo_data_uri()
    custom_css = f"""
<style>
  /* Global styles */
  body {{
    background: linear-gradient(135deg, {CSS_BACKGROUND_COLOR}, white);
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    scroll-behavior: smooth;
  }}
  /* Banner at the top of the page showing the fund logo */
  .header-container {{
    width: 100%;
    aspect-ratio: 3 / 1;
    background: url('{logo_uri}') center center no-repeat;
    background-size: contain;
    margin: 20px auto;
  }}
  /* Dark bar showing the company name and price after an analysis */
  .top-bar {{
    background-color: #0D1117;
    padding: 20px;
    border-radius: 4px;
    margin: 10px auto;
    width: 90%;
  }}
  .top-bar-content {{
    display: flex;
    justify-content: space-between;
    align-items: center;
  }}
  .ticker-title {{ color: white; font-size: 24px; font-weight: 700; }}
  .price-value  {{ color: white; font-size: 24px; font-weight: 600; }}
  /* Copyable data blocks */
  code, pre {{
    background-color: #F3F4F6;
    color: #1F2937;
    font-size: 14px;
    border-radius: 6px;
    padding: 10px;
    display: block;
    white-space: pre-wrap;
    word-break: break-word;
  }}
  /* Buttons, with a smooth hover animation */
  .stButton > button {{
    background-color: {CSS_ACCENT_COLOR};
    color: white;
    border: none;
    border-radius: 5px;
    padding: 10px 20px;
    font-weight: bold;
    transition: background-color 0.3s, transform 0.3s;
  }}
  .stButton > button:hover {{
    background-color: {CSS_PRIMARY_COLOR};
    color: white;
    transform: scale(1.05);
    cursor: pointer;
  }}
  /* Sidebar */
  [data-testid="stSidebar"] {{
    background-color: white;
  }}
</style>
"""
    st.markdown(custom_css, unsafe_allow_html=True)


def render_header():
    """Show the logo banner at the top of every page."""
    st.markdown('<div class="header-container"></div>', unsafe_allow_html=True)


def render_data_source_notice(analyzer):
    """Tell the user where the numbers came from when it was not Yahoo options.

    Also lists why each earlier source failed, which is the first thing to
    read when the hosted app misbehaves.
    """
    if analyzer.data_source == SOURCE_HISTORICAL:
        st.warning(
            "Live option prices could not be loaded, so the values labelled IV below are "
            "estimates based on the past year's realized volatility. They are not "
            "option-implied, and the expiration dates are stand-ins."
        )
    elif analyzer.data_source == SOURCE_EOD:
        st.info("Yahoo Finance was unavailable, so option prices come from EOD Historical Data.")

    if analyzer.source_errors:
        with st.expander("Why? Data source details"):
            for source_name, reason in analyzer.source_errors:
                st.write(f"- **{source_name}**: {reason}")


def render_top_bar(analyzer):
    """Show the dark bar with the company name and current price."""
    st.markdown(
        f"""
        <div class="top-bar">
          <div class="top-bar-content">
            <span class="ticker-title">{html.escape(analyzer.company_name).upper()} ({analyzer.ticker})</span>
            <span class="price-value">${analyzer.current_price:,.2f}</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_math_breakdown(analyzer):
    """Render the 'For Nerds' section: the Black-Scholes math, step by step.

    Uses the nearest-horizon option from the metrics that were already
    computed, so it needs no extra downloads.
    """
    metrics = analyzer.get_iv_by_timeframes()
    sigma = metrics[0]             # Nearest implied volatility
    expiration_date = metrics[4]   # Its expiration date
    K = metrics[8]                 # Its strike
    option_type = metrics[12].lower()

    S = analyzer.current_price
    T, _ = time_to_expiry(expiration_date)
    r = analyzer.risk_free_rate

    # Rebuild the option price from the solved volatility.
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    price = bs_price(S, K, T, r, sigma, option_type)

    st.markdown(f"<h4 style='color: {CSS_PRIMARY_COLOR};'>Black-Scholes Inputs</h4>", unsafe_allow_html=True)
    st.code(
        f"S = Current Stock Price = {S:.2f}\n"
        f"K = Strike Price = {K:.2f}\n"
        f"T = Time to Expiry = {T:.4f} years\n"
        f"r = Risk-Free Rate = {r:.4f}\n"
        f"σ = Implied Volatility = {sigma:.4f}\n"
        f"Type = {option_type.upper()}",
        language="text",
    )

    st.markdown(f"<h4 style='color: {CSS_PRIMARY_COLOR};'>Black-Scholes Calculation</h4>", unsafe_allow_html=True)
    st.code(
        f"d1 = (ln(S / K) + (r + 0.5 * σ²) * T) / (σ * sqrt(T)) = {d1:.4f}\n"
        f"d2 = d1 - σ * sqrt(T) = {d2:.4f}\n\n"
        f"Option Price ≈ {price:.4f}",
        language="text",
    )

    st.markdown(f"<h4 style='color: {CSS_PRIMARY_COLOR};'>Expected Price Movement (IV)</h4>", unsafe_allow_html=True)
    expected_move = S * sigma * np.sqrt(T)
    st.code(
        f"Expected Move = S * σ * sqrt(T) = {S:.2f} * {sigma:.4f} * sqrt({T:.4f}) = ±${expected_move:.2f}",
        language="text",
    )

    st.markdown(f"<h4 style='color: {CSS_PRIMARY_COLOR};'>Solving for σ using Newton-Raphson</h4>", unsafe_allow_html=True)
    st.markdown(
        r"""
To compute the implied volatility σ, we use the Newton-Raphson method:

$$
σ_{n+1} = σ_n - \frac{f(σ_n)}{f'(σ_n)}
$$

**At each step**, we:
1. Compute the Black-Scholes price using the current estimate of σ
2. Calculate Vega using the derivative of the BS formula
3. Adjust σ accordingly

**Example First Iteration (Starting with σ = 0.3000):**
"""
    )

    # Work through the first Newton step by hand so the user can follow it.
    sigma_guess = 0.3
    price_at_guess = bs_price(S, K, T, r, sigma_guess, option_type)
    vega = bs_vega(S, K, T, r, sigma_guess)
    sigma_next = sigma_guess - (price_at_guess - price) / max(vega, 1e-8)
    st.code(
        f"Start with σ = 0.3000\n\n"
        f"BS(σ) = {price_at_guess:.4f}\n"
        f"Vega = {vega:.4f}\n\n"
        f"σ₁ = σ₀ - (BS(σ₀) - OptionPrice) / Vega\n"
        f"= 0.3000 - ({price_at_guess:.4f} - {price:.4f}) / {vega:.4f}\n"
        f"= {sigma_next:.4f}",
        language="text",
    )
    st.markdown(
        "This process continues iteratively until the price difference is within the "
        "precision threshold (1e-8). Typically, convergence happens within 5 to 10 iterations."
    )


def render_single_stock_page():
    """Page 1: analyze one ticker and show the results in three tabs."""
    st.markdown(f"<h1 style='color: {CSS_PRIMARY_COLOR};'>📈 Implied Volatility Calculator</h1>", unsafe_allow_html=True)
    st.markdown(f"<p style='color: {CSS_TEXT_COLOR};'>Enter a stock ticker to retrieve its implied volatility metrics, simulation charts and Excel data outputs.</p>", unsafe_allow_html=True)
    ticker_input = st.text_input("Enter a stock ticker:", "AAPL", key="stock_ticker_input")

    # Everything below only runs when the button is pressed.
    if not st.button("Analyze"):
        return

    try:
        with st.spinner("Loading market data..."):
            analyzer = ImpliedVolatilityAnalyzer(ticker_input)
            analyzer.get_iv_by_timeframes()  # Download everything up front.

        render_data_source_notice(analyzer)
        render_top_bar(analyzer)

        overview_tab, monte_carlo_tab, excel_tab = st.tabs(["Overview", "Monte Carlo", "Excel Data"])
        with overview_tab:
            with st.container(border=True):
                analyzer.display_iv_metrics()
            with st.expander("🧠 For Nerds: Show Full Math & Formulas"):
                try:
                    render_math_breakdown(analyzer)
                except Exception as error:
                    st.warning(f"Could not display full math breakdown: {error}")
        with monte_carlo_tab:
            with st.container(border=True):
                st.markdown(f"<h2 style='color: {CSS_PRIMARY_COLOR};'>Monte Carlo Simulation</h2>", unsafe_allow_html=True)
                analyzer.monte_carlo_simulation()
        with excel_tab:
            with st.container(border=True):
                analyzer.display_data_for_excel()
    except Exception as error:
        # Show the real reason. A hidden error is much harder to fix.
        st.error(f"Error: {error}")


def render_portfolio_page():
    """Page 2: enter up to 12 tickers and weights, get the portfolio's IV."""
    st.markdown(f"<h1 style='color: {CSS_PRIMARY_COLOR};'>📊 Portfolio Implied Volatility</h1>", unsafe_allow_html=True)
    st.markdown(f"<p style='color: {CSS_TEXT_COLOR};'>Enter up to 12 stocks, with their respective weights and total portfolio value to calculate the portfolio’s implied volatility and expected movements.</p>", unsafe_allow_html=True)
    total_portfolio_value = st.number_input("Total Portfolio Value ($):", min_value=0.0, value=1000000.0, step=1000.0, format="%.2f")

    # Two columns: tickers on the left, their weights on the right.
    ticker_column, weight_column = st.columns([2, 1])
    with ticker_column:
        st.markdown(f"<h4 style='color: {CSS_PRIMARY_COLOR};'>Stock Tickers</h4>", unsafe_allow_html=True)
        tickers = []
        for i in range(12):
            value = st.text_input(f"Stock {i+1}:", key=f"ticker_{i}")
            tickers.append(value.strip().upper() if value else "")
    with weight_column:
        st.markdown(f"<h4 style='color: {CSS_PRIMARY_COLOR};'>Weights (%)</h4>", unsafe_allow_html=True)
        weights = []
        for i in range(12):
            weights.append(st.number_input(f"Weight {i+1} (%):", min_value=0.0, max_value=100.0, value=0.0, step=0.1, key=f"weight_{i}"))

    if not st.button("Calculate Portfolio IV"):
        return

    # Only rows that have a ticker count toward the 100% total.
    total_weight = sum(weight for ticker, weight in zip(tickers, weights) if ticker)
    if abs(total_weight - 100.0) > 0.01:
        st.error(f"Total weight must equal 100%. Current total: {total_weight:.2f}%")
    elif total_portfolio_value <= 0:
        st.error("Total portfolio value must be greater than zero.")
    else:
        try:
            with st.spinner("Loading market data..."):
                portfolio = PortfolioImpliedVolatilityAnalyzer(tickers, weights, total_portfolio_value)
            with st.container(border=True):
                portfolio.display_portfolio_iv()
        except Exception as error:
            st.error(f"Error: {error}")


def main():
    """Entry point: page setup, styling, then whichever page is selected."""
    # set_page_config must be the first Streamlit call on the page.
    st.set_page_config(
        page_title="Implied Volatility & Portfolio Analysis",
        page_icon=str(LOGO_PATH) if LOGO_PATH.exists() else "📈",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_css()
    render_header()

    st.sidebar.markdown(f"<h2 style='color: {CSS_PRIMARY_COLOR};'>Navigation</h2>", unsafe_allow_html=True)
    page = st.sidebar.selectbox("Select a page:", ["Implied Volatility Calculator", "Portfolio Implied Volatility"])

    if page == "Implied Volatility Calculator":
        render_single_stock_page()
    else:
        render_portfolio_page()


# Streamlit runs this file as a script, so __name__ is "__main__" there.
# Importing the file (as the tests do) defines everything without drawing a page.
if __name__ == "__main__":
    main()

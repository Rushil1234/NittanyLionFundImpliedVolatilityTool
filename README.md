# Nittany Lion Fund Implied Volatility Tool

A Streamlit app that turns live option prices into implied volatility (IV) figures the fund can paste into its Excel models.

It has two pages:

- **Implied Volatility Calculator**: enter one ticker and get its at-the-money IV at four horizons (nearest, ~3 months, ~6 months, ~1 year), the expected price move for each, historical volatility for comparison, a Monte Carlo chart, and copy-ready blocks for Excel.
- **Portfolio Implied Volatility**: enter up to 12 tickers and weights and get the portfolio's IV and expected dollar move, using the historical correlation between the holdings.

## Run it on your own machine

```
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Where the data comes from

The app tries three sources in order and tells you on screen whenever it is not using the first one:

1. **Yahoo Finance** (through `yfinance`). Free, no key needed.
2. **EOD Historical Data** options. Only used if you supply a token (see below). The options endpoint needs a paid EOD plan.
3. **Historical-volatility estimate**. If no option prices are available at all, the app shows the past year's realized volatility instead of IV and labels it clearly as an estimate.

If a source fails, open "Why? Data source details" under the warning to see the exact reason.

## Optional: EOD Historical Data token

Never put the token in the code. Supply it as a secret named `EOD_API_TOKEN`:

- **Streamlit Community Cloud**: open the app's Settings, then Secrets, and add
  ```
  EOD_API_TOKEN = "your-token-here"
  ```
- **Locally**: put the same line in `.streamlit/secrets.toml` (already git-ignored), or set an `EOD_API_TOKEN` environment variable.

## Deploy on Streamlit Community Cloud

1. Sign in at https://share.streamlit.io with the GitHub account that owns this repo.
2. Choose "Create app", then "Deploy a public app from GitHub".
3. Pick this repository, branch `main`, main file `streamlit_app.py`.
4. Under Advanced settings choose Python 3.12, and add the `EOD_API_TOKEN` secret if you have one.
5. Deploy. Every push to `main` redeploys automatically.

## Tests

The tests use a fake Yahoo Finance, so they need no network connection.

```
pip install pytest
python -m pytest tests
```

## How the numbers are calculated

- **Implied volatility**: for each horizon the app takes the option whose strike is closest to the current stock price, uses the midpoint of its bid and ask (or the last trade if there is no quote), and solves the Black-Scholes formula for the volatility that produces that price.
- **Expected move**: `price x IV x sqrt(years to expiration)`.
- **Historical volatility**: standard deviation of daily log returns, annualized with 252 trading days.
- **Portfolio IV**: `sqrt(sum of w_i x w_j x IV_i x IV_j x correlation_ij)`, with correlations taken from the last 252 trading days of returns.
- **Monte Carlo**: daily log returns drawn from a zero-mean normal distribution, scaled from the 1-year IV, over 365 calendar days.

The code in `streamlit_app.py` is commented section by section if you want the details.

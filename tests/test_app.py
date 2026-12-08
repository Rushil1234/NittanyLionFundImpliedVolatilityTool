"""
Tests for the Implied Volatility Tool.

Nothing here touches the network. Yahoo Finance is replaced with a fake that
serves option prices generated from a known volatility, so the tests can check
that the app recovers that volatility.

Run with:  python -m pytest tests
"""

import sys
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import streamlit as st

# Make the app importable from the repo root.
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import streamlit_app as app  # noqa: E402

TRUE_VOL = 0.25      # Volatility used to price the fake options.
SPOT = 100.0         # Fake stock price.
STRIKES = [90.0, 95.0, 100.0, 105.0, 110.0]


def _expirations():
    """Fake expirations: one that is too close, then ~1, 3, 6 and 12 months."""
    today = date.today()
    return [(today + timedelta(days=d)).strftime("%Y-%m-%d") for d in (1, 30, 91, 182, 365)]


def _fake_closes(days):
    """A deterministic price history ending exactly at SPOT."""
    rng = np.random.default_rng(0)
    returns = rng.normal(0, 0.015, size=days - 1)
    prices = SPOT * np.exp(np.concatenate([[0.0], np.cumsum(returns)]))
    prices = prices * (SPOT / prices[-1])
    index = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=days)
    return pd.Series(prices, index=index)


class FakeTicker:
    """Stands in for yfinance.Ticker. Set `blocked` to imitate a Yahoo outage."""

    blocked = False          # Everything fails, like a rate-limited server.
    options_blocked = False  # Only the option endpoints fail.

    def __init__(self, symbol):
        self.symbol = symbol

    def _check(self, options=False):
        if FakeTicker.blocked or (options and FakeTicker.options_blocked):
            raise RuntimeError("Too Many Requests")

    @property
    def info(self):
        self._check(options=True)  # Quote summary shares the option endpoints' limits.
        return {"regularMarketPrice": SPOT, "longName": f"{self.symbol} Inc."}

    @property
    def fast_info(self):
        self._check()
        return {"lastPrice": SPOT}

    @property
    def options(self):
        self._check(options=True)
        return tuple(_expirations())

    def option_chain(self, expiration):
        self._check(options=True)
        years, _ = app.time_to_expiry(expiration)

        def side(flag):
            prices = [app.bs_price(SPOT, k, years, 0.04, TRUE_VOL, flag) for k in STRIKES]
            return pd.DataFrame({
                "strike": STRIKES,
                "lastPrice": prices,
                "bid": [p * 0.99 for p in prices],
                "ask": [p * 1.01 for p in prices],
            })

        return SimpleNamespace(calls=side("call"), puts=side("put"))

    def history(self, period="1mo"):
        self._check()
        days = int(period.rstrip("d"))
        if self.symbol == "^IRX":
            return pd.DataFrame({"Close": [4.0] * days})  # 4% T-bill yield
        return pd.DataFrame({"Close": _fake_closes(days)})


@pytest.fixture(autouse=True)
def fake_market(monkeypatch):
    """Use the fake Yahoo, start with empty caches and no API token."""
    FakeTicker.blocked = False
    FakeTicker.options_blocked = False
    monkeypatch.setattr(app.yf, "Ticker", FakeTicker)
    monkeypatch.delenv(app.EOD_TOKEN_NAME, raising=False)
    st.cache_data.clear()
    yield
    st.cache_data.clear()


# ----------------------------------------------------------------------------
# Math
# ----------------------------------------------------------------------------

@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("vol", [0.15, 0.25, 0.80, 2.50])
@pytest.mark.parametrize("strike", [70.0, 100.0, 140.0])
def test_implied_volatility_recovers_the_volatility_used_to_price(option_type, vol, strike):
    price = app.bs_price(SPOT, strike, 0.5, 0.04, vol, option_type)
    solved = app.implied_volatility(price, SPOT, strike, 0.5, 0.04, option_type)
    # Deep in/out-of-the-money options barely react to volatility, so the
    # price is checked rather than the volatility itself.
    assert app.bs_price(SPOT, strike, 0.5, 0.04, solved, option_type) == pytest.approx(price, abs=1e-6)


def test_implied_volatility_is_nan_for_impossible_prices():
    # A call cannot be worth less than its intrinsic value or more than the stock.
    assert np.isnan(app.implied_volatility(1.0, 100.0, 50.0, 0.5, 0.04, "call"))
    assert np.isnan(app.implied_volatility(150.0, 100.0, 100.0, 0.5, 0.04, "call"))
    assert np.isnan(app.implied_volatility(float("nan"), 100.0, 100.0, 0.5, 0.04, "call"))
    assert np.isnan(app.implied_volatility(0.0, 100.0, 100.0, 0.5, 0.04, "put"))


def test_portfolio_volatility_matches_the_two_asset_formula():
    corr = np.array([[1.0, 0.3], [0.3, 1.0]])
    expected = np.sqrt(0.6**2 * 0.2**2 + 0.4**2 * 0.5**2 + 2 * 0.6 * 0.4 * 0.2 * 0.5 * 0.3)
    assert app.portfolio_volatility([0.2, 0.5], [0.6, 0.4], corr) == pytest.approx(expected)


def test_simulated_paths_have_the_requested_annual_volatility():
    np.random.seed(1)
    paths = app.simulate_price_paths(100.0, 0.30, 366, 4000)
    one_year_log_returns = np.log(paths[-1, :] / paths[0, :])
    assert one_year_log_returns.std() == pytest.approx(0.30, rel=0.05)


# ----------------------------------------------------------------------------
# Single stock
# ----------------------------------------------------------------------------

def test_live_data_recovers_the_market_volatility_at_every_horizon():
    analyzer = app.ImpliedVolatilityAnalyzer("TEST")
    metrics = analyzer.get_iv_by_timeframes()

    assert analyzer.data_source == app.SOURCE_YAHOO
    assert analyzer.company_name == "TEST Inc."
    assert analyzer.risk_free_rate == pytest.approx(0.04)
    assert list(metrics[0:4]) == pytest.approx([TRUE_VOL] * 4, abs=0.02)
    assert list(metrics[8:12]) == [100.0] * 4  # At-the-money strike every time.


def test_nearest_horizon_skips_an_expiration_that_is_days_away():
    analyzer = app.ImpliedVolatilityAnalyzer("TEST")
    nearest_date = analyzer.get_iv_by_timeframes()[4]
    assert nearest_date == _expirations()[1]  # The 30-day one, not tomorrow's.


def test_at_the_money_lookup_uses_the_closest_strike_even_with_duplicate_row_labels():
    # Calls and puts both labelled 0..n, as a raw concat of the two would be.
    analyzer = app.ImpliedVolatilityAnalyzer("TEST")
    expiration = _expirations()[2]
    years, _ = app.time_to_expiry(expiration)
    calls = pd.DataFrame({"strike": [80.0, 120.0], "flag": "call"})
    puts = pd.DataFrame({"strike": [60.0, 101.0], "flag": "put"})
    chain = pd.concat([calls, puts])
    chain["lastPrice"] = [
        app.bs_price(SPOT, row.strike, years, 0.04, TRUE_VOL, row.flag) for row in chain.itertuples()
    ]
    iv, strike, flag = analyzer.calculate_iv(chain, expiration)
    assert (strike, flag) == (101.0, "put")
    assert iv == pytest.approx(TRUE_VOL, abs=1e-4)


def test_when_options_are_blocked_the_app_falls_back_to_historical_volatility():
    # This is the situation the hosted app was in. It used to crash with
    # "Fallback IV estimation failed: -1".
    FakeTicker.options_blocked = True
    analyzer = app.ImpliedVolatilityAnalyzer("TEST")
    metrics = analyzer.get_iv_by_timeframes()

    assert analyzer.data_source == app.SOURCE_HISTORICAL
    assert analyzer.current_price == pytest.approx(SPOT)
    expected = app.annualized_volatility(_fake_closes(253))
    assert list(metrics[0:4]) == pytest.approx([expected] * 4)
    assert not np.isnan(analyzer.get_historical_volatility(30))
    # The reason Yahoo failed is kept so the UI can show it.
    assert "Too Many Requests" in analyzer.source_errors[0][1]


def test_when_everything_is_blocked_the_error_says_why():
    FakeTicker.blocked = True
    with pytest.raises(RuntimeError) as raised:
        app.ImpliedVolatilityAnalyzer("TEST")
    message = str(raised.value)
    assert "Too Many Requests" in message
    assert app.EOD_TOKEN_NAME in message


def test_eod_price_history_is_used_when_yahoo_is_down_and_a_token_is_set(monkeypatch):
    FakeTicker.blocked = True
    monkeypatch.setenv(app.EOD_TOKEN_NAME, "test-token")
    closes = _fake_closes(300)
    rows = [{"date": d.strftime("%Y-%m-%d"), "adjusted_close": float(p)} for d, p in closes.items()]

    def fake_get(url, params=None, timeout=None):
        assert params["api_token"] == "test-token"
        assert timeout is not None
        if "/api/options/" in url:
            return SimpleNamespace(status_code=403, json=lambda: {})  # Free plan
        return SimpleNamespace(status_code=200, json=lambda: rows)

    monkeypatch.setattr(app.requests, "get", fake_get)
    analyzer = app.ImpliedVolatilityAnalyzer("TEST")

    assert analyzer.data_source == app.SOURCE_HISTORICAL
    assert analyzer.current_price == pytest.approx(SPOT)
    assert [name for name, _ in analyzer.source_errors] == [
        "Yahoo Finance options", "EOD Historical Data options",
    ]


def test_eod_option_chains_are_parsed_in_both_layouts():
    documented = {
        "lastTradePrice": 100.0,
        "data": [{"expirationDate": "2030-01-18", "options": {
            "CALL": [{"strike": 100, "lastPrice": 5.0, "bid": 4.9, "ask": 5.1}],
            "PUT": [{"strike": 100, "lastPrice": 4.0, "bid": 3.9, "ask": 4.1}],
        }}],
    }
    legacy = {
        "underlying_price": 100.0,
        "options": {"2030-01-18": {
            "calls": [{"strike": "100", "lastPrice": "5.0"}],
            "puts": [{"strike": "100", "lastPrice": "4.0"}],
        }},
    }
    for payload in (documented, legacy):
        price, chains = app._parse_eod_options(payload)
        assert price == 100.0
        chain = chains["2030-01-18"]
        assert list(chain["flag"]) == ["call", "put"]
        assert list(chain["strike"]) == [100.0, 100.0]


@pytest.mark.parametrize("bad", ["", "   ", "AAPL/../x", "A B", "TOOLONGTICKERSYMBOL"])
def test_invalid_tickers_are_rejected_before_any_request(bad):
    with pytest.raises(ValueError):
        app.ImpliedVolatilityAnalyzer(bad)


# ----------------------------------------------------------------------------
# Portfolio
# ----------------------------------------------------------------------------

def test_portfolio_of_identical_stocks_has_the_same_volatility_as_one_stock():
    # Both fake stocks share one price history, so they are perfectly correlated.
    portfolio = app.PortfolioImpliedVolatilityAnalyzer(["AAA", "BBB", ""], [60.0, 40.0, 0.0], 1_000_000)
    result = portfolio.calculate_portfolio_iv()
    assert portfolio.weights == [0.6, 0.4]
    assert list(result[0:4]) == pytest.approx([TRUE_VOL] * 4, abs=0.02)
    assert result[8].shape == (2, 2)


def test_single_stock_portfolio_is_allowed():
    portfolio = app.PortfolioImpliedVolatilityAnalyzer(["AAA"], [100.0], 1_000_000)
    assert portfolio.calculate_portfolio_iv()[3] == pytest.approx(TRUE_VOL, abs=0.02)


def test_a_ticker_that_fails_to_load_does_not_leave_its_weight_behind():
    portfolio = app.PortfolioImpliedVolatilityAnalyzer(["AAA", "bad ticker"], [50.0, 50.0], 1_000_000)
    assert portfolio.tickers == ["AAA"]
    assert portfolio.weights == [0.5]
    assert [ticker for ticker, _ in portfolio.failed_tickers] == ["bad ticker"]


# ----------------------------------------------------------------------------
# Whole app, driven the way a user would
# ----------------------------------------------------------------------------

def _run_app():
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(str(REPO_ROOT / "streamlit_app.py"), default_timeout=60).run()


def test_clicking_analyze_renders_all_three_tabs_without_errors():
    at = _run_app()
    at.button[0].click().run()
    assert not at.exception and not at.error and not at.warning
    assert len(at.tabs) == 3
    assert len(at.code) >= 8  # Four Excel blocks plus the math breakdown.


def test_clicking_analyze_while_options_are_blocked_warns_instead_of_crashing():
    FakeTicker.options_blocked = True
    at = _run_app()
    at.button[0].click().run()
    assert not at.exception and not at.error
    assert any("not" in w.value and "option-implied" in w.value for w in at.warning)


def test_portfolio_page_calculates_for_two_stocks():
    at = _run_app()
    at.sidebar.selectbox[0].select("Portfolio Implied Volatility").run()
    at.text_input(key="ticker_0").set_value("AAA")
    at.text_input(key="ticker_1").set_value("BBB")
    at.number_input(key="weight_0").set_value(60.0)
    at.number_input(key="weight_1").set_value(40.0)
    at.run()
    at.button[0].click().run()
    assert not at.exception and not at.error
    assert len(at.code) == 1  # The Excel block.

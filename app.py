from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from portfolio_optimizer import (
    DEFAULT_RISK_FREE_RATE,
    build_return_matrix,
    fixed_n_selection,
    load_data,
    optimize_portfolio,
    portfolio_metrics,
    stock_statistics,
)


st.set_page_config(page_title="NIFTY 50 Portfolio Optimizer", layout="wide")

st.title("NIFTY 50 Portfolio Optimization")
st.caption("Financial Engineering metrics plus Operations Research optimization")

data_dir = Path("data")
historical, summary, metadata = load_data(data_dir)

with st.sidebar:
    st.header("Inputs")
    years = st.slider("Recent years for analysis", 2, 10, 5)
    investment = st.number_input("Investment amount", min_value=10000, value=100000, step=10000)
    risk_free_rate = st.number_input("Risk-free rate", min_value=0.0, max_value=0.20, value=DEFAULT_RISK_FREE_RATE, step=0.005)
    max_weight = st.slider("Maximum stock weight", 0.05, 0.40, 0.20, 0.01)
    sector_limit = st.slider("Maximum sector weight", 0.10, 0.70, 0.35, 0.01)
    objective = st.selectbox(
        "Objective",
        ["Maximum Sharpe", "Minimum Risk", "Target Return Minimum Risk", "Fixed N Stocks"],
    )
    target_return = st.slider("Target annual return", 0.05, 0.50, 0.18, 0.01)
    fixed_stocks = st.slider("Number of stocks", 5, 20, 12)

prices, returns = build_return_matrix(historical, years=years)
stats = stock_statistics(historical, returns, risk_free_rate).loc[returns.columns]

if objective == "Maximum Sharpe":
    weights = optimize_portfolio(returns, stats, "max_sharpe", max_weight=max_weight, sector_limit=sector_limit, risk_free_rate=risk_free_rate)
elif objective == "Minimum Risk":
    weights = optimize_portfolio(returns, stats, "min_variance", max_weight=max_weight, sector_limit=sector_limit, risk_free_rate=risk_free_rate)
elif objective == "Target Return Minimum Risk":
    weights = optimize_portfolio(
        returns,
        stats,
        "min_variance",
        target_return=target_return,
        max_weight=max_weight,
        sector_limit=sector_limit,
        risk_free_rate=risk_free_rate,
    )
else:
    weights = fixed_n_selection(
        returns,
        stats,
        n_select=fixed_stocks,
        max_weight=max_weight,
        sector_limit=sector_limit,
        risk_free_rate=risk_free_rate,
    )

result = portfolio_metrics(objective, weights, returns, stats, risk_free_rate)
allocation = pd.DataFrame(
    {
        "Ticker": result.weights.index,
        "Company": stats.loc[result.weights.index, "Company_Name"].values,
        "Sector": stats.loc[result.weights.index, "Sector"].values,
        "Weight": result.weights.values,
        "Amount": result.weights.values * investment,
    }
)

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Expected return", f"{result.expected_return:.2%}")
c2.metric("Volatility", f"{result.volatility:.2%}")
c3.metric("Sharpe", f"{result.sharpe:.2f}")
c4.metric("Beta", f"{result.beta:.2f}")
c5.metric("Max drawdown", f"{result.max_drawdown:.2%}")

st.subheader("Optimal Allocation")
st.dataframe(
    allocation.style.format({"Weight": "{:.2%}", "Amount": "₹{:,.0f}"}),
    use_container_width=True,
)

st.subheader("Sector Allocation")
sector_allocation = allocation.groupby("Sector", as_index=False)["Weight"].sum().sort_values("Weight", ascending=False)
st.bar_chart(sector_allocation.set_index("Sector"))

st.subheader("Top Stock Metrics")
top_stats = stats.sort_values("Sharpe", ascending=False).head(15)[
    ["Company_Name", "Sector", "Expected_Return", "Volatility", "Sharpe", "Beta", "PE_Ratio"]
]
st.dataframe(
    top_stats.style.format(
        {
            "Expected_Return": "{:.2%}",
            "Volatility": "{:.2%}",
            "Sharpe": "{:.2f}",
            "Beta": "{:.2f}",
            "PE_Ratio": "{:.2f}",
        }
    ),
    use_container_width=True,
)

st.caption(f"Dataset: {metadata['dataset_name']} | Stocks used: {len(returns.columns)} | Latest date: {prices.index.max().date()}")

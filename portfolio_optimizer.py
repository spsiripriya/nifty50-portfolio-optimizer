from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".mplconfig"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.optimize import minimize


TRADING_DAYS = 252
DEFAULT_RISK_FREE_RATE = 0.065


@dataclass
class PortfolioResult:
    name: str
    weights: pd.Series
    expected_return: float
    volatility: float
    sharpe: float
    beta: float
    max_drawdown: float


def load_data(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    historical = pd.read_csv(data_dir / "nifty50_historical_data.csv")
    summary = pd.read_csv(data_dir / "nifty50_summary_statistics.csv")
    with open(data_dir / "metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)

    historical["Date"] = pd.to_datetime(historical["Date"], utc=True).dt.tz_convert(None)
    historical = historical.sort_values(["Date", "Ticker"])
    historical = historical.drop_duplicates(["Date", "Ticker"], keep="last")
    historical = historical[historical["Close"].gt(0)]
    return historical, summary, metadata


def build_return_matrix(historical: pd.DataFrame, years: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    cutoff = historical["Date"].max() - pd.DateOffset(years=years)
    recent = historical[historical["Date"].ge(cutoff)].copy()
    prices = recent.pivot(index="Date", columns="Ticker", values="Close").sort_index()
    min_obs = int(TRADING_DAYS * years * 0.65)
    prices = prices.dropna(axis=1, thresh=min_obs).ffill().dropna(axis=1)
    returns = prices.pct_change().replace([np.inf, -np.inf], np.nan).dropna(how="all")
    returns = returns.dropna(axis=1, thresh=int(len(returns) * 0.9)).fillna(0)
    return prices[returns.columns], returns


def stock_statistics(
    historical: pd.DataFrame,
    returns: pd.DataFrame,
    risk_free_rate: float,
) -> pd.DataFrame:
    latest = (
        historical.sort_values("Date")
        .groupby("Ticker")
        .tail(1)
        .set_index("Ticker")[["Company_Name", "Sector", "Market_Cap", "PE_Ratio", "Beta"]]
    )
    mu = returns.mean() * TRADING_DAYS
    vol = returns.std() * np.sqrt(TRADING_DAYS)
    sharpe = (mu - risk_free_rate) / vol.replace(0, np.nan)
    stats = pd.DataFrame(
        {
            "Expected_Return": mu,
            "Volatility": vol,
            "Sharpe": sharpe,
        }
    ).join(latest, how="left")
    return stats.sort_values("Sharpe", ascending=False)


def portfolio_metrics(
    name: str,
    weights: pd.Series,
    returns: pd.DataFrame,
    stats: pd.DataFrame,
    risk_free_rate: float,
) -> PortfolioResult:
    weights = weights[weights.gt(1e-8)].sort_values(ascending=False)
    aligned_returns = returns[weights.index]
    mu = aligned_returns.mean() * TRADING_DAYS
    cov = aligned_returns.cov() * TRADING_DAYS
    expected_return = float(weights @ mu)
    volatility = float(np.sqrt(weights @ cov @ weights))
    sharpe = (expected_return - risk_free_rate) / volatility if volatility > 0 else np.nan
    beta = float(weights @ stats.loc[weights.index, "Beta"].fillna(1.0))
    portfolio_daily = aligned_returns @ weights
    wealth = (1 + portfolio_daily).cumprod()
    drawdown = wealth / wealth.cummax() - 1
    return PortfolioResult(name, weights, expected_return, volatility, sharpe, beta, float(drawdown.min()))


def _sector_constraint_matrix(tickers: list[str], stats: pd.DataFrame, sector_limit: float):
    sectors = stats.loc[tickers, "Sector"].fillna("Unknown")
    constraints = []
    for sector in sectors.unique():
        mask = (sectors == sector).astype(float).to_numpy()
        constraints.append({"type": "ineq", "fun": lambda w, m=mask: sector_limit - float(m @ w)})
    return constraints


def optimize_portfolio(
    returns: pd.DataFrame,
    stats: pd.DataFrame,
    objective: str,
    target_return: float | None = None,
    max_weight: float = 0.2,
    min_weight: float = 0.0,
    sector_limit: float = 0.35,
    tickers: list[str] | None = None,
    risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
) -> pd.Series:
    if tickers is None:
        tickers = list(returns.columns)
    tickers = [t for t in tickers if t in returns.columns]
    if not tickers:
        raise ValueError("No valid tickers were supplied.")

    r = returns[tickers]
    mu = r.mean().to_numpy() * TRADING_DAYS
    cov = r.cov().to_numpy() * TRADING_DAYS
    n = len(tickers)

    if min_weight * n > 1:
        raise ValueError("Minimum weight is infeasible for the number of selected stocks.")
    bounds = [(min_weight, max_weight) for _ in range(n)]
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]
    constraints.extend(_sector_constraint_matrix(tickers, stats, sector_limit))
    if target_return is not None:
        constraints.append({"type": "ineq", "fun": lambda w: float(w @ mu) - target_return})

    def variance(w: np.ndarray) -> float:
        return float(w @ cov @ w)

    def neg_sharpe(w: np.ndarray) -> float:
        vol = np.sqrt(max(variance(w), 1e-12))
        return -float((w @ mu - risk_free_rate) / vol)

    objective_fn = neg_sharpe if objective == "max_sharpe" else variance
    x0 = np.full(n, 1 / n)
    result = minimize(objective_fn, x0, method="SLSQP", bounds=bounds, constraints=constraints, options={"maxiter": 2000})
    if not result.success:
        raise RuntimeError(f"Optimization failed: {result.message}")
    weights = pd.Series(result.x, index=tickers)
    weights[weights.lt(1e-6)] = 0
    return weights / weights.sum()


def fixed_n_selection(
    returns: pd.DataFrame,
    stats: pd.DataFrame,
    n_select: int = 12,
    max_weight: float = 0.18,
    sector_limit: float = 0.3,
    risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
) -> pd.Series:
    scores = stats.loc[returns.columns].copy()
    scores["RankScore"] = scores["Sharpe"].rank(pct=True) + scores["Expected_Return"].rank(pct=True) - scores["Volatility"].rank(pct=True)
    candidates = list(scores.sort_values("RankScore", ascending=False).head(max(n_select * 3, n_select)).index)

    selected: list[str] = []
    sector_counts: dict[str, int] = {}
    for ticker in candidates:
        sector = str(stats.loc[ticker, "Sector"])
        allowed_count = max(1, int(np.floor(n_select * sector_limit / max_weight)))
        if sector_counts.get(sector, 0) >= allowed_count:
            continue
        selected.append(ticker)
        sector_counts[sector] = sector_counts.get(sector, 0) + 1
        if len(selected) == n_select:
            break

    if len(selected) < n_select:
        for ticker in candidates:
            if ticker not in selected:
                selected.append(ticker)
            if len(selected) == n_select:
                break

    return optimize_portfolio(
        returns,
        stats,
        objective="max_sharpe",
        max_weight=max_weight,
        min_weight=min(0.02, 1 / n_select),
        sector_limit=sector_limit,
        tickers=selected,
        risk_free_rate=risk_free_rate,
    )


def efficient_frontier(
    returns: pd.DataFrame,
    stats: pd.DataFrame,
    min_target: float,
    max_target: float,
    points: int,
    max_weight: float,
    sector_limit: float,
) -> pd.DataFrame:
    rows = []
    for target in np.linspace(min_target, max_target, points):
        try:
            w = optimize_portfolio(
                returns,
                stats,
                objective="min_variance",
                target_return=float(target),
                max_weight=max_weight,
                sector_limit=sector_limit,
            )
            result = portfolio_metrics("frontier", w, returns, stats, DEFAULT_RISK_FREE_RATE)
            rows.append(
                {
                    "Target_Return": target,
                    "Expected_Return": result.expected_return,
                    "Volatility": result.volatility,
                    "Sharpe": result.sharpe,
                }
            )
        except RuntimeError:
            continue
    return pd.DataFrame(rows)


def sensitivity_analysis(
    returns: pd.DataFrame,
    stats: pd.DataFrame,
    target_return: float,
    risk_free_rate: float,
) -> pd.DataFrame:
    rows = []
    for max_weight in [0.10, 0.15, 0.20, 0.25]:
        for sector_limit in [0.25, 0.35, 0.45]:
            try:
                w = optimize_portfolio(
                    returns,
                    stats,
                    objective="min_variance",
                    target_return=target_return,
                    max_weight=max_weight,
                    sector_limit=sector_limit,
                    risk_free_rate=risk_free_rate,
                )
                r = portfolio_metrics("sensitivity", w, returns, stats, risk_free_rate)
                rows.append(
                    {
                        "Max_Stock_Weight": max_weight,
                        "Sector_Limit": sector_limit,
                        "Expected_Return": r.expected_return,
                        "Volatility": r.volatility,
                        "Sharpe": r.sharpe,
                        "Holdings": int(w.gt(1e-6).sum()),
                    }
                )
            except RuntimeError:
                rows.append(
                    {
                        "Max_Stock_Weight": max_weight,
                        "Sector_Limit": sector_limit,
                        "Expected_Return": np.nan,
                        "Volatility": np.nan,
                        "Sharpe": np.nan,
                        "Holdings": np.nan,
                    }
                )
    return pd.DataFrame(rows)


def save_result_tables(
    results: list[PortfolioResult],
    stats: pd.DataFrame,
    output_dir: Path,
    investment_amount: float,
) -> pd.DataFrame:
    rows = []
    allocation_frames = []
    for result in results:
        rows.append(
            {
                "Portfolio": result.name,
                "Expected_Return": result.expected_return,
                "Volatility": result.volatility,
                "Sharpe": result.sharpe,
                "Beta": result.beta,
                "Max_Drawdown": result.max_drawdown,
                "Holdings": len(result.weights),
            }
        )
        allocation = pd.DataFrame(
            {
                "Portfolio": result.name,
                "Ticker": result.weights.index,
                "Company_Name": stats.loc[result.weights.index, "Company_Name"].values,
                "Sector": stats.loc[result.weights.index, "Sector"].values,
                "Weight": result.weights.values,
                "Investment_Amount": result.weights.values * investment_amount,
            }
        )
        allocation_frames.append(allocation)

    comparison = pd.DataFrame(rows).sort_values("Sharpe", ascending=False)
    comparison.to_csv(output_dir / "portfolio_comparison.csv", index=False)
    pd.concat(allocation_frames).to_csv(output_dir / "portfolio_allocations.csv", index=False)
    stats.to_csv(output_dir / "stock_metrics.csv")
    return comparison


def plot_outputs(
    returns: pd.DataFrame,
    stats: pd.DataFrame,
    frontier: pd.DataFrame,
    results: list[PortfolioResult],
    output_dir: Path,
) -> None:
    plt.figure(figsize=(10, 7))
    sns.heatmap(returns.corr(), cmap="coolwarm", center=0, linewidths=0.1)
    plt.title("NIFTY 50 Stock Return Correlation")
    plt.tight_layout()
    plt.savefig(output_dir / "correlation_heatmap.png", dpi=180)
    plt.close()

    plt.figure(figsize=(9, 6))
    plt.scatter(stats["Volatility"], stats["Expected_Return"], c=stats["Sharpe"], cmap="viridis", s=70)
    plt.colorbar(label="Sharpe Ratio")
    plt.xlabel("Annualized Volatility")
    plt.ylabel("Annualized Expected Return")
    plt.title("Stock Risk and Return")
    plt.tight_layout()
    plt.savefig(output_dir / "stock_risk_return.png", dpi=180)
    plt.close()

    plt.figure(figsize=(9, 6))
    if not frontier.empty:
        plt.plot(frontier["Volatility"], frontier["Expected_Return"], marker="o", label="Efficient frontier")
    for result in results:
        plt.scatter(result.volatility, result.expected_return, s=120, label=result.name)
    plt.xlabel("Annualized Volatility")
    plt.ylabel("Annualized Expected Return")
    plt.title("Efficient Frontier and Optimized Portfolios")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "efficient_frontier.png", dpi=180)
    plt.close()


def run_pipeline(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    historical, _, metadata = load_data(data_dir)
    prices, returns = build_return_matrix(historical, years=args.years)
    stats = stock_statistics(historical, returns, args.risk_free_rate)
    stats = stats.loc[returns.columns]

    expected_returns = stats["Expected_Return"]
    target = args.target_return if args.target_return is not None else float(expected_returns.quantile(0.65))

    min_risk_w = optimize_portfolio(
        returns,
        stats,
        objective="min_variance",
        max_weight=args.max_weight,
        sector_limit=args.sector_limit,
        risk_free_rate=args.risk_free_rate,
    )
    target_w = optimize_portfolio(
        returns,
        stats,
        objective="min_variance",
        target_return=target,
        max_weight=args.max_weight,
        sector_limit=args.sector_limit,
        risk_free_rate=args.risk_free_rate,
    )
    sharpe_w = optimize_portfolio(
        returns,
        stats,
        objective="max_sharpe",
        max_weight=args.max_weight,
        sector_limit=args.sector_limit,
        risk_free_rate=args.risk_free_rate,
    )
    fixed_w = fixed_n_selection(
        returns,
        stats,
        n_select=args.fixed_stocks,
        max_weight=min(args.max_weight, 1 / args.fixed_stocks + 0.07),
        sector_limit=args.sector_limit,
        risk_free_rate=args.risk_free_rate,
    )
    equal_w = pd.Series(1 / len(returns.columns), index=returns.columns)

    results = [
        portfolio_metrics("Equal Weight Benchmark", equal_w, returns, stats, args.risk_free_rate),
        portfolio_metrics("Minimum Risk", min_risk_w, returns, stats, args.risk_free_rate),
        portfolio_metrics("Target Return Minimum Risk", target_w, returns, stats, args.risk_free_rate),
        portfolio_metrics("Maximum Sharpe", sharpe_w, returns, stats, args.risk_free_rate),
        portfolio_metrics(f"Fixed {args.fixed_stocks} Stocks", fixed_w, returns, stats, args.risk_free_rate),
    ]

    frontier = efficient_frontier(
        returns,
        stats,
        min_target=float(expected_returns.quantile(0.15)),
        max_target=float(expected_returns.quantile(0.85)),
        points=args.frontier_points,
        max_weight=args.max_weight,
        sector_limit=args.sector_limit,
    )
    sensitivity = sensitivity_analysis(returns, stats, target, args.risk_free_rate)

    comparison = save_result_tables(results, stats, output_dir, args.investment_amount)
    frontier.to_csv(output_dir / "efficient_frontier.csv", index=False)
    sensitivity.to_csv(output_dir / "sensitivity_analysis.csv", index=False)
    plot_outputs(returns, stats, frontier, results, output_dir)

    with open(output_dir / "run_summary.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset": metadata.get("dataset_name"),
                "period_used_years": args.years,
                "latest_date": str(prices.index.max().date()),
                "stocks_used": int(len(returns.columns)),
                "target_return": target,
                "risk_free_rate": args.risk_free_rate,
                "max_stock_weight": args.max_weight,
                "sector_limit": args.sector_limit,
                "best_portfolio_by_sharpe": comparison.iloc[0].to_dict(),
            },
            f,
            indent=2,
        )

    print("\nPortfolio comparison")
    print(comparison.to_string(index=False, float_format=lambda x: f"{x:,.4f}"))
    print(f"\nSaved outputs to: {output_dir.resolve()}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NIFTY 50 portfolio optimization project")
    parser.add_argument("--data-dir", default="data", help="Folder containing the three dataset files")
    parser.add_argument("--output-dir", default="outputs", help="Folder for generated tables and plots")
    parser.add_argument("--years", type=int, default=5, help="Most recent years used for return and covariance estimation")
    parser.add_argument("--investment-amount", type=float, default=100000, help="Capital amount used for allocation table")
    parser.add_argument("--risk-free-rate", type=float, default=DEFAULT_RISK_FREE_RATE, help="Annual risk-free rate")
    parser.add_argument("--target-return", type=float, default=None, help="Annual target return for constrained optimization")
    parser.add_argument("--max-weight", type=float, default=0.2, help="Maximum allocation to one stock")
    parser.add_argument("--sector-limit", type=float, default=0.35, help="Maximum allocation to one sector")
    parser.add_argument("--fixed-stocks", type=int, default=12, help="Number of stocks in fixed-stock portfolio")
    parser.add_argument("--frontier-points", type=int, default=18, help="Efficient frontier target-return grid size")
    return parser.parse_args()


if __name__ == "__main__":
    run_pipeline(parse_args())

# NIFTY 50 Portfolio Optimization

This project completes the PPT workflow using the attached NIFTY 50 dataset.

## What It Produces

- Cleaned return matrix from historical prices
- Stock-level FE metrics: expected return, volatility, Sharpe ratio, Beta, PE ratio, sector
- Correlation heatmap
- Stock risk-return plot
- Efficient frontier
- Continuous optimization portfolios:
  - Minimum risk portfolio
  - Target-return minimum-risk portfolio
  - Maximum Sharpe portfolio
- Fixed-N-stock portfolio with sector and stock allocation limits
- Sensitivity analysis across stock-weight and sector limits
- Optional Streamlit interface for user-defined constraints

## Dataset Files

Place these files in `data/`:

- `nifty50_historical_data.csv`
- `nifty50_summary_statistics.csv`
- `metadata.json`

The attached archive has already been extracted into this folder.

## Run the Full Pipeline

```bash
python portfolio_optimizer.py --data-dir data --output-dir outputs
```

Useful options:

```bash
python portfolio_optimizer.py \
  --investment-amount 100000 \
  --years 5 \
  --risk-free-rate 0.065 \
  --target-return 0.18 \
  --max-weight 0.20 \
  --sector-limit 0.35 \
  --fixed-stocks 12
```

## Run the App

Install dependencies:

```bash
pip install -r requirements.txt
```

Start Streamlit:

```bash
streamlit run app.py
```

## Output Files

The pipeline writes these files into `outputs/`:

- `portfolio_comparison.csv`
- `portfolio_allocations.csv`
- `stock_metrics.csv`
- `efficient_frontier.csv`
- `sensitivity_analysis.csv`
- `run_summary.json`
- `correlation_heatmap.png`
- `stock_risk_return.png`
- `efficient_frontier.png`

## Academic Note

The optimizer uses historical data for academic decision support. The results are not investment advice. Historical returns can change, and optimized portfolios are sensitive to the return, covariance, stock-limit, and sector-limit assumptions.

# Momentum Trading System for S&P 500

A comprehensive Python-based algorithmic trading system implementing momentum strategies with advanced quantitative analytics, risk management, and educational components for understanding momentum trading and Black-Scholes option pricing.

## Overview

This system integrates multiple quantitative finance components into a unified framework for momentum-based trading of the S&P 500 index:

- **Data Ingestion**: Historical CSV and real-time API data (yfinance/Alpha Vantage)
- **Geometric Brownian Motion**: Price dynamics modeling with parameter calibration
- **Black-Scholes Model**: European option pricing with Greeks and sensitivity analysis
- **Momentum Strategy**: Multiple signal methods (ROC, RSI, MA crossovers, composite)
- **Backtesting Engine**: Comprehensive performance evaluation with attribution
- **Monte Carlo Simulation**: Stress testing and scenario analysis
- **Risk Analytics**: Sharpe ratio, maximum drawdown, VaR, Expected Shortfall
- **Database Persistence**: SQLite storage for trades, signals, and metrics

## Features

### 1. Data Management
- Load historical OHLC data from CSV files
- Fetch real-time data via yfinance or Alpha Vantage API
- Data validation and quality checks
- Automatic handling of missing values and gaps

### 2. Quantitative Modeling

#### Geometric Brownian Motion (GBM)
- Parameter calibration from historical returns
- Drift (μ) and volatility (σ) estimation
- Bootstrap confidence intervals
- Multi-path forecasting with uncertainty bands
- Goodness-of-fit tests (Shapiro-Wilk, Jarque-Bera)

#### Black-Scholes Option Pricing
- European call and put option pricing
- Full Greeks calculation (Delta, Gamma, Vega, Theta, Rho)
- Implied volatility solver (Newton-Raphson method)
- Put-Call parity verification
- Sensitivity analysis for all parameters

### 3. Trading Strategy

#### Momentum Indicators
- Rate of Change (ROC)
- Relative Strength Index (RSI)
- Moving Average crossovers
- Composite scoring system

#### Risk Management
- Volatility-based position sizing
- Stop-loss orders (default: 5%)
- Take-profit orders (default: 15%)
- Commission modeling

### 4. Backtesting & Analysis
- Historical performance simulation
- Risk-adjusted returns (Sharpe, Sortino, Calmar ratios)
- Drawdown analysis
- Value at Risk (VaR) at 95% and 99% confidence
- Expected Shortfall (Conditional VaR)
- Win rate and profit factor
- Comparison with buy-and-hold benchmark

### 5. Monte Carlo Simulation
- Multiple price path generation
- Strategy stress testing
- Scenario analysis (bull/bear/high volatility markets)
- Probability distributions for returns
- Confidence intervals for performance metrics

### 6. Database Persistence
- SQLite database for all trading data
- Tables: trades, signals, risk_metrics, portfolio_values, backtest_results
- Query interface for analysis
- Automatic indexing for performance

## Project Structure

```
momentum_app/
├── data/                          # Data directory
│   ├── sp500_2020_2024.csv       # Historical data (optional)
│   ├── trading.db                # SQLite database
│   └── backtest.db               # Backtest results database
├── src/                          # Source code
│   ├── __init__.py
│   ├── data_ingestion.py         # Data loading and validation
│   ├── gbm.py                    # Geometric Brownian Motion
│   ├── black_scholes.py          # Option pricing
│   ├── momentum_strategy.py      # Trading strategy
│   ├── backtester.py             # Backtesting engine
│   ├── monte_carlo.py            # Monte Carlo simulation
│   ├── risk_metrics.py           # Risk calculations
│   └── database.py               # Database interface
├── main.py                       # Main execution script
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

## Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup

1. Clone or download the repository:
```bash
cd momentum_app
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. (Optional) If you have a CSV file with historical data, place it in the `data/` directory.

## Usage

### Quick Start

Run the complete system demonstration:

```bash
python main.py
```

This will execute all components and display:
- Data loading and validation
- GBM calibration with confidence intervals
- Black-Scholes option prices and Greeks
- Momentum strategy backtest results
- Strategy comparison across methods
- Monte Carlo simulation results
- Stress test scenarios
- Database summary

### Individual Module Usage

#### 1. Data Ingestion

```python
from src.data_ingestion import DataIngestion

# Load from CSV
ingestion = DataIngestion('data/sp500_2020_2024.csv')
df = ingestion.load_csv()

# Or fetch from yfinance
ingestion = DataIngestion()
df = ingestion.fetch_yfinance(ticker="^GSPC",
                              start_date="2020-01-01",
                              end_date="2024-11-16")

# Validate data
is_valid, issues = ingestion.validate_data()
```

#### 2. Geometric Brownian Motion

```python
from src.gbm import GeometricBrownianMotion

gbm = GeometricBrownianMotion()
mu, sigma = gbm.calibrate(prices)

# Get confidence intervals
ci = gbm.get_confidence_intervals(confidence_level=0.95)

# Forecast with uncertainty bands
forecast = gbm.forecast_with_confidence_bands(
    T=1.0,  # 1 year
    n_steps=252,
    n_simulations=1000
)
```

#### 3. Black-Scholes Option Pricing

```python
from src.black_scholes import BlackScholes

bs = BlackScholes(S=4500, K=4500, T=0.25, r=0.05, sigma=0.20)

call_price = bs.call_price()
put_price = bs.put_price()

# Calculate Greeks
greeks = bs.all_greeks('call')

# Implied volatility
iv = bs.implied_volatility(market_price, 'call')
```

#### 4. Momentum Strategy

```python
from src.momentum_strategy import MomentumStrategy

strategy = MomentumStrategy(
    lookback_short=20,
    lookback_long=60,
    rsi_period=14,
    momentum_threshold=0.02
)

# Generate signals
signals = strategy.generate_signals(prices, method='composite')

# Backtest
results = strategy.backtest_strategy(
    prices,
    initial_capital=100000,
    method='composite'
)
```

#### 5. Backtesting

```python
from src.backtester import Backtester
from src.momentum_strategy import MomentumStrategy

backtester = Backtester(
    initial_capital=100000,
    commission=0.001,
    risk_free_rate=0.02,
    db_path='data/trading.db'
)

strategy = MomentumStrategy()

results = backtester.run_backtest(
    prices=prices,
    strategy=strategy,
    strategy_name='Momentum',
    method='composite',
    save_to_db=True
)

# Generate report
print(backtester.generate_performance_report(results))
```

#### 6. Monte Carlo Simulation

```python
from src.monte_carlo import MonteCarloSimulation

mc = MonteCarloSimulation(
    initial_price=4500,
    mu=0.10,
    sigma=0.20,
    risk_free_rate=0.02
)

# Simulate price paths
paths = mc.simulate_price_paths(T=1.0, n_steps=252, n_simulations=500)

# Test strategy
results = mc.strategy_backtest_monte_carlo(
    strategy_func,
    T=1.0,
    n_steps=252,
    n_simulations=100,
    initial_capital=100000
)

analysis = mc.analyze_simulation_results(results)
```

#### 7. Risk Metrics

```python
from src.risk_metrics import RiskMetrics

risk = RiskMetrics(returns, benchmark_returns, risk_free_rate=0.02)

# Individual metrics
sharpe = risk.sharpe_ratio()
max_dd = risk.maximum_drawdown()
var_95 = risk.value_at_risk(confidence_level=0.95)
es_95 = risk.expected_shortfall(confidence_level=0.95)

# All metrics at once
metrics = risk.all_metrics()

# Formatted summary
print(risk.summary())
```

## Output Examples

### Backtest Summary Table

```
Metric                      | Value
----------------------------|----------
Total Return (%)            | 45.23
Sharpe Ratio               | 1.856
Maximum Drawdown (%)        | -12.34
VaR 95% (%)                | -2.15
Expected Shortfall (%)      | -3.42
Win Rate (%)               | 58.50
Number of Trades           | 42
```

### Monte Carlo Analysis

```
MONTE CARLO SIMULATION ANALYSIS
================================================================

FINAL PORTFOLIO VALUE:
  Mean:              $   145,234.56
  Median:            $   142,890.12
  Std Dev:           $    23,456.78
  Range:             $    95,123.45 - $   205,678.90
  95% CI:            $   110,234.56 - $   185,678.90

TOTAL RETURN:
  Mean:                      45.23%
  Median:                    42.89%
  Probability of Profit:     78.50%
```

### Black-Scholes Output

```
Option Prices:
  Call Price: $156.23
  Put Price: $134.56

Call Option Greeks:
  Delta (Δ): 0.5234
  Gamma (Γ): 0.0015
  Vega (ν): 12.45 (per 1% vol)
  Theta (Θ): -0.85 (per day)
  Rho (ρ): 8.23 (per 1% rate)
```

## Mathematical Background

### Geometric Brownian Motion

Stock prices are modeled as:
```
dS = μ * S * dt + σ * S * dW
```

Solution:
```
S(t) = S(0) * exp((μ - σ²/2) * t + σ * W(t))
```

Where:
- μ = drift (expected return)
- σ = volatility
- W(t) = Wiener process (Brownian motion)

### Black-Scholes Formula

Call option price:
```
C = S * N(d1) - K * e^(-r*T) * N(d2)
```

Where:
```
d1 = [ln(S/K) + (r + σ²/2) * T] / (σ * √T)
d2 = d1 - σ * √T
```

Parameters:
- S = Current stock price
- K = Strike price
- T = Time to expiration
- r = Risk-free rate
- σ = Volatility
- N = Cumulative standard normal distribution

### Risk Metrics

**Sharpe Ratio:**
```
Sharpe = (E[R] - Rf) / σ(R)
```

**Value at Risk (VaR):**
```
VaR_α = -Percentile(Returns, 1-α)
```

**Expected Shortfall (ES):**
```
ES_α = E[Loss | Loss > VaR_α]
```

**Maximum Drawdown:**
```
MaxDD = max((Peak - Trough) / Peak)
```

## Performance Considerations

- Use `n_simulations=100-500` for Monte Carlo (balance speed vs accuracy)
- Database operations are indexed for fast queries
- Position sizing reduces risk but may lower returns
- Commission modeling provides realistic results
- Adjust `lookback_short` and `lookback_long` for different market regimes

## Educational Value

This system serves as both a functional trading tool and an educational resource:

1. **GBM Fundamentals**: Learn how to model price dynamics and calibrate parameters
2. **Option Pricing**: Understand Black-Scholes mechanics and Greeks interpretation
3. **Momentum Strategies**: See how different indicators combine for signals
4. **Risk Management**: Quantify risk using industry-standard metrics
5. **Backtesting**: Evaluate strategies rigorously before deployment
6. **Monte Carlo Methods**: Understand uncertainty and stress testing

## Important Notes

⚠️ **Disclaimer**: This system is for educational and research purposes. Do not use for live trading without:
- Extensive testing and validation
- Understanding of all components
- Proper risk management procedures
- Compliance with relevant regulations
- Professional financial advice

## Customization

### Adjust Strategy Parameters

Edit `main.py` or create custom scripts:

```python
strategy = MomentumStrategy(
    lookback_short=30,      # Longer lookback
    lookback_long=90,       # Adjust for market conditions
    momentum_threshold=0.03, # Higher threshold
    rsi_overbought=75,      # Adjust RSI levels
    rsi_oversold=25
)
```

### Add New Indicators

Extend `MomentumStrategy` class:

```python
def calculate_custom_indicator(self, prices):
    # Your custom logic
    return indicator_series
```

### Create Custom Scenarios

For Monte Carlo stress testing:

```python
custom_scenarios = [
    {'name': 'Flash Crash', 'mu': -0.30, 'sigma': 0.50},
    {'name': 'Steady Growth', 'mu': 0.15, 'sigma': 0.12},
    # Add more scenarios
]
```

## Database Schema

### Tables

- **trades**: Individual trade records with execution details
- **signals**: Trading signals generated by the strategy
- **risk_metrics**: Daily risk metrics and portfolio statistics
- **portfolio_values**: Portfolio value over time
- **backtest_results**: Summary of backtest runs

### Sample Queries

```python
from src.database import TradingDatabase

with TradingDatabase('data/trading.db') as db:
    # Get all trades for a symbol
    trades = db.get_trades(symbol='SPY')

    # Get signals in date range
    signals = db.get_signals(start_date='2024-01-01', end_date='2024-12-31')

    # Get backtest results
    results = db.get_backtest_results(strategy_name='Momentum_Composite')
```

## Troubleshooting

### Common Issues

1. **Import Errors**: Ensure all dependencies are installed: `pip install -r requirements.txt`
2. **Data Issues**: If CSV loading fails, try fetching from yfinance instead
3. **API Rate Limits**: yfinance is free but has rate limits; use delays between calls
4. **Database Locked**: Close all database connections before new operations
5. **Memory Issues**: Reduce `n_simulations` in Monte Carlo if memory is limited

## Future Enhancements

Potential extensions:
- Machine learning signal generation
- Multi-asset portfolio optimization
- Real-time trading execution
- Advanced visualization dashboards
- Walk-forward analysis
- Parameter optimization
- Transaction cost analysis
- Slippage modeling

## References

- Black, F., & Scholes, M. (1973). "The Pricing of Options and Corporate Liabilities"
- Sharpe, W. F. (1966). "Mutual Fund Performance"
- Jorion, P. (2006). "Value at Risk: The New Benchmark for Managing Financial Risk"
- Hull, J. C. (2017). "Options, Futures, and Other Derivatives"

## License

This project is provided as-is for educational purposes.

## Contact

For questions, issues, or contributions, please open an issue in the repository.

---

**Built with**: Python, NumPy, Pandas, SciPy, yfinance, SQLite

**Last Updated**: 2024-11-16

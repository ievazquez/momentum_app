"""
Momentum Trading System - Main Execution Script
================================================

A comprehensive momentum-based algorithmic trading system for S&P 500.

This script demonstrates:
1. Data ingestion from CSV/API
2. Geometric Brownian Motion calibration and forecasting
3. Black-Scholes option pricing
4. Momentum strategy backtesting
5. Monte Carlo simulation
6. Risk metrics calculation
7. Database persistence
8. Performance reporting

Author: Momentum Trading System
Date: 2024-11-16
"""

import sys
import os
import numpy as np
import pandas as pd
import logging
from datetime import datetime

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.data_ingestion import DataIngestion
from src.gbm import GeometricBrownianMotion
from src.black_scholes import BlackScholes, verify_put_call_parity
from src.momentum_strategy import MomentumStrategy
from src.backtester import Backtester
from src.monte_carlo import MonteCarloSimulation
from src.risk_metrics import RiskMetrics
from src.database import TradingDatabase

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def print_section(title: str):
    """Print formatted section header."""
    print("\n" + "="*70)
    print(f" {title}")
    print("="*70 + "\n")


def main():
    """Main execution function."""

    print("\n" + "#"*70)
    print("#" + " "*68 + "#")
    print("#" + "  MOMENTUM TRADING SYSTEM - S&P 500".center(68) + "#")
    print("#" + "  Comprehensive Algorithmic Trading Platform".center(68) + "#")
    print("#" + " "*68 + "#")
    print("#"*70 + "\n")

    # =========================================================================
    # 1. DATA INGESTION
    # =========================================================================
    print_section("1. DATA INGESTION")

    logger.info("Loading S&P 500 data...")

    # Option 1: Load from CSV (if available)
    # ingestion = DataIngestion('data/sp500_2020_2024.csv')
    # df = ingestion.load_csv()

    # Option 2: Fetch from yfinance
    ingestion = DataIngestion()
    df = ingestion.fetch_yfinance(
        ticker="^GSPC",
        start_date="2020-01-01",
        end_date="2024-11-16"
    )

    # Validate data
    is_valid, issues = ingestion.validate_data(df)
    print(f"Data validation: {'PASSED' if is_valid else 'FAILED'}")
    if issues:
        print(f"Issues found: {issues}")

    print(f"\nData Summary:")
    print(f"  Ticker: S&P 500 (^GSPC)")
    print(f"  Period: {df.index[0].date()} to {df.index[-1].date()}")
    print(f"  Total Days: {len(df)}")
    print(f"  Price Range: ${df['Close'].min():.2f} - ${df['Close'].max():.2f}")
    print(f"  Final Price: ${df['Close'].iloc[-1]:.2f}")

    # Calculate returns
    returns = ingestion.get_returns(df, 'Close')
    print(f"\nReturn Statistics:")
    print(f"  Mean Daily Return: {returns.mean()*100:.4f}%")
    print(f"  Daily Volatility: {returns.std()*100:.4f}%")
    print(f"  Annualized Return: {returns.mean()*252*100:.2f}%")
    print(f"  Annualized Volatility: {returns.std()*np.sqrt(252)*100:.2f}%")

    # =========================================================================
    # 2. GEOMETRIC BROWNIAN MOTION
    # =========================================================================
    print_section("2. GEOMETRIC BROWNIAN MOTION (GBM) CALIBRATION")

    logger.info("Calibrating GBM model...")

    gbm = GeometricBrownianMotion()
    mu, sigma = gbm.calibrate(df['Close'])

    print(f"Calibrated Parameters:")
    print(f"  Drift (μ): {mu:.4f} ({mu*100:.2f}% annualized)")
    print(f"  Volatility (σ): {sigma:.4f} ({sigma*100:.2f}% annualized)")
    print(f"  Initial Price (S₀): ${gbm.S0:.2f}")

    # Confidence intervals
    ci = gbm.get_confidence_intervals(confidence_level=0.95)
    print(f"\n95% Confidence Intervals:")
    print(f"  μ: [{ci['mu']['lower']:.4f}, {ci['mu']['upper']:.4f}]")
    print(f"  σ: [{ci['sigma']['lower']:.4f}, {ci['sigma']['upper']:.4f}]")

    # Forecast with confidence bands
    print(f"\nForecasting 1 year ahead...")
    forecast_result = gbm.forecast_with_confidence_bands(
        T=1.0,
        n_steps=252,
        n_simulations=1000,
        confidence_level=0.95
    )

    print(f"1-Year Forecast:")
    print(f"  Current Price: ${gbm.S0:.2f}")
    print(f"  Expected Price: ${forecast_result['mean'][-1]:.2f}")
    print(f"  Median Price: ${forecast_result['median'][-1]:.2f}")
    print(f"  95% CI: [${forecast_result['lower_band'][-1]:.2f}, ${forecast_result['upper_band'][-1]:.2f}]")

    # Goodness of fit
    gof = gbm.goodness_of_fit()
    print(f"\nGoodness of Fit Tests:")
    print(f"  Normality (Shapiro-Wilk): p={gof['normality']['p_value']:.4f}")
    print(f"  Skewness: {gof['moments']['skewness']:.4f}")
    print(f"  Kurtosis: {gof['moments']['kurtosis']:.4f}")

    # =========================================================================
    # 3. BLACK-SCHOLES OPTION PRICING
    # =========================================================================
    print_section("3. BLACK-SCHOLES OPTION PRICING")

    logger.info("Calculating option prices...")

    # Current market parameters
    S = df['Close'].iloc[-1]  # Current S&P 500 price
    K = S  # At-the-money strike
    T = 0.25  # 3 months to expiration
    r = 0.05  # 5% risk-free rate
    sigma_bs = sigma  # Use calibrated volatility

    bs = BlackScholes(S, K, T, r, sigma_bs)

    call_price = bs.call_price()
    put_price = bs.put_price()

    print(f"Option Parameters:")
    print(f"  Stock Price (S): ${S:.2f}")
    print(f"  Strike Price (K): ${K:.2f}")
    print(f"  Time to Expiration (T): {T} years ({T*365:.0f} days)")
    print(f"  Risk-Free Rate (r): {r*100:.1f}%")
    print(f"  Volatility (σ): {sigma_bs*100:.1f}%")

    print(f"\nOption Prices:")
    print(f"  Call Price: ${call_price:.2f}")
    print(f"  Put Price: ${put_price:.2f}")

    # Greeks
    print(f"\nOption Greeks (Call):")
    call_greeks = bs.all_greeks('call')
    print(f"  Delta (Δ): {call_greeks['delta']:.4f}")
    print(f"  Gamma (Γ): {call_greeks['gamma']:.6f}")
    print(f"  Vega (ν): {call_greeks['vega']:.4f} (per 1% vol)")
    print(f"  Theta (Θ): {call_greeks['theta']:.4f} (per day)")
    print(f"  Rho (ρ): {call_greeks['rho']:.4f} (per 1% rate)")

    # Verify Put-Call Parity
    parity = verify_put_call_parity(S, K, T, r, sigma_bs)
    print(f"\nPut-Call Parity Check:")
    print(f"  C - P = {parity['C - P']:.4f}")
    print(f"  S - K*e^(-rT) = {parity['S - K*e^(-rT)']:.4f}")
    print(f"  Parity Holds: {parity['holds']}")

    # =========================================================================
    # 4. MOMENTUM TRADING STRATEGY
    # =========================================================================
    print_section("4. MOMENTUM TRADING STRATEGY BACKTEST")

    logger.info("Running momentum strategy backtest...")

    # Initialize strategy
    strategy = MomentumStrategy(
        lookback_short=20,
        lookback_long=60,
        rsi_period=14,
        momentum_threshold=0.02,
        rsi_overbought=70,
        rsi_oversold=30
    )

    # Initialize backtester
    backtester = Backtester(
        initial_capital=100000,
        commission=0.001,
        risk_free_rate=0.02,
        db_path='data/trading.db'
    )

    # Run backtest with composite method
    results = backtester.run_backtest(
        prices=df['Close'],
        strategy=strategy,
        strategy_name='Momentum_Composite',
        method='composite',
        use_position_sizing=True,
        use_risk_management=True,
        benchmark_returns=returns,
        save_to_db=True
    )

    # Print performance report
    print(backtester.generate_performance_report(results))

    # Print summary table
    print("Performance Summary Table:")
    summary_table = backtester.generate_summary_table(results)
    print(summary_table.to_string(index=False))

    # =========================================================================
    # 5. COMPARE DIFFERENT METHODS
    # =========================================================================
    print_section("5. STRATEGY COMPARISON (Different Signal Methods)")

    logger.info("Comparing different momentum signal methods...")

    methods = ['roc', 'rsi', 'ma_crossover', 'composite']
    all_results = []

    for method in methods:
        method_results = backtester.run_backtest(
            prices=df['Close'],
            strategy=strategy,
            strategy_name=f'Momentum_{method}',
            method=method,
            use_position_sizing=True,
            use_risk_management=True,
            save_to_db=False
        )
        all_results.append(method_results)

    # Generate comparison table
    comparison = backtester.compare_strategies(all_results)
    print("\nStrategy Comparison:")
    print(comparison.to_string(index=False))

    # Find best strategy
    best_idx = comparison['Sharpe Ratio'].idxmax()
    best_strategy = comparison.loc[best_idx, 'Strategy']
    print(f"\nBest Strategy by Sharpe Ratio: {best_strategy}")

    # =========================================================================
    # 6. MONTE CARLO SIMULATION
    # =========================================================================
    print_section("6. MONTE CARLO SIMULATION & STRESS TESTING")

    logger.info("Running Monte Carlo simulation...")

    # Initialize Monte Carlo
    mc = MonteCarloSimulation(
        initial_price=df['Close'].iloc[-1],
        mu=mu,
        sigma=sigma,
        risk_free_rate=0.02
    )

    # Simulate price paths
    print("Simulating 500 price paths over 1 year...")
    price_paths = mc.simulate_price_paths(
        T=1.0,
        n_steps=252,
        n_simulations=500,
        seed=42
    )

    print(f"\nSimulated Price Path Statistics:")
    print(f"  Initial Price: ${df['Close'].iloc[-1]:.2f}")
    print(f"  Final Price Mean: ${price_paths[:, -1].mean():.2f}")
    print(f"  Final Price Median: ${np.median(price_paths[:, -1]):.2f}")
    print(f"  Final Price Range: ${price_paths[:, -1].min():.2f} - ${price_paths[:, -1].max():.2f}")

    # Strategy performance under Monte Carlo
    print("\nMonte Carlo Backtest of Composite Strategy (100 simulations)...")

    def composite_strategy_func(prices):
        """Wrapper for composite strategy."""
        price_series = pd.Series(prices)
        temp_strategy = MomentumStrategy()
        signals = temp_strategy.generate_signals(price_series, method='composite')
        return signals['position'].values

    mc_results = mc.strategy_backtest_monte_carlo(
        composite_strategy_func,
        T=1.0,
        n_steps=252,
        n_simulations=100,
        initial_capital=100000,
        seed=42
    )

    # Analyze results
    mc_analysis = mc.analyze_simulation_results(mc_results, confidence_level=0.95)
    print(mc.format_analysis_summary(mc_analysis))

    # Stress test scenarios
    print("Running Stress Test Scenarios...")
    scenarios = [
        {'name': 'Bull Market', 'mu': 0.20, 'sigma': 0.15},
        {'name': 'Base Case', 'mu': 0.10, 'sigma': 0.20},
        {'name': 'Bear Market', 'mu': -0.10, 'sigma': 0.25},
        {'name': 'High Volatility', 'mu': 0.10, 'sigma': 0.40},
        {'name': 'Low Volatility', 'mu': 0.10, 'sigma': 0.10},
    ]

    stress_results = mc.stress_test_scenarios(
        composite_strategy_func,
        scenarios,
        T=1.0,
        n_steps=252,
        n_simulations=50,
        initial_capital=100000
    )

    print("\nStress Test Results Summary:")
    print(f"{'Scenario':<20} {'Mean Return':>12} {'Sharpe':>10} {'Prob Profit':>12}")
    print("-" * 60)
    for scenario_name, scenario_data in stress_results.items():
        analysis = scenario_data['analysis']
        print(f"{scenario_name:<20} {analysis['total_return']['mean']*100:>11.2f}% "
              f"{analysis['sharpe_ratio']['mean']:>10.3f} "
              f"{analysis['probability_of_profit']*100:>11.2f}%")

    # =========================================================================
    # 7. DATABASE QUERIES
    # =========================================================================
    print_section("7. DATABASE PERSISTENCE")

    logger.info("Querying database...")

    with TradingDatabase('data/trading.db') as db:
        # Get backtest results
        backtest_results = db.get_backtest_results()
        print(f"Total Backtests Stored: {len(backtest_results)}")

        if len(backtest_results) > 0:
            print(f"\nLatest Backtest:")
            latest = backtest_results.iloc[0]
            print(f"  Strategy: {latest['strategy_name']}")
            print(f"  Period: {latest['start_date']} to {latest['end_date']}")
            print(f"  Total Return: {latest['total_return']*100:.2f}%")
            print(f"  Sharpe Ratio: {latest['sharpe_ratio']:.3f}")

        # Get signals
        signals = db.get_signals(symbol='SPY')
        print(f"\nTotal Signals Generated: {len(signals)}")

        if len(signals) > 0:
            print(f"Signal Distribution:")
            print(signals['signal_type'].value_counts())

        # Get portfolio values
        portfolio_values = db.get_portfolio_values()
        print(f"\nPortfolio Value Records: {len(portfolio_values)}")

    # =========================================================================
    # 8. FINAL SUMMARY
    # =========================================================================
    print_section("8. SYSTEM SUMMARY & RECOMMENDATIONS")

    print("MOMENTUM TRADING SYSTEM - COMPLETE")
    print("\nKey Findings:")
    print(f"  1. Data: Successfully loaded {len(df)} days of S&P 500 data")
    print(f"  2. GBM: Calibrated with μ={mu:.4f}, σ={sigma:.4f}")
    print(f"  3. Options: Call=${call_price:.2f}, Put=${put_price:.2f}")
    print(f"  4. Best Strategy: {best_strategy}")
    print(f"     - Total Return: {all_results[best_idx]['total_return']*100:.2f}%")
    print(f"     - Sharpe Ratio: {all_results[best_idx]['sharpe_ratio']:.3f}")
    print(f"     - Max Drawdown: {all_results[best_idx]['max_drawdown']*100:.2f}%")
    print(f"  5. Monte Carlo: {mc_analysis['probability_of_profit']*100:.1f}% probability of profit")
    print(f"  6. Database: All results persisted to SQLite")

    print("\nEducational Value:")
    print("  ✓ GBM for price dynamics and forecasting")
    print("  ✓ Black-Scholes for option valuation and Greeks")
    print("  ✓ Momentum indicators (ROC, RSI, MA crossovers)")
    print("  ✓ Risk metrics (Sharpe, VaR, ES, drawdown)")
    print("  ✓ Monte Carlo simulation for stress testing")
    print("  ✓ Database persistence for trade tracking")

    print("\nNext Steps:")
    print("  1. Review detailed performance reports above")
    print("  2. Adjust strategy parameters based on findings")
    print("  3. Run additional stress tests with custom scenarios")
    print("  4. Query database for detailed trade analysis")
    print("  5. Consider paper trading before live deployment")

    print("\n" + "="*70)
    print("EXECUTION COMPLETE")
    print("="*70 + "\n")

    backtester.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.error(f"Error in main execution: {e}", exc_info=True)
        raise

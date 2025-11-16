"""
Backtesting Engine Module
Comprehensive backtesting framework with performance attribution and risk analysis.

Integrates:
- Momentum strategy execution
- Risk metrics calculation
- Database persistence
- Performance reporting
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional
from datetime import datetime
import logging

from src.momentum_strategy import MomentumStrategy
from src.risk_metrics import RiskMetrics
from src.database import TradingDatabase

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Backtester:
    """
    Comprehensive backtesting engine.

    Features:
    - Strategy execution and simulation
    - Performance metrics calculation
    - Database persistence of trades and metrics
    - Detailed performance reporting
    - Comparison with benchmark
    """

    def __init__(self, initial_capital: float = 100000,
                 commission: float = 0.001,
                 risk_free_rate: float = 0.02,
                 db_path: Optional[str] = None):
        """
        Initialize backtester.

        Args:
            initial_capital: Starting capital
            commission: Commission per trade (as fraction)
            risk_free_rate: Risk-free rate for metrics
            db_path: Database path (None = don't persist)
        """
        self.initial_capital = initial_capital
        self.commission = commission
        self.risk_free_rate = risk_free_rate

        self.db = None
        if db_path:
            self.db = TradingDatabase(db_path)

    def run_backtest(self, prices: pd.Series,
                    strategy: MomentumStrategy,
                    strategy_name: str = 'Momentum',
                    method: str = 'composite',
                    use_position_sizing: bool = True,
                    use_risk_management: bool = True,
                    benchmark_returns: Optional[pd.Series] = None,
                    save_to_db: bool = True) -> Dict:
        """
        Run comprehensive backtest.

        Args:
            prices: Price series
            strategy: MomentumStrategy instance
            strategy_name: Name of strategy
            method: Signal generation method
            use_position_sizing: Use position sizing
            use_risk_management: Apply risk management
            benchmark_returns: Benchmark returns for comparison
            save_to_db: Save results to database

        Returns:
            Dictionary with comprehensive results
        """
        logger.info(f"Running backtest: {strategy_name}")
        logger.info(f"Period: {prices.index[0]} to {prices.index[-1]}")
        logger.info(f"Initial Capital: ${self.initial_capital:,.2f}")

        # Run strategy backtest
        strategy_results = strategy.backtest_strategy(
            prices=prices,
            initial_capital=self.initial_capital,
            commission=self.commission,
            method=method,
            use_position_sizing=use_position_sizing,
            use_risk_management=use_risk_management
        )

        df = strategy_results['signals_df']

        # Calculate risk metrics
        strategy_returns = df['strategy_returns'].dropna()
        risk = RiskMetrics(strategy_returns, benchmark_returns, self.risk_free_rate)
        risk_metrics = risk.all_metrics(confidence_level=0.95)

        # Prepare comprehensive results
        results = {
            'strategy_name': strategy_name,
            'start_date': str(prices.index[0].date()),
            'end_date': str(prices.index[-1].date()),
            'initial_capital': self.initial_capital,
            'final_value': strategy_results['final_value'],
            'total_return': strategy_results['total_return'],
            'num_trades': strategy_results['num_trades'],
            'win_rate': strategy_results['win_rate'],
            'commission_paid': strategy_results['commission_paid'],
            'signals_df': df,
            'risk_metrics': risk_metrics,
            'benchmark_returns': benchmark_returns
        }

        # Add risk metrics to top level
        results.update(risk_metrics)

        # Calculate buy-and-hold comparison
        buy_hold_return = (prices.iloc[-1] - prices.iloc[0]) / prices.iloc[0]
        results['buy_hold_return'] = buy_hold_return
        results['outperformance'] = results['total_return'] - buy_hold_return

        logger.info(f"Backtest complete")
        logger.info(f"Total Return: {results['total_return']*100:.2f}%")
        logger.info(f"Sharpe Ratio: {results['sharpe_ratio']:.3f}")
        logger.info(f"Max Drawdown: {results['max_drawdown']*100:.2f}%")

        # Save to database
        if save_to_db and self.db is not None:
            self._save_to_database(results, df)

        return results

    def _save_to_database(self, results: Dict, signals_df: pd.DataFrame):
        """
        Save backtest results to database.

        Args:
            results: Backtest results dictionary
            signals_df: Signals DataFrame
        """
        logger.info("Saving results to database")

        # Save backtest summary
        self.db.insert_backtest_result(
            run_date=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            strategy_name=results['strategy_name'],
            start_date=results['start_date'],
            end_date=results['end_date'],
            initial_capital=results['initial_capital'],
            final_value=results['final_value'],
            total_return=results['total_return'],
            sharpe_ratio=results.get('sharpe_ratio'),
            max_drawdown=results.get('max_drawdown'),
            var_95=results.get('var_95'),
            expected_shortfall=results.get('es_95'),
            win_rate=results['win_rate'],
            num_trades=int(results['num_trades'])
        )

        # Save signals
        for idx, row in signals_df.iterrows():
            if pd.notna(row['signal']) and row['signal'] != 0:
                signal_type = 'BUY' if row['signal'] > 0 else 'SELL'

                self.db.insert_signal(
                    date=idx.strftime('%Y-%m-%d'),
                    symbol='SPY',
                    signal_type=signal_type,
                    strength=row.get('signal_strength', 0),
                    momentum_value=row.get('roc_short', 0),
                    price=row['price'],
                    confidence=row.get('score', 0) / 3 if 'score' in row else None
                )

        # Save portfolio values
        for idx, row in signals_df.iterrows():
            if pd.notna(row.get('portfolio_value')):
                # Calculate cash and holdings (simplified)
                position = row.get('position', 0)
                total_value = row['portfolio_value']

                if position == 0:
                    cash = total_value
                    holdings = 0
                else:
                    # Assume fully invested when in position
                    holdings = total_value
                    cash = 0

                self.db.insert_portfolio_value(
                    date=idx.strftime('%Y-%m-%d'),
                    cash=cash,
                    holdings_value=holdings,
                    num_positions=1 if position != 0 else 0
                )

        # Save daily risk metrics
        cumulative_returns = (1 + signals_df['strategy_returns']).cumprod() - 1
        running_max = (1 + cumulative_returns).expanding().max()
        running_drawdown = ((1 + cumulative_returns) - running_max) / running_max

        for idx, row in signals_df.iterrows():
            if pd.notna(row.get('portfolio_value')):
                self.db.insert_risk_metrics(
                    date=idx.strftime('%Y-%m-%d'),
                    portfolio_value=row['portfolio_value'],
                    returns=row.get('strategy_returns')
                )

        logger.info("Results saved to database")

    def generate_performance_report(self, results: Dict) -> str:
        """
        Generate formatted performance report.

        Args:
            results: Backtest results dictionary

        Returns:
            Formatted report string
        """
        report = "\n" + "="*70 + "\n"
        report += f"BACKTEST PERFORMANCE REPORT: {results['strategy_name']}\n"
        report += "="*70 + "\n\n"

        report += "PERIOD & CAPITAL:\n"
        report += f"  Start Date:         {results['start_date']}\n"
        report += f"  End Date:           {results['end_date']}\n"
        report += f"  Initial Capital:    ${results['initial_capital']:>15,.2f}\n"
        report += f"  Final Value:        ${results['final_value']:>15,.2f}\n"
        report += f"  P&L:                ${results['final_value'] - results['initial_capital']:>15,.2f}\n\n"

        report += "RETURNS:\n"
        report += f"  Total Return:       {results['total_return']*100:>15.2f}%\n"
        report += f"  Annualized Return:  {results.get('annualized_return', 0)*100:>15.2f}%\n"
        report += f"  Buy & Hold Return:  {results.get('buy_hold_return', 0)*100:>15.2f}%\n"
        report += f"  Outperformance:     {results.get('outperformance', 0)*100:>15.2f}%\n\n"

        report += "RISK-ADJUSTED METRICS:\n"
        report += f"  Sharpe Ratio:       {results.get('sharpe_ratio', 0):>15.3f}\n"
        report += f"  Sortino Ratio:      {results.get('sortino_ratio', 0):>15.3f}\n"
        report += f"  Calmar Ratio:       {results.get('calmar_ratio', 0):>15.3f}\n"
        report += f"  Volatility (Ann.):  {results.get('volatility', 0)*100:>15.2f}%\n\n"

        report += "RISK METRICS:\n"
        report += f"  Maximum Drawdown:   {results.get('max_drawdown', 0)*100:>15.2f}%\n"
        report += f"  VaR (95%):          {results.get('var_95', 0)*100:>15.2f}%\n"
        report += f"  Expected Shortfall: {results.get('es_95', 0)*100:>15.2f}%\n\n"

        report += "TRADING STATISTICS:\n"
        report += f"  Number of Trades:   {results['num_trades']:>15.0f}\n"
        report += f"  Win Rate:           {results['win_rate']*100:>15.2f}%\n"
        report += f"  Profit Factor:      {results.get('profit_factor', 0):>15.3f}\n"
        report += f"  Commission Paid:    ${results.get('commission_paid', 0):>15,.2f}\n"

        if results.get('beta') is not None:
            report += "\nBENCHMARK COMPARISON:\n"
            report += f"  Beta:               {results.get('beta', 0):>15.3f}\n"
            report += f"  Alpha (Ann.):       {results.get('alpha', 0)*100:>15.2f}%\n"
            report += f"  Information Ratio:  {results.get('information_ratio', 0):>15.3f}\n"

        report += "\n" + "="*70 + "\n"

        return report

    def generate_summary_table(self, results: Dict) -> pd.DataFrame:
        """
        Generate summary table of key metrics.

        Args:
            results: Backtest results dictionary

        Returns:
            DataFrame with summary metrics
        """
        summary_data = {
            'Metric': [
                'Total Return (%)',
                'Sharpe Ratio',
                'Maximum Drawdown (%)',
                'VaR 95% (%)',
                'Expected Shortfall (%)',
                'Win Rate (%)',
                'Number of Trades'
            ],
            'Value': [
                f"{results['total_return']*100:.2f}",
                f"{results.get('sharpe_ratio', 0):.3f}",
                f"{results.get('max_drawdown', 0)*100:.2f}",
                f"{results.get('var_95', 0)*100:.2f}",
                f"{results.get('es_95', 0)*100:.2f}",
                f"{results['win_rate']*100:.2f}",
                f"{results['num_trades']:.0f}"
            ]
        }

        return pd.DataFrame(summary_data)

    def compare_strategies(self, results_list: list) -> pd.DataFrame:
        """
        Compare multiple strategy results.

        Args:
            results_list: List of backtest result dictionaries

        Returns:
            DataFrame comparing strategies
        """
        comparison_data = []

        for results in results_list:
            comparison_data.append({
                'Strategy': results['strategy_name'],
                'Total Return (%)': results['total_return'] * 100,
                'Sharpe Ratio': results.get('sharpe_ratio', 0),
                'Max Drawdown (%)': results.get('max_drawdown', 0) * 100,
                'VaR 95% (%)': results.get('var_95', 0) * 100,
                'Expected Shortfall (%)': results.get('es_95', 0) * 100,
                'Win Rate (%)': results['win_rate'] * 100,
                'Num Trades': results['num_trades']
            })

        return pd.DataFrame(comparison_data)

    def close(self):
        """Close database connection."""
        if self.db is not None:
            self.db.close()


if __name__ == "__main__":
    # Example usage
    print("Backtesting Engine Module Example\n")

    # Generate sample data
    np.random.seed(42)
    dates = pd.date_range('2020-01-01', '2024-11-16', freq='D')

    # Simulate S&P 500 prices
    initial_price = 3000
    n_days = len(dates)
    returns = np.random.normal(0.10/252, 0.20/np.sqrt(252), n_days)
    prices = initial_price * np.exp(np.cumsum(returns))
    price_series = pd.Series(prices, index=dates)

    # Simulate benchmark returns
    benchmark_returns = pd.Series(
        np.random.normal(0.10/252, 0.20/np.sqrt(252), n_days),
        index=dates
    )

    # Initialize backtester
    backtester = Backtester(
        initial_capital=100000,
        commission=0.001,
        risk_free_rate=0.02,
        db_path='data/backtest.db'
    )

    # Initialize strategy
    strategy = MomentumStrategy(
        lookback_short=20,
        lookback_long=60,
        rsi_period=14,
        momentum_threshold=0.02
    )

    # Run backtest
    results = backtester.run_backtest(
        prices=price_series,
        strategy=strategy,
        strategy_name='Momentum_Composite',
        method='composite',
        use_position_sizing=True,
        use_risk_management=True,
        benchmark_returns=benchmark_returns,
        save_to_db=True
    )

    # Generate report
    print(backtester.generate_performance_report(results))

    # Generate summary table
    print("\nSummary Table:")
    summary = backtester.generate_summary_table(results)
    print(summary.to_string(index=False))

    # Test multiple strategies
    print("\n\nComparing Different Methods:")
    methods = ['roc', 'rsi', 'ma_crossover', 'composite']
    all_results = []

    for method in methods:
        results = backtester.run_backtest(
            prices=price_series,
            strategy=strategy,
            strategy_name=f'Momentum_{method}',
            method=method,
            use_position_sizing=True,
            use_risk_management=True,
            save_to_db=False
        )
        all_results.append(results)

    # Compare strategies
    comparison = backtester.compare_strategies(all_results)
    print("\nStrategy Comparison:")
    print(comparison.to_string(index=False))

    backtester.close()

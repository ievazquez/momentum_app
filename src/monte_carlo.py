"""
Monte Carlo Simulation Module
Stress-test trading strategies under various market scenarios.

Uses geometric Brownian motion to generate multiple price paths and
evaluate strategy performance under different market conditions.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Callable
import logging
from src.gbm import GeometricBrownianMotion
from src.risk_metrics import RiskMetrics

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MonteCarloSimulation:
    """
    Monte Carlo simulation engine for strategy stress testing.

    Features:
    - Multiple price path generation
    - Strategy performance distribution
    - Risk metrics across scenarios
    - Confidence intervals for returns
    """

    def __init__(self, initial_price: float, mu: float, sigma: float,
                 risk_free_rate: float = 0.02):
        """
        Initialize Monte Carlo simulation.

        Args:
            initial_price: Starting price
            mu: Drift (expected return)
            sigma: Volatility
            risk_free_rate: Risk-free rate for metrics
        """
        self.initial_price = initial_price
        self.mu = mu
        self.sigma = sigma
        self.risk_free_rate = risk_free_rate

        # Initialize GBM model
        self.gbm = GeometricBrownianMotion()
        self.gbm.mu = mu
        self.gbm.sigma = sigma
        self.gbm.S0 = initial_price

    def simulate_price_paths(self, T: float, n_steps: int, n_simulations: int,
                           seed: Optional[int] = None) -> np.ndarray:
        """
        Simulate multiple price paths using GBM.

        Args:
            T: Time horizon in years
            n_steps: Number of time steps per path
            n_simulations: Number of paths to simulate
            seed: Random seed for reproducibility

        Returns:
            Array of shape (n_simulations, n_steps + 1)
        """
        logger.info(f"Simulating {n_simulations} price paths over {T} years ({n_steps} steps)")

        paths = self.gbm.simulate_paths(T, n_steps, n_simulations, self.initial_price, seed)

        logger.info(f"Simulation complete. Price range: ${paths.min():.2f} - ${paths.max():.2f}")

        return paths

    def simulate_returns(self, T: float, n_steps: int, n_simulations: int,
                        seed: Optional[int] = None) -> np.ndarray:
        """
        Simulate return paths from price paths.

        Args:
            T: Time horizon in years
            n_steps: Number of time steps per path
            n_simulations: Number of paths
            seed: Random seed

        Returns:
            Array of returns shape (n_simulations, n_steps)
        """
        price_paths = self.simulate_price_paths(T, n_steps, n_simulations, seed)

        # Calculate returns from prices
        returns = np.diff(price_paths, axis=1) / price_paths[:, :-1]

        return returns

    def strategy_backtest_monte_carlo(self, strategy_func: Callable,
                                     T: float, n_steps: int, n_simulations: int,
                                     initial_capital: float = 100000,
                                     seed: Optional[int] = None) -> Dict:
        """
        Run Monte Carlo backtest of a trading strategy.

        Args:
            strategy_func: Function that takes prices and returns positions
                          signature: strategy_func(prices: np.ndarray) -> np.ndarray
            T: Time horizon in years
            n_steps: Number of time steps
            n_simulations: Number of simulations
            initial_capital: Starting capital
            seed: Random seed

        Returns:
            Dictionary with simulation results
        """
        logger.info(f"Running Monte Carlo backtest with {n_simulations} simulations")

        # Simulate price paths
        price_paths = self.simulate_price_paths(T, n_steps, n_simulations, seed)

        final_values = []
        total_returns = []
        sharpe_ratios = []
        max_drawdowns = []
        all_portfolio_values = []

        for i, prices in enumerate(price_paths):
            if (i + 1) % 100 == 0:
                logger.debug(f"Processing simulation {i+1}/{n_simulations}")

            # Get positions from strategy
            positions = strategy_func(prices)

            # Calculate returns
            price_returns = np.diff(prices) / prices[:-1]

            # Portfolio returns = position * returns
            portfolio_returns = positions[:-1] * price_returns

            # Calculate portfolio value over time
            portfolio_values = initial_capital * np.cumprod(1 + portfolio_returns)
            portfolio_values = np.insert(portfolio_values, 0, initial_capital)

            # Calculate metrics
            final_value = portfolio_values[-1]
            total_return = (final_value - initial_capital) / initial_capital

            final_values.append(final_value)
            total_returns.append(total_return)
            all_portfolio_values.append(portfolio_values)

            # Calculate risk metrics
            returns_series = pd.Series(portfolio_returns)
            risk = RiskMetrics(returns_series, risk_free_rate=self.risk_free_rate)

            sharpe = risk.sharpe_ratio()
            max_dd = risk.maximum_drawdown()

            sharpe_ratios.append(sharpe)
            max_drawdowns.append(max_dd)

        results = {
            'n_simulations': n_simulations,
            'initial_capital': initial_capital,
            'final_values': np.array(final_values),
            'total_returns': np.array(total_returns),
            'sharpe_ratios': np.array(sharpe_ratios),
            'max_drawdowns': np.array(max_drawdowns),
            'all_portfolio_values': np.array(all_portfolio_values),
            'price_paths': price_paths
        }

        logger.info(f"Monte Carlo backtest complete")

        return results

    def analyze_simulation_results(self, results: Dict,
                                  confidence_level: float = 0.95) -> Dict:
        """
        Analyze Monte Carlo simulation results.

        Args:
            results: Results from strategy_backtest_monte_carlo
            confidence_level: Confidence level for intervals

        Returns:
            Dictionary with statistical analysis
        """
        final_values = results['final_values']
        total_returns = results['total_returns']
        sharpe_ratios = results['sharpe_ratios']
        max_drawdowns = results['max_drawdowns']

        alpha = 1 - confidence_level
        lower_pct = alpha / 2 * 100
        upper_pct = (1 - alpha / 2) * 100

        analysis = {
            'final_value': {
                'mean': np.mean(final_values),
                'median': np.median(final_values),
                'std': np.std(final_values),
                'min': np.min(final_values),
                'max': np.max(final_values),
                'lower_ci': np.percentile(final_values, lower_pct),
                'upper_ci': np.percentile(final_values, upper_pct),
            },
            'total_return': {
                'mean': np.mean(total_returns),
                'median': np.median(total_returns),
                'std': np.std(total_returns),
                'min': np.min(total_returns),
                'max': np.max(total_returns),
                'lower_ci': np.percentile(total_returns, lower_pct),
                'upper_ci': np.percentile(total_returns, upper_pct),
            },
            'sharpe_ratio': {
                'mean': np.mean(sharpe_ratios),
                'median': np.median(sharpe_ratios),
                'std': np.std(sharpe_ratios),
                'min': np.min(sharpe_ratios),
                'max': np.max(sharpe_ratios),
            },
            'max_drawdown': {
                'mean': np.mean(max_drawdowns),
                'median': np.median(max_drawdowns),
                'std': np.std(max_drawdowns),
                'min': np.min(max_drawdowns),
                'max': np.max(max_drawdowns),
            },
            'probability_of_profit': np.mean(total_returns > 0),
            'probability_of_loss': np.mean(total_returns < 0),
            'confidence_level': confidence_level
        }

        return analysis

    def stress_test_scenarios(self, strategy_func: Callable,
                             scenarios: List[Dict],
                             T: float, n_steps: int, n_simulations: int,
                             initial_capital: float = 100000) -> Dict:
        """
        Stress test strategy under different market scenarios.

        Args:
            strategy_func: Trading strategy function
            scenarios: List of scenario dicts with 'name', 'mu', 'sigma'
            T: Time horizon
            n_steps: Number of steps
            n_simulations: Simulations per scenario
            initial_capital: Starting capital

        Returns:
            Dictionary with results for each scenario
        """
        logger.info(f"Running stress test with {len(scenarios)} scenarios")

        scenario_results = {}

        for scenario in scenarios:
            name = scenario['name']
            logger.info(f"Testing scenario: {name}")

            # Temporarily update parameters
            original_mu = self.mu
            original_sigma = self.sigma

            self.mu = scenario['mu']
            self.sigma = scenario['sigma']
            self.gbm.mu = scenario['mu']
            self.gbm.sigma = scenario['sigma']

            # Run simulation
            results = self.strategy_backtest_monte_carlo(
                strategy_func, T, n_steps, n_simulations, initial_capital
            )

            # Analyze results
            analysis = self.analyze_simulation_results(results)

            scenario_results[name] = {
                'parameters': scenario,
                'results': results,
                'analysis': analysis
            }

            # Restore original parameters
            self.mu = original_mu
            self.sigma = original_sigma
            self.gbm.mu = original_mu
            self.gbm.sigma = original_sigma

        return scenario_results

    def format_analysis_summary(self, analysis: Dict) -> str:
        """
        Format analysis results as readable summary.

        Args:
            analysis: Analysis dictionary

        Returns:
            Formatted string summary
        """
        summary = "\n" + "="*60 + "\n"
        summary += "MONTE CARLO SIMULATION ANALYSIS\n"
        summary += "="*60 + "\n\n"

        summary += "FINAL PORTFOLIO VALUE:\n"
        fv = analysis['final_value']
        summary += f"  Mean:              ${fv['mean']:>12,.2f}\n"
        summary += f"  Median:            ${fv['median']:>12,.2f}\n"
        summary += f"  Std Dev:           ${fv['std']:>12,.2f}\n"
        summary += f"  Range:             ${fv['min']:>12,.2f} - ${fv['max']:>12,.2f}\n"
        summary += f"  {int(analysis['confidence_level']*100)}% CI:           ${fv['lower_ci']:>12,.2f} - ${fv['upper_ci']:>12,.2f}\n\n"

        summary += "TOTAL RETURN:\n"
        tr = analysis['total_return']
        summary += f"  Mean:              {tr['mean']*100:>12.2f}%\n"
        summary += f"  Median:            {tr['median']*100:>12.2f}%\n"
        summary += f"  Std Dev:           {tr['std']*100:>12.2f}%\n"
        summary += f"  Range:             {tr['min']*100:>12.2f}% - {tr['max']*100:>12.2f}%\n"
        summary += f"  {int(analysis['confidence_level']*100)}% CI:           {tr['lower_ci']*100:>12.2f}% - {tr['upper_ci']*100:>12.2f}%\n\n"

        summary += "SHARPE RATIO:\n"
        sr = analysis['sharpe_ratio']
        summary += f"  Mean:              {sr['mean']:>12.3f}\n"
        summary += f"  Median:            {sr['median']:>12.3f}\n"
        summary += f"  Std Dev:           {sr['std']:>12.3f}\n"
        summary += f"  Range:             {sr['min']:>12.3f} - {sr['max']:>12.3f}\n\n"

        summary += "MAXIMUM DRAWDOWN:\n"
        md = analysis['max_drawdown']
        summary += f"  Mean:              {md['mean']*100:>12.2f}%\n"
        summary += f"  Median:            {md['median']*100:>12.2f}%\n"
        summary += f"  Std Dev:           {md['std']*100:>12.2f}%\n"
        summary += f"  Range:             {md['min']*100:>12.2f}% - {md['max']*100:>12.2f}%\n\n"

        summary += "PROBABILITIES:\n"
        summary += f"  Probability of Profit: {analysis['probability_of_profit']*100:>8.2f}%\n"
        summary += f"  Probability of Loss:   {analysis['probability_of_loss']*100:>8.2f}%\n"

        summary += "\n" + "="*60 + "\n"

        return summary


def example_momentum_strategy(prices: np.ndarray, lookback: int = 20,
                             threshold: float = 0.02) -> np.ndarray:
    """
    Example momentum trading strategy for Monte Carlo testing.

    Args:
        prices: Array of prices
        lookback: Lookback period for momentum
        threshold: Momentum threshold for signal

    Returns:
        Array of positions (1 for long, 0 for no position)
    """
    positions = np.zeros(len(prices))

    for i in range(lookback, len(prices)):
        # Calculate momentum as percentage change
        momentum = (prices[i] - prices[i - lookback]) / prices[i - lookback]

        # Long if positive momentum above threshold
        if momentum > threshold:
            positions[i] = 1.0
        # Stay out if below threshold
        else:
            positions[i] = 0.0

    return positions


if __name__ == "__main__":
    # Example usage
    print("Monte Carlo Simulation Module Example\n")

    # Parameters
    initial_price = 4500
    mu = 0.10  # 10% drift
    sigma = 0.20  # 20% volatility
    T = 1.0  # 1 year
    n_steps = 252  # Daily steps
    n_simulations = 500

    # Initialize simulation
    mc = MonteCarloSimulation(initial_price, mu, sigma, risk_free_rate=0.02)

    # Simulate price paths
    price_paths = mc.simulate_price_paths(T, n_steps, n_simulations, seed=42)

    print(f"Simulated {n_simulations} price paths")
    print(f"Price statistics:")
    print(f"  Initial: ${initial_price:.2f}")
    print(f"  Final Mean: ${price_paths[:, -1].mean():.2f}")
    print(f"  Final Median: ${np.median(price_paths[:, -1]):.2f}")
    print(f"  Final Range: ${price_paths[:, -1].min():.2f} - ${price_paths[:, -1].max():.2f}")

    # Test strategy with Monte Carlo
    print("\nTesting momentum strategy...")
    results = mc.strategy_backtest_monte_carlo(
        example_momentum_strategy,
        T=1.0,
        n_steps=252,
        n_simulations=100,
        initial_capital=100000,
        seed=42
    )

    # Analyze results
    analysis = mc.analyze_simulation_results(results, confidence_level=0.95)

    print(mc.format_analysis_summary(analysis))

    # Stress test scenarios
    print("\nRunning stress test scenarios...")
    scenarios = [
        {'name': 'Bull Market', 'mu': 0.20, 'sigma': 0.15},
        {'name': 'Base Case', 'mu': 0.10, 'sigma': 0.20},
        {'name': 'Bear Market', 'mu': -0.10, 'sigma': 0.25},
        {'name': 'High Volatility', 'mu': 0.10, 'sigma': 0.40},
    ]

    stress_results = mc.stress_test_scenarios(
        example_momentum_strategy,
        scenarios,
        T=1.0,
        n_steps=252,
        n_simulations=50,
        initial_capital=100000
    )

    print("\nStress Test Results:")
    for scenario_name, scenario_data in stress_results.items():
        analysis = scenario_data['analysis']
        print(f"\n{scenario_name}:")
        print(f"  Mean Return: {analysis['total_return']['mean']*100:.2f}%")
        print(f"  Mean Sharpe: {analysis['sharpe_ratio']['mean']:.3f}")
        print(f"  Prob of Profit: {analysis['probability_of_profit']*100:.2f}%")

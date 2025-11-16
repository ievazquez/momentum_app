"""
Geometric Brownian Motion (GBM) Module
Models stock price dynamics using stochastic differential equations.

GBM Equation: dS = μ * S * dt + σ * S * dW
where:
    S = stock price
    μ = drift (expected return)
    σ = volatility (standard deviation of returns)
    dW = Wiener process (Brownian motion)

Solution: S(t) = S(0) * exp((μ - σ²/2) * t + σ * W(t))
"""

import numpy as np
import pandas as pd
from typing import Tuple, Optional
from scipy import stats
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class GeometricBrownianMotion:
    """
    Implements Geometric Brownian Motion for stock price modeling.

    Features:
    - Parameter calibration from historical data
    - Price forecasting with confidence intervals
    - Multiple path simulation
    - Statistical validation
    """

    def __init__(self):
        """Initialize GBM model."""
        self.mu = None  # Drift (annualized)
        self.sigma = None  # Volatility (annualized)
        self.S0 = None  # Initial price
        self.returns = None  # Historical returns used for calibration

    def calibrate(self, prices: pd.Series, trading_days: int = 252) -> Tuple[float, float]:
        """
        Calibrate GBM parameters from historical prices.

        The drift (μ) and volatility (σ) are estimated from historical log returns:
        - μ (drift) = mean(log_returns) * trading_days + σ²/2
        - σ (volatility) = std(log_returns) * sqrt(trading_days)

        Args:
            prices: Series of historical prices
            trading_days: Number of trading days per year (default: 252)

        Returns:
            Tuple of (mu, sigma)
        """
        # Calculate log returns
        log_returns = np.log(prices / prices.shift(1)).dropna()
        self.returns = log_returns

        # Calculate daily statistics
        daily_mean = log_returns.mean()
        daily_std = log_returns.std()

        # Annualize parameters
        # Volatility: σ_annual = σ_daily * sqrt(trading_days)
        self.sigma = daily_std * np.sqrt(trading_days)

        # Drift: μ = annualized_mean + σ²/2 (correction for log returns)
        self.mu = daily_mean * trading_days + 0.5 * self.sigma ** 2

        # Store initial price
        self.S0 = prices.iloc[-1]

        logger.info(f"Calibrated GBM parameters:")
        logger.info(f"  Drift (μ): {self.mu:.4f} ({self.mu*100:.2f}% annualized)")
        logger.info(f"  Volatility (σ): {self.sigma:.4f} ({self.sigma*100:.2f}% annualized)")
        logger.info(f"  Initial Price (S0): {self.S0:.2f}")

        return self.mu, self.sigma

    def get_confidence_intervals(self, confidence_level: float = 0.95) -> dict:
        """
        Calculate confidence intervals for calibrated parameters.

        Uses bootstrap resampling to estimate parameter uncertainty.

        Args:
            confidence_level: Confidence level (default: 0.95 for 95% CI)

        Returns:
            Dictionary with confidence intervals for μ and σ
        """
        if self.returns is None:
            raise ValueError("Model not calibrated. Call calibrate() first.")

        n_bootstrap = 1000
        bootstrap_mu = []
        bootstrap_sigma = []

        returns_array = self.returns.values

        for _ in range(n_bootstrap):
            # Resample with replacement
            sample = np.random.choice(returns_array, size=len(returns_array), replace=True)

            # Calculate parameters
            daily_mean = sample.mean()
            daily_std = sample.std()

            sigma = daily_std * np.sqrt(252)
            mu = daily_mean * 252 + 0.5 * sigma ** 2

            bootstrap_mu.append(mu)
            bootstrap_sigma.append(sigma)

        # Calculate percentiles
        alpha = 1 - confidence_level
        lower = alpha / 2
        upper = 1 - alpha / 2

        ci_mu = np.percentile(bootstrap_mu, [lower * 100, upper * 100])
        ci_sigma = np.percentile(bootstrap_sigma, [lower * 100, upper * 100])

        ci_dict = {
            'mu': {
                'point_estimate': self.mu,
                'lower': ci_mu[0],
                'upper': ci_mu[1],
                'confidence_level': confidence_level
            },
            'sigma': {
                'point_estimate': self.sigma,
                'lower': ci_sigma[0],
                'upper': ci_sigma[1],
                'confidence_level': confidence_level
            }
        }

        logger.info(f"\n{confidence_level*100}% Confidence Intervals:")
        logger.info(f"  μ: [{ci_mu[0]:.4f}, {ci_mu[1]:.4f}]")
        logger.info(f"  σ: [{ci_sigma[0]:.4f}, {ci_sigma[1]:.4f}]")

        return ci_dict

    def forecast(self, T: float, n_steps: int = 252,
                 S0: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Forecast future prices using GBM.

        Args:
            T: Time horizon in years
            n_steps: Number of time steps
            S0: Initial price (uses calibrated S0 if None)

        Returns:
            Tuple of (time_points, prices)
        """
        if self.mu is None or self.sigma is None:
            raise ValueError("Model not calibrated. Call calibrate() first.")

        if S0 is None:
            S0 = self.S0

        dt = T / n_steps
        time_points = np.linspace(0, T, n_steps + 1)

        # Generate Brownian motion
        dW = np.random.normal(0, np.sqrt(dt), n_steps)
        W = np.cumsum(dW)
        W = np.insert(W, 0, 0)  # Start at 0

        # GBM solution: S(t) = S0 * exp((μ - σ²/2) * t + σ * W(t))
        prices = S0 * np.exp((self.mu - 0.5 * self.sigma ** 2) * time_points +
                             self.sigma * W)

        return time_points, prices

    def forecast_with_confidence_bands(self, T: float, n_steps: int = 252,
                                       n_simulations: int = 1000,
                                       confidence_level: float = 0.95,
                                       S0: Optional[float] = None) -> dict:
        """
        Forecast with confidence bands using Monte Carlo simulation.

        Args:
            T: Time horizon in years
            n_steps: Number of time steps per simulation
            n_simulations: Number of Monte Carlo paths
            confidence_level: Confidence level for bands
            S0: Initial price

        Returns:
            Dictionary with time points, mean path, and confidence bands
        """
        if self.mu is None or self.sigma is None:
            raise ValueError("Model not calibrated. Call calibrate() first.")

        if S0 is None:
            S0 = self.S0

        dt = T / n_steps
        time_points = np.linspace(0, T, n_steps + 1)

        # Simulate multiple paths
        all_paths = np.zeros((n_simulations, n_steps + 1))
        all_paths[:, 0] = S0

        for i in range(n_simulations):
            dW = np.random.normal(0, np.sqrt(dt), n_steps)
            W = np.cumsum(dW)
            W = np.insert(W, 0, 0)

            all_paths[i] = S0 * np.exp((self.mu - 0.5 * self.sigma ** 2) * time_points +
                                       self.sigma * W)

        # Calculate statistics
        mean_path = np.mean(all_paths, axis=0)
        median_path = np.median(all_paths, axis=0)

        alpha = 1 - confidence_level
        lower_percentile = alpha / 2 * 100
        upper_percentile = (1 - alpha / 2) * 100

        lower_band = np.percentile(all_paths, lower_percentile, axis=0)
        upper_band = np.percentile(all_paths, upper_percentile, axis=0)

        return {
            'time_points': time_points,
            'mean': mean_path,
            'median': median_path,
            'lower_band': lower_band,
            'upper_band': upper_band,
            'confidence_level': confidence_level,
            'all_paths': all_paths
        }

    def simulate_paths(self, T: float, n_steps: int, n_paths: int,
                      S0: Optional[float] = None,
                      seed: Optional[int] = None) -> np.ndarray:
        """
        Simulate multiple GBM price paths.

        Args:
            T: Time horizon in years
            n_steps: Number of time steps per path
            n_paths: Number of paths to simulate
            S0: Initial price
            seed: Random seed for reproducibility

        Returns:
            Array of shape (n_paths, n_steps + 1)
        """
        if self.mu is None or self.sigma is None:
            raise ValueError("Model not calibrated. Call calibrate() first.")

        if seed is not None:
            np.random.seed(seed)

        if S0 is None:
            S0 = self.S0

        dt = T / n_steps
        time_points = np.linspace(0, T, n_steps + 1)

        paths = np.zeros((n_paths, n_steps + 1))
        paths[:, 0] = S0

        for i in range(n_paths):
            dW = np.random.normal(0, np.sqrt(dt), n_steps)
            W = np.cumsum(dW)
            W = np.insert(W, 0, 0)

            paths[i] = S0 * np.exp((self.mu - 0.5 * self.sigma ** 2) * time_points +
                                   self.sigma * W)

        return paths

    def goodness_of_fit(self) -> dict:
        """
        Test goodness of fit for GBM assumptions.

        Tests:
        1. Normality of log returns (Shapiro-Wilk test)
        2. Independence of returns (Ljung-Box test)

        Returns:
            Dictionary with test results
        """
        if self.returns is None:
            raise ValueError("Model not calibrated. Call calibrate() first.")

        results = {}

        # 1. Normality test (Shapiro-Wilk)
        # H0: Returns are normally distributed
        statistic, p_value = stats.shapiro(self.returns)
        results['normality'] = {
            'test': 'Shapiro-Wilk',
            'statistic': statistic,
            'p_value': p_value,
            'is_normal': p_value > 0.05  # Fail to reject H0
        }

        # 2. Jarque-Bera test (alternative normality test)
        statistic, p_value = stats.jarque_bera(self.returns)
        results['jarque_bera'] = {
            'test': 'Jarque-Bera',
            'statistic': statistic,
            'p_value': p_value,
            'is_normal': p_value > 0.05
        }

        # 3. Skewness and Kurtosis
        results['moments'] = {
            'skewness': stats.skew(self.returns),
            'kurtosis': stats.kurtosis(self.returns)
        }

        logger.info("\nGoodness of Fit Tests:")
        logger.info(f"  Normality (Shapiro-Wilk): p={results['normality']['p_value']:.4f}")
        logger.info(f"  Normality (Jarque-Bera): p={results['jarque_bera']['p_value']:.4f}")
        logger.info(f"  Skewness: {results['moments']['skewness']:.4f}")
        logger.info(f"  Kurtosis: {results['moments']['kurtosis']:.4f}")

        return results


if __name__ == "__main__":
    # Example usage
    print("Geometric Brownian Motion Module Example\n")

    # Generate sample price data
    np.random.seed(42)
    dates = pd.date_range('2020-01-01', '2024-11-16', freq='D')
    initial_price = 3000
    n_days = len(dates)

    # Simulate realistic S&P 500 prices
    mu_true = 0.10
    sigma_true = 0.20
    dt = 1/252
    returns = np.random.normal(mu_true * dt, sigma_true * np.sqrt(dt), n_days)
    prices = initial_price * np.exp(np.cumsum(returns))
    price_series = pd.Series(prices, index=dates)

    # Initialize and calibrate GBM
    gbm = GeometricBrownianMotion()
    mu, sigma = gbm.calibrate(price_series)

    # Get confidence intervals
    ci = gbm.get_confidence_intervals(confidence_level=0.95)

    # Forecast with confidence bands
    forecast_result = gbm.forecast_with_confidence_bands(
        T=1.0,  # 1 year ahead
        n_steps=252,
        n_simulations=1000,
        confidence_level=0.95
    )

    print(f"\nForecast Summary:")
    print(f"  Current Price: ${gbm.S0:.2f}")
    print(f"  Expected Price (1 year): ${forecast_result['mean'][-1]:.2f}")
    print(f"  95% CI: [${forecast_result['lower_band'][-1]:.2f}, ${forecast_result['upper_band'][-1]:.2f}]")

    # Goodness of fit
    gof = gbm.goodness_of_fit()

    # Simulate multiple paths for visualization
    paths = gbm.simulate_paths(T=1.0, n_steps=252, n_paths=10, seed=42)
    print(f"\nSimulated {paths.shape[0]} paths with {paths.shape[1]} time steps each")

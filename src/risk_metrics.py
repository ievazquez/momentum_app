"""
Risk Metrics Module
Calculate and interpret risk metrics for portfolio performance evaluation.

Key Metrics:
1. Sharpe Ratio: Risk-adjusted returns
2. Maximum Drawdown: Peak-to-trough decline
3. Value at Risk (VaR): Potential loss at given confidence level
4. Expected Shortfall (ES/CVaR): Average loss beyond VaR
5. Sortino Ratio: Downside deviation adjusted returns
6. Calmar Ratio: Return vs maximum drawdown
"""

import numpy as np
import pandas as pd
from typing import Optional, Dict, Tuple
from scipy import stats
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RiskMetrics:
    """
    Calculate comprehensive risk metrics for portfolio performance.

    Metrics include:
    - Sharpe Ratio (risk-adjusted returns)
    - Maximum Drawdown (peak-to-trough decline)
    - Value at Risk (VaR)
    - Expected Shortfall (ES/CVaR)
    - Sortino Ratio
    - Calmar Ratio
    - Information Ratio
    """

    def __init__(self, returns: pd.Series, benchmark_returns: Optional[pd.Series] = None,
                 risk_free_rate: float = 0.02):
        """
        Initialize RiskMetrics.

        Args:
            returns: Series of portfolio returns
            benchmark_returns: Series of benchmark returns (optional)
            risk_free_rate: Annual risk-free rate (default: 2%)
        """
        self.returns = returns.dropna()
        self.benchmark_returns = benchmark_returns.dropna() if benchmark_returns is not None else None
        self.risk_free_rate = risk_free_rate

        # Calculate excess returns
        daily_rf = (1 + risk_free_rate) ** (1/252) - 1
        self.excess_returns = self.returns - daily_rf

    def sharpe_ratio(self, periods_per_year: int = 252) -> float:
        """
        Calculate Sharpe Ratio.

        Sharpe Ratio = E[R - Rf] / σ(R)

        Where:
        - E[R - Rf] = Expected excess return
        - σ(R) = Standard deviation of returns

        Interpretation:
        - Sharpe > 1: Good risk-adjusted returns
        - Sharpe > 2: Very good
        - Sharpe > 3: Excellent

        Args:
            periods_per_year: Trading periods per year (252 for daily)

        Returns:
            Annualized Sharpe ratio
        """
        if len(self.excess_returns) == 0:
            return 0.0

        mean_excess = self.excess_returns.mean()
        std_excess = self.excess_returns.std()

        if std_excess == 0:
            return 0.0

        # Annualize
        sharpe = (mean_excess / std_excess) * np.sqrt(periods_per_year)

        return sharpe

    def sortino_ratio(self, target_return: float = 0, periods_per_year: int = 252) -> float:
        """
        Calculate Sortino Ratio.

        Sortino Ratio = E[R - T] / σ_downside(R)

        Similar to Sharpe but only penalizes downside volatility.

        Args:
            target_return: Target return (default: 0)
            periods_per_year: Trading periods per year

        Returns:
            Annualized Sortino ratio
        """
        excess = self.returns - target_return

        # Only consider negative excess returns (downside)
        downside_returns = excess[excess < 0]

        if len(downside_returns) == 0:
            return np.inf  # No downside

        downside_std = downside_returns.std()

        if downside_std == 0:
            return np.inf

        sortino = (excess.mean() / downside_std) * np.sqrt(periods_per_year)

        return sortino

    def maximum_drawdown(self, return_details: bool = False) -> float:
        """
        Calculate Maximum Drawdown.

        Maximum Drawdown = max(Peak - Trough) / Peak

        Measures the largest peak-to-trough decline in portfolio value.

        Args:
            return_details: If True, return (max_dd, peak_date, trough_date)

        Returns:
            Maximum drawdown as decimal (e.g., 0.20 = 20% drawdown)
        """
        # Calculate cumulative returns
        cumulative = (1 + self.returns).cumprod()

        # Calculate running maximum
        running_max = cumulative.expanding().max()

        # Calculate drawdown series
        drawdown = (cumulative - running_max) / running_max

        # Maximum drawdown
        max_dd = drawdown.min()

        if return_details:
            # Find peak and trough dates
            trough_date = drawdown.idxmin()
            peak_date = cumulative[:trough_date].idxmax()

            return max_dd, peak_date, trough_date

        return max_dd

    def drawdown_series(self) -> pd.Series:
        """
        Calculate drawdown series over time.

        Returns:
            Series of drawdowns at each point in time
        """
        cumulative = (1 + self.returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max

        return drawdown

    def value_at_risk(self, confidence_level: float = 0.95,
                     method: str = 'historical') -> float:
        """
        Calculate Value at Risk (VaR).

        VaR_α = -Percentile(Returns, 1-α)

        VaR answers: "What is the maximum loss we expect with α% confidence?"

        Args:
            confidence_level: Confidence level (e.g., 0.95 for 95% VaR)
            method: 'historical', 'parametric', or 'cornish_fisher'

        Returns:
            VaR as positive number (e.g., 0.05 = 5% loss)
        """
        if method == 'historical':
            # Historical VaR: Use empirical distribution
            var = -np.percentile(self.returns, (1 - confidence_level) * 100)

        elif method == 'parametric':
            # Parametric VaR: Assume normal distribution
            mean = self.returns.mean()
            std = self.returns.std()
            z_score = stats.norm.ppf(1 - confidence_level)
            var = -(mean + z_score * std)

        elif method == 'cornish_fisher':
            # Cornish-Fisher VaR: Adjust for skewness and kurtosis
            mean = self.returns.mean()
            std = self.returns.std()
            skew = stats.skew(self.returns)
            kurt = stats.kurtosis(self.returns)

            z = stats.norm.ppf(1 - confidence_level)

            # Cornish-Fisher expansion
            z_cf = z + (z**2 - 1) * skew / 6 + \
                   (z**3 - 3*z) * kurt / 24 - \
                   (2*z**3 - 5*z) * skew**2 / 36

            var = -(mean + z_cf * std)

        else:
            raise ValueError("method must be 'historical', 'parametric', or 'cornish_fisher'")

        return var

    def expected_shortfall(self, confidence_level: float = 0.95,
                          method: str = 'historical') -> float:
        """
        Calculate Expected Shortfall (ES) / Conditional Value at Risk (CVaR).

        ES_α = E[Loss | Loss > VaR_α]

        ES answers: "Given that we exceed VaR, what is the expected loss?"

        Args:
            confidence_level: Confidence level
            method: 'historical' or 'parametric'

        Returns:
            Expected Shortfall as positive number
        """
        if method == 'historical':
            # Historical ES: Average of losses beyond VaR
            var_threshold = -self.value_at_risk(confidence_level, 'historical')
            losses = self.returns[self.returns <= var_threshold]

            if len(losses) == 0:
                return 0.0

            es = -losses.mean()

        elif method == 'parametric':
            # Parametric ES: Assume normal distribution
            mean = self.returns.mean()
            std = self.returns.std()
            z_score = stats.norm.ppf(1 - confidence_level)

            # ES for normal distribution
            es = -(mean - std * stats.norm.pdf(z_score) / (1 - confidence_level))

        else:
            raise ValueError("method must be 'historical' or 'parametric'")

        return es

    def calmar_ratio(self, periods_per_year: int = 252) -> float:
        """
        Calculate Calmar Ratio.

        Calmar Ratio = Annualized Return / |Maximum Drawdown|

        Measures return relative to maximum drawdown.

        Args:
            periods_per_year: Trading periods per year

        Returns:
            Calmar ratio
        """
        annual_return = self.returns.mean() * periods_per_year
        max_dd = abs(self.maximum_drawdown())

        if max_dd == 0:
            return np.inf

        calmar = annual_return / max_dd

        return calmar

    def information_ratio(self, periods_per_year: int = 252) -> Optional[float]:
        """
        Calculate Information Ratio.

        Information Ratio = E[R_p - R_b] / σ(R_p - R_b)

        Measures excess return per unit of tracking error.

        Args:
            periods_per_year: Trading periods per year

        Returns:
            Information ratio (None if no benchmark)
        """
        if self.benchmark_returns is None:
            logger.warning("No benchmark returns provided")
            return None

        # Align returns
        aligned_returns = pd.concat([self.returns, self.benchmark_returns], axis=1, join='inner')
        active_returns = aligned_returns.iloc[:, 0] - aligned_returns.iloc[:, 1]

        mean_active = active_returns.mean()
        tracking_error = active_returns.std()

        if tracking_error == 0:
            return 0.0

        ir = (mean_active / tracking_error) * np.sqrt(periods_per_year)

        return ir

    def beta(self) -> Optional[float]:
        """
        Calculate portfolio beta relative to benchmark.

        Beta = Cov(R_p, R_b) / Var(R_b)

        Returns:
            Beta (None if no benchmark)
        """
        if self.benchmark_returns is None:
            logger.warning("No benchmark returns provided")
            return None

        # Align returns
        aligned = pd.concat([self.returns, self.benchmark_returns], axis=1, join='inner')

        if len(aligned) < 2:
            return None

        covariance = aligned.iloc[:, 0].cov(aligned.iloc[:, 1])
        benchmark_variance = aligned.iloc[:, 1].var()

        if benchmark_variance == 0:
            return None

        beta = covariance / benchmark_variance

        return beta

    def alpha(self, periods_per_year: int = 252) -> Optional[float]:
        """
        Calculate Jensen's alpha.

        Alpha = R_p - [R_f + β * (R_b - R_f)]

        Annualized excess return above CAPM prediction.

        Args:
            periods_per_year: Trading periods per year

        Returns:
            Annualized alpha (None if no benchmark)
        """
        if self.benchmark_returns is None:
            logger.warning("No benchmark returns provided")
            return None

        portfolio_beta = self.beta()
        if portfolio_beta is None:
            return None

        # Align returns
        aligned = pd.concat([self.returns, self.benchmark_returns], axis=1, join='inner')

        daily_rf = (1 + self.risk_free_rate) ** (1/252) - 1

        portfolio_return = aligned.iloc[:, 0].mean() * periods_per_year
        benchmark_return = aligned.iloc[:, 1].mean() * periods_per_year

        alpha = portfolio_return - (self.risk_free_rate + portfolio_beta * (benchmark_return - self.risk_free_rate))

        return alpha

    def volatility(self, periods_per_year: int = 252) -> float:
        """
        Calculate annualized volatility.

        Args:
            periods_per_year: Trading periods per year

        Returns:
            Annualized volatility
        """
        return self.returns.std() * np.sqrt(periods_per_year)

    def win_rate(self) -> float:
        """
        Calculate win rate (percentage of positive returns).

        Returns:
            Win rate as decimal (e.g., 0.55 = 55% win rate)
        """
        if len(self.returns) == 0:
            return 0.0

        win_rate = (self.returns > 0).sum() / len(self.returns)

        return win_rate

    def profit_factor(self) -> float:
        """
        Calculate profit factor.

        Profit Factor = Sum(Gains) / |Sum(Losses)|

        Returns:
            Profit factor
        """
        gains = self.returns[self.returns > 0].sum()
        losses = abs(self.returns[self.returns < 0].sum())

        if losses == 0:
            return np.inf if gains > 0 else 0.0

        return gains / losses

    def all_metrics(self, confidence_level: float = 0.95,
                   periods_per_year: int = 252) -> Dict[str, float]:
        """
        Calculate all risk metrics.

        Args:
            confidence_level: Confidence level for VaR and ES
            periods_per_year: Trading periods per year

        Returns:
            Dictionary of all metrics
        """
        metrics = {
            'total_return': (1 + self.returns).prod() - 1,
            'annualized_return': self.returns.mean() * periods_per_year,
            'volatility': self.volatility(periods_per_year),
            'sharpe_ratio': self.sharpe_ratio(periods_per_year),
            'sortino_ratio': self.sortino_ratio(0, periods_per_year),
            'max_drawdown': self.maximum_drawdown(),
            f'var_{int(confidence_level*100)}': self.value_at_risk(confidence_level, 'historical'),
            f'es_{int(confidence_level*100)}': self.expected_shortfall(confidence_level, 'historical'),
            'calmar_ratio': self.calmar_ratio(periods_per_year),
            'win_rate': self.win_rate(),
            'profit_factor': self.profit_factor(),
        }

        # Add benchmark-relative metrics if available
        if self.benchmark_returns is not None:
            metrics['beta'] = self.beta()
            metrics['alpha'] = self.alpha(periods_per_year)
            metrics['information_ratio'] = self.information_ratio(periods_per_year)

        return metrics

    def summary(self, confidence_level: float = 0.95) -> str:
        """
        Generate formatted summary of risk metrics.

        Args:
            confidence_level: Confidence level for VaR and ES

        Returns:
            Formatted string summary
        """
        metrics = self.all_metrics(confidence_level)

        summary = "\n" + "="*60 + "\n"
        summary += "RISK METRICS SUMMARY\n"
        summary += "="*60 + "\n\n"

        summary += "RETURNS:\n"
        summary += f"  Total Return:       {metrics['total_return']*100:>8.2f}%\n"
        summary += f"  Annualized Return:  {metrics['annualized_return']*100:>8.2f}%\n"
        summary += f"  Volatility (Ann.):  {metrics['volatility']*100:>8.2f}%\n\n"

        summary += "RISK-ADJUSTED METRICS:\n"
        summary += f"  Sharpe Ratio:       {metrics['sharpe_ratio']:>8.3f}\n"
        summary += f"  Sortino Ratio:      {metrics['sortino_ratio']:>8.3f}\n"
        summary += f"  Calmar Ratio:       {metrics['calmar_ratio']:>8.3f}\n\n"

        summary += "RISK METRICS:\n"
        summary += f"  Maximum Drawdown:   {metrics['max_drawdown']*100:>8.2f}%\n"
        summary += f"  VaR ({int(confidence_level*100)}%):          {metrics[f'var_{int(confidence_level*100)}']*100:>8.2f}%\n"
        summary += f"  Expected Shortfall: {metrics[f'es_{int(confidence_level*100)}']*100:>8.2f}%\n\n"

        summary += "TRADING STATISTICS:\n"
        summary += f"  Win Rate:           {metrics['win_rate']*100:>8.2f}%\n"
        summary += f"  Profit Factor:      {metrics['profit_factor']:>8.3f}\n"

        if 'beta' in metrics and metrics['beta'] is not None:
            summary += "\nBENCHMARK COMPARISON:\n"
            summary += f"  Beta:               {metrics['beta']:>8.3f}\n"
            summary += f"  Alpha (Ann.):       {metrics['alpha']*100:>8.2f}%\n"
            summary += f"  Information Ratio:  {metrics['information_ratio']:>8.3f}\n"

        summary += "\n" + "="*60 + "\n"

        return summary


if __name__ == "__main__":
    # Example usage
    print("Risk Metrics Module Example\n")

    # Generate sample returns data
    np.random.seed(42)
    dates = pd.date_range('2020-01-01', '2024-11-16', freq='D')

    # Simulate realistic returns
    mean_return = 0.10 / 252  # 10% annual return
    volatility = 0.20 / np.sqrt(252)  # 20% annual volatility

    portfolio_returns = pd.Series(
        np.random.normal(mean_return, volatility, len(dates)),
        index=dates
    )

    # Simulate benchmark returns (S&P 500)
    benchmark_returns = pd.Series(
        np.random.normal(mean_return * 0.9, volatility * 0.95, len(dates)),
        index=dates
    )

    # Calculate risk metrics
    risk = RiskMetrics(portfolio_returns, benchmark_returns, risk_free_rate=0.02)

    # Get all metrics
    metrics = risk.all_metrics(confidence_level=0.95)

    print("All Metrics:")
    for key, value in metrics.items():
        if value is not None:
            if 'ratio' in key or 'beta' in key or 'factor' in key:
                print(f"  {key}: {value:.3f}")
            else:
                print(f"  {key}: {value*100:.2f}%")

    # Print formatted summary
    print(risk.summary(confidence_level=0.95))

    # Test individual metrics
    print("\nDetailed Drawdown Analysis:")
    max_dd, peak_date, trough_date = risk.maximum_drawdown(return_details=True)
    print(f"  Maximum Drawdown: {max_dd*100:.2f}%")
    print(f"  Peak Date: {peak_date}")
    print(f"  Trough Date: {trough_date}")

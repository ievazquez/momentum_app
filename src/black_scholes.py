"""
Black-Scholes Option Pricing Module
Implements European option pricing using the Black-Scholes-Merton model.

BLACK-SCHOLES FORMULA DERIVATION:
==================================

The Black-Scholes model prices European options under these assumptions:
1. Stock prices follow Geometric Brownian Motion: dS = μ*S*dt + σ*S*dW
2. No arbitrage opportunities exist
3. Risk-free rate (r) and volatility (σ) are constant
4. No dividends paid during option lifetime
5. European-style exercise (only at expiration)

CALL OPTION PRICE:
C = S * N(d1) - K * e^(-r*T) * N(d2)

PUT OPTION PRICE (via Put-Call Parity):
P = K * e^(-r*T) * N(-d2) - S * N(-d1)

WHERE:
d1 = [ln(S/K) + (r + σ²/2) * T] / (σ * √T)
d2 = d1 - σ * √T

PARAMETERS:
S  = Current stock price
K  = Strike price
T  = Time to expiration (years)
r  = Risk-free interest rate (annualized)
σ  = Volatility (annualized standard deviation of returns)
N  = Cumulative standard normal distribution function

GREEKS (Sensitivities):
Delta (Δ)   = ∂C/∂S   : Price sensitivity to stock price
Gamma (Γ)   = ∂²C/∂S² : Rate of change of Delta
Vega (ν)    = ∂C/∂σ   : Price sensitivity to volatility
Theta (Θ)   = ∂C/∂T   : Price sensitivity to time (time decay)
Rho (ρ)     = ∂C/∂r   : Price sensitivity to interest rate
"""

import numpy as np
from scipy.stats import norm
from typing import Dict, Optional, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BlackScholes:
    """
    Black-Scholes option pricing model for European options.

    Features:
    - Call and put option pricing
    - Greek calculations (Delta, Gamma, Vega, Theta, Rho)
    - Implied volatility calculation
    - Sensitivity analysis
    """

    def __init__(self, S: float, K: float, T: float, r: float, sigma: float):
        """
        Initialize Black-Scholes model.

        Args:
            S: Current stock price
            K: Strike price
            T: Time to expiration (years)
            r: Risk-free rate (annualized)
            sigma: Volatility (annualized)
        """
        self.S = S
        self.K = K
        self.T = T
        self.r = r
        self.sigma = sigma

        # Calculate d1 and d2
        self.d1, self.d2 = self._calculate_d1_d2()

    def _calculate_d1_d2(self) -> Tuple[float, float]:
        """
        Calculate d1 and d2 parameters.

        d1 = [ln(S/K) + (r + σ²/2) * T] / (σ * √T)
        d2 = d1 - σ * √T

        Returns:
            Tuple of (d1, d2)
        """
        if self.T <= 0:
            raise ValueError("Time to expiration must be positive")

        if self.sigma <= 0:
            raise ValueError("Volatility must be positive")

        # d1 calculation
        d1 = (np.log(self.S / self.K) + (self.r + 0.5 * self.sigma ** 2) * self.T) / \
             (self.sigma * np.sqrt(self.T))

        # d2 calculation
        d2 = d1 - self.sigma * np.sqrt(self.T)

        return d1, d2

    def call_price(self) -> float:
        """
        Calculate European call option price.

        C = S * N(d1) - K * e^(-r*T) * N(d2)

        Interpretation:
        - S * N(d1): Expected present value of receiving stock at expiration
        - K * e^(-r*T) * N(d2): Expected present value of paying strike price

        Returns:
            Call option price
        """
        call = self.S * norm.cdf(self.d1) - \
               self.K * np.exp(-self.r * self.T) * norm.cdf(self.d2)

        return call

    def put_price(self) -> float:
        """
        Calculate European put option price.

        P = K * e^(-r*T) * N(-d2) - S * N(-d1)

        Alternatively via Put-Call Parity:
        P = C - S + K * e^(-r*T)

        Returns:
            Put option price
        """
        put = self.K * np.exp(-self.r * self.T) * norm.cdf(-self.d2) - \
              self.S * norm.cdf(-self.d1)

        return put

    def delta(self, option_type: str = 'call') -> float:
        """
        Calculate option Delta (∂V/∂S).

        Delta measures the rate of change of option price with respect to
        changes in the underlying stock price.

        Call Delta = N(d1)      : ranges from 0 to 1
        Put Delta  = N(d1) - 1  : ranges from -1 to 0

        Interpretation:
        - Delta ≈ probability of option expiring in-the-money
        - Delta = hedge ratio (shares to hedge 1 option)

        Args:
            option_type: 'call' or 'put'

        Returns:
            Delta value
        """
        if option_type.lower() == 'call':
            return norm.cdf(self.d1)
        elif option_type.lower() == 'put':
            return norm.cdf(self.d1) - 1
        else:
            raise ValueError("option_type must be 'call' or 'put'")

    def gamma(self) -> float:
        """
        Calculate option Gamma (∂²V/∂S²).

        Gamma measures the rate of change of Delta with respect to
        changes in the underlying stock price.

        Gamma = N'(d1) / (S * σ * √T)

        where N'(x) = 1/√(2π) * e^(-x²/2) is the standard normal PDF.

        Interpretation:
        - Gamma is highest for at-the-money options
        - High Gamma means Delta changes rapidly (risk for hedgers)
        - Same for calls and puts

        Returns:
            Gamma value
        """
        gamma = norm.pdf(self.d1) / (self.S * self.sigma * np.sqrt(self.T))
        return gamma

    def vega(self) -> float:
        """
        Calculate option Vega (∂V/∂σ).

        Vega measures the sensitivity of option price to changes in volatility.

        Vega = S * N'(d1) * √T

        Interpretation:
        - Vega is highest for at-the-money options
        - Vega decreases as expiration approaches
        - Same for calls and puts
        - Usually expressed as change per 1% change in volatility

        Returns:
            Vega value (change per 1% volatility change)
        """
        vega = self.S * norm.pdf(self.d1) * np.sqrt(self.T)
        return vega / 100  # Per 1% change in volatility

    def theta(self, option_type: str = 'call') -> float:
        """
        Calculate option Theta (∂V/∂t).

        Theta measures the rate of change of option price with respect to
        the passage of time (time decay).

        Call Theta = -(S * N'(d1) * σ) / (2 * √T) - r * K * e^(-r*T) * N(d2)
        Put Theta  = -(S * N'(d1) * σ) / (2 * √T) + r * K * e^(-r*T) * N(-d2)

        Interpretation:
        - Theta is usually negative (options lose value over time)
        - Theta accelerates as expiration approaches
        - Usually expressed per day (divide by 365)

        Args:
            option_type: 'call' or 'put'

        Returns:
            Theta value (per year, divide by 365 for daily)
        """
        term1 = -(self.S * norm.pdf(self.d1) * self.sigma) / (2 * np.sqrt(self.T))

        if option_type.lower() == 'call':
            term2 = -self.r * self.K * np.exp(-self.r * self.T) * norm.cdf(self.d2)
            theta = term1 + term2
        elif option_type.lower() == 'put':
            term2 = self.r * self.K * np.exp(-self.r * self.T) * norm.cdf(-self.d2)
            theta = term1 + term2
        else:
            raise ValueError("option_type must be 'call' or 'put'")

        return theta / 365  # Per day

    def rho(self, option_type: str = 'call') -> float:
        """
        Calculate option Rho (∂V/∂r).

        Rho measures the sensitivity of option price to changes in
        the risk-free interest rate.

        Call Rho = K * T * e^(-r*T) * N(d2)
        Put Rho  = -K * T * e^(-r*T) * N(-d2)

        Interpretation:
        - Call options have positive Rho (benefit from rate increases)
        - Put options have negative Rho (hurt by rate increases)
        - Usually expressed per 1% change in interest rate

        Args:
            option_type: 'call' or 'put'

        Returns:
            Rho value (change per 1% rate change)
        """
        if option_type.lower() == 'call':
            rho = self.K * self.T * np.exp(-self.r * self.T) * norm.cdf(self.d2)
        elif option_type.lower() == 'put':
            rho = -self.K * self.T * np.exp(-self.r * self.T) * norm.cdf(-self.d2)
        else:
            raise ValueError("option_type must be 'call' or 'put'")

        return rho / 100  # Per 1% change in rate

    def all_greeks(self, option_type: str = 'call') -> Dict[str, float]:
        """
        Calculate all Greeks for the option.

        Args:
            option_type: 'call' or 'put'

        Returns:
            Dictionary with all Greeks
        """
        return {
            'delta': self.delta(option_type),
            'gamma': self.gamma(),
            'vega': self.vega(),
            'theta': self.theta(option_type),
            'rho': self.rho(option_type)
        }

    def implied_volatility(self, option_price: float,
                          option_type: str = 'call',
                          max_iterations: int = 100,
                          tolerance: float = 1e-6) -> Optional[float]:
        """
        Calculate implied volatility using Newton-Raphson method.

        Implied volatility is the volatility value that makes the
        Black-Scholes price equal to the market price.

        Args:
            option_price: Observed market price of option
            option_type: 'call' or 'put'
            max_iterations: Maximum iterations for convergence
            tolerance: Convergence tolerance

        Returns:
            Implied volatility (or None if not converged)
        """
        # Initial guess for volatility
        sigma = 0.3

        for i in range(max_iterations):
            # Create temporary BS model with current sigma
            temp_bs = BlackScholes(self.S, self.K, self.T, self.r, sigma)

            # Calculate price and vega
            if option_type.lower() == 'call':
                price = temp_bs.call_price()
            else:
                price = temp_bs.put_price()

            vega = temp_bs.vega() * 100  # Vega per 100% (not 1%)

            # Price difference
            diff = price - option_price

            # Check convergence
            if abs(diff) < tolerance:
                return sigma

            # Newton-Raphson update
            if vega == 0:
                return None

            sigma = sigma - diff / vega

            # Ensure sigma stays positive
            sigma = max(sigma, 0.001)

        logger.warning(f"Implied volatility did not converge after {max_iterations} iterations")
        return None

    def sensitivity_analysis(self, option_type: str = 'call',
                           param: str = 'S',
                           param_range: Tuple[float, float] = None,
                           n_points: int = 50) -> Dict:
        """
        Perform sensitivity analysis on option price.

        Args:
            option_type: 'call' or 'put'
            param: Parameter to vary ('S', 'K', 'T', 'r', 'sigma')
            param_range: Tuple of (min, max) for parameter
            n_points: Number of points to evaluate

        Returns:
            Dictionary with parameter values and corresponding prices
        """
        # Default ranges if not specified
        default_ranges = {
            'S': (self.S * 0.7, self.S * 1.3),
            'K': (self.K * 0.7, self.K * 1.3),
            'T': (0.01, max(self.T * 2, 0.5)),
            'r': (0, 0.1),
            'sigma': (0.05, 0.6)
        }

        if param_range is None:
            param_range = default_ranges[param]

        param_values = np.linspace(param_range[0], param_range[1], n_points)
        prices = []
        deltas = []

        for value in param_values:
            # Create temporary BS model with varied parameter
            params = {
                'S': self.S,
                'K': self.K,
                'T': self.T,
                'r': self.r,
                'sigma': self.sigma
            }
            params[param] = value

            temp_bs = BlackScholes(**params)

            if option_type.lower() == 'call':
                price = temp_bs.call_price()
            else:
                price = temp_bs.put_price()

            delta = temp_bs.delta(option_type)

            prices.append(price)
            deltas.append(delta)

        return {
            'parameter': param,
            'param_values': param_values,
            'prices': np.array(prices),
            'deltas': np.array(deltas)
        }

    def __str__(self) -> str:
        """String representation of Black-Scholes model."""
        return f"BlackScholes(S={self.S}, K={self.K}, T={self.T}, r={self.r}, σ={self.sigma})"


def verify_put_call_parity(S: float, K: float, T: float, r: float, sigma: float) -> Dict:
    """
    Verify Put-Call Parity relationship.

    Put-Call Parity: C - P = S - K * e^(-r*T)

    This relationship must hold for European options on non-dividend stocks.

    Args:
        S, K, T, r, sigma: Black-Scholes parameters

    Returns:
        Dictionary with parity check results
    """
    bs = BlackScholes(S, K, T, r, sigma)

    call_price = bs.call_price()
    put_price = bs.put_price()

    lhs = call_price - put_price
    rhs = S - K * np.exp(-r * T)

    difference = abs(lhs - rhs)

    return {
        'call_price': call_price,
        'put_price': put_price,
        'C - P': lhs,
        'S - K*e^(-rT)': rhs,
        'difference': difference,
        'holds': difference < 1e-10
    }


if __name__ == "__main__":
    # Example usage
    print("Black-Scholes Option Pricing Module Example\n")
    print("=" * 60)

    # Parameters
    S = 4500      # Current S&P 500 price
    K = 4500      # Strike price (at-the-money)
    T = 0.25      # 3 months to expiration
    r = 0.05      # 5% risk-free rate
    sigma = 0.20  # 20% volatility

    print(f"\nParameters:")
    print(f"  Stock Price (S): ${S}")
    print(f"  Strike Price (K): ${K}")
    print(f"  Time to Expiration (T): {T} years ({T*365:.0f} days)")
    print(f"  Risk-Free Rate (r): {r*100}%")
    print(f"  Volatility (σ): {sigma*100}%")

    # Create Black-Scholes model
    bs = BlackScholes(S, K, T, r, sigma)

    # Calculate option prices
    call_price = bs.call_price()
    put_price = bs.put_price()

    print(f"\nOption Prices:")
    print(f"  Call Price: ${call_price:.2f}")
    print(f"  Put Price: ${put_price:.2f}")

    # Calculate Greeks for call
    print(f"\nCall Option Greeks:")
    call_greeks = bs.all_greeks('call')
    print(f"  Delta: {call_greeks['delta']:.4f}")
    print(f"  Gamma: {call_greeks['gamma']:.4f}")
    print(f"  Vega: {call_greeks['vega']:.4f} (per 1% vol change)")
    print(f"  Theta: {call_greeks['theta']:.4f} (per day)")
    print(f"  Rho: {call_greeks['rho']:.4f} (per 1% rate change)")

    # Calculate Greeks for put
    print(f"\nPut Option Greeks:")
    put_greeks = bs.all_greeks('put')
    print(f"  Delta: {put_greeks['delta']:.4f}")
    print(f"  Gamma: {put_greeks['gamma']:.4f}")
    print(f"  Vega: {put_greeks['vega']:.4f} (per 1% vol change)")
    print(f"  Theta: {put_greeks['theta']:.4f} (per day)")
    print(f"  Rho: {put_greeks['rho']:.4f} (per 1% rate change)")

    # Verify Put-Call Parity
    print(f"\nPut-Call Parity Verification:")
    parity = verify_put_call_parity(S, K, T, r, sigma)
    print(f"  C - P = {parity['C - P']:.4f}")
    print(f"  S - K*e^(-rT) = {parity['S - K*e^(-rT)']:.4f}")
    print(f"  Difference: {parity['difference']:.2e}")
    print(f"  Parity Holds: {parity['holds']}")

    # Implied Volatility
    print(f"\nImplied Volatility Example:")
    market_price = call_price  # Use calculated price as "market" price
    iv = bs.implied_volatility(market_price, 'call')
    print(f"  Market Price: ${market_price:.2f}")
    print(f"  Implied Volatility: {iv*100:.2f}%")
    print(f"  Input Volatility: {sigma*100:.2f}%")
    print(f"  Match: {abs(iv - sigma) < 0.0001}")

    # Sensitivity Analysis
    print(f"\nSensitivity Analysis (varying stock price):")
    sensitivity = bs.sensitivity_analysis('call', 'S', (4000, 5000), 10)
    for price, opt_price in zip(sensitivity['param_values'][:5], sensitivity['prices'][:5]):
        print(f"  S=${price:.0f} → Call=${opt_price:.2f}")

    print("\n" + "=" * 60)

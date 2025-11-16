"""
Momentum Trading Strategy Module
Implements momentum-based trading signals and position management.

Momentum Strategy Logic:
- Calculate price momentum over lookback period
- Generate buy/sell signals based on momentum thresholds
- Include momentum indicators: ROC, RSI, Moving Average crossovers
- Risk management via stop-loss and position sizing
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MomentumStrategy:
    """
    Momentum-based trading strategy for S&P 500.

    Features:
    - Rate of Change (ROC) momentum
    - Relative Strength Index (RSI)
    - Moving Average crossovers
    - Multiple timeframe analysis
    - Position sizing and risk management
    """

    def __init__(self, lookback_short: int = 20, lookback_long: int = 60,
                 rsi_period: int = 14, momentum_threshold: float = 0.02,
                 rsi_overbought: float = 70, rsi_oversold: float = 30):
        """
        Initialize momentum strategy.

        Args:
            lookback_short: Short-term lookback period (default: 20 days)
            lookback_long: Long-term lookback period (default: 60 days)
            rsi_period: RSI calculation period (default: 14)
            momentum_threshold: Minimum momentum for signal (default: 2%)
            rsi_overbought: RSI overbought level (default: 70)
            rsi_oversold: RSI oversold level (default: 30)
        """
        self.lookback_short = lookback_short
        self.lookback_long = lookback_long
        self.rsi_period = rsi_period
        self.momentum_threshold = momentum_threshold
        self.rsi_overbought = rsi_overbought
        self.rsi_oversold = rsi_oversold

    def calculate_roc(self, prices: pd.Series, period: int) -> pd.Series:
        """
        Calculate Rate of Change (ROC).

        ROC = (Price - Price_n_periods_ago) / Price_n_periods_ago

        Args:
            prices: Price series
            period: Lookback period

        Returns:
            ROC series
        """
        roc = (prices - prices.shift(period)) / prices.shift(period)
        return roc

    def calculate_rsi(self, prices: pd.Series, period: int = 14) -> pd.Series:
        """
        Calculate Relative Strength Index (RSI).

        RSI = 100 - (100 / (1 + RS))
        where RS = Average Gain / Average Loss

        Args:
            prices: Price series
            period: RSI period (default: 14)

        Returns:
            RSI series (0-100)
        """
        # Calculate price changes
        delta = prices.diff()

        # Separate gains and losses
        gains = delta.where(delta > 0, 0)
        losses = -delta.where(delta < 0, 0)

        # Calculate average gains and losses using EWM
        avg_gains = gains.ewm(span=period, adjust=False).mean()
        avg_losses = losses.ewm(span=period, adjust=False).mean()

        # Calculate RS and RSI
        rs = avg_gains / avg_losses
        rsi = 100 - (100 / (1 + rs))

        return rsi

    def calculate_moving_averages(self, prices: pd.Series,
                                 short_window: int, long_window: int) -> Tuple[pd.Series, pd.Series]:
        """
        Calculate short and long-term moving averages.

        Args:
            prices: Price series
            short_window: Short MA window
            long_window: Long MA window

        Returns:
            Tuple of (short_ma, long_ma)
        """
        short_ma = prices.rolling(window=short_window).mean()
        long_ma = prices.rolling(window=long_window).mean()

        return short_ma, long_ma

    def calculate_bollinger_bands(self, prices: pd.Series, period: int = 20,
                                 num_std: float = 2) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """
        Calculate Bollinger Bands.

        Args:
            prices: Price series
            period: Calculation period
            num_std: Number of standard deviations

        Returns:
            Tuple of (middle_band, upper_band, lower_band)
        """
        middle_band = prices.rolling(window=period).mean()
        std = prices.rolling(window=period).std()

        upper_band = middle_band + (std * num_std)
        lower_band = middle_band - (std * num_std)

        return middle_band, upper_band, lower_band

    def generate_signals(self, prices: pd.Series,
                        method: str = 'composite') -> pd.DataFrame:
        """
        Generate trading signals based on momentum indicators.

        Args:
            prices: Price series
            method: Signal method ('roc', 'rsi', 'ma_crossover', 'composite')

        Returns:
            DataFrame with signals and indicators
        """
        df = pd.DataFrame(index=prices.index)
        df['price'] = prices

        # Calculate indicators
        df['roc_short'] = self.calculate_roc(prices, self.lookback_short)
        df['roc_long'] = self.calculate_roc(prices, self.lookback_long)
        df['rsi'] = self.calculate_rsi(prices, self.rsi_period)

        short_ma, long_ma = self.calculate_moving_averages(
            prices, self.lookback_short, self.lookback_long
        )
        df['ma_short'] = short_ma
        df['ma_long'] = long_ma

        # Initialize signals
        df['signal'] = 0

        if method == 'roc':
            # Rate of Change signal
            df.loc[df['roc_short'] > self.momentum_threshold, 'signal'] = 1
            df.loc[df['roc_short'] < -self.momentum_threshold, 'signal'] = -1

        elif method == 'rsi':
            # RSI signal
            df.loc[df['rsi'] < self.rsi_oversold, 'signal'] = 1
            df.loc[df['rsi'] > self.rsi_overbought, 'signal'] = -1

        elif method == 'ma_crossover':
            # Moving Average crossover
            df.loc[df['ma_short'] > df['ma_long'], 'signal'] = 1
            df.loc[df['ma_short'] < df['ma_long'], 'signal'] = -1

        elif method == 'composite':
            # Composite signal (combines multiple indicators)
            # Initialize score
            df['score'] = 0

            # ROC contribution
            df.loc[df['roc_short'] > self.momentum_threshold, 'score'] += 1
            df.loc[df['roc_short'] < -self.momentum_threshold, 'score'] -= 1

            # RSI contribution
            df.loc[df['rsi'] < self.rsi_oversold, 'score'] += 1
            df.loc[df['rsi'] > self.rsi_overbought, 'score'] -= 1

            # MA crossover contribution
            df.loc[df['ma_short'] > df['ma_long'], 'score'] += 1
            df.loc[df['ma_short'] < df['ma_long'], 'score'] -= 1

            # Generate signal based on score
            # Buy if score >= 2 (majority bullish)
            # Sell if score <= -2 (majority bearish)
            df.loc[df['score'] >= 2, 'signal'] = 1
            df.loc[df['score'] <= -2, 'signal'] = -1

        else:
            raise ValueError(f"Unknown method: {method}")

        # Calculate signal strength (absolute momentum)
        df['signal_strength'] = abs(df['roc_short'])

        # Add position column (forward-filled signal)
        df['position'] = df['signal'].replace(0, np.nan).fillna(method='ffill').fillna(0)

        return df

    def calculate_position_size(self, prices: pd.Series, volatility_lookback: int = 30,
                               risk_per_trade: float = 0.02,
                               max_position: float = 1.0) -> pd.Series:
        """
        Calculate position size based on volatility (risk parity).

        Position Size = Risk_Per_Trade / Volatility

        Args:
            prices: Price series
            volatility_lookback: Window for volatility calculation
            risk_per_trade: Risk per trade as fraction of capital
            max_position: Maximum position size

        Returns:
            Series of position sizes (0-1)
        """
        # Calculate returns
        returns = prices.pct_change()

        # Calculate rolling volatility
        volatility = returns.rolling(window=volatility_lookback).std()

        # Annualize volatility
        annualized_vol = volatility * np.sqrt(252)

        # Position sizing: inversely proportional to volatility
        # Higher volatility -> smaller position
        position_size = risk_per_trade / annualized_vol

        # Cap at max position
        position_size = position_size.clip(upper=max_position)

        # Replace NaN with 0
        position_size = position_size.fillna(0)

        return position_size

    def apply_risk_management(self, df: pd.DataFrame,
                             stop_loss_pct: float = 0.05,
                             take_profit_pct: float = 0.15) -> pd.DataFrame:
        """
        Apply risk management rules (stop-loss and take-profit).

        Args:
            df: DataFrame with signals and prices
            stop_loss_pct: Stop-loss percentage (default: 5%)
            take_profit_pct: Take-profit percentage (default: 15%)

        Returns:
            DataFrame with risk-adjusted positions
        """
        df = df.copy()
        df['position_rm'] = df['position'].copy()

        entry_price = None
        current_position = 0

        for i in range(len(df)):
            if df['position'].iloc[i] != current_position:
                # Position change
                if df['position'].iloc[i] != 0:
                    # New position opened
                    entry_price = df['price'].iloc[i]
                    current_position = df['position'].iloc[i]
                else:
                    # Position closed
                    entry_price = None
                    current_position = 0

            # Check stop-loss and take-profit
            if entry_price is not None and current_position != 0:
                current_price = df['price'].iloc[i]
                pnl_pct = (current_price - entry_price) / entry_price

                # Adjust for short positions
                if current_position < 0:
                    pnl_pct = -pnl_pct

                # Stop-loss
                if pnl_pct < -stop_loss_pct:
                    df.loc[df.index[i]:, 'position_rm'] = 0
                    entry_price = None
                    current_position = 0

                # Take-profit
                elif pnl_pct > take_profit_pct:
                    df.loc[df.index[i]:, 'position_rm'] = 0
                    entry_price = None
                    current_position = 0

        return df

    def backtest_strategy(self, prices: pd.Series, initial_capital: float = 100000,
                         commission: float = 0.001, method: str = 'composite',
                         use_position_sizing: bool = True,
                         use_risk_management: bool = True) -> Dict:
        """
        Backtest the momentum strategy.

        Args:
            prices: Price series
            initial_capital: Starting capital
            commission: Commission per trade (as fraction)
            method: Signal generation method
            use_position_sizing: Use volatility-based position sizing
            use_risk_management: Apply stop-loss and take-profit

        Returns:
            Dictionary with backtest results
        """
        logger.info(f"Backtesting momentum strategy (method={method})")

        # Generate signals
        df = self.generate_signals(prices, method=method)

        # Calculate position sizing
        if use_position_sizing:
            position_size = self.calculate_position_size(prices)
            df['position_size'] = position_size
        else:
            df['position_size'] = 1.0

        # Apply risk management
        if use_risk_management:
            df = self.apply_risk_management(df)
            position_col = 'position_rm'
        else:
            position_col = 'position'

        # Calculate returns
        df['returns'] = prices.pct_change()

        # Strategy returns = position * returns * position_size
        df['strategy_returns'] = df[position_col].shift(1) * df['returns'] * df['position_size'].shift(1)

        # Apply commission on position changes
        df['position_change'] = df[position_col].diff().abs()
        df['commission_cost'] = df['position_change'] * commission
        df['strategy_returns'] = df['strategy_returns'] - df['commission_cost']

        # Calculate cumulative returns
        df['cumulative_returns'] = (1 + df['returns']).cumprod() - 1
        df['cumulative_strategy_returns'] = (1 + df['strategy_returns']).cumprod() - 1

        # Calculate portfolio value
        df['portfolio_value'] = initial_capital * (1 + df['cumulative_strategy_returns'])

        # Count trades
        num_trades = df['position_change'][df['position_change'] > 0].sum()

        # Calculate win rate
        winning_trades = df['strategy_returns'][df['strategy_returns'] > 0]
        losing_trades = df['strategy_returns'][df['strategy_returns'] < 0]
        win_rate = len(winning_trades) / (len(winning_trades) + len(losing_trades)) if (len(winning_trades) + len(losing_trades)) > 0 else 0

        results = {
            'signals_df': df,
            'initial_capital': initial_capital,
            'final_value': df['portfolio_value'].iloc[-1],
            'total_return': df['cumulative_strategy_returns'].iloc[-1],
            'num_trades': num_trades,
            'win_rate': win_rate,
            'commission_paid': df['commission_cost'].sum() * initial_capital
        }

        logger.info(f"Backtest complete. Final value: ${results['final_value']:,.2f}")
        logger.info(f"Total return: {results['total_return']*100:.2f}%")
        logger.info(f"Number of trades: {results['num_trades']:.0f}")

        return results


if __name__ == "__main__":
    # Example usage
    print("Momentum Trading Strategy Module Example\n")

    # Generate sample S&P 500 price data
    np.random.seed(42)
    dates = pd.date_range('2020-01-01', '2024-11-16', freq='D')

    # Simulate realistic price path
    initial_price = 3000
    n_days = len(dates)
    returns = np.random.normal(0.10/252, 0.20/np.sqrt(252), n_days)
    prices = initial_price * np.exp(np.cumsum(returns))
    price_series = pd.Series(prices, index=dates)

    # Initialize strategy
    strategy = MomentumStrategy(
        lookback_short=20,
        lookback_long=60,
        rsi_period=14,
        momentum_threshold=0.02,
        rsi_overbought=70,
        rsi_oversold=30
    )

    # Test different signal methods
    methods = ['roc', 'rsi', 'ma_crossover', 'composite']

    print("Testing different signal methods:\n")

    for method in methods:
        results = strategy.backtest_strategy(
            price_series,
            initial_capital=100000,
            commission=0.001,
            method=method,
            use_position_sizing=True,
            use_risk_management=True
        )

        print(f"{method.upper()}:")
        print(f"  Final Value: ${results['final_value']:,.2f}")
        print(f"  Total Return: {results['total_return']*100:.2f}%")
        print(f"  Number of Trades: {results['num_trades']:.0f}")
        print(f"  Win Rate: {results['win_rate']*100:.2f}%")
        print(f"  Commission Paid: ${results['commission_paid']:,.2f}\n")

    # Detailed analysis of composite method
    print("\nDetailed Analysis (Composite Method):")
    results = strategy.backtest_strategy(
        price_series,
        initial_capital=100000,
        method='composite'
    )

    df = results['signals_df']

    print(f"\nSignal Distribution:")
    print(df['signal'].value_counts())

    print(f"\nIndicator Statistics:")
    print(f"  ROC Short - Mean: {df['roc_short'].mean():.4f}, Std: {df['roc_short'].std():.4f}")
    print(f"  RSI - Mean: {df['rsi'].mean():.2f}, Std: {df['rsi'].std():.2f}")

    print(f"\nPerformance vs Buy-and-Hold:")
    buy_hold_return = (price_series.iloc[-1] - price_series.iloc[0]) / price_series.iloc[0]
    print(f"  Buy-and-Hold Return: {buy_hold_return*100:.2f}%")
    print(f"  Strategy Return: {results['total_return']*100:.2f}%")
    print(f"  Outperformance: {(results['total_return'] - buy_hold_return)*100:.2f}%")

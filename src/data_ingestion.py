"""
Data Ingestion Module
Handles loading historical data from CSV and fetching real-time data from APIs.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Optional, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataIngestion:
    """
    Manages data loading from CSV files and API sources (yfinance/Alpha Vantage).

    Supports:
    - CSV file loading with validation
    - yfinance API integration for real-time/extended data
    - Data quality checks and preprocessing
    """

    def __init__(self, csv_path: Optional[str] = None):
        """
        Initialize DataIngestion.

        Args:
            csv_path: Path to historical CSV file (OHLC format)
        """
        self.csv_path = csv_path
        self.data = None

    def load_csv(self, csv_path: Optional[str] = None) -> pd.DataFrame:
        """
        Load historical OHLC data from CSV file.

        Expected CSV format:
        Date, Open, High, Low, Close, Volume

        Args:
            csv_path: Path to CSV file (overrides initialization path)

        Returns:
            DataFrame with datetime index and OHLC columns
        """
        path = csv_path or self.csv_path

        if not path:
            raise ValueError("No CSV path provided")

        logger.info(f"Loading data from {path}")

        try:
            df = pd.read_csv(path)

            # Standardize column names
            df.columns = df.columns.str.strip().str.title()

            # Convert date column to datetime
            if 'Date' in df.columns:
                df['Date'] = pd.to_datetime(df['Date'])
                df.set_index('Date', inplace=True)
            else:
                # Assume first column is date
                df.iloc[:, 0] = pd.to_datetime(df.iloc[:, 0])
                df.set_index(df.columns[0], inplace=True)

            # Sort by date
            df.sort_index(inplace=True)

            # Validate required columns
            required_cols = ['Open', 'High', 'Low', 'Close']
            missing_cols = [col for col in required_cols if col not in df.columns]

            if missing_cols:
                raise ValueError(f"Missing required columns: {missing_cols}")

            # Add 'Adj Close' if not present (use Close)
            if 'Adj Close' not in df.columns:
                df['Adj Close'] = df['Close']

            logger.info(f"Loaded {len(df)} rows from {df.index[0]} to {df.index[-1]}")

            self.data = df
            return df

        except Exception as e:
            logger.error(f"Error loading CSV: {e}")
            raise

    def fetch_yfinance(self, ticker: str = "^GSPC",
                       start_date: Optional[str] = None,
                       end_date: Optional[str] = None) -> pd.DataFrame:
        """
        Fetch data from Yahoo Finance using yfinance.

        Args:
            ticker: Stock ticker symbol (default: ^GSPC for S&P 500)
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: End date in 'YYYY-MM-DD' format

        Returns:
            DataFrame with OHLC data
        """
        try:
            import yfinance as yf
        except ImportError:
            raise ImportError("yfinance not installed. Run: pip install yfinance")

        logger.info(f"Fetching {ticker} from yfinance")

        # Default to last 5 years if no dates provided
        if not start_date:
            start_date = (datetime.now() - timedelta(days=5*365)).strftime('%Y-%m-%d')
        if not end_date:
            end_date = datetime.now().strftime('%Y-%m-%d')

        try:
            df = yf.download(ticker, start=start_date, end=end_date, progress=False)

            if df.empty:
                raise ValueError(f"No data retrieved for {ticker}")

            logger.info(f"Fetched {len(df)} rows from {df.index[0]} to {df.index[-1]}")

            self.data = df
            return df

        except Exception as e:
            logger.error(f"Error fetching from yfinance: {e}")
            raise

    def fetch_alpha_vantage(self, ticker: str = "SPY",
                           api_key: str = None,
                           outputsize: str = 'full') -> pd.DataFrame:
        """
        Fetch data from Alpha Vantage API.

        Args:
            ticker: Stock ticker symbol (default: SPY as proxy for S&P 500)
            api_key: Alpha Vantage API key
            outputsize: 'compact' (100 days) or 'full' (20+ years)

        Returns:
            DataFrame with OHLC data
        """
        try:
            import requests
        except ImportError:
            raise ImportError("requests not installed. Run: pip install requests")

        if not api_key:
            raise ValueError("Alpha Vantage API key required")

        logger.info(f"Fetching {ticker} from Alpha Vantage")

        url = 'https://www.alphavantage.co/query'
        params = {
            'function': 'TIME_SERIES_DAILY_ADJUSTED',
            'symbol': ticker,
            'outputsize': outputsize,
            'apikey': api_key
        }

        try:
            response = requests.get(url, params=params)
            data = response.json()

            if 'Error Message' in data:
                raise ValueError(f"API Error: {data['Error Message']}")

            if 'Note' in data:
                raise ValueError(f"API limit reached: {data['Note']}")

            # Parse time series data
            time_series = data.get('Time Series (Daily)', {})

            if not time_series:
                raise ValueError("No time series data in response")

            # Convert to DataFrame
            df = pd.DataFrame.from_dict(time_series, orient='index')
            df.index = pd.to_datetime(df.index)
            df.sort_index(inplace=True)

            # Rename columns
            df.columns = ['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume', 'Dividend', 'Split']

            # Convert to numeric
            for col in df.columns:
                df[col] = pd.to_numeric(df[col])

            logger.info(f"Fetched {len(df)} rows from {df.index[0]} to {df.index[-1]}")

            self.data = df
            return df

        except Exception as e:
            logger.error(f"Error fetching from Alpha Vantage: {e}")
            raise

    def validate_data(self, df: Optional[pd.DataFrame] = None) -> Tuple[bool, list]:
        """
        Validate data quality.

        Args:
            df: DataFrame to validate (uses self.data if None)

        Returns:
            Tuple of (is_valid, list_of_issues)
        """
        if df is None:
            df = self.data

        if df is None:
            return False, ["No data loaded"]

        issues = []

        # Check for missing values
        missing = df.isnull().sum()
        if missing.any():
            issues.append(f"Missing values: {missing[missing > 0].to_dict()}")

        # Check for negative prices
        price_cols = ['Open', 'High', 'Low', 'Close']
        for col in price_cols:
            if col in df.columns and (df[col] < 0).any():
                issues.append(f"Negative values in {col}")

        # Check High >= Low
        if 'High' in df.columns and 'Low' in df.columns:
            if (df['High'] < df['Low']).any():
                issues.append("High < Low detected")

        # Check for duplicate dates
        if df.index.duplicated().any():
            issues.append("Duplicate dates detected")

        # Check date continuity (warn about large gaps)
        date_diff = df.index.to_series().diff()
        large_gaps = date_diff[date_diff > timedelta(days=7)]
        if len(large_gaps) > 0:
            issues.append(f"Large gaps in data: {len(large_gaps)} gaps > 7 days")

        is_valid = len(issues) == 0

        if is_valid:
            logger.info("Data validation passed")
        else:
            logger.warning(f"Data validation issues: {issues}")

        return is_valid, issues

    def get_returns(self, df: Optional[pd.DataFrame] = None,
                    column: str = 'Adj Close') -> pd.Series:
        """
        Calculate daily log returns.

        Args:
            df: DataFrame (uses self.data if None)
            column: Price column to use for returns

        Returns:
            Series of log returns
        """
        if df is None:
            df = self.data

        if df is None:
            raise ValueError("No data available")

        returns = np.log(df[column] / df[column].shift(1))
        return returns.dropna()

    def merge_data(self, csv_df: pd.DataFrame, api_df: pd.DataFrame) -> pd.DataFrame:
        """
        Merge CSV data with API data, preferring CSV for overlapping dates.

        Args:
            csv_df: DataFrame from CSV
            api_df: DataFrame from API

        Returns:
            Merged DataFrame
        """
        # Combine and remove duplicates, keeping CSV values
        merged = pd.concat([csv_df, api_df])
        merged = merged[~merged.index.duplicated(keep='first')]
        merged.sort_index(inplace=True)

        logger.info(f"Merged data: {len(merged)} total rows")

        return merged


def create_sample_data(output_path: str = 'data/sp500_2020_2024.csv'):
    """
    Create sample S&P 500 data using yfinance.
    Useful if user doesn't have the CSV file.

    Args:
        output_path: Where to save the CSV file
    """
    logger.info("Creating sample data from yfinance...")

    ingestion = DataIngestion()
    df = ingestion.fetch_yfinance(ticker="^GSPC",
                                  start_date="2020-01-01",
                                  end_date="2024-12-31")

    df.to_csv(output_path)
    logger.info(f"Sample data saved to {output_path}")

    return df


if __name__ == "__main__":
    # Example usage
    print("Data Ingestion Module Example\n")

    # Method 1: Load from CSV
    # ingestion = DataIngestion('data/sp500_2020_2024.csv')
    # df = ingestion.load_csv()

    # Method 2: Fetch from yfinance
    ingestion = DataIngestion()
    df = ingestion.fetch_yfinance(ticker="^GSPC",
                                  start_date="2020-01-01",
                                  end_date="2024-11-16")

    # Validate data
    is_valid, issues = ingestion.validate_data()
    print(f"\nData valid: {is_valid}")
    if issues:
        print(f"Issues: {issues}")

    # Calculate returns
    returns = ingestion.get_returns()
    print(f"\nReturns statistics:")
    print(returns.describe())

    print(f"\nData shape: {df.shape}")
    print(f"Date range: {df.index[0]} to {df.index[-1]}")
    print(f"\nFirst few rows:")
    print(df.head())

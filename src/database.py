"""
Database Module
SQLite database for persisting trading data, signals, and performance metrics.
"""

import sqlite3
from typing import Optional, List, Dict, Any
from datetime import datetime
import pandas as pd
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TradingDatabase:
    """
    Manages SQLite database for trading system persistence.

    Tables:
    - trades: Individual trade records
    - signals: Trading signals generated
    - risk_metrics: Daily risk metrics
    - portfolio_values: Portfolio value over time
    """

    def __init__(self, db_path: str = 'data/trading.db'):
        """
        Initialize database connection.

        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = db_path
        self.conn = None
        self.connect()
        self.create_tables()

    def connect(self):
        """Establish database connection."""
        try:
            self.conn = sqlite3.connect(self.db_path)
            self.conn.row_factory = sqlite3.Row  # Enable column access by name
            logger.info(f"Connected to database: {self.db_path}")
        except Exception as e:
            logger.error(f"Database connection error: {e}")
            raise

    def create_tables(self):
        """Create database schema."""
        cursor = self.conn.cursor()

        # Trades table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS trades (
                trade_id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL,
                symbol TEXT NOT NULL,
                action TEXT NOT NULL,  -- 'BUY' or 'SELL'
                quantity REAL NOT NULL,
                price REAL NOT NULL,
                commission REAL DEFAULT 0,
                total_value REAL NOT NULL,
                strategy TEXT,
                notes TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Signals table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS signals (
                signal_id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL,
                symbol TEXT NOT NULL,
                signal_type TEXT NOT NULL,  -- 'BUY', 'SELL', 'HOLD'
                strength REAL,  -- Signal strength (0-1)
                momentum_value REAL,
                price REAL,
                confidence REAL,
                metadata TEXT,  -- JSON string for additional info
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Risk Metrics table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS risk_metrics (
                metric_id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL,
                portfolio_value REAL NOT NULL,
                returns REAL,
                sharpe_ratio REAL,
                max_drawdown REAL,
                var_95 REAL,
                expected_shortfall REAL,
                volatility REAL,
                beta REAL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Portfolio Values table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS portfolio_values (
                portfolio_id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL UNIQUE,
                cash REAL NOT NULL,
                holdings_value REAL NOT NULL,
                total_value REAL NOT NULL,
                num_positions INTEGER DEFAULT 0,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Backtest Results table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS backtest_results (
                backtest_id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_date TEXT NOT NULL,
                strategy_name TEXT NOT NULL,
                start_date TEXT NOT NULL,
                end_date TEXT NOT NULL,
                initial_capital REAL NOT NULL,
                final_value REAL NOT NULL,
                total_return REAL NOT NULL,
                sharpe_ratio REAL,
                max_drawdown REAL,
                var_95 REAL,
                expected_shortfall REAL,
                win_rate REAL,
                num_trades INTEGER,
                metadata TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Create indices for better query performance
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_trades_date ON trades(date)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_trades_symbol ON trades(symbol)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_signals_date ON signals(date)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_signals_symbol ON signals(symbol)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_risk_metrics_date ON risk_metrics(date)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_portfolio_values_date ON portfolio_values(date)")

        self.conn.commit()
        logger.info("Database tables created/verified")

    def insert_trade(self, date: str, symbol: str, action: str, quantity: float,
                    price: float, commission: float = 0, strategy: str = None,
                    notes: str = None) -> int:
        """
        Insert a trade record.

        Args:
            date: Trade date (YYYY-MM-DD)
            symbol: Stock symbol
            action: 'BUY' or 'SELL'
            quantity: Number of shares
            price: Price per share
            commission: Trading commission
            strategy: Strategy name
            notes: Additional notes

        Returns:
            Trade ID
        """
        total_value = quantity * price + commission

        cursor = self.conn.cursor()
        cursor.execute("""
            INSERT INTO trades (date, symbol, action, quantity, price, commission, total_value, strategy, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (date, symbol, action, quantity, price, commission, total_value, strategy, notes))

        self.conn.commit()
        trade_id = cursor.lastrowid
        logger.debug(f"Inserted trade {trade_id}: {action} {quantity} {symbol} @ ${price}")

        return trade_id

    def insert_signal(self, date: str, symbol: str, signal_type: str,
                     strength: float = None, momentum_value: float = None,
                     price: float = None, confidence: float = None,
                     metadata: str = None) -> int:
        """
        Insert a trading signal.

        Args:
            date: Signal date
            symbol: Stock symbol
            signal_type: 'BUY', 'SELL', or 'HOLD'
            strength: Signal strength (0-1)
            momentum_value: Momentum indicator value
            price: Current price
            confidence: Confidence level
            metadata: JSON string with additional data

        Returns:
            Signal ID
        """
        cursor = self.conn.cursor()
        cursor.execute("""
            INSERT INTO signals (date, symbol, signal_type, strength, momentum_value, price, confidence, metadata)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (date, symbol, signal_type, strength, momentum_value, price, confidence, metadata))

        self.conn.commit()
        return cursor.lastrowid

    def insert_risk_metrics(self, date: str, portfolio_value: float,
                          returns: float = None, sharpe_ratio: float = None,
                          max_drawdown: float = None, var_95: float = None,
                          expected_shortfall: float = None, volatility: float = None,
                          beta: float = None) -> int:
        """
        Insert risk metrics for a date.

        Args:
            date: Metrics date
            portfolio_value: Total portfolio value
            returns: Daily return
            sharpe_ratio: Sharpe ratio
            max_drawdown: Maximum drawdown
            var_95: Value at Risk (95%)
            expected_shortfall: Expected Shortfall
            volatility: Portfolio volatility
            beta: Portfolio beta

        Returns:
            Metric ID
        """
        cursor = self.conn.cursor()
        cursor.execute("""
            INSERT INTO risk_metrics (date, portfolio_value, returns, sharpe_ratio, max_drawdown,
                                     var_95, expected_shortfall, volatility, beta)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (date, portfolio_value, returns, sharpe_ratio, max_drawdown,
              var_95, expected_shortfall, volatility, beta))

        self.conn.commit()
        return cursor.lastrowid

    def insert_portfolio_value(self, date: str, cash: float, holdings_value: float,
                              num_positions: int = 0) -> int:
        """
        Insert portfolio value for a date.

        Args:
            date: Portfolio date
            cash: Cash balance
            holdings_value: Value of holdings
            num_positions: Number of open positions

        Returns:
            Portfolio ID
        """
        total_value = cash + holdings_value

        cursor = self.conn.cursor()
        cursor.execute("""
            INSERT OR REPLACE INTO portfolio_values (date, cash, holdings_value, total_value, num_positions)
            VALUES (?, ?, ?, ?, ?)
        """, (date, cash, holdings_value, total_value, num_positions))

        self.conn.commit()
        return cursor.lastrowid

    def insert_backtest_result(self, run_date: str, strategy_name: str,
                              start_date: str, end_date: str,
                              initial_capital: float, final_value: float,
                              total_return: float, sharpe_ratio: float = None,
                              max_drawdown: float = None, var_95: float = None,
                              expected_shortfall: float = None, win_rate: float = None,
                              num_trades: int = 0, metadata: str = None) -> int:
        """
        Insert backtest results.

        Args:
            run_date: Date of backtest run
            strategy_name: Strategy name
            start_date: Backtest start date
            end_date: Backtest end date
            initial_capital: Starting capital
            final_value: Final portfolio value
            total_return: Total return percentage
            sharpe_ratio: Sharpe ratio
            max_drawdown: Maximum drawdown
            var_95: Value at Risk (95%)
            expected_shortfall: Expected Shortfall
            win_rate: Win rate percentage
            num_trades: Number of trades
            metadata: JSON string with additional data

        Returns:
            Backtest ID
        """
        cursor = self.conn.cursor()
        cursor.execute("""
            INSERT INTO backtest_results (run_date, strategy_name, start_date, end_date,
                                         initial_capital, final_value, total_return,
                                         sharpe_ratio, max_drawdown, var_95, expected_shortfall,
                                         win_rate, num_trades, metadata)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (run_date, strategy_name, start_date, end_date, initial_capital, final_value,
              total_return, sharpe_ratio, max_drawdown, var_95, expected_shortfall,
              win_rate, num_trades, metadata))

        self.conn.commit()
        return cursor.lastrowid

    def get_trades(self, symbol: Optional[str] = None,
                  start_date: Optional[str] = None,
                  end_date: Optional[str] = None) -> pd.DataFrame:
        """
        Retrieve trades as DataFrame.

        Args:
            symbol: Filter by symbol
            start_date: Filter by start date
            end_date: Filter by end date

        Returns:
            DataFrame of trades
        """
        query = "SELECT * FROM trades WHERE 1=1"
        params = []

        if symbol:
            query += " AND symbol = ?"
            params.append(symbol)

        if start_date:
            query += " AND date >= ?"
            params.append(start_date)

        if end_date:
            query += " AND date <= ?"
            params.append(end_date)

        query += " ORDER BY date"

        df = pd.read_sql_query(query, self.conn, params=params)
        return df

    def get_signals(self, symbol: Optional[str] = None,
                   signal_type: Optional[str] = None,
                   start_date: Optional[str] = None,
                   end_date: Optional[str] = None) -> pd.DataFrame:
        """
        Retrieve signals as DataFrame.

        Args:
            symbol: Filter by symbol
            signal_type: Filter by signal type
            start_date: Filter by start date
            end_date: Filter by end date

        Returns:
            DataFrame of signals
        """
        query = "SELECT * FROM signals WHERE 1=1"
        params = []

        if symbol:
            query += " AND symbol = ?"
            params.append(symbol)

        if signal_type:
            query += " AND signal_type = ?"
            params.append(signal_type)

        if start_date:
            query += " AND date >= ?"
            params.append(start_date)

        if end_date:
            query += " AND date <= ?"
            params.append(end_date)

        query += " ORDER BY date"

        df = pd.read_sql_query(query, self.conn, params=params)
        return df

    def get_risk_metrics(self, start_date: Optional[str] = None,
                        end_date: Optional[str] = None) -> pd.DataFrame:
        """
        Retrieve risk metrics as DataFrame.

        Args:
            start_date: Filter by start date
            end_date: Filter by end date

        Returns:
            DataFrame of risk metrics
        """
        query = "SELECT * FROM risk_metrics WHERE 1=1"
        params = []

        if start_date:
            query += " AND date >= ?"
            params.append(start_date)

        if end_date:
            query += " AND date <= ?"
            params.append(end_date)

        query += " ORDER BY date"

        df = pd.read_sql_query(query, self.conn, params=params)
        return df

    def get_portfolio_values(self, start_date: Optional[str] = None,
                           end_date: Optional[str] = None) -> pd.DataFrame:
        """
        Retrieve portfolio values as DataFrame.

        Args:
            start_date: Filter by start date
            end_date: Filter by end date

        Returns:
            DataFrame of portfolio values
        """
        query = "SELECT * FROM portfolio_values WHERE 1=1"
        params = []

        if start_date:
            query += " AND date >= ?"
            params.append(start_date)

        if end_date:
            query += " AND date <= ?"
            params.append(end_date)

        query += " ORDER BY date"

        df = pd.read_sql_query(query, self.conn, params=params)
        return df

    def get_backtest_results(self, strategy_name: Optional[str] = None) -> pd.DataFrame:
        """
        Retrieve backtest results as DataFrame.

        Args:
            strategy_name: Filter by strategy name

        Returns:
            DataFrame of backtest results
        """
        query = "SELECT * FROM backtest_results WHERE 1=1"
        params = []

        if strategy_name:
            query += " AND strategy_name = ?"
            params.append(strategy_name)

        query += " ORDER BY run_date DESC"

        df = pd.read_sql_query(query, self.conn, params=params)
        return df

    def clear_table(self, table_name: str):
        """
        Clear all data from a table.

        Args:
            table_name: Name of table to clear
        """
        valid_tables = ['trades', 'signals', 'risk_metrics', 'portfolio_values', 'backtest_results']

        if table_name not in valid_tables:
            raise ValueError(f"Invalid table name. Must be one of {valid_tables}")

        cursor = self.conn.cursor()
        cursor.execute(f"DELETE FROM {table_name}")
        self.conn.commit()
        logger.info(f"Cleared table: {table_name}")

    def close(self):
        """Close database connection."""
        if self.conn:
            self.conn.close()
            logger.info("Database connection closed")

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()


if __name__ == "__main__":
    # Example usage
    print("Trading Database Module Example\n")

    # Create database
    with TradingDatabase('data/example.db') as db:
        # Clear existing data
        db.clear_table('trades')
        db.clear_table('signals')
        db.clear_table('portfolio_values')

        # Insert sample trade
        trade_id = db.insert_trade(
            date='2024-01-15',
            symbol='SPY',
            action='BUY',
            quantity=100,
            price=450.00,
            commission=1.00,
            strategy='Momentum',
            notes='Strong momentum signal'
        )
        print(f"Inserted trade ID: {trade_id}")

        # Insert sample signal
        signal_id = db.insert_signal(
            date='2024-01-15',
            symbol='SPY',
            signal_type='BUY',
            strength=0.85,
            momentum_value=0.05,
            price=450.00,
            confidence=0.90
        )
        print(f"Inserted signal ID: {signal_id}")

        # Insert portfolio value
        portfolio_id = db.insert_portfolio_value(
            date='2024-01-15',
            cash=50000,
            holdings_value=45000,
            num_positions=1
        )
        print(f"Inserted portfolio ID: {portfolio_id}")

        # Retrieve trades
        print("\nTrades:")
        trades_df = db.get_trades()
        print(trades_df)

        # Retrieve signals
        print("\nSignals:")
        signals_df = db.get_signals()
        print(signals_df)

        # Retrieve portfolio values
        print("\nPortfolio Values:")
        portfolio_df = db.get_portfolio_values()
        print(portfolio_df)

"""
Utility functions for Birkin Fund project
"""
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Optional


def calculate_returns(prices: pd.Series, periods: int = 1) -> pd.Series:
    """
    Calculate returns from price series
    
    Args:
        prices: Price series
        periods: Number of periods for return calculation
    
    Returns:
        pd.Series: Returns
    """
    return prices.pct_change(periods=periods)


def calculate_cagr(start_price: float, end_price: float, years: float) -> float:
    """
    Calculate Compound Annual Growth Rate (CAGR)
    
    Args:
        start_price: Starting price
        end_price: Ending price
        years: Number of years
    
    Returns:
        float: CAGR as percentage
    """
    if years <= 0 or start_price <= 0:
        return np.nan
    
    cagr = ((end_price / start_price) ** (1 / years) - 1) * 100
    return cagr


def calculate_sharpe_ratio(returns: pd.Series, risk_free_rate: float = 0.02) -> float:
    """
    Calculate Sharpe ratio
    
    Args:
        returns: Return series
        risk_free_rate: Annual risk-free rate (default 2%)
    
    Returns:
        float: Sharpe ratio
    """
    if len(returns) == 0 or returns.std() == 0:
        return np.nan
    
    excess_returns = returns - (risk_free_rate / 252)  # Daily risk-free rate
    sharpe = np.sqrt(252) * excess_returns.mean() / returns.std()
    return sharpe


def format_currency(value: float, currency: str = 'USD') -> str:
    """Format value as currency string"""
    if pd.isna(value):
        return 'N/A'
    
    if currency == 'USD':
        return f"${value:,.0f}"
    elif currency == 'EUR':
        return f"€{value:,.0f}"
    else:
        return f"{value:,.0f} {currency}"


def get_output_path(filename: str) -> str:
    """Get path to outputs directory"""
    from pathlib import Path
    project_root = Path(__file__).parent.parent
    output_dir = project_root / 'outputs'
    output_dir.mkdir(exist_ok=True)
    return str(output_dir / filename)


def save_figure(fig, filename: str, dpi: int = 300):
    """Save matplotlib figure to outputs directory"""
    import matplotlib.pyplot as plt
    output_path = get_output_path(filename)
    fig.savefig(output_path, dpi=dpi, bbox_inches='tight')
    print(f"Saved figure to: {output_path}")


def validate_data(df: pd.DataFrame) -> bool:
    """
    Validate dataset has required columns
    
    Returns:
        bool: True if valid
    """
    required_cols = ['year', 'model_name', 'price_usd', 'price_usd_infl_adj']
    
    missing = [col for col in required_cols if col not in df.columns]
    
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    
    return True


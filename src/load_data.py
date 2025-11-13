"""
Load Birkin price dataset
"""
import pandas as pd
import os
from pathlib import Path


def get_data_path(filename='birkin_prices.csv'):
    """Get absolute path to data file"""
    project_root = Path(__file__).parent.parent
    return project_root / 'data' / filename


def load_birkin_data(filename='birkin_prices.csv'):
    """
    Load Birkin price dataset
    
    Returns:
        pd.DataFrame: Birkin price data with all ML features
    """
    data_path = get_data_path(filename)
    
    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")
    
    df = pd.read_csv(data_path)
    
    # Ensure year is integer
    df['year'] = df['year'].astype(int)
    
    # Convert size_cm to float
    df['size_cm'] = pd.to_numeric(df['size_cm'], errors='coerce')
    
    return df


def load_external_data(data_type='sp500'):
    """
    Load external datasets (S&P500, inflation, etc.)
    
    Args:
        data_type: Type of data to load ('sp500', 'inflation', 'currency')
    
    Returns:
        pd.DataFrame: External data
    """
    data_path = get_data_path(f'{data_type}.csv')
    
    if data_path.exists():
        return pd.read_csv(data_path)
    else:
        print(f"Warning: {data_type}.csv not found in data/ directory")
        return None


if __name__ == '__main__':
    # Test loading
    df = load_birkin_data()
    print(f"Loaded {len(df)} rows")
    print(f"Columns: {list(df.columns)}")
    print(f"\nFirst few rows:")
    print(df.head())


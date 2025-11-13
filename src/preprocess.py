"""
Data preprocessing and cleaning
"""
import pandas as pd
import numpy as np
from typing import Optional


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and prepare Birkin dataset
    
    Args:
        df: Raw Birkin dataset
    
    Returns:
        pd.DataFrame: Cleaned dataset
    """
    df = df.copy()
    
    # Remove rows with missing critical data
    df = df.dropna(subset=['year', 'price_usd'])
    
    # Ensure numeric columns are proper types
    numeric_cols = ['year', 'size_cm', 'price_usd', 'price_usd_infl_adj', 
                    'is_exotic', 'is_neutral_color']
    
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # Sort by year
    df = df.sort_values('year').reset_index(drop=True)
    
    return df


def filter_retail_prices(df: pd.DataFrame, 
                         price_types: Optional[list] = None) -> pd.DataFrame:
    """
    Filter to only retail/high-confidence prices
    
    Args:
        df: Dataset
        price_types: List of price_type values to keep
                    Default: ['retail', 'historical_retail']
    
    Returns:
        pd.DataFrame: Filtered dataset
    """
    if price_types is None:
        price_types = ['retail', 'historical_retail']
    
    return df[df['price_type'].isin(price_types)].copy()


def filter_by_region(df: pd.DataFrame, region: str = 'USA') -> pd.DataFrame:
    """Filter dataset by region"""
    return df[df['region'] == region].copy()


def filter_by_size(df: pd.DataFrame, sizes: list) -> pd.DataFrame:
    """Filter dataset by size (cm)"""
    return df[df['size_cm'].isin(sizes)].copy()


def filter_by_leather(df: pd.DataFrame, leather_type: str = 'Togo') -> pd.DataFrame:
    """Filter dataset by leather type"""
    return df[df['leather_type'] == leather_type].copy()


def create_time_series(df: pd.DataFrame, 
                      groupby_cols: list = ['size_cm', 'leather_type', 'region'],
                      price_col: str = 'price_usd_infl_adj') -> pd.DataFrame:
    """
    Create time series by grouping
    
    Args:
        df: Dataset
        groupby_cols: Columns to group by
        price_col: Price column to aggregate
    
    Returns:
        pd.DataFrame: Time series with mean prices per year
    """
    # Group by year and specified columns, take mean price
    ts = df.groupby(['year'] + groupby_cols)[price_col].mean().reset_index()
    ts = ts.sort_values('year')
    
    return ts


def handle_duplicates(df: pd.DataFrame, 
                     strategy: str = 'latest') -> pd.DataFrame:
    """
    Handle duplicate year/size/region combinations
    
    Args:
        df: Dataset
        strategy: 'latest' (keep highest price) or 'earliest' (keep lowest)
    
    Returns:
        pd.DataFrame: Dataset with duplicates resolved
    """
    # Identify duplicates
    dup_cols = ['year', 'size_cm', 'region', 'leather_type']
    
    # For duplicates, keep the one with highest price (latest/most recent)
    if strategy == 'latest':
        df = df.sort_values('price_usd', ascending=False)
        df = df.drop_duplicates(subset=dup_cols, keep='first')
    else:
        df = df.sort_values('price_usd', ascending=True)
        df = df.drop_duplicates(subset=dup_cols, keep='first')
    
    return df.sort_values('year').reset_index(drop=True)


if __name__ == '__main__':
    from load_data import load_birkin_data
    
    # Test preprocessing
    df = load_birkin_data()
    print(f"Original: {len(df)} rows")
    
    df_clean = clean_data(df)
    print(f"After cleaning: {len(df_clean)} rows")
    
    df_retail = filter_retail_prices(df_clean)
    print(f"Retail prices only: {len(df_retail)} rows")
    
    df_usa = filter_by_region(df_retail, 'USA')
    print(f"USA only: {len(df_usa)} rows")
    
    df_togo = filter_by_leather(df_usa, 'Togo')
    print(f"USA + Togo: {len(df_togo)} rows")


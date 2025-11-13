"""
Create Birkin Index - track Birkin prices as an asset class
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from typing import Optional
from utils import calculate_returns, calculate_cagr, get_output_path, save_figure


def create_birkin_index(df: pd.DataFrame,
                       base_year: int = 2000,
                       base_value: float = 100.0,
                       price_col: str = 'price_usd_infl_adj',
                       groupby: Optional[list] = None) -> pd.DataFrame:
    """
    Create Birkin Index from price data
    
    Args:
        df: Dataset with prices
        base_year: Base year for index (starts at base_value)
        base_value: Starting index value (default 100)
        price_col: Price column to use
        groupby: Columns to group by (None = aggregate all)
    
    Returns:
        pd.DataFrame: Index values over time
    """
    df = df.copy()
    df = df.sort_values('year')
    
    # Filter to base year and later
    df = df[df['year'] >= base_year]
    
    if groupby:
        # Create separate index for each group
        indices = []
        for name, group in df.groupby(groupby):
            index_series = _calculate_index_series(group, base_year, base_value, price_col)
            index_series['group'] = str(name)
            indices.append(index_series)
        
        index_df = pd.concat(indices, ignore_index=True)
    else:
        # Aggregate all prices (mean by year)
        yearly_prices = df.groupby('year')[price_col].mean().reset_index()
        index_series = _calculate_index_series(yearly_prices, base_year, base_value, price_col)
        index_df = index_series
    
    return index_df


def _calculate_index_series(df: pd.DataFrame,
                           base_year: int,
                           base_value: float,
                           price_col: str) -> pd.DataFrame:
    """Helper to calculate index series for a single group"""
    df = df.sort_values('year')
    
    # Get base year price
    base_price = df[df['year'] == base_year][price_col].values
    
    if len(base_price) == 0:
        # If no base year data, use first year
        base_price = df[price_col].iloc[0]
        base_year = df['year'].iloc[0]
    else:
        base_price = base_price[0]
    
    # Calculate index: (current_price / base_price) * base_value
    df['index_value'] = (df[price_col] / base_price) * base_value
    df['price'] = df[price_col]
    
    return df[['year', 'index_value', 'price']].copy()


def plot_birkin_index(index_df: pd.DataFrame,
                      title: str = 'Birkin Index (2000-2025)',
                      save: bool = True):
    """
    Plot Birkin Index over time
    
    Args:
        index_df: Index dataframe
        title: Plot title
        save: Whether to save figure
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    
    if 'group' in index_df.columns:
        # Multiple series
        for group_name, group_data in index_df.groupby('group'):
            ax.plot(group_data['year'], group_data['index_value'], 
                   marker='o', label=group_name, linewidth=2)
    else:
        # Single series
        ax.plot(index_df['year'], index_df['index_value'], 
               marker='o', linewidth=2, markersize=6, color='#2E86AB')
    
    ax.axhline(y=100, color='gray', linestyle='--', alpha=0.5, label='Base (100)')
    ax.set_xlabel('Year', fontsize=12, fontweight='bold')
    ax.set_ylabel('Index Value', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    plt.tight_layout()
    
    if save:
        save_figure(fig, 'birkin_index.png')
    else:
        plt.show()


def calculate_index_returns(index_df: pd.DataFrame) -> dict:
    """
    Calculate returns and statistics for Birkin Index
    
    Args:
        index_df: Index dataframe
    
    Returns:
        dict: Returns and statistics
    """
    if 'group' in index_df.columns:
        # Calculate for each group
        results = {}
        for group_name, group_data in index_df.groupby('group'):
            results[group_name] = _calculate_returns_single(group_data)
        return results
    else:
        return _calculate_returns_single(index_df)


def _calculate_returns_single(index_df: pd.DataFrame) -> dict:
    """Calculate returns for single index series"""
    index_df = index_df.sort_values('year')
    
    start_value = index_df['index_value'].iloc[0]
    end_value = index_df['index_value'].iloc[-1]
    start_year = index_df['year'].iloc[0]
    end_year = index_df['year'].iloc[-1]
    years = end_year - start_year
    
    # CAGR
    cagr = calculate_cagr(start_value, end_value, years)
    
    # Annual returns
    index_df['returns'] = index_df['index_value'].pct_change()
    annual_returns = index_df['returns'].dropna()
    
    results = {
        'start_year': int(start_year),
        'end_year': int(end_year),
        'years': years,
        'start_value': start_value,
        'end_value': end_value,
        'total_return': ((end_value / start_value) - 1) * 100,
        'cagr': cagr,
        'mean_annual_return': annual_returns.mean() * 100,
        'volatility': annual_returns.std() * np.sqrt(1) * 100,  # Annualized
        'sharpe_ratio': (annual_returns.mean() / annual_returns.std()) * np.sqrt(1) if annual_returns.std() > 0 else np.nan
    }
    
    return results


if __name__ == '__main__':
    from load_data import load_birkin_data
    from preprocess import clean_data, filter_retail_prices, filter_by_region
    
    # Load and prepare data
    print("Creating Birkin Index...")
    df = load_birkin_data()
    df = clean_data(df)
    df = filter_retail_prices(df)
    df = filter_by_region(df, 'USA')
    
    # Create index
    index_df = create_birkin_index(df, base_year=2000, base_value=100.0)
    
    print(f"\nIndex created: {len(index_df)} data points")
    print(f"Years: {index_df['year'].min()} - {index_df['year'].max()}")
    
    # Calculate returns
    returns = calculate_index_returns(index_df)
    print("\nBirkin Index Returns:")
    for key, value in returns.items():
        if isinstance(value, float):
            if 'return' in key.lower() or 'cagr' in key.lower() or 'sharpe' in key.lower():
                print(f"  {key}: {value:.2f}%")
            else:
                print(f"  {key}: {value:.2f}")
        else:
            print(f"  {key}: {value}")
    
    # Plot
    plot_birkin_index(index_df)
    print("\n✅ Birkin Index created and plotted!")


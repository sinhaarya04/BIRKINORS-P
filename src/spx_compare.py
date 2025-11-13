"""
Compare Birkin Index performance vs S&P 500
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from typing import Optional
import warnings
warnings.filterwarnings('ignore')

try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except ImportError:
    YFINANCE_AVAILABLE = False
    print("Warning: yfinance not installed. Install with: pip install yfinance")


def fetch_sp500_data(start_date: str = '2000-01-01',
                    end_date: Optional[str] = None) -> pd.DataFrame:
    """
    Fetch S&P 500 data from Yahoo Finance
    
    Args:
        start_date: Start date (YYYY-MM-DD)
        end_date: End date (YYYY-MM-DD), None = today
    
    Returns:
        pd.DataFrame: S&P 500 data with Date, Close, Returns
    """
    if not YFINANCE_AVAILABLE:
        raise ImportError("yfinance required. Install with: pip install yfinance")
    
    if end_date is None:
        end_date = datetime.now().strftime('%Y-%m-%d')
    
    print(f"Fetching S&P 500 data from {start_date} to {end_date}...")
    
    spx = yf.Ticker("^GSPC")
    data = spx.history(start=start_date, end=end_date)
    
    if len(data) == 0:
        raise ValueError("No S&P 500 data retrieved")
    
    # Prepare dataframe
    df = pd.DataFrame({
        'Date': data.index,
        'Close': data['Close'].values,
        'Returns': data['Close'].pct_change().values
    })
    
    df['Year'] = df['Date'].dt.year
    df = df.dropna()
    
    print(f"Retrieved {len(df)} days of S&P 500 data")
    return df


def create_sp500_index(sp500_df: pd.DataFrame,
                      base_year: int = 2000,
                      base_value: float = 100.0) -> pd.DataFrame:
    """
    Create S&P 500 index (normalized to base year)
    
    Args:
        sp500_df: S&P 500 dataframe
        base_year: Base year for index
        base_value: Starting index value
    
    Returns:
        pd.DataFrame: S&P 500 index by year
    """
    # Get yearly average close price
    yearly_prices = sp500_df.groupby('Year')['Close'].mean().reset_index()
    yearly_prices = yearly_prices[yearly_prices['Year'] >= base_year]
    
    # Calculate index
    base_price = yearly_prices[yearly_prices['Year'] == base_year]['Close'].values[0]
    yearly_prices['index_value'] = (yearly_prices['Close'] / base_price) * base_value
    
    return yearly_prices[['Year', 'index_value', 'Close']].rename(columns={'Year': 'year'})


def compare_returns(birkin_index: pd.DataFrame,
                   sp500_index: pd.DataFrame) -> pd.DataFrame:
    """
    Compare Birkin vs S&P 500 returns
    
    Args:
        birkin_index: Birkin index dataframe
        sp500_index: S&P 500 index dataframe
    
    Returns:
        pd.DataFrame: Comparison dataframe
    """
    # Merge on year
    comparison = pd.merge(
        birkin_index[['year', 'index_value']].rename(columns={'index_value': 'birkin_index'}),
        sp500_index[['year', 'index_value']].rename(columns={'index_value': 'sp500_index'}),
        on='year',
        how='inner'
    )
    
    # Calculate returns
    comparison['birkin_return'] = comparison['birkin_index'].pct_change()
    comparison['sp500_return'] = comparison['sp500_index'].pct_change()
    comparison['excess_return'] = comparison['birkin_return'] - comparison['sp500_return']
    
    return comparison


def plot_comparison(birkin_index: pd.DataFrame,
                   sp500_index: pd.DataFrame,
                   save: bool = True):
    """
    Plot Birkin Index vs S&P 500
    
    Args:
        birkin_index: Birkin index dataframe
        sp500_index: S&P 500 index dataframe
        save: Whether to save figure
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
    
    # Plot 1: Index comparison
    ax1.plot(birkin_index['year'], birkin_index['index_value'], 
            marker='o', label='Birkin Index', linewidth=2, color='#2E86AB')
    ax1.plot(sp500_index['year'], sp500_index['index_value'], 
            marker='s', label='S&P 500', linewidth=2, color='#A23B72')
    ax1.axhline(y=100, color='gray', linestyle='--', alpha=0.5)
    ax1.set_xlabel('Year', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Index Value (Base 2000 = 100)', fontsize=12, fontweight='bold')
    ax1.set_title('Birkin Index vs S&P 500 Performance', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Returns comparison
    comparison = compare_returns(birkin_index, sp500_index)
    ax2.plot(comparison['year'], comparison['birkin_return'] * 100, 
            marker='o', label='Birkin Returns', linewidth=2, color='#2E86AB', alpha=0.7)
    ax2.plot(comparison['year'], comparison['sp500_return'] * 100, 
            marker='s', label='S&P 500 Returns', linewidth=2, color='#A23B72', alpha=0.7)
    ax2.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax2.set_xlabel('Year', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Annual Return (%)', fontsize=12, fontweight='bold')
    ax2.set_title('Annual Returns Comparison', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save:
        from utils import save_figure
        save_figure(fig, 'birkin_vs_sp500.png')
    else:
        plt.show()


def calculate_alpha(birkin_index: pd.DataFrame,
                   sp500_index: pd.DataFrame,
                   risk_free_rate: float = 0.02) -> dict:
    """
    Calculate Birkin alpha (excess return vs S&P 500)
    
    Args:
        birkin_index: Birkin index dataframe
        sp500_index: S&P 500 index dataframe
        risk_free_rate: Annual risk-free rate (default 2%)
    
    Returns:
        dict: Alpha metrics
    """
    comparison = compare_returns(birkin_index, sp500_index)
    
    birkin_returns = comparison['birkin_return'].dropna()
    sp500_returns = comparison['sp500_return'].dropna()
    
    # Annualized metrics
    birkin_cagr = ((birkin_index['index_value'].iloc[-1] / birkin_index['index_value'].iloc[0]) ** 
                   (1 / (birkin_index['year'].iloc[-1] - birkin_index['year'].iloc[0])) - 1) * 100
    
    sp500_cagr = ((sp500_index['index_value'].iloc[-1] / sp500_index['index_value'].iloc[0]) ** 
                  (1 / (sp500_index['year'].iloc[-1] - sp500_index['year'].iloc[0])) - 1) * 100
    
    alpha = birkin_cagr - sp500_cagr
    
    # Sharpe ratios
    birkin_sharpe = (birkin_returns.mean() / birkin_returns.std()) * np.sqrt(252) if birkin_returns.std() > 0 else np.nan
    sp500_sharpe = (sp500_returns.mean() / sp500_returns.std()) * np.sqrt(252) if sp500_returns.std() > 0 else np.nan
    
    metrics = {
        'birkin_cagr': birkin_cagr,
        'sp500_cagr': sp500_cagr,
        'alpha': alpha,
        'birkin_sharpe': birkin_sharpe,
        'sp500_sharpe': sp500_sharpe,
        'correlation': comparison['birkin_return'].corr(comparison['sp500_return'])
    }
    
    return metrics


if __name__ == '__main__':
    from birkin_index import create_birkin_index
    from load_data import load_birkin_data
    from preprocess import clean_data, filter_retail_prices, filter_by_region
    
    # Create Birkin Index
    print("Creating Birkin Index...")
    df = load_birkin_data()
    df = clean_data(df)
    df = filter_retail_prices(df)
    df = filter_by_region(df, 'USA')
    birkin_index = create_birkin_index(df, base_year=2000)
    
    # Fetch S&P 500
    print("\nFetching S&P 500 data...")
    sp500_data = fetch_sp500_data(start_date='2000-01-01')
    sp500_index = create_sp500_index(sp500_data, base_year=2000)
    
    # Compare
    print("\nCalculating alpha...")
    alpha_metrics = calculate_alpha(birkin_index, sp500_index)
    
    print("\nPerformance Comparison:")
    print(f"  Birkin CAGR: {alpha_metrics['birkin_cagr']:.2f}%")
    print(f"  S&P 500 CAGR: {alpha_metrics['sp500_cagr']:.2f}%")
    print(f"  Alpha: {alpha_metrics['alpha']:.2f}%")
    print(f"  Correlation: {alpha_metrics['correlation']:.3f}")
    
    # Plot
    plot_comparison(birkin_index, sp500_index)
    print("\n✅ Comparison complete!")


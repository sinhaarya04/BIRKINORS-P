"""
Feature engineering for Birkin price modeling
"""
import pandas as pd
import numpy as np
from typing import Optional


def create_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create temporal features (year trends, etc.)
    
    Args:
        df: Dataset
    
    Returns:
        pd.DataFrame: Dataset with temporal features
    """
    df = df.copy()
    
    # Years since 2000 (baseline)
    df['years_since_2000'] = df['year'] - 2000
    
    # Decade
    df['decade'] = (df['year'] // 10) * 10
    
    # Year squared (for non-linear trends)
    df['year_squared'] = df['year'] ** 2
    
    return df


def create_size_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create size-related features
    
    Args:
        df: Dataset
    
    Returns:
        pd.DataFrame: Dataset with size features
    """
    df = df.copy()
    
    # Size categories
    df['size_category'] = pd.cut(
        df['size_cm'],
        bins=[0, 27, 32, 37, 100],
        labels=['Small (25)', 'Medium (30)', 'Large (35)', 'Extra Large (40+)']
    )
    
    # Size squared (for non-linear size effects)
    df['size_cm_squared'] = df['size_cm'] ** 2
    
    return df


def create_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create interaction features
    
    Args:
        df: Dataset
    
    Returns:
        pd.DataFrame: Dataset with interaction features
    """
    df = df.copy()
    
    # Size × Year interaction
    df['size_year_interaction'] = df['size_cm'] * df['year']
    
    # Exotic × Size interaction
    df['exotic_size_interaction'] = df['is_exotic'] * df['size_cm']
    
    # Region × Size interaction (encoded)
    df['region_encoded'] = pd.Categorical(df['region']).codes
    df['region_size_interaction'] = df['region_encoded'] * df['size_cm']
    
    return df


def create_price_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create price-based features (lags, changes, etc.)
    
    Args:
        df: Dataset
    
    Returns:
        pd.DataFrame: Dataset with price features
    """
    df = df.copy()
    df = df.sort_values(['size_cm', 'region', 'year'])
    
    # Price change from previous year (by size/region)
    df['price_change'] = df.groupby(['size_cm', 'region'])['price_usd_infl_adj'].diff()
    df['price_change_pct'] = df.groupby(['size_cm', 'region'])['price_usd_infl_adj'].pct_change()
    
    # Rolling averages
    df['price_ma_3y'] = df.groupby(['size_cm', 'region'])['price_usd_infl_adj'].transform(
        lambda x: x.rolling(window=3, min_periods=1).mean()
    )
    
    return df


def encode_categorical_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode categorical variables for ML
    
    Args:
        df: Dataset
    
    Returns:
        pd.DataFrame: Dataset with encoded features
    """
    df = df.copy()
    
    # One-hot encode region
    region_dummies = pd.get_dummies(df['region'], prefix='region')
    df = pd.concat([df, region_dummies], axis=1)
    
    # One-hot encode country_group
    country_dummies = pd.get_dummies(df['country_group'], prefix='country')
    df = pd.concat([df, country_dummies], axis=1)
    
    # Label encode leather_type (keep original too)
    df['leather_type_encoded'] = pd.Categorical(df['leather_type']).codes
    
    return df


def create_all_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create all engineered features
    
    Args:
        df: Raw dataset
    
    Returns:
        pd.DataFrame: Dataset with all features
    """
    df = create_temporal_features(df)
    df = create_size_features(df)
    df = create_interaction_features(df)
    df = create_price_features(df)
    df = encode_categorical_features(df)
    
    return df


def get_feature_columns(df: pd.DataFrame, 
                        exclude_cols: Optional[list] = None) -> list:
    """
    Get list of feature columns for ML model
    
    Args:
        df: Dataset
        exclude_cols: Columns to exclude from features
    
    Returns:
        list: Feature column names
    """
    if exclude_cols is None:
        exclude_cols = [
            'year', 'model_name', 'size', 'leather_type', 'region', 
            'country_group', 'currency', 'source', 'notes', 'price_original',
            'price_usd', 'price_usd_infl_adj', 'price_type',
            'sp500_return_12m', 'vix_level', 'usd_eur_rate',
            'hermes_stock_return_12m', 'luxury_index_return_12m',
            'price_change', 'price_change_pct', 'price_ma_3y'  # Target leakage
        ]
    
    feature_cols = [col for col in df.columns 
                   if col not in exclude_cols and not col.startswith('Unnamed')]
    
    return feature_cols


if __name__ == '__main__':
    from load_data import load_birkin_data
    from preprocess import clean_data, filter_retail_prices
    
    # Test feature engineering
    df = load_birkin_data()
    df = clean_data(df)
    df = filter_retail_prices(df)
    
    df_features = create_all_features(df)
    
    print(f"Original columns: {len(df.columns)}")
    print(f"With features: {len(df_features.columns)}")
    
    feature_cols = get_feature_columns(df_features)
    print(f"\nFeature columns ({len(feature_cols)}):")
    for col in feature_cols[:10]:
        print(f"  - {col}")
    if len(feature_cols) > 10:
        print(f"  ... and {len(feature_cols) - 10} more")


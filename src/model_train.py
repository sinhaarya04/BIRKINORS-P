"""
Train ML model for Birkin fair value prediction
"""
import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from typing import Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

try:
    import lightgbm as lgb
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    print("Warning: lightgbm not installed. Install with: pip install lightgbm")


def train_fair_value_model(df: pd.DataFrame,
                           target_col: str = 'price_usd_infl_adj',
                           test_size: float = 0.2,
                           random_state: int = 42) -> Tuple[object, dict]:
    """
    Train LightGBM model to predict Birkin fair value
    
    Args:
        df: Dataset with features
        target_col: Target column to predict
        test_size: Proportion of data for testing
        random_state: Random seed
    
    Returns:
        tuple: (trained_model, metrics_dict)
    """
    if not LIGHTGBM_AVAILABLE:
        raise ImportError("lightgbm required. Install with: pip install lightgbm")
    
    from features import get_feature_columns, create_all_features
    from preprocess import clean_data
    
    # Ensure features are created
    if 'years_since_2000' not in df.columns:
        df = create_all_features(df)
    
    # Get feature columns
    feature_cols = get_feature_columns(df)
    
    # Remove rows with missing target or key features
    df_clean = df.dropna(subset=[target_col] + feature_cols)
    
    if len(df_clean) < 10:
        raise ValueError(f"Insufficient data: only {len(df_clean)} rows after cleaning")
    
    X = df_clean[feature_cols].copy()
    
    # Handle missing values - convert categorical to string first, then fillna
    for col in X.columns:
        if X[col].dtype.name == 'category':
            X[col] = X[col].astype(str)
        X[col] = pd.to_numeric(X[col], errors='coerce').fillna(0)
    
    y = df_clean[target_col]
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    # Train LightGBM model
    print("Training LightGBM model...")
    model = lgb.LGBMRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=5,
        random_state=random_state,
        verbose=-1
    )
    
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        eval_metric='mae',
        callbacks=[lgb.early_stopping(stopping_rounds=10, verbose=False)]
    )
    
    # Evaluate
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    metrics = {
        'train_mae': mean_absolute_error(y_train, y_pred_train),
        'test_mae': mean_absolute_error(y_test, y_pred_test),
        'train_rmse': np.sqrt(mean_squared_error(y_train, y_pred_train)),
        'test_rmse': np.sqrt(mean_squared_error(y_test, y_pred_test)),
        'train_r2': r2_score(y_train, y_pred_train),
        'test_r2': r2_score(y_test, y_pred_test),
        'n_features': len(feature_cols),
        'n_train': len(X_train),
        'n_test': len(X_test)
    }
    
    print("\nModel Performance:")
    print(f"  Train MAE: ${metrics['train_mae']:,.0f}")
    print(f"  Test MAE: ${metrics['test_mae']:,.0f}")
    print(f"  Train R²: {metrics['train_r2']:.3f}")
    print(f"  Test R²: {metrics['test_r2']:.3f}")
    
    return model, metrics


def save_model(model: object, filename: str = 'fair_value_model.pkl'):
    """Save trained model to models/ directory"""
    project_root = Path(__file__).parent.parent
    models_dir = project_root / 'models'
    models_dir.mkdir(exist_ok=True)
    
    model_path = models_dir / filename
    
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    
    print(f"Model saved to: {model_path}")
    return model_path


def load_model(filename: str = 'fair_value_model.pkl'):
    """Load trained model from models/ directory"""
    project_root = Path(__file__).parent.parent
    model_path = project_root / 'models' / filename
    
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    
    return model


def predict_fair_value(model: object, df: pd.DataFrame) -> pd.Series:
    """
    Predict fair value for dataset
    
    Args:
        model: Trained model
        df: Dataset with features
    
    Returns:
        pd.Series: Predicted fair values
    """
    from features import get_feature_columns, create_all_features
    
    # Ensure features exist
    if 'years_since_2000' not in df.columns:
        df = create_all_features(df)
    
    feature_cols = get_feature_columns(df)
    X = df[feature_cols].fillna(0)
    
    predictions = model.predict(X)
    return pd.Series(predictions, index=df.index)


if __name__ == '__main__':
    from load_data import load_birkin_data
    from preprocess import clean_data, filter_retail_prices
    from features import create_all_features
    
    # Load and prepare data
    print("Loading data...")
    df = load_birkin_data()
    df = clean_data(df)
    df = filter_retail_prices(df)
    df = create_all_features(df)
    
    # Train model
    model, metrics = train_fair_value_model(df)
    
    # Save model
    save_model(model)
    
    print("\n✅ Model training complete!")


import yfinance as yf
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

def get_proxy_symbol(country: str) -> str:
    """
    Returns an ETF or Index proxy for the given country to perform economic forecasting.
    """
    proxy_map = {
        "United States": "SPY",
        "Japan": "EWJ",
        "Brazil": "EWZ",
        "United Kingdom": "EWU",
        "China": "MCHI",
        "India": "INDA",
        "Germany": "EWG",
        "Canada": "EWC",
        "Australia": "EWA",
        "France": "EWQ",
    }
    
    # Fallback to a world ETF if the country is not mapped
    for k, v in proxy_map.items():
        if k.lower() in country.lower():
            return v
    return "URTH"  # iShares MSCI World ETF

def fetch_and_train_xgboost(country: str) -> dict:
    """
    Fetches real historical financial data, generates structural time-series features,
    and trains an XGBoost model on the fly to predict near-term financial stability.
    """
    symbol = get_proxy_symbol(country)
    
    try:
        # Fetch 2 years of daily data
        data = yf.download(symbol, period="2y", progress=False)
        if data.empty or len(data) < 50:
            return {"status": "error", "message": "Not enough data"}

        df = data.copy()
        # Flatten MultiIndex columns if necessary
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        # Ensure we have a Close column
        if 'Close' not in df.columns:
            return {"status": "error", "message": "'Close' column missing in historical data"}
            
        # Ensure we don't accidentally get multi-ticker data (which happens sometimes in yfinance)
        if isinstance(df['Close'], pd.DataFrame):
             df['Close'] = df['Close'].iloc[:, 0]

        # Use 'Close' exactly 
        df['Return'] = df['Close'].pct_change()
        
        # Feature Engineering: Moving Averages and Volatility
        df['Target_1d'] = df['Close'].shift(-1)
        df['Target_7d'] = df['Close'].shift(-7)
        
        df['MA_5'] = df['Close'].rolling(window=5).mean()
        df['MA_20'] = df['Close'].rolling(window=20).mean()
        df['Volatility_20'] = df['Return'].rolling(window=20).std()
        
        df = df.dropna()
        
        # We will separately predict 1 day and 7 days
        features = ['Close', 'Return', 'MA_5', 'MA_20', 'Volatility_20']
        X = df[features]
        y_1d = df['Target_1d']
        y_7d = df['Target_7d']
        
        # Train XGBoost 1 day model
        # Using the last 80% as train to keep chronological order
        train_size = int(len(X) * 0.8)
        X_train, X_test = X.iloc[:train_size], X.iloc[train_size:]
        y_train_1d, y_test_1d = y_1d.iloc[:train_size], y_1d.iloc[train_size:]
        y_train_7d, y_test_7d = y_7d.iloc[:train_size], y_7d.iloc[train_size:]
        
        model_1d = xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
        model_1d.fit(X_train, y_train_1d)
        
        model_7d = xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
        model_7d.fit(X_train, y_train_7d)
        
        # Evaluate to provide an internal 'Confidence' / R-squared approx
        preds_1d = model_1d.predict(X_test)
        rmse_1d = np.sqrt(mean_squared_error(y_test_1d, preds_1d))
        baseline_rmse_1d = np.sqrt(mean_squared_error(y_test_1d, X_test['Close']))
        
        # If the model RMSE is lower than just carrying forward the last close, it's learning something.
        ml_confidence_score = max(50.0, 100.0 - (rmse_1d / max(0.001, baseline_rmse_1d) * 50.0))
        ml_confidence_score = min(99.0, ml_confidence_score) # Cap at 99%
        
        # Make future predictions based on exactly the VERY LAST row
        latest_features = X.iloc[[-1]]
        current_price = latest_features['Close'].values[0]
        
        pred_val_1d = model_1d.predict(latest_features)[0]
        pred_val_7d = model_7d.predict(latest_features)[0]
        
        pct_change_1d = ((pred_val_1d - current_price) / current_price) * 100
        pct_change_7d = ((pred_val_7d - current_price) / current_price) * 100
        
        return {
            "status": "success",
            "proxy_symbol": symbol,
            "1_day_forecast_pct": round(pct_change_1d, 2),
            "7_day_forecast_pct": round(pct_change_7d, 2),
            "xgboost_confidence": round(ml_confidence_score, 1),
            "current_base_price": round(current_price, 2)
        }
        
    except Exception as e:
        return {"status": "error", "message": f"ML pipeline failed: {str(e)}"}

if __name__ == "__main__":
    print(fetch_and_train_xgboost("Japan"))

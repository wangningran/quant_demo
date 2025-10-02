# strategies/ml_model.py

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import LinearRegression

def create_features(df):
    df = df.copy()
    
    # 滞后收益率
    df['lag_1_ret'] = df['Close'].pct_change(1)
    df['lag_2_ret'] = df['Close'].pct_change(2)
    df['lag_3_ret'] = df['Close'].pct_change(3)

    # 技术指标
    df['rsi'] = compute_rsi(df['Close'], 14)
    df['macd'], df['macd_signal'] = compute_macd(df['Close'])
    df['volatility'] = df['Close'].rolling(window=5).std()

    # 成交量变化
    df['vol_change'] = df['Volume'].pct_change(1)

    # 趋势斜率（线性回归）
    df['trend_slope'] = df['Close'].rolling(5).apply(lambda x: LinearRegression().fit(
        np.arange(len(x)).reshape(-1, 1), x).coef_[0], raw=False)

    df.dropna(inplace=True)
    return df

def compute_rsi(series, period=14):
    delta = series.diff()
    gain = delta.where(delta > 0, 0).rolling(window=period).mean()
    loss = -delta.where(delta < 0, 0).rolling(window=period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

def compute_macd(series, fast=12, slow=26, signal=9):
    ema_fast = series.ewm(span=fast).mean()
    ema_slow = series.ewm(span=slow).mean()
    macd = ema_fast - ema_slow
    macd_signal = macd.ewm(span=signal).mean()
    return macd, macd_signal

def generate_labels(df, threshold=0.01):
    df['future_return'] = df['Close'].pct_change(periods=3).shift(-3)
    df['Target'] = np.where(df['future_return'] > threshold, 1,
                    np.where(df['future_return'] < -threshold, 0, np.nan))
    df.dropna(subset=['Target'], inplace=True)
    return df

def train_and_backtest(df):
    df = create_features(df)
    df = generate_labels(df)
    
    features = ['lag_1_ret', 'lag_2_ret', 'lag_3_ret', 'rsi', 'macd', 'macd_signal', 
                'volatility', 'vol_change', 'trend_slope']
    
    X = df[features]
    y = df['Target']

    # 滚动时间切分
    split_index = int(len(df) * 0.8)
    X_train, X_test = X[:split_index], X[split_index:]
    y_train, y_test = y[:split_index], y[split_index:]
    df_test = df.iloc[split_index:]

    # 模型训练
    clf = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
    clf.fit(X_train, y_train)

    # 预测 + 评估
    y_pred = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)[:, 1]

    print("\nClassification Report (last 20% period):")
    print(classification_report(y_test, y_pred))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    # 回测逻辑
    df_test = df_test.copy()
    df_test['proba'] = y_proba
    df_test['Signal'] = (df_test['proba'] > 0.6).astype(int)
    df_test['Return'] = df_test['Close'].pct_change()
    df_test['Position'] = df_test['Signal'].shift(1).fillna(0)
    df_test['Strategy_Return'] = df_test['Position'] * df_test['Return']
    df_test['Equity'] = 10000 * (1 + df_test['Strategy_Return']).cumprod()

    # 绩效指标
    total_return = df_test['Equity'].iloc[-1] / 10000 - 1
    annual_return = (1 + total_return) ** (252 / len(df_test)) - 1
    max_dd = ((df_test['Equity'].cummax() - df_test['Equity']) / df_test['Equity'].cummax()).max()
    sharpe = df_test['Strategy_Return'].mean() / df_test['Strategy_Return'].std() * np.sqrt(252)
    win_rate = (df_test['Strategy_Return'] > 0).sum() / (df_test['Strategy_Return'] != 0).sum()
    trades = (df_test['Position'].diff().abs() > 0).sum()

    results = {
        'Total Return': f"{total_return:.2%}",
        'Annual Return': f"{annual_return:.2%}",
        'Max Drawdown': f"{-max_dd:.2%}",
        'Sharpe Ratio': f"{sharpe:.2f}",
        'Win Rate': f"{win_rate:.0%}",
        'Trades': trades
    }

    return results

def run_ml_strategy(df):
    return train_and_backtest(df)

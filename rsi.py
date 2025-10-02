# strategies/rsi.py

import pandas as pd
import numpy as np

# Step 1: 计算 RSI 值
def calculate_rsi(data, period=14):
    delta = data['Close'].diff()
    gain = delta.where(delta > 0, 0).rolling(window=period).mean()
    loss = -delta.where(delta < 0, 0).rolling(window=period).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    data['RSI'] = rsi
    return data

# Step 2: 生成 RSI 策略信号
def generate_rsi_signals(data, overbought=70, oversold=30):
    data = calculate_rsi(data)
    data['Signal'] = 0
    data.loc[data['RSI'] > overbought, 'Signal'] = -1  # Sell
    data.loc[data['RSI'] < oversold, 'Signal'] = 1     # Buy
    return data[['Close', 'RSI', 'Signal']]

# Step 3: 主策略函数，返回带信号的 DataFrame
def run_rsi_strategy(df):
    result = generate_rsi_signals(df)
    print(result.tail())
    return result

# Step 4: 回测函数
def backtest_strategy(df, signal_col='Signal', initial_cash=10000):
    df = df.copy()
    df['Return'] = df['Close'].pct_change()
    df['Position'] = df[signal_col].shift(1).fillna(0)
    df['Strategy_Return'] = df['Position'] * df['Return']
    df['Equity'] = initial_cash * (1 + df['Strategy_Return']).cumprod()

    # 绩效指标
    total_return = df['Equity'].iloc[-1] / initial_cash - 1
    annual_return = (1 + total_return) ** (252 / len(df)) - 1  # 252 代表交易日
    max_drawdown = ((df['Equity'].cummax() - df['Equity']) / df['Equity'].cummax()).max()
    sharpe = df['Strategy_Return'].mean() / df['Strategy_Return'].std() * np.sqrt(252)
    win_rate = (df['Strategy_Return'] > 0).sum() / (df['Strategy_Return'] != 0).sum()
    trades = (df['Position'].diff().abs() > 0).sum()

    return {
        'Total Return': f"{total_return:.2%}",
        'Annual Return': f"{annual_return:.2%}",
        'Max Drawdown': f"{-max_drawdown:.2%}",
        'Sharpe Ratio': f"{sharpe:.2f}",
        'Win Rate': f"{win_rate:.0%}",
        'Trades': trades
    }

from strategies.rsi import run_rsi_strategy, backtest_strategy

#df = pd.read_csv("data/BTC.csv", parse_dates=True, index_col=0)
#df = df.sort_index()



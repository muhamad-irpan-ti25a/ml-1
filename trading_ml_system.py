import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

# ============================================
# 1. AMBIL DATA REAL DARI YAHOO FINANCE
# ============================================
def get_data(tickers, start='2015-01-01', end='2025-01-01'):
    """Ambil data historis untuk emas (GLD) dan saham (SPY)"""
    print(f"   Downloading data for {tickers}...")
    data = yf.download(tickers, start=start, end=end, group_by='ticker', progress=False)
    
    if len(tickers) > 1:
        close_df = pd.DataFrame()
        for ticker in tickers:
            close_df[ticker] = data[ticker]['Close']
        return close_df
    else:
        return data['Close']

# ============================================
# 2. FEATURE ENGINEERING OTOMATIS
# ============================================
def add_technical_features(df, ticker):
    """Tambahkan RSI, MACD, Bollinger Bands"""
    prices = df[ticker].copy()
    
    # Return sederhana
    df[f'{ticker}_return_1d'] = prices.pct_change()
    df[f'{ticker}_return_5d'] = prices.pct_change(5)
    df[f'{ticker}_return_20d'] = prices.pct_change(20)
    
    # RSI (14 hari)
    delta = prices.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df[f'{ticker}_RSI'] = 100 - (100 / (1 + rs))
    
    # MACD
    exp1 = prices.ewm(span=12, adjust=False).mean()
    exp2 = prices.ewm(span=26, adjust=False).mean()
    df[f'{ticker}_MACD'] = exp1 - exp2
    df[f'{ticker}_MACD_signal'] = df[f'{ticker}_MACD'].ewm(span=9, adjust=False).mean()
    df[f'{ticker}_MACD_diff'] = df[f'{ticker}_MACD'] - df[f'{ticker}_MACD_signal']
    
    # Moving Averages
    df[f'{ticker}_MA20'] = prices.rolling(window=20).mean()
    df[f'{ticker}_MA50'] = prices.rolling(window=50).mean()
    df[f'{ticker}_MA200'] = prices.rolling(window=200).mean()
    
    # Price position relative to MA
    df[f'{ticker}_price_vs_MA20'] = (prices - df[f'{ticker}_MA20']) / df[f'{ticker}_MA20']
    df[f'{ticker}_price_vs_MA50'] = (prices - df[f'{ticker}_MA50']) / df[f'{ticker}_MA50']
    
    # Bollinger Bands
    sma = prices.rolling(window=20).mean()
    std = prices.rolling(window=20).std()
    df[f'{ticker}_BB_upper'] = sma + (std * 2)
    df[f'{ticker}_BB_lower'] = sma - (std * 2)
    df[f'{ticker}_BB_width'] = (df[f'{ticker}_BB_upper'] - df[f'{ticker}_BB_lower']) / sma
    df[f'{ticker}_BB_position'] = (prices - df[f'{ticker}_BB_lower']) / (df[f'{ticker}_BB_upper'] - df[f'{ticker}_BB_lower'])
    
    # Volatility
    df[f'{ticker}_volatility'] = prices.pct_change().rolling(window=20).std()
    
    return df

# ============================================
# 3. PREPARE TARGET (NAIK/TURUN)
# ============================================
def prepare_target(df, ticker, horizon=1):
    """target = 1 jika harga naik dalam horizon hari ke depan"""
    future_price = df[ticker].shift(-horizon)
    df['target'] = (future_price > df[ticker]).astype(int)
    return df

# ============================================
# 4. BACKTESTING ENGINE DENGAN FEE
# ============================================
class BacktestEngine:
    def __init__(self, initial_capital=10000, fee_pct=0.001, slippage_pct=0.0005):
        self.initial_capital = initial_capital
        self.fee_pct = fee_pct
        self.slippage_pct = slippage_pct
    
    def run(self, df, price_col, signal_col):
        """signal_col: 1 = beli, 0 = sell/tidak trading"""
        capital = self.initial_capital
        position = 0
        equity_curve = []
        trades = []
        
        for i in range(1, len(df)):
            price = df[price_col].iloc[i]
            signal = df[signal_col].iloc[i]
            prev_signal = df[signal_col].iloc[i-1] if i > 0 else 0
            
            current_equity = capital + (position * price)
            equity_curve.append(current_equity)
            
            # Buy signal
            if signal == 1 and prev_signal == 0:
                cost = price * (1 + self.slippage_pct)
                units_to_buy = (capital * 0.95) / cost
                fee = units_to_buy * cost * self.fee_pct
                capital -= (units_to_buy * cost + fee)
                position += units_to_buy
                trades.append(('BUY', df.index[i], price, units_to_buy, fee))
            
            # Sell signal
            elif signal == 0 and position > 0 and prev_signal == 1:
                sell_price = price * (1 - self.slippage_pct)
                fee = position * sell_price * self.fee_pct
                capital += (position * sell_price - fee)
                position = 0
                trades.append(('SELL', df.index[i], price, position, fee))
        
        # Close final position
        if position > 0:
            sell_price = df[price_col].iloc[-1] * (1 - self.slippage_pct)
            fee = position * sell_price * self.fee_pct
            capital += (position * sell_price - fee)
        
        final_equity = capital
        total_return = (final_equity / self.initial_capital - 1) * 100
        
        # Calculate metrics
        equity_series = pd.Series(equity_curve, index=df.index[1:len(equity_curve)+1])
        daily_returns = equity_series.pct_change().dropna()
        sharpe = np.sqrt(252) * daily_returns.mean() / daily_returns.std() if daily_returns.std() > 0 else 0
        
        # Max drawdown
        rolling_max = equity_series.expanding().max()
        drawdown = (equity_series - rolling_max) / rolling_max
        max_drawdown = drawdown.min() * 100
        
        return {
            'final_equity': final_equity,
            'total_return_pct': total_return,
            'sharpe_ratio': sharpe,
            'max_drawdown_pct': max_drawdown,
            'num_trades': len([t for t in trades if t[0]=='BUY']),
            'equity_curve': equity_series,
            'trades': trades
        }

# ============================================
# 5. TRAIN MULTIPLE MODELS
# ============================================
def train_models(X_train, y_train, X_test, y_test):
    """Train XGBoost, Random Forest, and Gradient Boosting"""
    models = {
        'XGBoost': xgb.XGBClassifier(n_estimators=100, learning_rate=0.05, max_depth=5, random_state=42, eval_metric='logloss'),
        'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, learning_rate=0.05, max_depth=5, random_state=42)
    }
    
    results = {}
    predictions = {}
    
    for name, model in models.items():
        print(f"      Training {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        results[name] = {'model': model, 'accuracy': acc}
        predictions[name] = y_pred
    
    # Simple ensemble (voting)
    ensemble_pred = np.round((predictions['XGBoost'] + predictions['Random Forest'] + predictions['Gradient Boosting']) / 3)
    ensemble_acc = accuracy_score(y_test, ensemble_pred)
    results['Ensemble'] = {'accuracy': ensemble_acc}
    predictions['Ensemble'] = ensemble_pred
    
    return results, predictions

# ============================================
# MAIN EXECUTION
# ============================================
if __name__ == "__main__":
    # Konfigurasi
    TICKERS = ['GLD', 'SPY']
    START_DATE = '2018-01-01'
    END_DATE = '2024-12-31'
    TARGET_TICKER = 'SPY'  # Bisa ganti ke 'GLD' untuk emas
    
    print("=" * 60)
    print("📈 TRADING ML SYSTEM - ANALISIS EMAS VS SAHAM")
    print("=" * 60)
    
    print("\n1️⃣ Mengambil data dari Yahoo Finance...")
    prices = get_data(TICKERS, START_DATE, END_DATE)
    print(f"   Data berhasil diambil: {len(prices)} hari")
    
    # Gabungkan fitur dari kedua aset
    df = prices.copy()
    for ticker in TICKERS:
        print(f"   Menambahkan fitur teknikal untuk {ticker}...")
        df = add_technical_features(df, ticker)
    
    # Target
    df = prepare_target(df, TARGET_TICKER, horizon=1)
    
    # Hapus NaN
    df.dropna(inplace=True)
    print(f"   Total data setelah preprocessing: {len(df)} hari")
    
    # Pilih fitur
    exclude_cols = ['GLD', 'SPY', 'target', 'GLD_BB_upper', 'GLD_BB_lower', 'SPY_BB_upper', 'SPY_BB_lower']
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    print(f"   Jumlah fitur yang digunakan: {len(feature_cols)}")
    
    X = df[feature_cols]
    y = df['target']
    
    # Time series split
    tscv = TimeSeriesSplit(n_splits=3)
    
    all_results = []
    
    for fold, (train_idx, test_idx) in enumerate(tscv.split(X)):
        print(f"\n{'='*60}")
        print(f"🔄 FOLD {fold+1}")
        print(f"{'='*60}")
        print(f"   Periode Training: {X.index[train_idx[0]].strftime('%Y-%m-%d')} to {X.index[train_idx[-1]].strftime('%Y-%m-%d')}")
        print(f"   Periode Testing:  {X.index[test_idx[0]].strftime('%Y-%m-%d')} to {X.index[test_idx[-1]].strftime('%Y-%m-%d')}")
        
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        
        # Standardize
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Convert back to DataFrame
        X_train_df = pd.DataFrame(X_train_scaled, columns=feature_cols, index=X_train.index)
        X_test_df = pd.DataFrame(X_test_scaled, columns=feature_cols, index=X_test.index)
        
        # Train models
        print("\n   📚 Training models...")
        results, predictions = train_models(X_train_df, y_train, X_test_df, y_test)
        
        # Print accuracies
        print("\n   📊 Model Accuracy:")
        for name, res in results.items():
            print(f"      {name}: {res['accuracy']:.4f} ({res['accuracy']*100:.2f}%)")
        
        # Backtest dengan model terbaik (Ensemble)
        print("\n   💰 Running Backtest...")
        backtest = BacktestEngine(initial_capital=10000, fee_pct=0.001)
        df_test = df.loc[X_test.index].copy()
        df_test['signal'] = predictions['Ensemble']
        
        result = backtest.run(df_test, TARGET_TICKER, 'signal')
        
        print(f"\n   📈 BACKTEST RESULT (Investasi Awal: $10,000):")
        print(f"      Final Equity: ${result['final_equity']:,.2f}")
        print(f"      Total Return: {result['total_return_pct']:.2f}%")
        print(f"      Sharpe Ratio: {result['sharpe_ratio']:.2f}")
        print(f"      Max Drawdown: {result['max_drawdown_pct']:.2f}%")
        print(f"      Jumlah Trades: {result['num_trades']}")
        
        all_results.append(result)
    
    # Plot final equity curve
    print("\n" + "=" * 60)
    print("📊 MENAMPILKAN GRAFIK EQUITY CURVE...")
    print("=" * 60)
    
    plt.figure(figsize=(14, 6))
    for i, result in enumerate(all_results):
        plt.plot(result['equity_curve'], label=f'Fold {i+1} - Return: {result["total_return_pct"]:.1f}%')
    plt.axhline(y=10000, color='r', linestyle='--', label='Initial Capital ($10,000)')
    plt.title(f'Backtest Equity Curve - Ensemble Model ({TARGET_TICKER})', fontsize=14, fontweight='bold')
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Equity ($)', fontsize=12)
    plt.legend(loc='best')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    # Summary
    print("\n" + "=" * 60)
    print("✅ ANALISIS SELESAI")
    print("=" * 60)
    avg_return = np.mean([r['total_return_pct'] for r in all_results])
    avg_sharpe = np.mean([r['sharpe_ratio'] for r in all_results])
    avg_drawdown = np.mean([r['max_drawdown_pct'] for r in all_results])
    
    print(f"\n📊 RATA-RATA PERFORMANCE 3 FOLD:")
    print(f"   Return Rata-rata: {avg_return:.2f}%")
    print(f"   Sharpe Rata-rata: {avg_sharpe:.2f}")
    print(f"   Max Drawdown Rata-rata: {avg_drawdown:.2f}%")
    
    print("\n" + "=" * 60)
    print("⚠️  DISCLAIMER:")
    print("   Hasil ini hanya untuk edukasi dan pembelajaran.")
    print("   Jangan gunakan untuk trading real tanpa validasi lebih lanjut.")
    print("   Pasar saham dan emas memiliki risiko tinggi.")
    print("=" * 60)
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from ta.momentum import RSIIndicator
from ta.trend import MACD, SMAIndicator
from ta.volatility import BollingerBands
import joblib
import requests
import warnings
warnings.filterwarnings('ignore')

def fetch_historical_data(symbol, api_key, exchange='NASDAQ'):
    """Fetch 1 year of data from Twelve Data"""
    url = f"https://api.twelvedata.com/time_series?symbol={symbol}&interval=1day&outputsize=365&apikey={api_key}&exchange={exchange}"
    
    response = requests.get(url)
    data = response.json()
    
    if 'values' not in data:
        raise Exception(f"Error: {data}")
    
    df = pd.DataFrame(data['values'])
    df['datetime'] = pd.to_datetime(df['datetime'])
    df = df.sort_values('datetime')
    
    for col in ['open', 'high', 'low', 'close', 'volume']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # Remove any rows with NaN prices
    df = df.dropna(subset=['open', 'high', 'low', 'close', 'volume'])
    
    return df

def calculate_features(df):
    """Calculate technical indicators with NaN handling"""
    
    # Make a copy to avoid warnings
    df = df.copy()
    
    # RSI (14 days)
    try:
        rsi = RSIIndicator(close=df['close'], window=14)
        df['rsi'] = rsi.rsi()
    except:
        df['rsi'] = 50  # Default neutral value
    
    # MACD
    try:
        macd = MACD(close=df['close'])
        df['macd'] = macd.macd()
        df['macd_signal'] = macd.macd_signal()
        df['macd_diff'] = macd.macd_diff()
    except:
        df['macd'] = 0
        df['macd_signal'] = 0
        df['macd_diff'] = 0
    
    # Moving Averages
    df['sma_20'] = SMAIndicator(close=df['close'], window=20).sma_indicator()
    df['sma_50'] = SMAIndicator(close=df['close'], window=50).sma_indicator()
    df['ema_12'] = df['close'].ewm(span=12, adjust=False).mean()
    
    # Bollinger Bands
    try:
        bb = BollingerBands(close=df['close'], window=20)
        df['bb_high'] = bb.bollinger_hband()
        df['bb_low'] = bb.bollinger_lband()
        df['bb_mid'] = bb.bollinger_mavg()
    except:
        df['bb_high'] = df['close']
        df['bb_low'] = df['close']
        df['bb_mid'] = df['close']
    
    # Price changes
    df['price_change'] = df['close'].pct_change()
    df['price_change_3d'] = df['close'].pct_change(periods=3)
    df['price_change_5d'] = df['close'].pct_change(periods=5)
    
    # Volume
    df['volume_change'] = df['volume'].pct_change()
    df['volume_sma'] = df['volume'].rolling(window=20).mean()
    
    # Volatility
    df['volatility'] = df['close'].rolling(window=20).std()
    
    # Distance from MAs (handle division by zero)
    df['price_sma20_diff'] = np.where(
        df['sma_20'] != 0,
        (df['close'] - df['sma_20']) / df['sma_20'],
        0
    )
    df['price_sma50_diff'] = np.where(
        df['sma_50'] != 0,
        (df['close'] - df['sma_50']) / df['sma_50'],
        0
    )
    
    # Replace any remaining inf/nan values
    df = df.replace([np.inf, -np.inf], np.nan)
    
    return df

def create_labels(df, threshold=0.02):
    """
    Create labels:
    BUY if price goes up >2% in 3 days
    SELL if price goes down >2% in 3 days
    HOLD otherwise
    """
    df['future_return'] = df['close'].shift(-3) / df['close'] - 1
    
    df['signal'] = 0  # HOLD
    df.loc[df['future_return'] > threshold, 'signal'] = 1  # BUY
    df.loc[df['future_return'] < -threshold, 'signal'] = 2  # SELL
    
    return df

def train_model(symbol, api_key, exchange='NASDAQ'):
    """Train and save the model"""
    
    print(f"\n{'='*60}")
    print(f"📊 Training AI Model for {symbol}")
    print('='*60)
    
    try:
        print(f"📥 Fetching historical data from {exchange}...")
        df = fetch_historical_data(symbol, api_key, exchange)
        print(f"✅ Got {len(df)} days of data")
        
        if len(df) < 100:
            raise Exception(f"Not enough data! Got {len(df)} days, need at least 100")
        
        print("🔧 Calculating 17 technical indicators...")
        df = calculate_features(df)
        
        print("🏷️  Creating BUY/SELL/HOLD labels...")
        df = create_labels(df)
        
        # Remove NaN values
        initial_len = len(df)
        df = df.dropna()
        print(f"📈 Training samples: {len(df)} (removed {initial_len - len(df)} incomplete rows)")
        
        if len(df) < 50:
            raise Exception(f"Not enough clean data! Only {len(df)} samples after cleaning")
        
        # Features list
        features = [
            'rsi', 'macd', 'macd_signal', 'macd_diff',
            'sma_20', 'sma_50', 'ema_12',
            'bb_high', 'bb_low', 'bb_mid',
            'price_change', 'price_change_3d', 'price_change_5d',
            'volume_change', 'volatility',
            'price_sma20_diff', 'price_sma50_diff'
        ]
        
        X = df[features]
        y = df['signal']
        
        # Check for infinity or NaN in features
        if X.isnull().any().any():
            print("⚠️  Warning: Found NaN values in features, filling with 0")
            X = X.fillna(0)
        
        if np.isinf(X.values).any():
            print("⚠️  Warning: Found infinity values in features, replacing with 0")
            X = X.replace([np.inf, -np.inf], 0)
        
        # Split data (80% train, 20% test)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Train Random Forest
        print("🤖 Training Random Forest with 100 trees...")
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            random_state=42,
            n_jobs=-1
        )
        
        model.fit(X_train, y_train)
        
        # Evaluate
        train_score = model.score(X_train, y_train)
        test_score = model.score(X_test, y_test)
        
        print(f"\n✅ MODEL TRAINED SUCCESSFULLY!")
        print(f"📊 Training Accuracy: {train_score * 100:.2f}%")
        print(f"📊 Testing Accuracy: {test_score * 100:.2f}%")
        
        # Signal distribution
        signal_counts = y.value_counts()
        print(f"\n📈 Signal Distribution:")
        print(f"   HOLD: {signal_counts.get(0, 0)} samples ({signal_counts.get(0, 0)/len(y)*100:.1f}%)")
        print(f"   BUY:  {signal_counts.get(1, 0)} samples ({signal_counts.get(1, 0)/len(y)*100:.1f}%)")
        print(f"   SELL: {signal_counts.get(2, 0)} samples ({signal_counts.get(2, 0)/len(y)*100:.1f}%)")
        
        # Save model
        joblib.dump(model, f'{symbol}_model.pkl')
        joblib.dump(features, f'{symbol}_features.pkl')
        
        print(f"\n💾 Saved: {symbol}_model.pkl")
        print(f"💾 Saved: {symbol}_features.pkl")
        
        return True
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        return False

if __name__ == '__main__':
    # ⚠️ REPLACE THIS WITH YOUR ACTUAL TWELVE DATA API KEY!
    API_KEY = 'c6098ddd25b44505a8a4b380c752aa05'

    
    # US stocks are ALWAYS FREE on Twelve Data
    # These will work 100% guaranteed
    stocks = [
        ('AAPL', 'NASDAQ'),    # Apple
        ('MSFT', 'NASDAQ'),    # Microsoft  
        ('GOOGL', 'NASDAQ'),   # Google
    ]
    
    # If you want to try Indian stocks (may need paid plan):
    # stocks = [
    #     ('INFY', 'NSE'),
    #     ('WIPRO', 'NSE'),
    #     ('HCLTECH', 'NSE'),
    # ]
    
    success_count = 0
    total = len(stocks)
    
    for symbol, exchange in stocks:
        if train_model(symbol, API_KEY, exchange):
            success_count += 1
    
    print("\n" + "="*60)
    print(f"🎉 TRAINING COMPLETE: {success_count}/{total} models trained successfully!")
    print("="*60)
    
    if success_count == 0:
        print("\n⚠️  WARNING: No models were trained!")
        print("Please check:")
        print("1. Your API key is correct")
        print("2. You have internet connection")
        print("3. Twelve Data API is responding")


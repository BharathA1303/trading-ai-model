from flask import Flask, request, jsonify
import pandas as pd
import numpy as np
import joblib
import requests
from ta.momentum import RSIIndicator
from ta.trend import MACD, SMAIndicator
from ta.volatility import BollingerBands
import os

app = Flask(__name__)

TWELVE_DATA_KEY = os.getenv('TWELVE_DATA_KEY', '')

def fetch_latest_data(symbol, api_key):
    """Fetch latest 100 days"""
    url = f"https://api.twelvedata.com/time_series?symbol={symbol}&interval=1day&outputsize=100&apikey={api_key}&exchange=NSE"
    
    response = requests.get(url)
    data = response.json()
    
    if 'values' not in data:
        return None
    
    df = pd.DataFrame(data['values'])
    df['datetime'] = pd.to_datetime(df['datetime'])
    df = df.sort_values('datetime')
    
    for col in ['open', 'high', 'low', 'close', 'volume']:
        df[col] = pd.to_numeric(df[col])
    
    return df

def calculate_features(df):
    """Same indicators as training"""
    rsi = RSIIndicator(close=df['close'], window=14)
    df['rsi'] = rsi.rsi()
    
    macd = MACD(close=df['close'])
    df['macd'] = macd.macd()
    df['macd_signal'] = macd.macd_signal()
    df['macd_diff'] = macd.macd_diff()
    
    df['sma_20'] = SMAIndicator(close=df['close'], window=20).sma_indicator()
    df['sma_50'] = SMAIndicator(close=df['close'], window=50).sma_indicator()
    df['ema_12'] = df['close'].ewm(span=12).mean()
    
    bb = BollingerBands(close=df['close'], window=20)
    df['bb_high'] = bb.bollinger_hband()
    df['bb_low'] = bb.bollinger_lband()
    df['bb_mid'] = bb.bollinger_mavg()
    
    df['price_change'] = df['close'].pct_change()
    df['price_change_3d'] = df['close'].pct_change(periods=3)
    df['price_change_5d'] = df['close'].pct_change(periods=5)
    
    df['volume_change'] = df['volume'].pct_change()
    df['volume_sma'] = df['volume'].rolling(window=20).mean()
    
    df['volatility'] = df['close'].rolling(window=20).std()
    
    df['price_sma20_diff'] = (df['close'] - df['sma_20']) / df['sma_20']
    df['price_sma50_diff'] = (df['close'] - df['sma_50']) / df['sma_50']
    
    return df

@app.route('/')
def home():
    return jsonify({
        'status': 'online',
        'service': 'Trading AI Model API',
        'version': '1.0',
        'available_stocks': ['INFY', 'RELIANCE', 'TCS']
    })

@app.route('/predict', methods=['POST'])
def predict():
    """
    Make prediction
    POST: {"symbol": "INFY"}
    """
    try:
        data = request.get_json()
        symbol = data.get('symbol', 'INFY').upper()
        
        # Fetch data
        df = fetch_latest_data(symbol, TWELVE_DATA_KEY)
        
        if df is None:
            return jsonify({'error': 'Failed to fetch data'}), 400
        
        # Calculate features
        df = calculate_features(df)
        df = df.dropna()
        
        # Load model
        try:
            model = joblib.load(f'{symbol}_model.pkl')
            features = joblib.load(f'{symbol}_features.pkl')
        except:
            return jsonify({'error': f'Model not found for {symbol}'}), 404
        
        # Get latest data
        latest = df.iloc[-1]
        
        X = latest[features].values.reshape(1, -1)
        
        # Predict
        signal_num = model.predict(X)[0]
        probabilities = model.predict_proba(X)[0]
        
        signal_map = {0: 'HOLD', 1: 'BUY', 2: 'SELL'}
        signal = signal_map[signal_num]
        confidence = max(probabilities) * 100
        
        return jsonify({
            'symbol': symbol,
            'signal': signal,
            'confidence': round(confidence, 2),
            'current_price': round(float(latest['close']), 2),
            'rsi': round(float(latest['rsi']), 2),
            'macd': round(float(latest['macd']), 2),
            'volatility': round(float(latest['volatility']), 2),
            'sma_20': round(float(latest['sma_20']), 2),
            'sma_50': round(float(latest['sma_50']), 2),
            'probabilities': {
                'hold': round(float(probabilities[0]) * 100, 2),
                'buy': round(float(probabilities[1]) * 100, 2),
                'sell': round(float(probabilities[2]) * 100, 2)
            },
            'timestamp': str(latest['datetime'])
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health')
def health():
    return jsonify({'status': 'healthy'})

if __name__ == '__main__':
    port = int(os.getenv('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
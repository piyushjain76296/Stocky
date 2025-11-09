"""
Live Stock Data Fetcher
Fetches real-time stock data from Yahoo Finance and NSE/BSE
"""

import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
import requests
from bs4 import BeautifulSoup
import json

class LiveStockData:
    def __init__(self):
        self.nse_symbols_cache = {}
        
    def get_stock_data(self, symbol, period='1y', interval='1d'):
        """
        Fetch live stock data from Yahoo Finance
        
        Args:
            symbol: Stock symbol (e.g., 'RELIANCE.NS', 'TCS.NS', 'AAPL')
            period: Data period ('1mo', '3mo', '6mo', '1y', '2y', '5y', 'max')
            interval: Data interval ('1d', '1h', '5m', '15m')
            
        Returns:
            DataFrame with OHLCV data
        """
        try:
            # Download data
            stock = yf.Ticker(symbol)
            df = stock.history(period=period, interval=interval)
            
            # Reset index to get date as column
            df = df.reset_index()
            
            # Rename columns to match our format
            df.columns = [col.lower() for col in df.columns]
            
            # Select relevant columns
            if 'date' not in df.columns and 'datetime' in df.columns:
                df.rename(columns={'datetime': 'date'}, inplace=True)
            
            df = df[['date', 'open', 'high', 'low', 'close', 'volume']]
            
            # Convert date to string format
            df['date'] = pd.to_datetime(df['date']).dt.strftime('%Y-%m-%d')
            
            return df
            
        except Exception as e:
            print(f"Error fetching data for {symbol}: {e}")
            return None
    
    def get_current_price(self, symbol):
        """
        Get current/latest stock price
        
        Args:
            symbol: Stock symbol
            
        Returns:
            Dictionary with current price info
        """
        try:
            stock = yf.Ticker(symbol)
            info = stock.info
            
            # Get fast info for latest price
            current_data = stock.history(period='1d', interval='1m')
            
            if len(current_data) > 0:
                latest = current_data.iloc[-1]
                
                return {
                    'symbol': symbol,
                    'current_price': float(latest['Close']),
                    'open': float(latest['Open']),
                    'high': float(latest['High']),
                    'low': float(latest['Low']),
                    'volume': int(latest['Volume']),
                    'timestamp': latest.name.strftime('%Y-%m-%d %H:%M:%S'),
                    'company_name': info.get('longName', symbol),
                    'currency': info.get('currency', 'INR'),
                    'previous_close': info.get('previousClose', 0),
                    'change': float(latest['Close'] - info.get('previousClose', latest['Close'])),
                    'change_percent': float((latest['Close'] - info.get('previousClose', latest['Close'])) / info.get('previousClose', latest['Close']) * 100) if info.get('previousClose') else 0
                }
            else:
                return None
                
        except Exception as e:
            print(f"Error getting current price for {symbol}: {e}")
            return None
    
    def search_stock(self, query):
        """
        Search for stock symbols
        
        Args:
            query: Search query (company name or symbol)
            
        Returns:
            List of matching stocks
        """
        try:
            # Common Indian stocks
            indian_stocks = {
                'RELIANCE': 'RELIANCE.NS',
                'TCS': 'TCS.NS',
                'INFY': 'INFY.NS',
                'HDFCBANK': 'HDFCBANK.NS',
                'ICICIBANK': 'ICICIBANK.NS',
                'HINDUNILVR': 'HINDUNILVR.NS',
                'ITC': 'ITC.NS',
                'SBIN': 'SBIN.NS',
                'BHARTIARTL': 'BHARTIARTL.NS',
                'KOTAKBANK': 'KOTAKBANK.NS',
                'LT': 'LT.NS',
                'AXISBANK': 'AXISBANK.NS',
                'BAJFINANCE': 'BAJFINANCE.NS',
                'MARUTI': 'MARUTI.NS',
                'TITAN': 'TITAN.NS',
                'WIPRO': 'WIPRO.NS',
                'TATAMOTORS': 'TATAMOTORS.NS',
                'TATASTEEL': 'TATASTEEL.NS',
                'SUNPHARMA': 'SUNPHARMA.NS',
                'ADANIPORTS': 'ADANIPORTS.NS',
                'ABCAPITAL': 'ABCAPITAL.NS'
            }
            
            query_upper = query.upper()
            results = []
            
            # Search in Indian stocks
            for name, symbol in indian_stocks.items():
                if query_upper in name:
                    stock = yf.Ticker(symbol)
                    try:
                        info = stock.info
                        results.append({
                            'symbol': symbol,
                            'name': info.get('longName', name),
                            'exchange': 'NSE'
                        })
                    except:
                        results.append({
                            'symbol': symbol,
                            'name': name,
                            'exchange': 'NSE'
                        })
            
            # If exact symbol match, add it
            if query_upper in indian_stocks:
                return results[:10]
            
            # Try as direct symbol
            try:
                test_symbol = query_upper + '.NS'
                stock = yf.Ticker(test_symbol)
                info = stock.info
                if 'longName' in info:
                    results.insert(0, {
                        'symbol': test_symbol,
                        'name': info['longName'],
                        'exchange': 'NSE'
                    })
            except:
                pass
            
            return results[:10]
            
        except Exception as e:
            print(f"Error searching stocks: {e}")
            return []
    
    def get_stock_info(self, symbol):
        """
        Get detailed stock information
        
        Args:
            symbol: Stock symbol
            
        Returns:
            Dictionary with stock info
        """
        try:
            stock = yf.Ticker(symbol)
            info = stock.info
            
            return {
                'symbol': symbol,
                'name': info.get('longName', symbol),
                'sector': info.get('sector', 'N/A'),
                'industry': info.get('industry', 'N/A'),
                'market_cap': info.get('marketCap', 0),
                'pe_ratio': info.get('trailingPE', 0),
                'dividend_yield': info.get('dividendYield', 0),
                'fifty_two_week_high': info.get('fiftyTwoWeekHigh', 0),
                'fifty_two_week_low': info.get('fiftyTwoWeekLow', 0),
                'average_volume': info.get('averageVolume', 0),
                'description': info.get('longBusinessSummary', 'N/A')
            }
            
        except Exception as e:
            print(f"Error getting stock info: {e}")
            return None
    
    # def get_trending_stocks(self):
    #     """
    #     Get list of trending/popular stocks
        
    #     Returns:
    #         List of trending stocks
    #     """
    #     # Top Indian stocks
    #     trending = [
    #         'RELIANCE.NS', 'TCS.NS', 'HDFCBANK.NS', 'INFY.NS',
    #         'ICICIBANK.NS', 'HINDUNILVR.NS', 'ITC.NS', 'SBIN.NS',
    #         'BHARTIARTL.NS', 'KOTAKBANK.NS'
    #     ]
        
    #     results = []
    #     for symbol in trending:
    #         price_data = self.get_current_price(symbol)
    #         if price_data:
    #             results.append(price_data)
        
    #     return results
    
    def get_trending_stocks(self):
        """Get list of trending/popular stocks using historical data"""
        # Top Indian stocks
        trending_symbols = [
            'RELIANCE.NS', 'TCS.NS', 'HDFCBANK.NS', 'INFY.NS', 'ICICIBANK.NS'
        ]
        
        results = []
        for symbol in trending_symbols:
            try:
                # Use historical data instead of real-time
                stock = yf.Ticker(symbol)
                hist = stock.history(period='2d')
                
                if len(hist) >= 2:
                    current = hist.iloc[-1]
                    previous = hist.iloc[-2]
                    
                    change = current['Close'] - previous['Close']
                    change_pct = (change / previous['Close']) * 100
                    
                    results.append({
                        'symbol': symbol,
                        'company_name': symbol.replace('.NS', ''),
                        'current_price': float(current['Close']),
                        'change': float(change),
                        'change_percent': float(change_pct),
                        'volume': int(current['Volume']),
                        'timestamp': current.name.strftime('%Y-%m-%d %H:%M:%S')
                    })
                    
                    # Small delay to avoid rate limiting
                    time.sleep(0.5)
            except Exception as e:
                print(f"Error fetching {symbol}: {e}")
                continue
        
        return results
    
    def validate_symbol(self, symbol):
        """
        Check if a stock symbol is valid
        
        Args:
            symbol: Stock symbol to validate
            
        Returns:
            Boolean indicating if symbol is valid
        """
        try:
            stock = yf.Ticker(symbol)
            info = stock.info
            return 'regularMarketPrice' in info or 'currentPrice' in info
        except:
            return False

# Utility functions
def format_indian_number(num):
    """Format number in Indian style (lakhs, crores)"""
    if num >= 10000000:  # 1 crore
        return f"₹{num/10000000:.2f} Cr"
    elif num >= 100000:  # 1 lakh
        return f"₹{num/100000:.2f} L"
    else:
        return f"₹{num:,.2f}"

def get_market_status():
    """
    Check if market is open
    
    Returns:
        Dictionary with market status
    """
    now = datetime.now()
    
    # NSE timing: 9:15 AM to 3:30 PM IST, Mon-Fri
    market_open = now.replace(hour=9, minute=15, second=0)
    market_close = now.replace(hour=15, minute=30, second=0)
    
    is_open = (
        now.weekday() < 5 and  # Monday to Friday
        market_open <= now <= market_close
    )
    
    return {
        'is_open': is_open,
        'status': 'OPEN' if is_open else 'CLOSED',
        'next_open': market_open if not is_open else None,
        'next_close': market_close if is_open else None
    }

# Example usage
if __name__ == "__main__":
    fetcher = LiveStockData()
    
    # Get live data
    print("Fetching RELIANCE.NS data...")
    df = fetcher.get_stock_data('RELIANCE.NS', period='3mo')
    if df is not None:
        print(f"Fetched {len(df)} records")
        print(df.tail())
    
    # Get current price
    print("\nGetting current price...")
    current = fetcher.get_current_price('RELIANCE.NS')
    if current:
        print(f"Current Price: ₹{current['current_price']:.2f}")
        print(f"Change: {current['change']:.2f} ({current['change_percent']:.2f}%)")
    
    # Search stocks
    print("\nSearching for 'TATA'...")
    results = fetcher.search_stock('TATA')
    for stock in results:
        print(f"  {stock['symbol']}: {stock['name']}")
    
    # Market status
    print("\nMarket Status:")
    status = get_market_status()
    print(f"  Status: {status['status']}")
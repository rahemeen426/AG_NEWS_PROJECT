import datetime
import random
import pandas as pd

try:
    import yfinance as yf  # type: ignore
    HAS_YFINANCE = True
except ImportError:
    HAS_YFINANCE = False


class DataAgent:
    def __init__(self, tickers=None, start_date=None, end_date=None):
        self.tickers = tickers if tickers else ['AAPL']
        self.start_date = start_date if start_date else '2023-01-01'
        today = datetime.datetime.today().strftime('%Y-%m-%d')
        self.end_date = end_date if end_date else today

    def fetch_stock_data(self, ticker):
        print(f"[{self.__class__.__name__}] Fetching data for {ticker}...")

        if not HAS_YFINANCE:
            print(f"[{self.__class__.__name__}] yfinance is missing.")
            return pd.DataFrame()

        stock_data = yf.download(
            ticker, start=self.start_date, end=self.end_date
        )

        if isinstance(stock_data.columns, pd.MultiIndex):
            # Ensure flat index if returning multiindex
            stock_data.columns = stock_data.columns.droplevel(1)

        # Calculate daily return and movement
        stock_data['Daily_Return'] = stock_data['Close'].pct_change()
        # 1 for up, 0 for down
        stock_data['Movement'] = (stock_data['Daily_Return'] > 0).astype(int)
        stock_data = stock_data.dropna()
        stock_data.reset_index(inplace=True)
        return stock_data

    def load_news_data(self, file_path=None):
        print(f"[{self.__class__.__name__}] Loading news data...")
        if file_path:
            try:
                df = pd.read_csv(file_path)
                return df
            except Exception:
                msg = f"Could not load {file_path}, generating synthetic."
                print(f"[{self.__class__.__name__}] {msg}")

        # Generator for realistic looking synthetic news
        headlines_positive = [
            "Apple reports record breaking quarter",
            "Tesla deliveries smash estimates",
            "New iPhone receives rave reviews",
            "Market rallies on strong tech earnings",
            "Company XYZ to acquire competitor in major deal",
            "CEO announces revolutionary new product line",
            "Profits surge amid cost cutting measures",
            "Stock hits all time high after analyst upgrade"
        ]
        headlines_negative = [
            "Company faces massive lawsuit",
            "Earnings miss expectations, stock plunges",
            "Supply chain issues disrupt production again",
            "CEO resigns abruptly amid scandal",
            "Inflation fears drive market selloff",
            "Sales decline in key overseas markets",
            "Analyst downgrades stock citing poor guidance",
            "Regulatory probe launched into company practices"
        ]
        headlines_neutral = [
            "Company holds annual shareholder meeting",
            "New CFO appointed",
            "Market remains flat ahead of Fed decision",
            "Tech sector performances mixed today",
            "Quarterly results meet expectations",
            "Company signs standard lease for new office space",
            "Dividend payout announced",
            "Nothing major to report for the day"
        ]

        # Generate random dates within the range
        start = datetime.datetime.strptime(self.start_date, '%Y-%m-%d')
        end = datetime.datetime.strptime(self.end_date, '%Y-%m-%d')

        data = []
        for _ in range(500):
            days_diff = (end - start).days
            random_date = start + datetime.timedelta(
                days=random.randint(0, days_diff)
            )
            category = random.choice(['positive', 'negative', 'neutral'])
            if category == 'positive':
                headline = random.choice(headlines_positive)
            elif category == 'negative':
                headline = random.choice(headlines_negative)
            else:
                headline = random.choice(headlines_neutral)

            data.append({
                'Date': random_date.strftime('%Y-%m-%d'),
                'Headline': headline,
                'Mock_Label': category  # Just for our own sanity testing
            })

        df = pd.DataFrame(data)
        df['Date'] = pd.to_datetime(df['Date']).dt.tz_localize(None)
        return df

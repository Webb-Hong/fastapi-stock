import yfinance as yf


def get_stock_data(ticker: str, start_date: str = "2015-01-01"):
    df = yf.download(ticker, start=start_date, progress=False)
    df = df[["Close"]].dropna()
    df.rename(columns={"Close": "price"}, inplace=True)
    return df

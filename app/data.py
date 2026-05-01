import yfinance as yf


def get_stock_data(ticker: str):
    df = yf.download(ticker, start="2015-01-01")
    df = df[["Close"]].dropna()
    df.rename(columns={"Close": "price"}, inplace=True)
    return df

try:
    import streamlit as st
    HAS_STREAMLIT = True
except ImportError:
    HAS_STREAMLIT = False

from data_agent import DataAgent
from nlp_agent import NLPAgent
from analysis_agent import AnalysisAgent
from dashboard_agent import DashboardAgent

# --- Streamlit Session State & Caching ---


def conditional_cache_data(func):
    if HAS_STREAMLIT:
        return st.cache_data(func)
    return func


def conditional_cache_resource(func):
    if HAS_STREAMLIT:
        return st.cache_resource(func)
    return func


@conditional_cache_data
def fetch_data(ticker):
    data_agent = DataAgent(tickers=[ticker])
    stock_df = data_agent.fetch_stock_data(ticker)
    news_df = data_agent.load_news_data()
    return stock_df, news_df


@conditional_cache_resource
def get_nlp_agent():
    return NLPAgent()


@conditional_cache_data
def process_text(_nlp_agent, news_df):
    return _nlp_agent.process_news(news_df)


@conditional_cache_data
def analyze_align(_analysis_agent, stock_df, processed_news):
    merged_df = _analysis_agent.align_data(stock_df, processed_news)
    metrics = _analysis_agent.evaluate_models(merged_df)
    return merged_df, metrics


def main():
    if not HAS_STREAMLIT:
        print("Streamlit not found. Running in CLI mode.")
        ticker = 'AAPL'
        stock_df, news_df = fetch_data(ticker)
        nlp_agent = get_nlp_agent()
        processed_news_df = process_text(nlp_agent, news_df)
        analysis_agent = AnalysisAgent()
        res = analyze_align(analysis_agent, stock_df, processed_news_df)
        merged_df, metrics = res
        print(f"Alignment complete. Metrics: {metrics}")
        return

    st.set_page_config(page_title="Financial NLP Dashboard", layout="wide")
    ticker = 'AAPL'

    with st.spinner(f"Loading data for {ticker}..."):
        stock_df, news_df = fetch_data(ticker)

    with st.spinner("Running NLP Sentiment Analysis (FinBERT + TF-IDF)..."):
        nlp_agent = get_nlp_agent()
        processed_news_df = process_text(nlp_agent, news_df)

    with st.spinner("Aligning records and computing metrics..."):
        analysis_agent = AnalysisAgent()
        res = analyze_align(analysis_agent, stock_df, processed_news_df)
        merged_df, metrics = res

    # Run dashboard
    dashboard_agent = DashboardAgent()
    dashboard_agent.run(merged_df, processed_news_df, metrics, ticker)


if __name__ == "__main__":
    main()

try:
    import streamlit as st
    HAS_STREAMLIT = True
except ImportError:
    HAS_STREAMLIT = False

try:
    import plotly.graph_objects as go  # type: ignore
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False


class DashboardAgent:
    def __init__(self):
        pass

    def run(self, merged_df, news_df, metrics, ticker):
        if not HAS_STREAMLIT:
            print(f"[{self.__class__.__name__}] Streamlit missing. Dashboard skipped.")
            return

        st.title("📈 Financial News Sentiment & Stock Movement Dashboard")
        st.markdown(f"**Target Ticker:** `{ticker}`")

        # Top Metrics
        st.header("Project Metrics Evaluation")
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("FinBERT Model (Transformers)")
            st.json(metrics.get("FinBERT_Daily_Score", {}))

        with col2:
            st.subheader("TF-IDF Model (Heuristic)")
            st.json(metrics.get("TFIDF_Daily_Score", {}))

        st.markdown("---")

        # Stock Trends vs Sentiment
        st.header(f"{ticker} Price & Sentiment Trend")

        if HAS_PLOTLY and not merged_df.empty:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=merged_df['Date'], y=merged_df['Close'],
                name='Close Price', line=dict(color='#1f77b4')
            ))
            fig.update_layout(
                title=f"{ticker} Closing Price Over Time",
                xaxis_title="Date", yaxis_title="Price (USD)"
            )
            st.plotly_chart(fig, width="stretch")

            fig2 = go.Figure()
            fig2.add_trace(go.Bar(
                x=merged_df['Date'], y=merged_df['FinBERT_Daily_Score'],
                name='FinBERT Sentiment Score', marker_color='#2ca02c'
            ))
            fig2.update_layout(
                title="Daily Aggregated FinBERT Sentiment (-1 to 1)",
                xaxis_title="Date", yaxis_title="Average Sentiment"
            )
            st.plotly_chart(fig2, width="stretch")
        else:
            if not HAS_PLOTLY:
                st.warning("Plotly is missing. Charts cannot be displayed.")
            else:
                st.info("No data available for charts.")

        st.markdown("---")

        # Tables
        col_left, col_right = st.columns(2)
        with col_left:
            st.header("Aggregated Data Timeline")
            cols = [
                'Date', 'Close', 'Daily_Return',
                'FinBERT_Daily_Score', 'TFIDF_Daily_Score', 'News_Count'
            ]
            if not merged_df.empty and all(c in merged_df for c in cols):
                df_view = merged_df[cols].sort_values('Date', ascending=False)
                st.dataframe(df_view, width="stretch")
            else:
                st.info("Data timeline unavailable.")

        with col_right:
            st.header("Recent Processed Headlines")
            cols_news = [
                'Date', 'Headline', 'FinBERT_Sentiment',
                'FinBERT_Score', 'TFIDF_Sentiment'
            ]
            if not news_df.empty and all(c in news_df for c in cols_news):
                df_news_view = news_df[cols_news].sort_values(
                    'Date', ascending=False
                ).head(50)
                st.dataframe(df_news_view, width="stretch")
            else:
                st.info("No news headlines to display.")

import pandas as pd  # type: ignore
import numpy as np  # type: ignore

try:
    from sklearn.metrics import (  # type: ignore
        accuracy_score, precision_score, recall_score, f1_score
    )
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


class AnalysisAgent:
    def __init__(self):
        pass

    def align_data(self, stock_df, news_df):
        print(f"[{self.__class__.__name__}] Aligning stock and news data...")
        # Aggregate daily news sentiments
        news_df['Date'] = pd.to_datetime(news_df['Date']).dt.\
            tz_localize(None).dt.normalize()
        stock_df['Date'] = pd.to_datetime(stock_df['Date']).dt.\
            tz_localize(None).dt.normalize()

        daily_sentiment = news_df.groupby('Date').agg({
            'FinBERT_Score': 'mean',
            'TFIDF_Score': 'mean',
            'Headline': 'count'
        }).reset_index()
        daily_sentiment.columns = [
            'Date', 'FinBERT_Daily_Score', 'TFIDF_Daily_Score', 'News_Count'
        ]

        # Merge exactly on Date
        # Shift movement backwards by 1 to represent "next day movement"
        stock_df['Next_Day_Movement'] = stock_df['Movement'].shift(-1)

        merged_df = pd.merge(daily_sentiment, stock_df, on='Date', how='inner')
        merged_df = merged_df.dropna(subset=['Next_Day_Movement'])

        return merged_df

    def evaluate_models(self, merged_df):
        print(f"[{self.__class__.__name__}] Evaluating predictive models...")

        if not HAS_SKLEARN:
            print(f"[{self.__class__.__name__}] sklearn not available.")
            return {}

        # Treat threshold > 0 as predicting Up movement
        y_true = merged_df['Next_Day_Movement'].astype(int)

        metrics = {}
        for model_col in ['FinBERT_Daily_Score', 'TFIDF_Daily_Score']:
            y_pred = (merged_df[model_col] > 0).astype(int)

            # Simple metrics
            if len(y_true) > 0:
                acc = accuracy_score(y_true, y_pred)
                prec = precision_score(y_true, y_pred, zero_division=0.0)
                rec = recall_score(y_true, y_pred, zero_division=0.0)
                f1 = f1_score(y_true, y_pred, zero_division=0.0)

                # Correlation between score and magnitude of return
                corr = merged_df[model_col].corr(merged_df['Daily_Return'])
            else:
                acc = prec = rec = f1 = corr = 0.0

            metrics[model_col] = {
                'Accuracy': round(acc, 3),
                'Precision': round(prec, 3),
                'Recall': round(rec, 3),
                'F1 Score': round(f1, 3),
                'Pearson Corr': round(corr, 3) if not np.isnan(corr) else 0.0
            }

        return metrics

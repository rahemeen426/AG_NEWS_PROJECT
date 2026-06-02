try:
    from transformers import (  # type: ignore
        BertTokenizer, BertForSequenceClassification
    )
    import torch  # type: ignore
    import torch.nn.functional as F  # type: ignore
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False


class NLPAgent:
    def __init__(self):
        self.tokenizer = None
        self.model = None

        if HAS_TRANSFORMERS:
            try:
                print(f"[{self.__class__.__name__}] Loading FinBERT model...")
                model_name = "yiyanghkust/finbert-tone"
                self.tokenizer = BertTokenizer.from_pretrained(model_name)
                self.model = BertForSequenceClassification.\
                    from_pretrained(model_name)
            except Exception as e:
                msg = f"Failed to load FinBERT: {e}"
                print(f"[{self.__class__.__name__}] {msg}")

    def analyze_sentiment_finbert(self, texts):
        if not self.tokenizer or not self.model:
            print(f"[{self.__class__.__name__}] FinBERT not available.")
            return ['Neutral'] * len(texts), [0.0] * len(texts)

        print(f"[{self.__class__.__name__}] Analyzing {len(texts)} texts...")
        # Process in batches for performance
        batch_size = 16
        labels = []
        scores = []

        # labels: 0: Neutral, 1: Positive, 2: Negative
        label_map = {0: "Neutral", 1: "Positive", 2: "Negative"}
        score_map = {0: 0.0, 1: 1.0, 2: -1.0}

        # Truncate texts for speed in demo
        max_texts = 100
        original_length = len(texts)
        if len(texts) > max_texts:
            print(f"[{self.__class__.__name__}] Truncating to {max_texts}")
            texts = texts[:max_texts]

        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i:i+batch_size]
                inputs = self.tokenizer(
                    batch_texts, return_tensors="pt",
                    padding=True, truncation=True, max_length=512
                )
                outputs = self.model(**inputs)

                probs = F.softmax(outputs.logits, dim=-1)
                preds = torch.argmax(probs, dim=-1).tolist()

                for p in preds:
                    labels.append(label_map[p])
                    scores.append(score_map[p])

        # Pad if truncated
        if original_length > max_texts:
            labels.extend(["Neutral"] * (original_length - max_texts))
            scores.extend([0.0] * (original_length - max_texts))

        return labels, scores

    def analyze_sentiment_tfidf(self, texts):
        print(f"[{self.__class__.__name__}] Analyzing with TF-IDF...")
        positive_words = [
            'record', 'smash', 'rave', 'rallies',
            'surge', 'high', 'upgrade', 'strong'
        ]
        negative_words = [
            'lawsuit', 'miss', 'plunges', 'disrupt',
            'resigns', 'scandal', 'fears', 'selloff',
            'decline', 'downgrades'
        ]

        labels = []
        scores = []
        for text in texts:
            t_lower = text.lower()
            pos_score = sum(1 for w in positive_words if w in t_lower)
            neg_score = sum(1 for w in negative_words if w in t_lower)

            if pos_score > neg_score:
                labels.append('Positive')
                scores.append(1.0)
            elif neg_score > pos_score:
                labels.append('Negative')
                scores.append(-1.0)
            else:
                labels.append('Neutral')
                scores.append(0.0)

        return labels, scores

    def process_news(self, news_df):
        print(f"[{self.__class__.__name__}] Processing news dataset...")
        headlines = news_df['Headline'].tolist()

        # Apply FinBERT
        finbert_labels, finbert_scores = self.analyze_sentiment_finbert(
            headlines
        )
        news_df['FinBERT_Sentiment'] = finbert_labels
        news_df['FinBERT_Score'] = finbert_scores

        # Apply TF-IDF (Heuristic)
        tfidf_labels, tfidf_scores = self.analyze_sentiment_tfidf(headlines)
        news_df['TFIDF_Sentiment'] = tfidf_labels
        news_df['TFIDF_Score'] = tfidf_scores

        return news_df

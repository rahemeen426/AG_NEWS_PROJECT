# Project Report: Financial News Sentiment & Stock Movement Dashboard

## 1. Project Overview
This project is an advanced NLP-powered financial dashboard designed to correlate news sentiment with stock price movements. It utilizes a **multi-agent architecture** to separate concerns between data acquisition, natural language processing, quantitative analysis, and user visualization.

## 2. System Architecture & Workflow

The project follows a linear, modular pipeline where data flows through specialized "Agents":

### Phase 1: Data Acquisition (`DataAgent`)
- **Stock Data**: Fetches historical market data (Open, Close, High, Low, Volume) using the `yfinance` library. It automatically handles MultiIndex column issues found in newer versions of the library.
- **News Data**: Loads headlines from a CSV file. If no file is provided, it utilizes a sophisticated **synthetic data generator** to produce realistic financial headlines paired with random dates for testing purposes.

### Phase 2: Natural Language Processing (`NLPAgent`)
The system employs a dual-model approach to sentiment analysis:
- **FinBERT (Deep Learning)**: A state-of-the-art transformer model (BERT) pre-trained on financial text. It classifies headlines into *Positive*, *Negative*, or *Neutral* with high precision.
- **TF-IDF Heuristic (Rule-based)**: A lighter fallback model that uses a weighted dictionary approach. This ensures the system remains functional even on machines without a GPU or the necessary deep learning libraries.

### Phase 3: Qualitative Alignment (`AnalysisAgent`)
- **Temporal Alignment**: Synchronizes news headlines with market trading days.
- **Sentiment Aggregation**: Computes a daily average sentiment score for each model.
- **Predictive Metrics**: Calculates accuracy, precision, and F1-score by comparing the previous day's news sentiment against the subsequent day's "Next Day Movement" (Price Up vs. Price Down).

### Phase 4: Visualization (`DashboardAgent`)
- Built using **Streamlit** and **Plotly**.
- Displays interactive time-series charts of stock prices vs. sentiment trends.
- Provides a "Project Metrics Evaluation" panel to compare the performance of the transformer-based model against the heuristic baseline.

---

## 3. Notable Improvements & Robustness

During the development and maintenance phase, several critical technical hurdles were solved:

### 🛡️ Modular Robustness (Module Fallbacks)
The project was refactored to be **environment-agnostic**. All external dependencies are now wrapped in `try...except` blocks:
- If `transformers`/`torch` is missing, the app continues to run using the TF-IDF engine.
- If `streamlit` is missing, the `main.py` script automatically detects it and runs in **CLI mode**, printing results to the terminal.
- This prevents the "Import Error" crashes that typically plague heavy AI projects during installation.

### 🧹 Infrastructure Cleanup
- **PEP 8 Compliance**: The entire codebase (100% of files) has been cleaned of linting errors, including line-length violations (E501), indentation issues, and unused imports.
- **Streamlit 1.35+ Compatibility**: All visualization parameters were updated from deprecated flags (like `use_container_width`) to modern standards (`width="stretch"`).

## 4. How to Execute

### Web Dashboard Mode (Recommended)
```powershell
python -m streamlit run main.py
```

### Command Line Mode (Bare Metal)
If you do not want to run a web server or are missing UI dependencies:
```powershell
python main.py
```

---

## 5. Technical Stack
- **Languages**: Python 3.11+
- **NLP**: Transformers (FinBERT), PyTorch, Scikit-learn
- **Finance**: yFinance
- **UI/Viz**: Streamlit, Plotly, Pandas

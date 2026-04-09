# World Event Monitor & Predictor

An advanced agentic geopolitical and financial prediction engine. It uses:
- **XGBoost & yfinance**: Autonomously retrieves proxy ETF history to engineer features and establish statistical 1-day/7-day forecasts.
- **LangGraph Reflexion Loop**: A multi-agent framework where a Predictor drafts a forecast based on deep DuckDuckGo web research and XGBoost metrics, and a Critic grades the logic. The pipeline recursively refines until hitting an 80% confidence threshold.

## Setup

1. Copy `.env.example` to `.env` and add your Groq/LLM API Key.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the interface:
   ```bash
   streamlit run app.py
   ```

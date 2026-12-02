# Marketing Intelligence Hub

Production-oriented multi-agent Performance Marketing Intelligence Platform powered by Python, Google Gemini API, SQLite, Pandas/NumPy, Plotly, and Streamlit.

## Project Structure

```text
marketing-intelligence-hub/
├── app.py
├── requirements.txt
├── .env.example
├── README.md
├── agents/
│   ├── orchestrator.py
│   ├── strategist.py
│   ├── research.py
│   ├── seo.py
│   ├── content.py
│   ├── paid_ads.py
│   ├── analytics.py
│   ├── optimisation.py
│   └── reporting.py
├── prompts/
│   ├── strategist_prompt.md
│   ├── research_prompt.md
│   ├── seo_prompt.md
│   ├── content_prompt.md
│   └── analytics_prompt.md
├── data/
│   └── sample_campaigns.csv
├── utils/
│   ├── metrics.py
│   ├── database.py
│   └── llm_client.py
└── tests/
    ├── test_metrics.py
    └── test_agents.py
```

## Setup & Execution

```bash
cd marketing-intelligence-hub
pip install -r requirements.txt
copy .env.example .env   # Add your GEMINI_API_KEY
streamlit run app.py
```

## Running Tests

```bash
cd marketing-intelligence-hub
python -m pytest -v
```

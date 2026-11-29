# CMPE 255: Exploratory Data Analysis, Data Preparation and Agentic EDA

Two parts:

| | What | Where | Video walkthrough |
|---|---|---|---|
| **Part 1** | Manual + automated EDA, cleaning, imputation, anomaly removal, clustering, feature engineering and selection, and AutoViML models on two Kaggle datasets: one **tabular** (Airbnb NYC 2019) and one **time series** (Daily Delhi Climate) | [`part1/`](part1/) | [YouTube: Part 1](https://youtu.be/PART1_VIDEO_ID) |
| **Part 2** | The same EDA done by **AI agents** instead of by hand, using the open-source [AI Data Science Team](https://github.com/business-science/ai-data-science-team) (LangGraph + OpenAI), with the agents' findings checked against Part 1 | [`part2/`](part2/) | [YouTube: Part 2](https://youtu.be/PART2_VIDEO_ID) |

All notebooks are committed **already executed**, so every output, chart and model score can be read on GitHub
without running anything.

## Repository layout

```
part1/
  01_airbnb_nyc_tabular.ipynb        tabular: Airbnb NYC 2019, predict nightly price
  02_delhi_climate_timeseries.ipynb  time series: Delhi daily climate, forecast tomorrow's temperature
  data/                              the raw Kaggle CSVs
  reports/                           Sweetviz HTML reports + AutoViz charts
  requirements.txt
part2/
  agentic_eda_ai_data_science_team.ipynb   agent-driven EDA on the same two datasets
  outputs/                                 agent-generated charts, reports, code and run log
  requirements.txt
.env.example                         OPENAI_API_KEY placeholder for Part 2 (real .env is gitignored)
```

## Headline results

**Airbnb NYC (tabular):** predict `log(1 + price)`, 80/20 split, 48,571 listings after cleaning.

| Model | RMSE (log) | MAE ($) |
|---|---|---|
| Median by borough × room type | 0.49 | 58.5 |
| Random Forest (engineered features) | 0.40 | 48.8 |
| AutoViML (engineered features) | 0.40 | 48.3 |

**Delhi climate (time series):** next-day mean temperature, trained on 2013–2016 and tested on Jan–Apr 2017.

| Model | MAE (°C) |
|---|---|
| Persistence (tomorrow = today) | 1.32 |
| AutoViML (predicting the day-over-day change) | 1.37 |
| Ridge on engineered lag features | 1.29 |

Full discussion is in each notebook's summary section and in [`part1/README.md`](part1/README.md).

## Running it

Part 1 and Part 2 use **separate** Python 3.12 environments, because AutoViML's pinned SciPy/pandas versions
conflict with LangChain.

```bash
# Part 1
python -m venv .venv && .venv/Scripts/activate          # (source .venv/bin/activate on macOS/Linux)
pip install -r part1/requirements.txt
cd part1 && jupyter lab

# Part 2
python -m venv .venv-agents && .venv-agents/Scripts/activate
pip install -r part2/requirements.txt
cp .env.example .env    # then put your OpenAI key in .env
cd part2 && jupyter lab
```

The notebooks also run on Google Colab. Upload the notebook together with its `data/` folder and
`pip install` the matching requirements file first.

## Datasets

* **Airbnb NYC 2019**: [kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data)
* **Daily Delhi Climate**: [kaggle.com/datasets/sumanthvrao/daily-climate-time-series-data](https://www.kaggle.com/datasets/sumanthvrao/daily-climate-time-series-data)

A coding agent helped write the code. Every notebook step has a written explanation of what it does and why, and
the findings and conclusions are my own reading of the outputs.

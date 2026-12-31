# COVID-19 Trend Analysis & 7-Day Forecasting

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/omkaar-sandhibigraha/covid19-analysis/blob/main/covid19_trends_and_prophet_forecast.ipynb)

Interactive global and India COVID-19 trend analysis using **Plotly** and 7-day-ahead time-series forecasting using **Facebook Prophet**.

## Key Results
- **Dataset:** `31,891` global daily records (`covid_19_clean_complete.csv`).
- **Rate Tracking:** Computed daily new cases, infection growth rate (%), recovery rate (`38.5%` global, `41.5%` India as of May 2020), and mortality rate (%).
- **7-Day Prophet Forecasting:** Trained Prophet models on Global Confirmed, Recovered, and Death series as well as India Confirmed Cases, achieving an **India Confirmed Cases 7-day holdout RMSE = 18,212**.

## Visualizations & Pipeline
1. **Global & Regional Dashboards:** Interactive Plotly line charts, choropleth maps, and Top-15 country comparisons.
2. **India Deep-Dive:** Daily new cases, recovery/mortality rate trajectories, and 7-day holdout validation.
3. **Forecasting:** 7-day-ahead projections with 95% uncertainty intervals (`yhat_lower`, `yhat_upper`).

## How to Run
Developed and executed in **Google Colab** (click the **Open In Colab** badge above), or run locally:
```bash
pip install -r requirements.txt
jupyter notebook covid19_trends_and_prophet_forecast.ipynb
```
*(Place `covid_19_clean_complete.csv` in the project root before running.)*

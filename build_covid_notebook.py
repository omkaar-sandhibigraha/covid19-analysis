import json
from pathlib import Path

def md_cell(source: str):
    lines = [ln + "\n" for ln in source.strip().split("\n")]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {"cell_type": "markdown", "metadata": {}, "source": lines}

def code_cell(source: str):
    lines = [ln + "\n" for ln in source.strip().split("\n")]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }

cells = []

# Title
cells.append(md_cell("""# Project: Analyzing the Trends of COVID-19 with Python
**Objectives:**
- Accumulate and clean COVID-19 data (Global & India) using `pandas`.
- Visualize impact, infection rate, and recovery rate trends interactively using `plotly`.
- Predict COVID-19 cases **7 days (1 week) into the future** using **Facebook Prophet** (`prophet`) and visualize the forecasts interactively."""))

# Cell 1: Imports
cells.append(code_cell("""# Uncomment in Colab if prophet is not pre-installed
# !pip install -q prophet plotly

import warnings
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from prophet import Prophet
from prophet.plot import plot_plotly

warnings.filterwarnings("ignore")"""))

# Cell 2: Data Loading & Preprocessing
cells.append(code_cell("""# Load the dataset directly using pd.read_csv
df = pd.read_csv("covid_19_clean_complete.csv")

# Convert Date to datetime and sort chronologically
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values(["Date", "Country/Region"]).reset_index(drop=True)

# Handle missing values: fill missing Province/State with 'All' and numeric columns with 0
df["Province/State"] = df["Province/State"].fillna("All")
for col in ["Confirmed", "Deaths", "Recovered", "Active"]:
    df[col] = df[col].fillna(0)

print(df.shape)
print(df.isnull().sum())
df.head()"""))

# Section 1: Global Trends
cells.append(md_cell("""## 1. Global COVID-19 Impact, Infection Rate & Recovery Rate Trends"""))

cells.append(code_cell("""# Accumulate global daily totals
global_daily = (
    df.groupby("Date")[["Confirmed", "Deaths", "Recovered", "Active"]]
    .sum()
    .reset_index()
)

# Compute daily new cases, infection growth rate (%), recovery rate (%), and mortality rate (%)
global_daily["Daily_New_Cases"] = global_daily["Confirmed"].diff().fillna(0).clip(lower=0)
global_daily["Infection_Growth_Rate_%"] = (
    global_daily["Daily_New_Cases"] / global_daily["Confirmed"].shift(1).replace(0, np.nan) * 100
).fillna(0).round(2)
global_daily["Recovery_Rate_%"] = (
    global_daily["Recovered"] / global_daily["Confirmed"].replace(0, np.nan) * 100
).fillna(0).round(2)
global_daily["Mortality_Rate_%"] = (
    global_daily["Deaths"] / global_daily["Confirmed"].replace(0, np.nan) * 100
).fillna(0).round(2)

print("Latest Global Snapshot:")
print(global_daily.tail(3).to_string(index=False))

# Interactive Plotly chart: Global cumulative cases over time
fig1 = px.line(
    global_daily,
    x="Date",
    y=["Confirmed", "Active", "Recovered", "Deaths"],
    title="Global COVID-19 Cumulative Cases Over Time",
    labels={"value": "Number of Cases", "variable": "Category"},
)
fig1.update_layout(hovermode="x unified")
fig1.show()

# Interactive Plotly chart: Global Infection Growth Rate vs Recovery Rate (%)
fig2 = go.Figure()
fig2.add_trace(go.Scatter(
    x=global_daily["Date"], y=global_daily["Recovery_Rate_%"],
    mode="lines", name="Recovery Rate (%)", line=dict(color="green", width=2)
))
fig2.add_trace(go.Scatter(
    x=global_daily["Date"], y=global_daily["Mortality_Rate_%"],
    mode="lines", name="Mortality Rate (%)", line=dict(color="red", width=2)
))
fig2.add_trace(go.Scatter(
    x=global_daily["Date"], y=global_daily["Infection_Growth_Rate_%"],
    mode="lines", name="Daily Infection Growth Rate (%)", line=dict(color="orange", width=2, dash="dot")
))
fig2.update_layout(
    title="Global COVID-19 Infection Growth Rate vs Recovery & Mortality Rates (%)",
    xaxis_title="Date",
    yaxis_title="Percentage (%)",
    hovermode="x unified",
)
fig2.show()"""))

# Section 2: Country-wise & WHO Region Impact
cells.append(md_cell("""## 2. Country-wise & WHO Region Impact (Interactive Plotly Maps & Charts)"""))

cells.append(code_cell("""# Accumulate latest totals by Country/Region and WHO Region
latest_date = df["Date"].max()
latest_country = (
    df[df["Date"] == latest_date]
    .groupby(["Country/Region", "WHO Region"], as_index=False)[["Confirmed", "Deaths", "Recovered", "Active"]]
    .sum()
)

# Interactive Choropleth Map of Confirmed Cases
fig_map = px.choropleth(
    latest_country,
    locations="Country/Region",
    locationmode="country names",
    color="Confirmed",
    hover_name="Country/Region",
    hover_data=["Deaths", "Recovered", "Active"],
    color_continuous_scale="Reds",
    title=f"Global COVID-19 Confirmed Cases by Country (as of {latest_date.date()})",
)
fig_map.show()

# Top 15 Countries Bar Chart
top15 = latest_country.sort_values("Confirmed", ascending=False).head(15)
fig_top15 = px.bar(
    top15,
    x="Country/Region",
    y=["Confirmed", "Recovered", "Deaths"],
    barmode="group",
    title="Top 15 Most Affected Countries (Confirmed, Recovered, Deaths)",
)
fig_top15.show()

# WHO Region breakdown
who_summary = latest_country.groupby("WHO Region", as_index=False)[["Confirmed", "Deaths", "Recovered", "Active"]].sum()
fig_who = px.bar(
    who_summary.sort_values("Confirmed", ascending=False),
    x="WHO Region",
    y="Confirmed",
    color="Deaths",
    title="COVID-19 Confirmed Cases & Deaths by WHO Region",
)
fig_who.show()"""))

# Section 3: India Trend Analysis
cells.append(md_cell("""## 3. India COVID-19 Trend Analysis (Infection & Recovery Rates)"""))

cells.append(code_cell("""# Filter and accumulate daily COVID-19 data for India
india_daily = (
    df[df["Country/Region"] == "India"]
    .groupby("Date")[["Confirmed", "Deaths", "Recovered", "Active"]]
    .sum()
    .reset_index()
)

india_daily["Daily_New_Cases"] = india_daily["Confirmed"].diff().fillna(0).clip(lower=0)
india_daily["Recovery_Rate_%"] = (
    india_daily["Recovered"] / india_daily["Confirmed"].replace(0, np.nan) * 100
).fillna(0).round(2)
india_daily["Mortality_Rate_%"] = (
    india_daily["Deaths"] / india_daily["Confirmed"].replace(0, np.nan) * 100
).fillna(0).round(2)

print("Latest India Snapshot:")
print(india_daily.tail(3).to_string(index=False))

# Interactive Plotly chart for India cumulative trends
fig_india = px.line(
    india_daily,
    x="Date",
    y=["Confirmed", "Active", "Recovered", "Deaths"],
    title="India COVID-19 Cases Trend Over Time",
    labels={"value": "Number of Cases", "variable": "Category"},
)
fig_india.update_layout(hovermode="x unified")
fig_india.show()

# Interactive Plotly chart for India daily new cases & recovery rate
fig_india_rate = go.Figure()
fig_india_rate.add_trace(go.Bar(
    x=india_daily["Date"], y=india_daily["Daily_New_Cases"],
    name="Daily New Cases", marker_color="steelblue", opacity=0.6
))
fig_india_rate.add_trace(go.Scatter(
    x=india_daily["Date"], y=india_daily["Recovery_Rate_%"],
    name="Recovery Rate (%)", yaxis="y2", line=dict(color="green", width=2.5)
))
fig_india_rate.update_layout(
    title="India: Daily New Cases vs Recovery Rate (%)",
    xaxis_title="Date",
    yaxis=dict(title="Daily New Cases"),
    yaxis2=dict(title="Recovery Rate (%)", overlaying="y", side="right"),
    hovermode="x unified",
)
fig_india_rate.show()"""))

# Section 4: Facebook Prophet 7-Day (1-Week) Forecasting & Plotly Visualization
cells.append(md_cell("""## 4. 7-Day (1-Week) Future Forecasting with Facebook Prophet & Plotly"""))

cells.append(code_cell("""def forecast_with_prophet(ts_df: pd.DataFrame, col: str, title: str, days_ahead: int = 7):
    \"\"\"Fit a Facebook Prophet model on (Date, col) and visualize the 7-day future forecast with Plotly.\"\"\"
    prophet_df = ts_df[["Date", col]].rename(columns={"Date": "ds", col: "y"})

    # Validate on last 7 days to report RMSE
    train_df = prophet_df.iloc[:-days_ahead]
    test_df = prophet_df.iloc[-days_ahead:]
    val_model = Prophet(interval_width=0.95, daily_seasonality=False, yearly_seasonality=False)
    val_model.fit(train_df)
    val_future = val_model.make_future_dataframe(periods=days_ahead)
    val_pred = val_model.predict(val_future).tail(days_ahead)
    rmse = np.sqrt(np.mean((val_pred["yhat"].values - test_df["y"].values) ** 2))
    print(f"[{title}] Holdout Last {days_ahead} Days RMSE: {rmse:,.2f}")

    # Fit on full history and forecast 7 days ahead
    model = Prophet(interval_width=0.95, daily_seasonality=False, yearly_seasonality=False)
    model.fit(prophet_df)
    future = model.make_future_dataframe(periods=days_ahead)
    forecast = model.predict(future)

    # Display next 7 days predicted values
    next_week = forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(days_ahead).copy()
    next_week[["yhat", "yhat_lower", "yhat_upper"]] = next_week[["yhat", "yhat_lower", "yhat_upper"]].round(0)
    print(f"\\n{title} — Next {days_ahead} Days Forecast:")
    print(next_week.to_string(index=False))

    # Interactive Plotly visualization combining Prophet forecast + uncertainty interval
    fig = plot_plotly(model, forecast)
    fig.update_layout(title=f"{title} (Next {days_ahead} Days Prophet Forecast)", xaxis_title="Date", yaxis_title=col)
    fig.show()
    return next_week

# 1) Global 7-day forecasts for Confirmed, Recovered, and Deaths
global_conf_fc = forecast_with_prophet(global_daily, "Confirmed", "Global Confirmed Cases", days_ahead=7)
global_rec_fc = forecast_with_prophet(global_daily, "Recovered", "Global Recovered Cases", days_ahead=7)
global_death_fc = forecast_with_prophet(global_daily, "Deaths", "Global Death Cases", days_ahead=7)

# 2) India 7-day forecast for Confirmed Cases
india_conf_fc = forecast_with_prophet(india_daily, "Confirmed", "India Confirmed Cases", days_ahead=7)"""))

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.10.0",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out_path = Path("/Users/omkaarsandhibigraha/Documents/Omkaar/AI DS Course IIT Roorkee/Assignments/Capstone Projects/3 - covid19/covid19_trends_and_prophet_forecast.ipynb")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=2)

print(f"Successfully wrote {out_path} with {len(cells)} cells.")

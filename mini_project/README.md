https://myaiportfolio44111075-domfkpivwbvdohatsyeity.streamlit.app/
# Ride-Hailing Trip Analyzer

## Project Overview
A data analytics dashboard built using Python, Streamlit, and Pandas to analyze ride-hailing trip data and generate AI-powered operational insights using Groq API.

## Technologies Used
- Python
- Streamlit
- Pandas
- Groq API
- Plotly

## Project Features
- Upload CSV trip data
- Validate and clean trip records
- Analyze trips by hour and pickup zone
- Calculate average fare and distance
- Analyze cancellation rates and customer ratings
- Detect and exclude fare-per-kilometre outliers
- Interactive dashboard with charts and heatmap
- Generate AI Operations Brief using Groq
- Ask follow-up questions based on calculated data
- Download AI report in Markdown format

## Dataset
- File: `data/trips.csv`
- Minimum requirement: 300 trip records
- Required columns: `trip_id`, `pickup_zone`, `drop_zone`, `start_time`, `distance_km`, `fare`, `rating`, `cancelled`

## Installation

Install the required packages:

```bash
pip install -r requirements.txt
```

## API Key Setup

Create `.streamlit/secrets.toml` and add:

```toml
GROQ_API_KEY = "your_groq_api_key"
```

Never upload your actual API key to GitHub.

## Run the Application

```bash
python -m streamlit run app.py
```

## Responsible AI
Pandas performs all numerical calculations. Groq AI receives only aggregated analytical results and provides operational recommendations. Individual trip records and the complete CSV are not sent to the AI model.

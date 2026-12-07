
import os
from io import BytesIO
from datetime import datetime

import pandas as pd
import streamlit as st
from groq import Groq


# ---------------------------------------------------------------------
# Page configuration and constants
# ---------------------------------------------------------------------

st.set_page_config(
    page_title="Ride-Hailing Trip Analyzer",
    page_icon="🚕",
    layout="wide",
)

st.title("🚕 Ride-Hailing Trip Analyzer")
st.caption(
    "Analyze demand peaks, fare patterns, cancellations, and rider ratings "
    "using Pandas and Groq AI."
)

MODEL_NAME = "openai/gpt-oss-20b"

REQUIRED_COLUMNS = [
    "trip_id",
    "pickup_zone",
    "drop_zone",
    "start_time",
    "distance_km",
    "fare",
    "rating",
    "cancelled",
]

LOW_RATING_THRESHOLD = 3.0


# ---------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------

def get_groq_api_key():
    """Read the API key from Streamlit secrets first, then environment."""
    try:
        key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        key = ""

    return key or os.getenv("GROQ_API_KEY", "")


def load_csv(uploaded_file):
    """Load an uploaded CSV or return a useful error message."""
    try:
        if uploaded_file is not None:
            uploaded_file.seek(0)
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_csv("data/trips.csv")

        if df.empty:
            return None, "The CSV file is empty. Please upload a file with trip records."

        return df, None

    except FileNotFoundError:
        return None, (
            "Could not find data/trips.csv. Upload a CSV file above, "
            "or place trips.csv inside the project's data folder."
        )
    except pd.errors.EmptyDataError:
        return None, "The selected CSV file is empty."
    except pd.errors.ParserError as exc:
        return None, f"Could not read the CSV format: {exc}"
    except UnicodeDecodeError:
        return None, "The CSV encoding could not be read. Save the file as UTF-8 and try again."
    except Exception as exc:
        return None, f"Unable to load the CSV file: {exc}"


def validate_and_clean(raw_df):
    """
    Validate required fields and convert data types.
    Returns a cleaned DataFrame and a list of validation messages.
    """
    messages = []
    missing_columns = [col for col in REQUIRED_COLUMNS if col not in raw_df.columns]

    if missing_columns:
        raise ValueError(
            "Missing required column(s): " + ", ".join(missing_columns)
        )

    df = raw_df[REQUIRED_COLUMNS].copy()

    # Remove completely blank rows.
    df = df.dropna(how="all")

    if df.empty:
        raise ValueError("The CSV contains no usable trip records.")

    # Clean text fields.
    for col in ["trip_id", "pickup_zone", "drop_zone", "cancelled"]:
        df[col] = df[col].astype("string").str.strip()

    # Convert numeric fields. Invalid non-empty values are rejected.
    for col in ["distance_km", "fare", "rating"]:
        original = df[col].copy()
        converted = pd.to_numeric(df[col], errors="coerce")
        invalid_mask = original.notna() & converted.isna()

        if invalid_mask.any():
            examples = original[invalid_mask].astype(str).head(3).tolist()
            raise ValueError(
                f"Column '{col}' contains non-numeric value(s), for example: "
                + ", ".join(examples)
            )
        df[col] = converted

    # Parse dates and reject invalid non-empty date values.
    original_time = df["start_time"].copy()
    parsed_time = pd.to_datetime(df["start_time"], errors="coerce")
    invalid_time = original_time.notna() & parsed_time.isna()

    if invalid_time.any():
        examples = original_time[invalid_time].astype(str).head(3).tolist()
        raise ValueError(
            "Column 'start_time' contains invalid date/time value(s), for example: "
            + ", ".join(examples)
        )

    df["start_time"] = parsed_time

    # Required values for trip analysis.
    required_non_null = [
        "trip_id", "pickup_zone", "drop_zone", "start_time",
        "distance_km", "fare", "cancelled"
    ]
    missing_required = df[required_non_null].isna().any(axis=1)

    if missing_required.any():
        messages.append(
            f"{int(missing_required.sum())} row(s) with missing required values "
            "were removed."
        )
        df = df.loc[~missing_required].copy()

    if df.empty:
        raise ValueError("No valid rows remain after removing missing required values.")

    if (df["distance_km"] < 0).any():
        raise ValueError("Column 'distance_km' contains negative values.")
    if (df["fare"] < 0).any():
        raise ValueError("Column 'fare' contains negative values.")
    if df["rating"].dropna().between(1, 5).eq(False).any():
        raise ValueError("Ratings must be between 1 and 5, or blank.")

    # Normalize cancellation values.
    cancelled_map = {
        "yes": "Yes",
        "y": "Yes",
        "true": "Yes",
        "1": "Yes",
        "no": "No",
        "n": "No",
        "false": "No",
        "0": "No",
    }
    normalized_cancelled = df["cancelled"].str.lower().map(cancelled_map)

    if normalized_cancelled.isna().any():
        bad_values = df.loc[normalized_cancelled.isna(), "cancelled"].dropna().unique()
        raise ValueError(
            "Column 'cancelled' must contain Yes/No values. Invalid value(s): "
            + ", ".join(map(str, bad_values[:5]))
        )

    df["cancelled"] = normalized_cancelled
    df["hour"] = df["start_time"].dt.hour

    return df, messages


def apply_outlier_rule(df):
    """
    Critical trainer rule:
    1. Exclude distance == 0.
    2. On positive-distance rows, calculate fare/km.
    3. Exclude fare/km > 3 * median fare/km.
    Returns analyzed rows, excluded rows, and the median.
    """
    work = df.copy()

    zero_distance = work["distance_km"].eq(0)
    zero_distance_rows = work.loc[zero_distance].copy()
    positive_distance = work.loc[~zero_distance].copy()

    if positive_distance.empty:
        positive_distance["fare_per_km"] = pd.Series(dtype="float64")
        return positive_distance, zero_distance_rows, None, 0

    positive_distance["fare_per_km"] = (
        positive_distance["fare"] / positive_distance["distance_km"]
    )

    median_fare_per_km = positive_distance["fare_per_km"].median()
    upper_limit = 3 * median_fare_per_km

    high_fare_mask = positive_distance["fare_per_km"] > upper_limit
    high_fare_rows = positive_distance.loc[high_fare_mask].copy()
    valid_rows = positive_distance.loc[~high_fare_mask].copy()

    excluded_rows = pd.concat(
        [zero_distance_rows.assign(exclusion_reason="Distance is zero"),
         high_fare_rows.assign(exclusion_reason="Fare per km is above 3x median")],
        ignore_index=True,
    )

    return valid_rows, excluded_rows, median_fare_per_km, int(high_fare_mask.sum())


def calculate_analysis(valid_df):
    """Calculate every statistic with Pandas; AI is not used for arithmetic."""
    if valid_df.empty:
        return {}

    total_valid = len(valid_df)
    avg_fare = valid_df["fare"].mean()
    avg_distance = valid_df["distance_km"].mean()

    cancellation_rate = (
        valid_df["cancelled"].eq("Yes").sum() / total_valid * 100
    )

    rated_rows = valid_df["rating"].dropna()
    low_rating_share = (
        rated_rows.le(LOW_RATING_THRESHOLD).sum() / len(rated_rows) * 100
        if len(rated_rows) else 0.0
    )

    trips_by_hour_zone = (
        valid_df.pivot_table(
            index="hour",
            columns="pickup_zone",
            values="trip_id",
            aggfunc="count",
            fill_value=0,
        )
        .sort_index()
    )

    trips_by_zone = (
        valid_df.groupby("pickup_zone")
        .agg(
            trips=("trip_id", "count"),
            cancelled_trips=("cancelled", lambda s: s.eq("Yes").sum()),
            average_fare=("fare", "mean"),
            average_distance_km=("distance_km", "mean"),
            average_fare_per_km=("fare_per_km", "mean"),
            average_rating=("rating", "mean"),
            low_rating_count=("rating", lambda s: s.le(LOW_RATING_THRESHOLD).sum()),
        )
        .reset_index()
    )

    trips_by_zone["cancellation_rate_pct"] = (
        trips_by_zone["cancelled_trips"] / trips_by_zone["trips"] * 100
    )

    trips_by_hour = (
        valid_df.groupby("hour")
        .agg(trips=("trip_id", "count"))
        .reset_index()
        .sort_values("trips", ascending=False)
    )

    fare_by_zone = (
        valid_df.groupby("pickup_zone")
        .agg(average_fare_per_km=("fare_per_km", "mean"))
        .reset_index()
        .sort_values("average_fare_per_km", ascending=False)
    )

    summary = {
        "total_valid_trips": int(total_valid),
        "average_fare_inr": float(avg_fare),
        "average_distance_km": float(avg_distance),
        "cancellation_rate_pct": float(cancellation_rate),
        "low_rating_share_pct": float(low_rating_share),
        "rated_trip_count": int(len(rated_rows)),
        "trips_by_hour_zone": trips_by_hour_zone,
        "trips_by_zone": trips_by_zone,
        "trips_by_hour": trips_by_hour,
        "fare_by_zone": fare_by_zone,
    }

    return summary


def dataframe_to_prompt_table(df, max_rows=30):
    """Convert a small aggregate table to text for the AI prompt."""
    if df is None or df.empty:
        return "No data available."
    return df.head(max_rows).round(2).to_string(index=False)


def call_groq(prompt, api_key):
    """Call Groq and return plain text, with errors handled by the caller."""
    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an operations analyst assistant. Use only the "
                    "aggregated facts and tables supplied in the user's prompt. "
                    "Do not invent figures, calculate new statistics, or claim "
                    "to have access to individual rider or driver records. "
                    "If the supplied tables do not answer a question, say so."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
        max_completion_tokens=1400,
    )

    content = response.choices[0].message.content
    if not content or not content.strip():
        raise ValueError("Groq returned an empty response.")

    return content.strip()


def build_ai_context(summary, excluded_count, zero_count, high_fare_count, median):
    """Prepare only aggregate tables and computed summary for Groq."""
    median_text = (
        f"₹{median:.2f} per km" if median is not None else "Not available"
    )

    return f"""
PROJECT: Ride-Hailing Trip Analyzer

PANDAS-COMPUTED SUMMARY:
- Valid trips after outlier removal: {summary['total_valid_trips']}
- Average fare: ₹{summary['average_fare_inr']:.2f}
- Average distance: {summary['average_distance_km']:.2f} km
- Cancellation rate: {summary['cancellation_rate_pct']:.2f}%
- Low-rating share (rating <= {LOW_RATING_THRESHOLD}, among trips with a rating):
  {summary['low_rating_share_pct']:.2f}%
- Number of trips with a rating: {summary['rated_trip_count']}
- Excluded trips: {excluded_count}
- Excluded because distance was zero: {zero_count}
- Excluded because fare/km exceeded 3x median: {high_fare_count}
- Median fare/km before high-fare outlier removal (positive-distance trips): {median_text}

PANDAS TABLE: DEMAND BY HOUR
{dataframe_to_prompt_table(summary['trips_by_hour'])}

PANDAS TABLE: DEMAND AND SERVICE METRICS BY PICKUP ZONE
{dataframe_to_prompt_table(summary['trips_by_zone'])}

PANDAS TABLE: AVERAGE FARE PER KM BY PICKUP ZONE
{dataframe_to_prompt_table(summary['fare_by_zone'])}

PANDAS TABLE: HOUR x PICKUP ZONE DEMAND
{summary['trips_by_hour_zone'].round(2).to_string()}

RULES:
- These values and tables were computed by Pandas.
- Do not recalculate, estimate, or alter any number.
- Base operational suggestions only on these tables.
- Do not make individual rider or driver profiles.
"""


# ---------------------------------------------------------------------
# Sidebar: data source
# ---------------------------------------------------------------------

st.sidebar.header("📂 Data")
uploaded_file = st.sidebar.file_uploader(
    "Upload trips.csv",
    type=["csv"],
    help="Upload a CSV containing all eight required columns.",
)

use_default_data = st.sidebar.checkbox(
    "Load data/trips.csv automatically",
    value=uploaded_file is None,
    disabled=uploaded_file is not None,
)

st.sidebar.caption(
    "The uploaded file is used when selected. Otherwise, the app can load "
    "data/trips.csv from the project folder."
)

if uploaded_file is not None:
    raw_df, load_error = load_csv(uploaded_file)
elif use_default_data:
    raw_df, load_error = load_csv(None)
else:
    raw_df, load_error = None, "Upload a CSV or enable automatic loading."


# ---------------------------------------------------------------------
# Load, validate, and preview
# ---------------------------------------------------------------------

st.header("1. Upload and preview trip data")

if load_error:
    st.error(load_error)
    st.info("Expected CSV columns: " + ", ".join(REQUIRED_COLUMNS))
    st.stop()

try:
    clean_df, validation_messages = validate_and_clean(raw_df)
except ValueError as exc:
    st.error(str(exc))
    st.stop()

for message in validation_messages:
    st.warning(message)

left, right = st.columns([2, 1])
with left:
    st.success(f"Loaded {len(clean_df):,} usable trip row(s).")
with right:
    st.metric("Dataset columns", len(raw_df.columns))

with st.expander("Preview dataset", expanded=True):
    st.dataframe(clean_df.drop(columns=["hour"], errors="ignore"), use_container_width=True)


# ---------------------------------------------------------------------
# Apply critical outlier rule before analysis
# ---------------------------------------------------------------------

st.header("2. Outlier detection and exclusion")

valid_df, excluded_df, median_fare_per_km, high_fare_count = apply_outlier_rule(clean_df)

zero_distance_count = int(clean_df["distance_km"].eq(0).sum())
excluded_count = len(excluded_df)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Rows before filtering", f"{len(clean_df):,}")
c2.metric("Zero-distance excluded", f"{zero_distance_count:,}")
c3.metric("High fare/km excluded", f"{high_fare_count:,}")
c4.metric("Total excluded", f"{excluded_count:,}")

if median_fare_per_km is not None:
    st.write(
        f"Median fare per km among positive-distance trips: "
        f"**₹{median_fare_per_km:.2f}**. "
        f"High-fare exclusion threshold: **above ₹{3 * median_fare_per_km:.2f}/km**."
    )

if excluded_count:
    st.warning(
        f"{excluded_count} trip(s) were excluded before analysis: "
        f"{zero_distance_count} with zero distance and "
        f"{high_fare_count} with fare per km above 3 times the median."
    )
    with st.expander("View excluded trips and reasons"):
        display_cols = REQUIRED_COLUMNS + ["fare_per_km", "exclusion_reason"]
        available_cols = [c for c in display_cols if c in excluded_df.columns]
        st.dataframe(excluded_df[available_cols], use_container_width=True)
else:
    st.success("No trips were excluded by the outlier rules.")

if valid_df.empty:
    st.error(
        "No valid trips remain after outlier removal. Upload a dataset with "
        "positive distances and valid fare values."
    )
    st.stop()


# ---------------------------------------------------------------------
# Calculate Pandas metrics and display dashboard
# ---------------------------------------------------------------------

st.header("3. Operations dashboard")

summary = calculate_analysis(valid_df)

m1, m2, m3 = st.columns(3)
m1.metric("Total valid trips", f"{summary['total_valid_trips']:,}")
m2.metric("Average fare", f"₹{summary['average_fare_inr']:,.2f}")
m3.metric("Average distance", f"{summary['average_distance_km']:.2f} km")

m4, m5, m6 = st.columns(3)
m4.metric("Cancellation rate", f"{summary['cancellation_rate_pct']:.2f}%")
m5.metric("Low-rating share", f"{summary['low_rating_share_pct']:.2f}%")
m6.metric("Trips with ratings", f"{summary['rated_trip_count']:,}")

st.caption(
    f"Low-rating share means the percentage of non-missing ratings that are "
    f"{LOW_RATING_THRESHOLD:.1f} or below. Missing ratings are not counted "
    "in the low-rating denominator."
)

st.subheader("Demand by hour and pickup zone")
heatmap = summary["trips_by_hour_zone"]

if heatmap.empty:
    st.info("There is not enough data to display the demand heatmap.")
else:
    st.caption("Cell values represent trip counts for each hour and pickup zone.")
    try:
        st.dataframe(
            heatmap.style.background_gradient(cmap="YlOrRd"),
            use_container_width=True,
        )
    except Exception:
        st.dataframe(heatmap, use_container_width=True)

st.subheader("Average fare per kilometre by pickup zone")
fare_chart = summary["fare_by_zone"].set_index("pickup_zone")
if fare_chart.empty:
    st.info("There is not enough data to display the fare-per-km chart.")
else:
    st.bar_chart(fare_chart["average_fare_per_km"])

st.subheader("Zone-wise operations table")
st.dataframe(
    summary["trips_by_zone"].round(2),
    use_container_width=True,
    hide_index=True,
)


# ---------------------------------------------------------------------
# Groq AI: operations brief
# ---------------------------------------------------------------------

st.header("4. AI-generated operations brief")

api_key = get_groq_api_key()

if not api_key:
    st.warning(
        "Groq API key not found. Add GROQ_API_KEY to "
        ".streamlit/secrets.toml or your environment variables to enable AI features."
    )
    ai_context = None
else:
    ai_context = build_ai_context(
        summary,
        excluded_count,
        zero_distance_count,
        high_fare_count,
        median_fare_per_km,
    )

    if st.button("✨ Generate operations brief", type="primary"):
        brief_prompt = f"""
{ai_context}

Write an operations brief for ride-hailing operations analysts.

Use these headings:
1. Executive Summary
2. Demand Peaks
3. Cancellation Patterns
4. Rider Rating Observations
5. Driver Allocation Suggestions
6. Data Quality and Outlier Notes

Give practical driver allocation suggestions by pickup zone and hour using
only the supplied aggregate tables. Mention the specific zones and hours
supported by the tables. Do not invent numbers or claim causation.
If the dataset is too small or insufficient for a conclusion, state that.
"""
        with st.spinner("Groq is preparing the operations brief..."):
            try:
                st.session_state["operations_brief"] = call_groq(
                    brief_prompt, api_key
                )
                st.session_state["brief_error"] = None
            except Exception as exc:
                st.session_state["brief_error"] = (
                    "Unable to generate the operations brief. "
                    f"Check your API key, model access, and internet connection. Details: {exc}"
                )

    if st.session_state.get("brief_error"):
        st.error(st.session_state["brief_error"])

    brief = st.session_state.get("operations_brief")
    if brief:
        st.markdown(brief)
        report_markdown = (
            "# Ride-Hailing Trip Analyzer – Operations Brief\n\n"
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n"
            f"{brief}\n\n"
            "---\n"
            "Statistics were calculated using Pandas. AI generated the written "
            "interpretation from aggregated tables only.\n"
        )
        st.download_button(
            label="⬇️ Download operations brief (Markdown)",
            data=report_markdown,
            file_name="ride_hailing_operations_brief.md",
            mime="text/markdown",
        )
    else:
        st.info("Click 'Generate operations brief' to create the AI report.")


# ---------------------------------------------------------------------
# Groq AI: follow-up questions using aggregate tables only
# ---------------------------------------------------------------------

st.header("5. Ask a follow-up question")

st.write(
    "Ask about demand, pickup zones, fare patterns, cancellations, ratings, "
    "or driver allocation. Answers are restricted to the computed aggregate tables."
)

if api_key and ai_context:
    question = st.text_input(
        "Your question",
        placeholder="Example: Which pickup zones have the highest demand?",
        key="followup_question",
    )

    if st.button("Ask Groq AI"):
        if not question.strip():
            st.warning("Please enter a question first.")
        else:
            followup_prompt = f"""
{ai_context}

FOLLOW-UP QUESTION:
{question.strip()}

Answer using ONLY the computed summary and aggregate tables above.
Do not calculate new statistics, invent missing figures, or use outside
knowledge. If the answer is not supported by the tables, clearly say
that the available data is insufficient. Keep the answer concise and useful
for an operations analyst.
"""
            with st.spinner("Finding an answer from the computed tables..."):
                try:
                    answer = call_groq(followup_prompt, api_key)
                    st.session_state["followup_answer"] = answer
                    st.session_state["followup_error"] = None
                except Exception as exc:
                    st.session_state["followup_error"] = (
                        f"Could not get an AI answer: {exc}"
                    )

    if st.session_state.get("followup_error"):
        st.error(st.session_state["followup_error"])

    if st.session_state.get("followup_answer"):
        st.markdown("**AI answer**")
        st.write(st.session_state["followup_answer"])
else:
    st.info("Configure your Groq API key to enable follow-up questions.")


# ---------------------------------------------------------------------
# Responsible AI note and footer
# ---------------------------------------------------------------------

st.divider()
st.subheader("Responsible AI")
st.info(
    """
    - No individual rider or driver profiling is performed.
    - The app sends only aggregated Pandas tables and summary metrics to Groq.
    - The complete CSV and individual trip rows are not sent to the AI model.
    - Pandas performs all counts, totals, averages, percentages, and filtering.
    - AI suggestions are operational support, not automatic driver instructions.
    - Use synthetic or public non-confidential data. Do not upload real personal
      or confidential information.
    - Manually verify important dashboard figures before making decisions.
    """
)

st.caption(
    f"Model: {MODEL_NAME} via Groq API | "
    "Dashboard calculations: Pandas | "
    "Application: Streamlit"
)

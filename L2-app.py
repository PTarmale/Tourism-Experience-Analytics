
import pickle
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


# =========================================================
# TRAVELSCOPE - TOURISM EXPERIENCE ANALYTICS
# =========================================================

st.set_page_config(
    page_title="TravelScope",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE = Path(__file__).resolve().parent
DATA_FILE = BASE / "data" / "processed" / "tourism_master_dataset.csv"
MODEL_DIR = BASE / "models"

GREEN = "#183F35"
GREEN2 = "#275B49"
CREAM = "#F5F0E6"
PAPER = "#FBF9F4"
ORANGE = "#C86B45"
GOLD = "#D6B56D"


# =========================================================
# DESIGN
# =========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700&display=swap');

:root {
    --green: #183F35;
    --green2: #275B49;
    --cream: #F5F0E6;
    --paper: #FBF9F4;
    --orange: #C86B45;
    --gold: #D6B56D;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: var(--paper);
    color: var(--green);
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: var(--green);
}

[data-testid="stSidebar"] * {
    color: #F5F0E6 !important;
}

.brand {
    font-family: 'Playfair Display', serif;
    font-size: 34px;
    font-weight: 700;
    color: #F5F0E6;
}

.brand-caption {
    font-size: 9px;
    letter-spacing: 3px;
    color: #D6B56D;
    margin-top: 5px;
    margin-bottom: 35px;
}

.sidebar-note {
    background: rgba(255,255,255,.08);
    border: 1px solid rgba(255,255,255,.13);
    padding: 15px;
    border-radius: 12px;
    margin-top: 30px;
    font-size: 12px;
}

.hero {
    min-height: 400px;
    padding: 48px;
    border-radius: 5px;
    display: flex;
    flex-direction: column;
    justify-content: flex-end;
    background:
      linear-gradient(0deg, rgba(13,39,31,.88), rgba(13,39,31,.05)),
      url("https://images.unsplash.com/photo-1530789253388-582c481c54b0?auto=format&fit=crop&w=1800&q=90");
    background-size: cover;
    background-position: center;
    margin-bottom: 34px;
}

.hero-label {
    color: #E4C98B;
    letter-spacing: 4px;
    font-size: 10px;
    font-weight: 700;
}

.hero h1 {
    font-family: 'Playfair Display', serif;
    font-size: clamp(38px, 5vw, 65px);
    line-height: 1.05;
    color: white;
    max-width: 700px;
    margin: 15px 0;
}

.hero p {
    color: #F0EDE4;
    max-width: 560px;
    font-size: 15px;
}

.eyebrow {
    color: var(--orange);
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 3px;
    text-transform: uppercase;
}

.heading {
    font-family: 'Playfair Display', serif;
    font-size: 32px;
    color: var(--green);
    margin: 4px 0 18px;
}

.metric {
    background: var(--cream);
    padding: 23px;
    min-height: 125px;
    border-radius: 4px;
    border-left: 3px solid var(--gold);
}

.metric-label {
    font-size: 10px;
    letter-spacing: 2px;
    color: #79847A;
    font-weight: 700;
}

.metric-value {
    font-family: 'Playfair Display', serif;
    font-size: 30px;
    color: var(--green);
    margin-top: 12px;
    overflow-wrap: anywhere;
}

.metric-note {
    color: var(--orange);
    font-size: 11px;
}

.destination-card {
    background: white;
    padding: 20px;
    border: 1px solid #ECE7DC;
    border-radius: 5px;
    min-height: 115px;
    margin-bottom: 12px;
}

.destination-name {
    font-family: 'Playfair Display', serif;
    font-size: 20px;
    color: var(--green);
}

.destination-info {
    font-size: 12px;
    color: #7D8980;
    margin-top: 8px;
}

div[data-testid="stButton"] button {
    background: var(--green);
    color: white;
    border-radius: 3px;
    border: none;
    font-weight: 600;
    padding: 12px 18px;
}

div[data-testid="stButton"] button:hover {
    background: var(--orange);
    color: white;
}

[data-testid="stPlotlyChart"] {
    width: 100%;
    overflow: visible;
}

.footer {
    border-top: 1px solid #E7E1D6;
    margin-top: 50px;
    padding: 25px;
    text-align: center;
    color: #89938A;
    letter-spacing: 4px;
    font-size: 10px;
}

/* BLACK SIDEBAR OPEN/CLOSE NAVIGATION ARROW */
[data-testid="stSidebarCollapseButton"],
[data-testid="stSidebarCollapsedControl"],
[data-testid="stSidebarCollapseButton"] button,
[data-testid="stSidebarCollapsedControl"] button {
    color: #000000 !important;
    background: #FFFFFF !important;
    border: 1px solid #D8D8D8 !important;
    opacity: 1 !important;
}

[data-testid="stSidebarCollapseButton"] svg,
[data-testid="stSidebarCollapsedControl"] svg,
[data-testid="stSidebarCollapseButton"] svg *,
[data-testid="stSidebarCollapsedControl"] svg * {
    color: #000000 !important;
    fill: #000000 !important;
    stroke: #000000 !important;
}

/* Support alternate Streamlit header navigation button markup */
[data-testid="stHeader"] button,
[data-testid="stHeader"] button svg,
[data-testid="stHeader"] button svg * {
    color: #000000 !important;
    fill: #000000 !important;
    stroke: #000000 !important;
}
[data-testid="stHeader"] button {
    background: #FFFFFF !important;
    border-radius: 5px !important;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# LOAD DATA AND MODELS
# =========================================================

@st.cache_data
def load_data():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")
    return pd.read_csv(DATA_FILE)


@st.cache_resource
def load_model(filename):
    path = MODEL_DIR / filename

    if not path.exists():
        return None, f"Model file not found: {filename}"

    try:
        return joblib.load(path), None
    except Exception as first_error:
        try:
            with open(path, "rb") as file:
                return pickle.load(file), None
        except Exception as second_error:
            return None, (
                f"Joblib error: {first_error}\n"
                f"Pickle error: {second_error}"
            )


try:
    df = load_data()
except Exception as error:
    st.error(f"Dataset loading failed: {error}")
    st.stop()

rating_model, rating_error = load_model("rating_prediction_model.pkl")
mode_model, mode_error = load_model("visit_mode_classification_model.pkl")


# =========================================================
# COLUMN DETECTION
# =========================================================

def get_col(names):
    for name in names:
        if name in df.columns:
            return name
    return None


rating_col = get_col(["Rating"])
mode_col = get_col(["VisitMode", "VisitMode_x", "VisitMode_y"])
attraction_col = get_col(["Attraction"])
type_col = get_col(["AttractionType"])
continent_col = get_col(["UserContinent"])
region_col = get_col(["UserRegion"])
country_col = get_col(["UserCountry"])


def get_options(col):
    if col is None:
        return ["Unknown"]

    values = df[col].dropna().astype(str).unique().tolist()
    return sorted(values) if values else ["Unknown"]


# =========================================================
# COMMON DISPLAY FUNCTIONS
# =========================================================

def show_heading(kicker, title, description=None):
    st.markdown(
        f'<div class="eyebrow">{kicker}</div>'
        f'<div class="heading">{title}</div>',
        unsafe_allow_html=True
    )

    if description:
        st.write(description)


def show_metric(label, value, note):
    st.markdown(
        f"""
        <div class="metric">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# CHART DESIGN - HIGH CONTRAST AND VISIBLE LABELS
# =========================================================

def chart_layout(fig, height=450):
    fig.update_layout(
        template="plotly_white",
        height=height,
        autosize=True,
        paper_bgcolor=PAPER,
        plot_bgcolor=PAPER,
        font=dict(
            family="DM Sans",
            color=GREEN,
            size=14
        ),
        margin=dict(
            l=100,
            r=130,
            t=80,
            b=115,
            pad=12
        ),
        xaxis=dict(
            automargin=True,
            tickfont=dict(size=14, color=GREEN),
            title_font=dict(size=15, color=GREEN),
            title_standoff=15,
            showgrid=True,
            gridcolor="#DDD8CE"
        ),
        yaxis=dict(
            automargin=True,
            tickfont=dict(size=14, color=GREEN),
            title_font=dict(size=15, color=GREEN),
            title_standoff=15,
            showgrid=False
        )
    )
    return fig


def horizontal_chart(data, x, y, title, color="#275B49",
                     value_format=",.0f", height=None):

    chart_height = height or max(560, len(data) * 62)
    numeric_values = pd.to_numeric(data[x], errors="coerce").dropna()
    max_value = float(numeric_values.max()) if not numeric_values.empty else 1
    axis_max = max_value * 1.22 if max_value > 0 else 1

    fig = px.bar(
        data,
        x=x,
        y=y,
        orientation="h",
        text=x,
        title=title,
        color_discrete_sequence=[color]
    )

    fig.update_traces(
        texttemplate=f"%{{x:{value_format}}}",
        textposition="outside",
        cliponaxis=False,
        constraintext="none",
        textfont=dict(
            family="DM Sans",
            size=14,
            color="#183F35"
        )
    )

    fig.update_layout(
        template="plotly_white",
        height=chart_height,
        autosize=True,
        paper_bgcolor=PAPER,
        plot_bgcolor=PAPER,
        font=dict(
            family="DM Sans",
            color="#183F35",
            size=14
        ),
        margin=dict(l=330, r=175, t=90, b=125, pad=14),
        xaxis=dict(
            title="Number of reviews",
            range=[0, axis_max],
            automargin=True,
            tickfont=dict(size=14, color="#183F35"),
            title_font=dict(size=15, color="#183F35"),
            showgrid=True,
            gridcolor="#DDD8CE",
            fixedrange=False
        ),
        yaxis=dict(
            title="",
            automargin=True,
            tickfont=dict(size=14, color="#183F35"),
            showgrid=False,
            fixedrange=False
        ),
        showlegend=False
    )
    return fig


def rating_chart(data, x, y, title):

    fig = px.bar(
        data,
        x=x,
        y=y,
        orientation="h",
        text=x,
        title=title,
        color_discrete_sequence=[ORANGE]
    )

    fig.update_traces(
        texttemplate="%{x:.2f}",
        textposition="outside",
        cliponaxis=False,
        constraintext="none",
        textfont=dict(
            family="DM Sans",
            size=14,
            color="#183F35"
        )
    )

    fig.update_layout(
        template="plotly_white",
        height=max(560, len(data) * 62),
        autosize=True,
        paper_bgcolor=PAPER,
        plot_bgcolor=PAPER,
        font=dict(
            family="DM Sans",
            color="#183F35",
            size=14
        ),
        margin=dict(l=330, r=160, t=90, b=125, pad=14),
        xaxis=dict(
            title="Average rating out of 5",
            range=[0, 5.8],
            automargin=True,
            tickfont=dict(size=14, color="#183F35"),
            title_font=dict(size=15, color="#183F35"),
            showgrid=True,
            gridcolor="#DDD8CE",
            fixedrange=False
        ),
        yaxis=dict(
            title="",
            automargin=True,
            tickfont=dict(size=14, color="#183F35"),
            showgrid=False,
            fixedrange=False
        ),
        showlegend=False
    )
    return fig


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown(
        """
        <div class="brand">TravelScope.</div>
        <div class="brand-caption">
            TOURISM EXPERIENCE ANALYTICS
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("### EXPLORE")

    page = st.radio(
        "Choose a section",
        [
            "Overview",
            "Rating Prediction",
            "Visit Mode Prediction",
            "Attraction Explorer"
        ],
        label_visibility="collapsed"
    )

    st.markdown(
        """
        <div class="sidebar-note">
        <b>THE ART OF EXPLORATION</b><br><br>
        Discover travel patterns, predict visitor experiences
        and find inspiration for your next journey.
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# PAGE 1 - OVERVIEW
# =========================================================

if page == "Overview":

    st.markdown(
        """
        <div class="hero">
            <div class="hero-label">A WORLD OF EXPERIENCES</div>
            <h1>Travel beyond<br>the ordinary.</h1>
            <p>
                Every destination tells a story.
                Discover what travellers love, explore
                experiences and uncover the patterns
                behind every journey.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    show_heading(
        "YOUR TRAVEL INSIGHTS",
        "A snapshot of the journey",
        "A closer look at visitor experiences and destination trends."
    )

    avg_rating = df[rating_col].mean() if rating_col else 0
    total_users = df["UserId"].nunique() if "UserId" in df.columns else 0
    total_attractions = df[attraction_col].nunique() if attraction_col else 0

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        show_metric("TOTAL REVIEWS", f"{len(df):,}", "Experiences recorded")

    with c2:
        show_metric("TRAVELLERS", f"{total_users:,}", "Unique visitors")

    with c3:
        show_metric("ATTRACTIONS", f"{total_attractions:,}", "Destinations explored")

    with c4:
        show_metric("AVG. RATING", f"{avg_rating:.2f}/5", "Visitor satisfaction")

    st.write("")

    # Rating distribution
    show_heading("01 / VISITOR SENTIMENT", "How are experiences rated?")

    if rating_col:
        rating_data = (
            df[rating_col].value_counts()
            .sort_index()
            .rename_axis("Rating")
            .reset_index(name="Reviews")
        )

        fig = px.bar(
            rating_data,
            x="Rating",
            y="Reviews",
            text="Reviews",
            color="Rating",
            color_continuous_scale=["#E7D9B9", ORANGE]
        )

        fig.update_traces(
            texttemplate="%{y:,.0f}",
            textposition="outside",
            cliponaxis=False,
            textfont=dict(size=14, color=GREEN)
        )

        fig = chart_layout(fig, 470)

        fig.update_layout(
            coloraxis_showscale=False,
            xaxis=dict(
                title="Rating out of 5",
                tickmode="linear",
                dtick=1,
                automargin=True,
                tickfont=dict(size=14, color=GREEN),
                title_font=dict(size=15, color=GREEN)
            ),
            yaxis=dict(
                title="Number of reviews",
                automargin=True,
                tickfont=dict(size=14, color=GREEN),
                title_font=dict(size=15, color=GREEN)
            )
        )

        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # Visit mode
    show_heading("02 / TRAVEL STYLE", "Who travels how?")

    if mode_col:
        mode_data = (
            df[mode_col].fillna("Unknown")
            .value_counts()
            .reset_index()
        )
        mode_data.columns = ["Mode", "Reviews"]

        fig = px.pie(
            mode_data,
            names="Mode",
            values="Reviews",
            hole=.60,
            color_discrete_sequence=[
                GREEN, ORANGE, GOLD, "#76A998", "#B5C8B9"
            ]
        )

        fig.update_traces(
            textposition="outside",
            textinfo="label+percent+value",
            textfont=dict(
                family="DM Sans",
                size=14,
                color=GREEN
            ),
            automargin=True
        )

        fig = chart_layout(fig, 520)
        fig.update_layout(
            margin=dict(l=100, r=150, t=65, b=100)
        )

        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # Top attractions
    show_heading("03 / DESTINATION FAVOURITES", "Places people love")

    if attraction_col:
        top = (
            df[attraction_col].value_counts()
            .head(10)
            .reset_index()
        )

        top.columns = ["Attraction", "Reviews"]
        top = top.sort_values("Reviews", ascending=True)

        fig = horizontal_chart(
            top,
            "Reviews",
            "Attraction",
            "Top 10 Most Visited Attractions",
            color=GREEN2
        )

        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # Attraction type rating
    show_heading(
        "04 / EXPERIENCE CATEGORIES",
        "Ratings across attraction types"
    )

    if type_col and rating_col:
        type_data = (
            df.groupby(type_col)[rating_col]
            .mean()
            .sort_values()
            .tail(10)
            .reset_index()
        )

        fig = rating_chart(
            type_data,
            rating_col,
            type_col,
            "Top 10 Attraction Types by Average Rating"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    show_heading("EDITOR'S PICKS", "The traveller favourites")

    if attraction_col:
        favourites = df[attraction_col].value_counts().head(3)
        cols = st.columns(3)

        for i, (name, count) in enumerate(favourites.items()):
            with cols[i]:
                st.markdown(
                    f"""
                    <div class="destination-card">
                        <div class="eyebrow">DESTINATION 0{i+1}</div>
                        <div class="destination-name">{name}</div>
                        <div class="destination-info">
                            {count:,} visitor reviews
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )


# =========================================================
# PAGE 2 - RATING PREDICTION
# =========================================================

elif page == "Rating Prediction":

    show_heading(
        "EXPERIENCE FORECAST",
        "What rating might this journey receive?",
        "Choose an attraction and visitor profile to estimate its expected rating."
    )

    if rating_model is None:
        st.error("Rating prediction model could not be loaded.")
        if rating_error:
            st.code(rating_error)

    else:
        st.markdown("### Plan the experience")

        left, right = st.columns(2)

        with left:
            attraction = st.selectbox(
                "Destination",
                get_options(attraction_col)
            )

            visit_mode = st.selectbox(
                "Travel style",
                get_options(mode_col)
            )

            year = st.number_input(
                "Year of visit",
                min_value=2000,
                max_value=2035,
                value=2018
            )

            month = st.selectbox(
                "Month",
                range(1, 13),
                format_func=lambda x: pd.Timestamp(
                    2000, x, 1
                ).strftime("%B")
            )

        with right:
            attraction_type = st.selectbox(
                "Experience category",
                get_options(type_col)
            )

            continent = st.selectbox(
                "Visitor continent",
                get_options(continent_col)
            )

            region = st.selectbox(
                "Visitor region",
                get_options(region_col)
            )

            country = st.selectbox(
                "Visitor country",
                get_options(country_col)
            )

        if st.button(
            "Calculate experience rating →",
            use_container_width=True
        ):

            input_data = pd.DataFrame([{
                "VisitYear": year,
                "VisitMonth": month,
                "VisitMode": visit_mode,
                "Attraction": attraction,
                "AttractionType": attraction_type,
                "UserContinent": continent,
                "UserRegion": region,
                "UserCountry": country
            }])

            try:
                prediction = float(
                    np.asarray(
                        rating_model.predict(input_data)
                    ).ravel()[0]
                )

                prediction = float(np.clip(prediction, 1, 5))

                st.write("")

                st.markdown(
                    '<div class="eyebrow">YOUR EXPERIENCE FORECAST</div>',
                    unsafe_allow_html=True
                )

                st.markdown(
                    f"""
                    <div class="metric" style="padding:35px;">
                        <div class="metric-label">
                            ESTIMATED VISITOR RATING
                        </div>
                        <div class="metric-value" style="font-size:55px;">
                            {prediction:.2f}<span style="font-size:20px;"> / 5</span>
                        </div>
                        <div style="color:#C86B45;font-size:22px;margin-top:10px;">
                            {"★" * round(prediction)}{"☆" * (5-round(prediction))}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.progress(prediction / 5)

                st.caption(
                    "Model estimate based on historical tourism records. "
                    "Actual visitor ratings may differ."
                )

            except Exception as error:
                st.error(f"Prediction failed: {error}")


# =========================================================
# PAGE 3 - VISIT MODE PREDICTION
# =========================================================

elif page == "Visit Mode Prediction":

    show_heading(
        "TRAVEL BEHAVIOUR",
        "Discover the likely travel style",
        "Explore which visitor group is most associated with a selected travel context."
    )

    if mode_model is None:
        st.error("Visit mode classification model could not be loaded.")
        if mode_error:
            st.code(mode_error)

    else:
        left, right = st.columns(2)

        with left:
            attraction = st.selectbox(
                "Select attraction",
                get_options(attraction_col),
                key="v_attraction"
            )

            year = st.number_input(
                "Visit year",
                min_value=2000,
                max_value=2035,
                value=2018,
                key="v_year"
            )

            month = st.selectbox(
                "Visit month",
                range(1, 13),
                key="v_month"
            )

        with right:
            attraction_type = st.selectbox(
                "Attraction type",
                get_options(type_col),
                key="v_type"
            )

            continent = st.selectbox(
                "Visitor continent",
                get_options(continent_col),
                key="v_continent"
            )

            region = st.selectbox(
                "Visitor region",
                get_options(region_col),
                key="v_region"
            )

            country = st.selectbox(
                "Visitor country",
                get_options(country_col),
                key="v_country"
            )

        if st.button(
            "Discover travel style →",
            use_container_width=True
        ):

            input_data = pd.DataFrame([{
                "VisitYear": year,
                "VisitMonth": month,
                "Attraction": attraction,
                "AttractionType": attraction_type,
                "UserContinent": continent,
                "UserRegion": region,
                "UserCountry": country
            }])

            try:
                prediction = mode_model.predict(input_data)[0]

                st.write("")
                st.success(
                    f"Most likely travel style: {prediction}"
                )

                if hasattr(mode_model, "predict_proba"):
                    probabilities = mode_model.predict_proba(input_data)[0]
                    classes = mode_model.classes_

                    probability_data = pd.DataFrame({
                        "Travel style": classes,
                        "Probability": probabilities
                    }).sort_values(
                        "Probability",
                        ascending=True
                    )

                    fig = px.bar(
                        probability_data,
                        x="Probability",
                        y="Travel style",
                        orientation="h",
                        text=probability_data["Probability"].map(
                            lambda x: f"{x:.1%}"
                        ),
                        color_discrete_sequence=[GREEN2]
                    )

                    fig.update_traces(
                        textposition="outside",
                        cliponaxis=False,
                        textfont=dict(size=14, color=GREEN)
                    )

                    fig.update_layout(
                        template="plotly_white",
                        height=470,
                        autosize=True,
                        paper_bgcolor=PAPER,
                        plot_bgcolor=PAPER,
                        font=dict(
                            family="DM Sans",
                            color=GREEN,
                            size=14
                        ),
                        margin=dict(
                            l=130,
                            r=140,
                            t=70,
                            b=110,
                            pad=10
                        ),
                        xaxis=dict(
                            title="Predicted probability",
                            tickformat=".0%",
                            range=[0, 1.15],
                            automargin=True,
                            tickfont=dict(size=13, color=GREEN),
                            title_font=dict(size=15, color=GREEN),
                            showgrid=True,
                            gridcolor="#DDD8CE"
                        ),
                        yaxis=dict(
                            title="Travel style",
                            automargin=True,
                            tickfont=dict(size=14, color=GREEN)
                        )
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

                st.caption(
                    "Probabilities describe the model's estimated "
                    "class likelihoods, not guaranteed visitor behaviour."
                )

            except Exception as error:
                st.error(f"Prediction failed: {error}")


# =========================================================
# PAGE 4 - ATTRACTION EXPLORER
# =========================================================

elif page == "Attraction Explorer":

    show_heading(
        "THE DESTINATION COLLECTION",
        "Find a place worth remembering",
        "Search attractions, explore categories and compare visitor experiences."
    )

    if attraction_col is None:
        st.error("Attraction data is not available.")

    else:
        categories = ["All categories"]

        if type_col:
            categories += get_options(type_col)

        category = st.selectbox(
            "Explore by category",
            categories
        )

        search = st.text_input(
            "Search destinations",
            placeholder="Search attraction name..."
        )

        filtered = df.copy()

        if type_col and category != "All categories":
            filtered = filtered[
                filtered[type_col].astype(str) == category
            ]

        if search:
            filtered = filtered[
                filtered[attraction_col].astype(str).str.contains(
                    search,
                    case=False,
                    na=False
                )
            ]

        summary = (
            filtered.groupby(attraction_col)
            .size()
            .reset_index(name="Reviews")
        )

        if rating_col:
            avg_ratings = (
                filtered.groupby(attraction_col)[rating_col]
                .mean()
                .reset_index(name="Average Rating")
            )

            summary = summary.merge(
                avg_ratings,
                on=attraction_col
            )

        summary = summary.sort_values(
            "Reviews",
            ascending=False
        )

        st.markdown(
            f"**{len(summary)} destinations match your search.**"
        )

        if not summary.empty:

            display = summary.head(12)

            for start in range(0, len(display), 2):
                cols = st.columns(2)

                for j, (_, row) in enumerate(
                    display.iloc[start:start+2].iterrows()
                ):

                    with cols[j]:
                        name = row[attraction_col]
                        reviews = int(row["Reviews"])

                        average = (
                            f"{row['Average Rating']:.2f}/5"
                            if "Average Rating" in row
                            else "Not available"
                        )

                        st.markdown(
                            f"""
                            <div class="destination-card">
                                <div class="eyebrow">
                                    DISCOVER THE EXPERIENCE
                                </div>
                                <div class="destination-name">
                                    {name}
                                </div>
                                <div class="destination-info">
                                    {reviews:,} visitor reviews
                                    &nbsp; • &nbsp; Rating: {average}
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

            st.divider()

            show_heading(
                "DESTINATION DETAILS",
                "Explore visitor feedback"
            )

            selected = st.selectbox(
                "Choose a destination",
                summary[attraction_col].tolist()
            )

            selected_data = filtered[
                filtered[attraction_col] == selected
            ]

            c1, c2, c3 = st.columns(3)

            with c1:
                show_metric(
                    "VISITOR REVIEWS",
                    f"{len(selected_data):,}",
                    "Recorded reviews"
                )

            with c2:
                avg = (
                    selected_data[rating_col].mean()
                    if rating_col else 0
                )

                show_metric(
                    "AVERAGE RATING",
                    f"{avg:.2f}/5",
                    "Visitor rating"
                )

            with c3:
                if type_col:
                    category_name = selected_data[type_col].dropna().mode()
                    category_name = (
                        category_name.iloc[0]
                        if not category_name.empty
                        else "Unknown"
                    )
                else:
                    category_name = "Unknown"

                show_metric(
                    "CATEGORY",
                    category_name,
                    "Experience type"
                )

            if rating_col:
                counts = (
                    selected_data[rating_col].value_counts()
                    .sort_index()
                    .rename_axis("Rating")
                    .reset_index(name="Reviews")
                )

                fig = px.bar(
                    counts,
                    x="Rating",
                    y="Reviews",
                    text="Reviews",
                    color_discrete_sequence=[ORANGE]
                )

                fig.update_traces(
                    texttemplate="%{y:,.0f}",
                    textposition="outside",
                    cliponaxis=False,
                    textfont=dict(size=14, color=GREEN)
                )

                fig = chart_layout(fig, 450)

                fig.update_layout(
                    xaxis=dict(
                        title="Rating out of 5",
                        tickmode="linear",
                        dtick=1,
                        automargin=True,
                        tickfont=dict(size=14, color=GREEN),
                        title_font=dict(size=15, color=GREEN)
                    ),
                    yaxis=dict(
                        title="Number of reviews",
                        automargin=True,
                        tickfont=dict(size=14, color=GREEN),
                        title_font=dict(size=15, color=GREEN)
                    )
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            with st.expander("View visitor records"):
                st.dataframe(
                    selected_data.head(100),
                    use_container_width=True,
                    hide_index=True
                )

        else:
            st.info("No destinations found. Try another search.")


# =========================================================
# FOOTER
# =========================================================

st.markdown(
    """
    <div class="footer">
        EXPLORE &nbsp; • &nbsp; PREDICT &nbsp; • &nbsp; DISCOVER
    </div>
    """,
    unsafe_allow_html=True
)

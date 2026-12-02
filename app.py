
import io
import re

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Airbnb Market Intelligence",
    page_icon="🏡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #f5f7fb;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

.hero {
    background: linear-gradient(
        115deg,
        #102a43 0%,
        #176b87 55%,
        #39a6a3 100%
    );
    padding: 2rem 2.2rem;
    border-radius: 22px;
    color: white;
    margin-bottom: 1.3rem;
    box-shadow: 0 12px 32px rgba(16,42,67,.15);
}

.hero h1 {
    font-family: Manrope, sans-serif;
    font-size: 2.25rem;
    font-weight: 800;
    margin: 0;
    color: white;
}

.hero p {
    color: #d8edf2;
    margin: .45rem 0 0 0;
}

.metric {
    background: white;
    padding: 1rem 1.15rem;
    border: 1px solid #e8edf3;
    border-radius: 16px;
    box-shadow: 0 5px 18px rgba(16,42,67,.04);
    min-height: 105px;
}

.metric-label {
    color: #68788a;
    font-size: .83rem;
    font-weight: 600;
}

.metric-value {
    color: #102a43;
    font-family: Manrope, sans-serif;
    font-size: 1.7rem;
    font-weight: 800;
    margin-top: .25rem;
}

.section-title {
    font-family: Manrope, sans-serif;
    color: #102a43;
    font-size: 1.25rem;
    font-weight: 800;
    margin: .6rem 0 .2rem;
}

div[data-testid="stFileUploader"] {
    background: white;
    padding: 1rem;
    border: 1px dashed #8bb8c7;
    border-radius: 16px;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# DATA UPLOAD
# ==========================================

def read_data(upload):

    name = upload.name.lower()
    raw = upload.getvalue()

    if name.endswith(".csv"):
        try:
            return pd.read_csv(
                io.BytesIO(raw),
                low_memory=False
            )
        except UnicodeDecodeError:
            return pd.read_csv(
                io.BytesIO(raw),
                encoding="latin-1",
                low_memory=False
            )

    elif name.endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(raw))

    elif name.endswith(".parquet"):
        return pd.read_parquet(io.BytesIO(raw))

    else:
        raise ValueError("Unsupported file format.")


# ==========================================
# DATA CLEANING
# ==========================================

ALIASES = {
    "name": ["name", "listing name"],
    "host_name": ["host name", "host_name", "host"],
    "neighbourhood_group": [
        "neighbourhood group",
        "neighborhood group",
        "neighbourhood_group",
        "borough"
    ],
    "neighbourhood": [
        "neighbourhood",
        "neighborhood"
    ],
    "room_type": [
        "room type",
        "room_type",
        "property type"
    ],
    "price": ["price"],
    "reviews": [
        "number of reviews",
        "number_of_reviews",
        "no_of_reviews",
        "reviews"
    ],
    "ratings": [
        "review rate number",
        "review_rate_number",
        "ratings",
        "review score"
    ],
    "availability": [
        "availability 365",
        "availability_365",
        "availability"
    ],
    "minimum_nights": [
        "minimum nights",
        "minimum_nights"
    ],
    "last_review": [
        "last review",
        "last_review"
    ],
    "verified": [
        "host_identity_verified",
        "host identity verified"
    ]
}


def clean_data(source):

    df = source.copy()

    df.columns = [
        str(c).strip() for c in df.columns
    ]

    lookup = {
        re.sub(r"[\s_-]+", " ", c.lower()).strip(): c
        for c in df.columns
    }

    mapped = {}

    for canonical, aliases in ALIASES.items():

        for alias in aliases:

            key = re.sub(
                r"[\s_-]+",
                " ",
                alias.lower()
            ).strip()

            if key in lookup:
                mapped[canonical] = lookup[key]
                break

    for key, original in mapped.items():

        if original != key:
            df[key] = df[original]

    # Convert numeric columns

    for col in [
        "price",
        "reviews",
        "ratings",
        "availability",
        "minimum_nights"
    ]:

        if col in df:

            df[col] = pd.to_numeric(
                df[col].astype(str).str.replace(
                    r"[$,]",
                    "",
                    regex=True
                ),
                errors="coerce"
            )

    # Convert date column

    if "last_review" in df:

        df["last_review"] = pd.to_datetime(
            df["last_review"],
            errors="coerce"
        )

        df["review_month"] = (
            df["last_review"].dt.month_name()
        )

    # Default columns

    defaults = {
        "name": "Unnamed listing",
        "host_name": "Unknown host",
        "neighbourhood_group": "Not specified",
        "neighbourhood": "Not specified",
        "room_type": "Not specified"
    }

    for col, value in defaults.items():

        if col not in df:
            df[col] = value

    for col in [
        "price",
        "ratings",
        "availability",
        "reviews"
    ]:

        if col not in df:
            df[col] = np.nan

    df["reviews"] = df["reviews"].fillna(0)

    return df, mapped


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def money(value):

    if pd.isna(value):
        return "—"

    return f"${value:,.0f}"


def metric(label, value):

    st.markdown(
        f"""
        <div class="metric">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def chart_layout(fig, height=390):

    fig.update_layout(
        height=height,
        margin=dict(l=10, r=15, t=45, b=10),
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(
            family="DM Sans",
            color="#334e68"
        ),
        title_font=dict(
            size=16,
            color="#102a43"
        ),
        legend_title_text=""
    )

    fig.update_xaxes(showgrid=False)

    fig.update_yaxes(
        gridcolor="#edf2f7",
        zeroline=False
    )

    return fig


# ==========================================
# DASHBOARD HEADER
# ==========================================

st.markdown("""
<div class="hero">
    <h1>🏡 Airbnb Market Intelligence</h1>
    <p>
    Explore listing distribution, pricing, availability,
    host performance and guest engagement.
    </p>
</div>
""", unsafe_allow_html=True)


# ==========================================
# SIDEBAR FILE UPLOAD
# ==========================================

with st.sidebar:

    st.markdown("## 📂 Your Dataset")

    st.caption(
        "Upload your main Airbnb dataset here."
    )

    upload = st.file_uploader(
        "Upload Airbnb data",
        type=["csv", "xlsx", "xls", "parquet"]
    )

    st.markdown("---")

    st.markdown("### About this dashboard")

    st.caption(
        "Interactive Airbnb analytics dashboard."
    )

    st.caption(
        "Your dataset does not need to be stored on GitHub."
    )


# ==========================================
# WAITING FOR DATA
# ==========================================

if upload is None:

    st.markdown(
        "### Welcome to Airbnb Market Intelligence"
    )

    st.write(
        "Upload your main dataset using the sidebar "
        "to start exploring your Airbnb business data."
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        metric("SUPPORTED FORMATS", "CSV / Excel")

    with c2:
        metric("ALSO SUPPORTED", "Parquet")

    with c3:
        metric("DASHBOARD SECTIONS", "6")

    st.info(
        "Expected fields include NAME, host name, "
        "neighbourhood group, room type, price, "
        "number of reviews and availability 365."
    )

    st.stop()


# ==========================================
# LOAD DATASET
# ==========================================

try:

    raw_df = read_data(upload)

    df, mapped = clean_data(raw_df)

except Exception as e:

    st.error(f"Unable to load dataset: {e}")

    st.stop()


if df.empty:

    st.error("Your uploaded dataset is empty.")

    st.stop()


# ==========================================
# SIDEBAR FILTERS
# ==========================================

with st.sidebar:

    st.markdown("---")

    st.markdown("## 🎛️ Explore Filters")

    groups = sorted(
        df["neighbourhood_group"]
        .dropna()
        .astype(str)
        .unique()
    )

    selected_groups = st.multiselect(
        "Neighbourhood Group",
        groups,
        default=groups
    )

    rooms = sorted(
        df["room_type"]
        .dropna()
        .astype(str)
        .unique()
    )

    selected_rooms = st.multiselect(
        "Room Type",
        rooms,
        default=rooms
    )

    nhoods = sorted(
        df["neighbourhood"]
        .dropna()
        .astype(str)
        .unique()
    )

    selected_nhoods = st.multiselect(
        "Neighbourhood",
        nhoods
    )

    price_max = (
        float(df["price"].quantile(.99))
        if df["price"].notna().any()
        else 1000
    )

    price_max = max(price_max, 1)

    price_range = st.slider(
        "Price Range ($)",
        0.0,
        price_max,
        (0.0, price_max),
        step=max(price_max / 100, 1.0)
    )

    search = st.text_input(
        "Search Listing or Host",
        placeholder="Type a name..."
    )


# ==========================================
# APPLY FILTERS
# ==========================================

filtered = df.copy()

if selected_groups:

    filtered = filtered[
        filtered["neighbourhood_group"]
        .astype(str)
        .isin(selected_groups)
    ]

if selected_rooms:

    filtered = filtered[
        filtered["room_type"]
        .astype(str)
        .isin(selected_rooms)
    ]

if selected_nhoods:

    filtered = filtered[
        filtered["neighbourhood"]
        .astype(str)
        .isin(selected_nhoods)
    ]

if filtered["price"].notna().any():

    filtered = filtered[
        filtered["price"].isna()
        | filtered["price"].between(*price_range)
    ]

if search:

    mask = (
        filtered["name"].astype(str).str.contains(
            search,
            case=False,
            na=False
        )
        |
        filtered["host_name"].astype(str).str.contains(
            search,
            case=False,
            na=False
        )
    )

    filtered = filtered[mask]


st.caption(
    f"Showing {len(filtered):,} of {len(df):,} listings "
    f" | File: {upload.name}"
)

if filtered.empty:

    st.warning(
        "No listings match your selected filters."
    )

    st.stop()


# ==========================================
# DASHBOARD NAVIGATION
# ==========================================

pages = [
    "Overview",
    "Location Insights",
    "Pricing",
    "Availability",
    "Hosts & Guests",
    "Explore Data"
]

page = st.radio(
    "Dashboard",
    pages,
    horizontal=True,
    label_visibility="collapsed"
)


# ==========================================
# PAGE 1: OVERVIEW
# ==========================================

if page == "Overview":

    st.markdown(
        '<div class="section-title">Market at a Glance</div>',
        unsafe_allow_html=True
    )

    a, b, c, d, e = st.columns(5)

    with a:
        metric("LISTINGS", f"{len(filtered):,}")

    with b:
        metric(
            "HOSTS",
            f"{filtered.host_name.nunique():,}"
        )

    with c:
        metric(
            "AVERAGE PRICE",
            money(filtered.price.mean())
        )

    with d:
        rating = (
            f"{filtered.ratings.mean():.2f}/5"
            if filtered.ratings.notna().any()
            else "—"
        )

        metric("AVG RATING", rating)

    with e:
        metric(
            "TOTAL REVIEWS",
            f"{filtered.reviews.sum():,.0f}"
        )

    left, right = st.columns(2)

    with left:

        counts = (
            filtered.neighbourhood_group
            .value_counts()
            .reset_index()
        )

        counts.columns = [
            "Neighbourhood Group",
            "Listings"
        ]

        fig = px.bar(
            counts,
            x="Neighbourhood Group",
            y="Listings",
            color="Neighbourhood Group",
            title="Listings by Neighbourhood Group",
            color_discrete_sequence=px.colors.sequential.Teal
        )

        st.plotly_chart(
            chart_layout(fig),
            use_container_width=True
        )

    with right:

        counts = (
            filtered.room_type
            .value_counts()
            .reset_index()
        )

        counts.columns = ["Room Type", "Listings"]

        fig = px.pie(
            counts,
            names="Room Type",
            values="Listings",
            hole=.62,
            title="Room Type Distribution"
        )

        fig.update_traces(
            textposition="inside",
            textinfo="percent+label"
        )

        st.plotly_chart(
            chart_layout(fig),
            use_container_width=True
        )

    left, right = st.columns(2)

    with left:

        fig = px.histogram(
            filtered.dropna(subset=["price"]),
            x="price",
            nbins=45,
            title="Listing Price Distribution",
            color_discrete_sequence=["#178b8c"]
        )

        st.plotly_chart(
            chart_layout(fig),
            use_container_width=True
        )

    with right:

        if filtered.availability.notna().any():

            fig = px.histogram(
                filtered.dropna(
                    subset=["availability"]
                ),
                x="availability",
                nbins=35,
                title="Availability Across the Year",
                color_discrete_sequence=["#f4a261"]
            )

            st.plotly_chart(
                chart_layout(fig),
                use_container_width=True
            )


# ==========================================
# PAGE 2: LOCATION INSIGHTS
# ==========================================

elif page == "Location Insights":

    st.markdown(
        '<div class="section-title">Location Analysis</div>',
        unsafe_allow_html=True
    )

    left, right = st.columns(2)

    with left:

        counts = (
            filtered.neighbourhood_group
            .value_counts()
            .head(15)
            .reset_index()
        )

        counts.columns = ["Area", "Listings"]

        fig = px.bar(
            counts.sort_values("Listings"),
            x="Listings",
            y="Area",
            orientation="h",
            title="Top Neighbourhood Groups",
            color="Listings",
            color_continuous_scale="Teal"
        )

        st.plotly_chart(
            chart_layout(fig, 440),
            use_container_width=True
        )

    with right:

        counts = (
            filtered.neighbourhood
            .value_counts()
            .head(15)
            .reset_index()
        )

        counts.columns = ["Neighbourhood", "Listings"]

        fig = px.bar(
            counts.sort_values("Listings"),
            x="Listings",
            y="Neighbourhood",
            orientation="h",
            title="Top 15 Neighbourhoods",
            color="Listings",
            color_continuous_scale="Blues"
        )

        st.plotly_chart(
            chart_layout(fig, 440),
            use_container_width=True
        )

    if filtered.price.notna().any():

        area = (
            filtered.dropna(subset=["price"])
            .groupby("neighbourhood", as_index=False)
            .agg(
                avg_price=("price", "mean"),
                listings=("name", "count")
            )
            .query("listings >= 3")
            .nlargest(15, "avg_price")
        )

        fig = px.bar(
            area.sort_values("avg_price"),
            x="avg_price",
            y="neighbourhood",
            orientation="h",
            color="listings",
            title="Highest Average-Priced Neighbourhoods",
            labels={
                "avg_price": "Average Price ($)",
                "neighbourhood": "Neighbourhood",
                "listings": "Listings"
            },
            color_continuous_scale="Teal"
        )

        st.plotly_chart(
            chart_layout(fig, 470),
            use_container_width=True
        )


# ==========================================
# PAGE 3: PRICING
# ==========================================

elif page == "Pricing":

    st.markdown(
        '<div class="section-title">Pricing Analysis</div>',
        unsafe_allow_html=True
    )

    priced = filtered.dropna(subset=["price"])

    if priced.empty:

        st.warning("No valid price data found.")

    else:

        a, b, c = st.columns(3)

        with a:
            metric(
                "MEDIAN PRICE",
                money(priced.price.median())
            )

        with b:
            metric(
                "PRICE RANGE",
                f"{money(priced.price.quantile(.25))} - "
                f"{money(priced.price.quantile(.75))}"
            )

        with c:
            metric(
                "HIGHEST PRICE",
                money(priced.price.max())
            )

        left, right = st.columns(2)

        with left:

            fig = px.box(
                priced,
                x="room_type",
                y="price",
                color="room_type",
                points=False,
                title="Price Distribution by Room Type"
            )

            upper = priced.price.quantile(.98)

            fig.update_yaxes(
                range=[0, upper]
            )

            st.plotly_chart(
                chart_layout(fig),
                use_container_width=True
            )

        with right:

            summary = (
                priced.groupby("room_type")["price"]
                .mean()
                .reset_index(name="Average Price")
            )

            fig = px.bar(
                summary,
                x="room_type",
                y="Average Price",
                color="room_type",
                title="Average Price by Room Type"
            )

            st.plotly_chart(
                chart_layout(fig),
                use_container_width=True
            )

        area = (
            priced.groupby("neighbourhood")["price"]
            .mean()
            .reset_index()
            .nlargest(12, "price")
        )

        fig = px.bar(
            area.sort_values("price"),
            x="price",
            y="neighbourhood",
            orientation="h",
            color="price",
            title="Most Expensive Neighbourhoods",
            labels={
                "price": "Average Price ($)",
                "neighbourhood": "Neighbourhood"
            },
            color_continuous_scale="Teal"
        )

        st.plotly_chart(
            chart_layout(fig, 430),
            use_container_width=True
        )


# ==========================================
# PAGE 4: AVAILABILITY
# ==========================================

elif page == "Availability":

    st.markdown(
        '<div class="section-title">Availability Analysis</div>',
        unsafe_allow_html=True
    )

    avail = filtered.dropna(
        subset=["availability"]
    ).copy()

    if avail.empty:

        st.info("Availability data not found.")

    else:

        a, b, c = st.columns(3)

        with a:
            metric(
                "AVERAGE DAYS",
                f"{avail.availability.mean():.1f}"
            )

        with b:
            metric(
                "MEDIAN DAYS",
                f"{avail.availability.median():.0f}"
            )

        with c:
            metric(
                "FULLY AVAILABLE",
                f"{(avail.availability >= 365).mean()*100:.1f}%"
            )

        avail["Availability Band"] = pd.cut(
            avail.availability,
            [-1, 60, 180, 300, 366],
            labels=[
                "Low",
                "Moderate",
                "High",
                "Very High"
            ]
        )

        left, right = st.columns(2)

        with left:

            counts = (
                avail["Availability Band"]
                .value_counts()
                .reset_index()
            )

            counts.columns = [
                "Availability Band",
                "Listings"
            ]

            fig = px.bar(
                counts,
                x="Availability Band",
                y="Listings",
                color="Availability Band",
                title="Availability Categories"
            )

            st.plotly_chart(
                chart_layout(fig),
                use_container_width=True
            )

        with right:

            fig = px.scatter(
                avail.sample(
                    min(2500, len(avail)),
                    random_state=7
                ),
                x="price",
                y="availability",
                color="room_type",
                hover_name="name",
                title="Price vs Availability"
            )

            st.plotly_chart(
                chart_layout(fig),
                use_container_width=True
            )

        if "review_month" in avail:

            trend = (
                avail.dropna(subset=["review_month"])
                .groupby("review_month")["availability"]
                .mean()
                .reset_index()
            )

            fig = px.bar(
                trend,
                x="review_month",
                y="availability",
                title="Availability by Review Month"
            )

            st.plotly_chart(
                chart_layout(fig),
                use_container_width=True
            )


# ==========================================
# PAGE 5: HOSTS & GUESTS
# ==========================================

elif page == "Hosts & Guests":

    st.markdown(
        '<div class="section-title">Host & Guest Analysis</div>',
        unsafe_allow_html=True
    )

    left, right = st.columns(2)

    with left:

        hosts = (
            filtered.groupby("host_name")
            .agg(
                listings=("name", "count"),
                avg_rating=("ratings", "mean"),
                reviews=("reviews", "sum")
            )
            .reset_index()
            .nlargest(12, "listings")
        )

        fig = px.bar(
            hosts.sort_values("listings"),
            x="listings",
            y="host_name",
            orientation="h",
            color="listings",
            title="Top Hosts by Number of Listings",
            color_continuous_scale="Teal"
        )

        st.plotly_chart(
            chart_layout(fig, 430),
            use_container_width=True
        )

    with right:

        rooms = (
            filtered.groupby("room_type")["ratings"]
            .mean()
            .reset_index(name="Average Rating")
        )

        fig = px.bar(
            rooms,
            x="room_type",
            y="Average Rating",
            color="room_type",
            title="Average Rating by Room Type"
        )

        st.plotly_chart(
            chart_layout(fig, 430),
            use_container_width=True
        )

    sample = filtered.dropna(
        subset=["price"]
    ).sample(
        min(2500, len(filtered)),
        random_state=7
    )

    fig = px.scatter(
        sample,
        x="price",
        y="reviews",
        color="room_type",
        hover_name="name",
        title="Price vs Guest Reviews"
    )

    st.plotly_chart(
        chart_layout(fig, 420),
        use_container_width=True
    )


# ==========================================
# PAGE 6: EXPLORE DATA
# ==========================================

else:

    st.markdown(
        '<div class="section-title">Explore Your Dataset</div>',
        unsafe_allow_html=True
    )

    cols = [
        col for col in [
            "name",
            "host_name",
            "neighbourhood_group",
            "neighbourhood",
            "room_type",
            "price",
            "reviews",
            "ratings",
            "availability",
            "minimum_nights"
        ]
        if col in filtered.columns
    ]

    sort_col = st.selectbox(
        "Sort Table By",
        cols
    )

    ascending = st.toggle(
        "Ascending Order",
        value=False
    )

    st.dataframe(
        filtered[cols].sort_values(
            sort_col,
            ascending=ascending,
            na_position="last"
        ),
        use_container_width=True,
        height=520,
        hide_index=True
    )

    csv = filtered.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "⬇️ Download Filtered Data",
        csv,
        file_name="airbnb_filtered_data.csv",
        mime="text/csv"
    )

    with st.expander("Dataset Profile"):

        st.write(
            f"Rows: {len(raw_df):,} | "
            f"Columns: {len(raw_df.columns):,}"
        )

        st.write("Detected columns:", mapped)

        st.dataframe(
            pd.DataFrame({
                "Column": raw_df.columns,
                "Data Type": raw_df.dtypes.astype(str).values,
                "Missing Values": raw_df.isna().sum().values
            }),
            use_container_width=True,
            hide_index=True
        )


# ==========================================
# FOOTER
# ==========================================

st.markdown("---")

st.markdown(
    """
    <p style="text-align:center;color:#718096;">
    Airbnb Market Intelligence Dashboard |
    Built with Python, Streamlit, Pandas & Plotly
    </p>
    """,
    unsafe_allow_html=True
)

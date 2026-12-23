
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from io import BytesIO

# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Airbnb Market Intelligence",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# CUSTOM CSS - HIGH CONTRAST DESIGN
# =========================================================


st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #f3f6fb !important;
}

/* Main text */
html, body, [class*="st-"] {
    color: #172b4d;
}

/* Streamlit top header */
header[data-testid="stHeader"] {
    background-color: #f3f6fb !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #e8eef7 !important;
}

/* Sidebar headings */
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] p {
    color: #172b4d !important;
}

/* Dashboard banner */
.main-header {
    background: linear-gradient(110deg, #12344d, #087e83) !important;
    padding: 32px !important;
    border-radius: 18px !important;
    margin-bottom: 25px !important;
}

.main-header h1 {
    color: #ffffff !important;
    font-size: 34px !important;
    font-weight: 800 !important;
}

.main-header p {
    color: #ffffff !important;
    font-size: 16px !important;
}

/* Section headings */
h1, h2, h3, h4 {
    color: #12344d !important;
}

/* Metrics */
[data-testid="stMetric"] {
    background: #ffffff !important;
    padding: 18px !important;
    border-radius: 14px !important;
    border: 1px solid #dce4ef !important;
}

[data-testid="stMetricLabel"] {
    color: #52647a !important;
}

[data-testid="stMetricValue"] {
    color: #12344d !important;
}

/* File uploader */
section[data-testid="stFileUploaderDropzone"] {
    background-color: #ffffff !important;
    border: 2px dashed #087e83 !important;
    border-radius: 12px !important;
}

section[data-testid="stFileUploaderDropzone"] * {
    color: #12344d !important;
}

section[data-testid="stFileUploaderDropzone"] button {
    background-color: #087e83 !important;
    color: white !important;
    border: none !important;
}

/* Inputs */
div[data-baseweb="select"] > div {
    background-color: #ffffff !important;
    color: #12344d !important;
}

input, textarea {
    background-color: #ffffff !important;
    color: #12344d !important;
}

/* Information boxes */
div[data-testid="stAlert"] {
    background-color: #e0f2f1 !important;
    color: #12344d !important;
    border: 1px solid #087e83 !important;
}

/* Buttons */
.stButton button,
.stDownloadButton button {
    background-color: #087e83 !important;
    color: #ffffff !important;
    border-radius: 9px !important;
    border: none !important;
    font-weight: 600 !important;
}

/* Charts and tables */
div[data-testid="stPlotlyChart"],
div[data-testid="stDataFrame"] {
    background-color: #ffffff !important;
    border-radius: 12px !important;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# HEADER
# =========================================================


st.markdown("""
<div class="main-header">
    <h1 style="color:white !important;">
        🏠 Airbnb Market Intelligence
    </h1>
    <p style="color:white !important;">
        Explore listing distribution, pricing, availability,
        host performance and guest engagement.
    </p>
</div>
""", unsafe_allow_html=True)


# =========================================================
# DATA LOADING
# =========================================================

@st.cache_data(show_spinner=False)
def load_data(file_bytes, file_name):

    extension = file_name.lower().split(".")[-1]

    if extension == "csv":
        try:
            return pd.read_csv(BytesIO(file_bytes))
        except UnicodeDecodeError:
            return pd.read_csv(BytesIO(file_bytes), encoding="latin1")

    elif extension in ["xlsx", "xls"]:
        return pd.read_excel(BytesIO(file_bytes))

    elif extension == "parquet":
        return pd.read_parquet(BytesIO(file_bytes))

    else:
        raise ValueError("Unsupported file format")


# =========================================================
# COLUMN DETECTION
# =========================================================

def find_column(df, possible_names):

    lookup = {
        str(col).strip().lower().replace(" ", "_"): col
        for col in df.columns
    }

    for name in possible_names:
        key = name.lower().replace(" ", "_")

        if key in lookup:
            return lookup[key]

    return None


def prepare_data(df):

    df = df.copy()

    # Common Airbnb column names
    column_aliases = {
        "price": [
            "price", "nightly_price", "listing_price"
        ],
        "room_type": [
            "room_type", "roomtype"
        ],
        "neighbourhood": [
            "neighbourhood", "neighborhood",
            "neighbourhood_cleansed",
            "neighborhood_cleansed"
        ],
        "neighbourhood_group": [
            "neighbourhood_group",
            "neighborhood_group",
            "neighbourhood_group_cleansed"
        ],
        "latitude": [
            "latitude", "lat"
        ],
        "longitude": [
            "longitude", "long", "lon", "lng"
        ],
        "reviews": [
            "number_of_reviews", "reviews",
            "review_count"
        ],
        "rating": [
            "review_scores_rating", "rating",
            "reviews_rating"
        ],
        "availability": [
            "availability_365", "availability"
        ],
        "host_id": [
            "host_id"
        ],
        "host_name": [
            "host_name"
        ],
        "listing_id": [
            "id", "listing_id"
        ],
        "minimum_nights": [
            "minimum_nights"
        ]
    }

    rename_mapping = {}

    for standard_name, aliases in column_aliases.items():

        original_column = find_column(df, aliases)

        if original_column is not None:
            rename_mapping[original_column] = standard_name

    df = df.rename(columns=rename_mapping)

    # Remove duplicate column names after renaming
    df = df.loc[:, ~df.columns.duplicated()]

    # Convert numeric columns
    numeric_columns = [
        "price",
        "latitude",
        "longitude",
        "reviews",
        "rating",
        "availability",
        "minimum_nights"
    ]

    for col in numeric_columns:

        if col in df.columns:

            if df[col].dtype == "object":

                df[col] = (
                    df[col]
                    .astype(str)
                    .str.replace(r"[$,]", "", regex=True)
                )

            df[col] = pd.to_numeric(
                df[col],
                errors="coerce"
            )

    # Remove invalid prices
    if "price" in df.columns:
        df.loc[df["price"] <= 0, "price"] = np.nan

    # Remove invalid coordinates
    if "latitude" in df.columns:
        df.loc[
            ~df["latitude"].between(-90, 90),
            "latitude"
        ] = np.nan

    if "longitude" in df.columns:
        df.loc[
            ~df["longitude"].between(-180, 180),
            "longitude"
        ] = np.nan

    return df


# =========================================================
# CHART THEME
# =========================================================

CHART_COLORS = [
    "#087e83",
    "#219ebc",
    "#4c78a8",
    "#f4a261",
    "#e76f51",
    "#8e7dbe",
    "#2a9d8f"
]

def style_chart(fig, height=400):

    fig.update_layout(
        height=height,
        template="plotly_white",
        font=dict(
            family="Arial",
            size=13,
            color="#172b4d"
        ),
        title_font=dict(
            size=17,
            color="#12344d"
        ),
        paper_bgcolor="white",
        plot_bgcolor="white",
        margin=dict(l=35, r=25, t=65, b=40),
        hoverlabel=dict(
            bgcolor="white",
            font_size=13,
            font_color="#172b4d"
        ),
        legend=dict(
            font=dict(color="#172b4d")
        )
    )

    fig.update_xaxes(
        showgrid=True,
        gridcolor="#edf1f5",
        zeroline=False
    )

    fig.update_yaxes(
        showgrid=True,
        gridcolor="#edf1f5",
        zeroline=False
    )

    return fig


# =========================================================
# FILE UPLOADER
# =========================================================

st.sidebar.title("📂 Dashboard Controls")

uploaded_file = st.sidebar.file_uploader(
    "Upload Airbnb Dataset",
    type=["csv", "xlsx", "xls", "parquet"]
)


if uploaded_file is None:

    st.markdown("""
    <div style="
        background: #ffffff;
        padding: 25px;
        border-radius: 15px;
        border-left: 6px solid #087e83;
        margin-bottom: 25px;
    ">
        <h2 style="color:#12344d;">
            👋 Welcome to Airbnb Analytics!
        </h2>
        <p style="color:#52647a; font-size:16px;">
            Upload your Airbnb dataset using the sidebar
            to explore the market through interactive analytics.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("🚀 Dashboard Features")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div style="background:white;padding:20px;
        border-radius:12px;border-top:5px solid #087e83;">
            <h3>📊 Market Overview</h3>
            <p>Explore listings, hosts, prices and reviews.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div style="background:white;padding:20px;
        border-radius:12px;border-top:5px solid #219ebc;">
            <h3>🗺️ Interactive Map</h3>
            <p>Explore Airbnb listing locations.</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div style="background:white;padding:20px;
        border-radius:12px;border-top:5px solid #f4a261;">
            <h3>💰 Pricing Analysis</h3>
            <p>Understand pricing trends and room types.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    st.subheader("📈 More Features")

    st.markdown("""
    - 🏘️ Neighbourhood insights
    - 📅 Availability analysis
    - 👥 Host and guest performance
    - 📥 Download filtered datasets
    """)

    st.info("👈 Upload your CSV, Excel or Parquet dataset from the sidebar.")

    st.stop()


# =========================================================
# PROCESS DATA
# =========================================================

try:

    with st.spinner("Loading and preparing your dataset..."):

        raw_df = load_data(
            uploaded_file.getvalue(),
            uploaded_file.name
        )

        df = prepare_data(raw_df)

except Exception as e:

    st.error(f"Unable to load dataset: {e}")
    st.stop()


if df.empty:
    st.error("Your uploaded dataset is empty.")
    st.stop()


# =========================================================
# DATASET INFORMATION
# =========================================================

st.sidebar.success("Dataset loaded successfully!")

st.sidebar.write(f"**Rows:** {len(df):,}")
st.sidebar.write(f"**Columns:** {len(df.columns):,}")


# =========================================================
# FILTERS
# =========================================================

st.sidebar.markdown("---")
st.sidebar.subheader("🔎 Filters")

filtered_df = df.copy()

# Neighbourhood group
if "neighbourhood_group" in df.columns:

    groups = sorted(
        df["neighbourhood_group"]
        .dropna()
        .astype(str)
        .unique()
    )

    selected_groups = st.sidebar.multiselect(
        "Neighbourhood Group",
        groups,
        default=groups
    )

    filtered_df = filtered_df[
        filtered_df["neighbourhood_group"]
        .astype(str)
        .isin(selected_groups)
    ]


# Neighbourhood
if "neighbourhood" in filtered_df.columns:

    neighbourhoods = sorted(
        filtered_df["neighbourhood"]
        .dropna()
        .astype(str)
        .unique()
    )

    selected_neighbourhoods = st.sidebar.multiselect(
        "Neighbourhood",
        neighbourhoods,
        default=neighbourhoods
    )

    filtered_df = filtered_df[
        filtered_df["neighbourhood"]
        .astype(str)
        .isin(selected_neighbourhoods)
    ]


# Room type
if "room_type" in filtered_df.columns:

    room_types = sorted(
        filtered_df["room_type"]
        .dropna()
        .astype(str)
        .unique()
    )

    selected_rooms = st.sidebar.multiselect(
        "Room Type",
        room_types,
        default=room_types
    )

    filtered_df = filtered_df[
        filtered_df["room_type"]
        .astype(str)
        .isin(selected_rooms)
    ]


# Price filter
if "price" in filtered_df.columns:

    valid_prices = filtered_df["price"].dropna()

    if not valid_prices.empty:

        min_price = float(valid_prices.min())
        max_price = float(valid_prices.max())

        if min_price < max_price:

            price_range = st.sidebar.slider(
                "Price Range",
                min_value=min_price,
                max_value=max_price,
                value=(min_price, max_price)
            )

            filtered_df = filtered_df[
                filtered_df["price"].between(
                    price_range[0],
                    price_range[1]
                )
            ]


st.sidebar.markdown("---")

if st.sidebar.button("🔄 Reset Filters"):

    st.rerun()


# =========================================================
# NAVIGATION
# =========================================================

st.sidebar.subheader("📌 Navigation")

page = st.sidebar.selectbox(
    "Select Dashboard Page",
    [
        "Overview",
        "Location Insights",
        "Interactive Map",
        "Pricing Analysis",
        "Availability",
        "Hosts & Guests",
        "Explore Data"
    ]
)


# =========================================================
# KPI CALCULATIONS
# =========================================================

total_listings = len(filtered_df)

if "host_id" in filtered_df.columns:
    total_hosts = filtered_df["host_id"].nunique()
else:
    total_hosts = 0

if "price" in filtered_df.columns:
    avg_price = filtered_df["price"].mean()
else:
    avg_price = np.nan

if "rating" in filtered_df.columns:
    avg_rating = filtered_df["rating"].mean()
else:
    avg_rating = np.nan

if "reviews" in filtered_df.columns:
    total_reviews = filtered_df["reviews"].sum()
else:
    total_reviews = 0


# =========================================================
# OVERVIEW PAGE
# =========================================================

if page == "Overview":

    st.markdown(
        '<div class="section-title">📊 Market at a Glance</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric(
        "Total Listings",
        f"{total_listings:,}"
    )

    c2.metric(
        "Total Hosts",
        f"{total_hosts:,}"
    )

    c3.metric(
        "Average Price",
        f"${avg_price:,.0f}" if pd.notna(avg_price) else "N/A"
    )

    c4.metric(
        "Average Rating",
        f"{avg_rating:.2f}/5" if pd.notna(avg_rating) else "N/A"
    )

    c5.metric(
        "Total Reviews",
        f"{total_reviews:,.0f}"
    )

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Listings by Neighbourhood Group")

        if "neighbourhood_group" in filtered_df.columns:

            chart_data = (
                filtered_df["neighbourhood_group"]
                .value_counts()
                .reset_index()
            )

            chart_data.columns = [
                "Neighbourhood Group",
                "Listings"
            ]

            fig = px.bar(
                chart_data,
                x="Neighbourhood Group",
                y="Listings",
                color="Neighbourhood Group",
                color_discrete_sequence=CHART_COLORS,
                text_auto=True
            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )

        else:
            st.info("Neighbourhood group column not found.")

    with col2:

        st.subheader("Room Type Distribution")

        if "room_type" in filtered_df.columns:

            room_data = (
                filtered_df["room_type"]
                .value_counts()
                .reset_index()
            )

            room_data.columns = ["Room Type", "Listings"]

            fig = px.pie(
                room_data,
                names="Room Type",
                values="Listings",
                hole=0.55,
                color_discrete_sequence=CHART_COLORS
            )

            fig.update_traces(
                textposition="inside",
                textinfo="percent+label"
            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )

        else:
            st.info("Room type column not found.")

    col3, col4 = st.columns(2)

    with col3:

        st.subheader("Listing Price Distribution")

        if "price" in filtered_df.columns:

            fig = px.histogram(
                filtered_df.dropna(subset=["price"]),
                x="price",
                nbins=40,
                color_discrete_sequence=["#078b8c"],
                labels={"price": "Price per Night"}
            )

            fig.update_layout(
                bargap=0.05
            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )

        else:
            st.info("Price column not found.")

    with col4:

        st.subheader("Availability Across Listings")

        if "availability" in filtered_df.columns:

            fig = px.histogram(
                filtered_df.dropna(subset=["availability"]),
                x="availability",
                nbins=30,
                color_discrete_sequence=["#f4a261"],
                labels={
                    "availability": "Available Days"
                }
            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )

        else:
            st.info("Availability column not found.")


# =========================================================
# LOCATION INSIGHTS
# =========================================================

elif page == "Location Insights":

    st.title("🏘️ Location Insights")

    if "neighbourhood" in filtered_df.columns:

        location_data = (
            filtered_df
            .groupby("neighbourhood", as_index=False)
            .agg(Listings=("neighbourhood", "size"))
            .sort_values("Listings", ascending=False)
            .head(15)
        )

        fig = px.bar(
            location_data,
            x="Listings",
            y="neighbourhood",
            orientation="h",
            color="Listings",
            color_continuous_scale="Teal",
            title="Top 15 Neighbourhoods by Listing Count"
        )

        fig.update_layout(
            yaxis={"categoryorder": "total ascending"}
        )

        st.plotly_chart(
            style_chart(fig, 500),
            use_container_width=True
        )

    if (
        "neighbourhood_group" in filtered_df.columns
        and "price" in filtered_df.columns
    ):

        st.subheader("Average Price by Neighbourhood Group")

        price_data = (
            filtered_df
            .groupby("neighbourhood_group", as_index=False)
            ["price"]
            .mean()
            .sort_values("price", ascending=False)
        )

        fig = px.bar(
            price_data,
            x="neighbourhood_group",
            y="price",
            color="price",
            color_continuous_scale="Teal",
            title="Average Listing Price"
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )


# =========================================================
# INTERACTIVE MAP
# =========================================================

elif page == "Interactive Map":

    st.title("🗺️ Airbnb Listing Map")

    if (
        "latitude" not in filtered_df.columns
        or "longitude" not in filtered_df.columns
    ):

        st.warning(
            "Latitude and longitude columns were not found. "
            "Your dataset needs location coordinates to display this map."
        )

    else:

        map_df = filtered_df.dropna(
            subset=["latitude", "longitude"]
        ).copy()

        if map_df.empty:

            st.warning("No valid location coordinates are available.")

        else:

            st.write(
                f"Displaying {len(map_df):,} listings with valid coordinates."
            )

            # Avoid rendering too many points in the browser
            map_limit = st.selectbox(
                "Map detail",
                [1000, 3000, 5000, 10000],
                index=1
            )

            if len(map_df) > map_limit:

                map_df = map_df.sample(
                    map_limit,
                    random_state=42
                )

                st.caption(
                    f"Showing a sample of {map_limit:,} listings "
                    "for better map performance."
                )

            hover_columns = {}

            for col in [
                "price",
                "room_type",
                "neighbourhood",
                "neighbourhood_group",
                "rating",
                "reviews"
            ]:

                if col in map_df.columns:
                    hover_columns[col] = True

            map_color = None

            if "price" in map_df.columns:
                map_color = "price"

            fig = px.scatter_mapbox(
                map_df,
                lat="latitude",
                lon="longitude",
                color=map_color,
                hover_name=(
                    "neighbourhood"
                    if "neighbourhood" in map_df.columns
                    else None
                ),
                hover_data=hover_columns,
                color_continuous_scale="Teal",
                zoom=10,
                height=650,
                opacity=0.65,
                title="Explore Airbnb Listings by Location"
            )

            fig.update_layout(
                mapbox_style="open-street-map",
                mapbox_center={
                    "lat": map_df["latitude"].mean(),
                    "lon": map_df["longitude"].mean()
                },
                margin={
                    "l": 0,
                    "r": 0,
                    "t": 55,
                    "b": 0
                },
                paper_bgcolor="white",
                font_color="#172b4d"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            if "neighbourhood" in map_df.columns:

                st.subheader("Listings by Location")

                location_counts = (
                    map_df["neighbourhood"]
                    .value_counts()
                    .head(10)
                    .reset_index()
                )

                location_counts.columns = [
                    "Neighbourhood",
                    "Listings"
                ]

                st.dataframe(
                    location_counts,
                    use_container_width=True,
                    hide_index=True
                )


# =========================================================
# PRICING ANALYSIS
# =========================================================

elif page == "Pricing Analysis":

    st.title("💰 Pricing Analysis")

    if "price" not in filtered_df.columns:

        st.warning("Price column not found.")

    else:

        price_df = filtered_df.dropna(subset=["price"])

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Average Price",
            f"${price_df['price'].mean():,.2f}"
        )

        c2.metric(
            "Median Price",
            f"${price_df['price'].median():,.2f}"
        )

        c3.metric(
            "Maximum Price",
            f"${price_df['price'].max():,.2f}"
        )

        fig = px.histogram(
            price_df,
            x="price",
            nbins=50,
            title="Price Distribution",
            color_discrete_sequence=["#078b8c"]
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

        if "room_type" in price_df.columns:

            st.subheader("Price Comparison by Room Type")

            fig = px.box(
                price_df,
                x="room_type",
                y="price",
                color="room_type",
                color_discrete_sequence=CHART_COLORS,
                title="Room Type vs Price"
            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )

        if "neighbourhood_group" in price_df.columns:

            st.subheader("Neighbourhood Price Comparison")

            price_group = (
                price_df
                .groupby("neighbourhood_group", as_index=False)
                ["price"]
                .mean()
                .sort_values("price", ascending=False)
            )

            fig = px.bar(
                price_group,
                x="neighbourhood_group",
                y="price",
                color="price",
                color_continuous_scale="Teal"
            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )


# =========================================================
# AVAILABILITY
# =========================================================

elif page == "Availability":

    st.title("📅 Availability Analysis")

    if "availability" not in filtered_df.columns:

        st.warning("Availability column not found.")

    else:

        availability_df = filtered_df.dropna(
            subset=["availability"]
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Average Available Days",
            f"{availability_df['availability'].mean():.1f}"
        )

        c2.metric(
            "Maximum Available Days",
            f"{availability_df['availability'].max():.0f}"
        )

        c3.metric(
            "Listings with Zero Availability",
            f"{(availability_df['availability'] == 0).sum():,}"
        )

        fig = px.histogram(
            availability_df,
            x="availability",
            nbins=30,
            color_discrete_sequence=["#e9a23b"],
            title="Availability Distribution"
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

        if "room_type" in availability_df.columns:

            availability_group = (
                availability_df
                .groupby("room_type", as_index=False)
                ["availability"]
                .mean()
            )

            fig = px.bar(
                availability_group,
                x="room_type",
                y="availability",
                color="room_type",
                color_discrete_sequence=CHART_COLORS,
                title="Average Availability by Room Type"
            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )


# =========================================================
# HOSTS AND GUESTS
# =========================================================

elif page == "Hosts & Guests":

    st.title("👥 Hosts & Guest Engagement")

    col1, col2 = st.columns(2)

    with col1:

        if "host_id" in filtered_df.columns:

            host_counts = (
                filtered_df["host_id"]
                .value_counts()
                .head(10)
                .reset_index()
            )

            host_counts.columns = [
                "Host ID",
                "Listings"
            ]

            fig = px.bar(
                host_counts,
                x="Listings",
                y="Host ID",
                orientation="h",
                title="Top 10 Hosts by Number of Listings",
                color="Listings",
                color_continuous_scale="Teal"
            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )

        else:
            st.info("Host ID column not found.")

    with col2:

        if "reviews" in filtered_df.columns:

            fig = px.histogram(
                filtered_df.dropna(subset=["reviews"]),
                x="reviews",
                nbins=30,
                title="Review Count Distribution",
                color_discrete_sequence=["#219ebc"]
            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )

        else:
            st.info("Review column not found.")

    if (
        "price" in filtered_df.columns
        and "reviews" in filtered_df.columns
    ):

        st.subheader("Price vs Guest Reviews")

        scatter_df = filtered_df.dropna(
            subset=["price", "reviews"]
        )

        if len(scatter_df) > 5000:

            scatter_df = scatter_df.sample(
                5000,
                random_state=42
            )

        fig = px.scatter(
            scatter_df,
            x="price",
            y="reviews",
            color=(
                "room_type"
                if "room_type" in scatter_df.columns
                else None
            ),
            hover_data=[
                c for c in [
                    "neighbourhood",
                    "price",
                    "reviews"
                ]
                if c in scatter_df.columns
            ],
            title="Listing Price vs Number of Reviews",
            opacity=0.6
        )

        st.plotly_chart(
            style_chart(fig, 500),
            use_container_width=True
        )


# =========================================================
# EXPLORE DATA
# =========================================================

elif page == "Explore Data":

    st.title("📋 Explore Airbnb Dataset")

    st.write(
        f"Showing {len(filtered_df):,} filtered records."
    )

    st.subheader("Dataset Preview")

    st.dataframe(
        filtered_df.head(500),
        use_container_width=True,
        height=450
    )

    st.subheader("Column Information")

    info_df = pd.DataFrame({
        "Column": filtered_df.columns,
        "Data Type": [
            str(filtered_df[col].dtype)
            for col in filtered_df.columns
        ],
        "Missing Values": [
            filtered_df[col].isna().sum()
            for col in filtered_df.columns
        ],
        "Unique Values": [
            filtered_df[col].nunique()
            for col in filtered_df.columns
        ]
    })

    st.dataframe(
        info_df,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Download Filtered Dataset")

    csv = filtered_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="📥 Download CSV",
        data=csv,
        file_name="filtered_airbnb_data.csv",
        mime="text/csv"
    )


# =========================================================
# FOOTER
# =========================================================

st.markdown("---")

st.markdown("""
<center>
    <p style="color:#52647a;">
        🏠 Airbnb Market Intelligence Dashboard |
        Built using Python, Streamlit, Pandas and Plotly
    </p>
</center>
""", unsafe_allow_html=True)

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud, STOPWORDS


# Load Data
@st.cache_data
def load_data(nrows=10000):  # load part of big file for performance
    df = pd.read_csv(r"C:\Users\SHANN\Desktop\PLP CODES\Python Assignment8\metadata.csv", nrows=nrows)
    df["publish_time"] = pd.to_datetime(df["publish_time"], errors="coerce")
    df["publish_year"] = df["publish_time"].dt.year
    return df

df = load_data()

# App Layout
st.title("CORD-19 Data Explorer ")
st.write("Simple exploration of COVID-19 research papers")

# Show sample data
st.subheader("Sample of the Data")
st.write(df.head())

# Interactive Widgets
# Year range slider
year_min, year_max = int(df["publish_year"].min()), int(df["publish_year"].max())
year_range = st.slider("Select year range", year_min, year_max, (2020, 2021))

# Filter dataset
df_filtered = df[(df["publish_year"] >= year_range[0]) & (df["publish_year"] <= year_range[1])]

st.write(f"Showing {df_filtered.shape[0]} papers published between {year_range[0]} and {year_range[1]}")

# Dropdown for visualization choice
viz_choice = st.selectbox("Choose a visualization", 
                          ["Publications Over Time", "Top Journals", "Word Cloud"])

# Visualizations
if viz_choice == "Publications Over Time":
    st.subheader("Publications Over Time")
    papers_per_year = df_filtered["publish_year"].value_counts().sort_index()
    
    fig, ax = plt.subplots()
    sns.lineplot(x=papers_per_year.index, y=papers_per_year.values, marker="o", ax=ax)
    ax.set_xlabel("Year")
    ax.set_ylabel("Number of Papers")
    st.pyplot(fig)

elif viz_choice == "Top Journals":
    st.subheader("Top Journals")
    top_journals = df_filtered["journal"].value_counts().head(10)
    
    fig, ax = plt.subplots()
    sns.barplot(x=top_journals.values, y=top_journals.index, ax=ax)
    ax.set_xlabel("Paper Count")
    ax.set_ylabel("Journal")
    st.pyplot(fig)

elif viz_choice == "Word Cloud":
    st.subheader("Word Cloud of Paper Titles")
    text = " ".join(df_filtered["title"].dropna())
    wordcloud = WordCloud(width=800, height=400, background_color="white",
                          stopwords=STOPWORDS, colormap="viridis").generate(text)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.imshow(wordcloud, interpolation="bilinear")
    ax.axis("off")
    st.pyplot(fig)

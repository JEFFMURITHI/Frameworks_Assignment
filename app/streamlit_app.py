# app/streamlit_app.py
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer
from wordcloud import WordCloud

@st.cache_data
def load_data(path="data/metadata.csv", nrows=None):
    df = pd.read_csv(path, nrows=nrows, low_memory=False)
    df['publish_time'] = pd.to_datetime(df['publish_time'], errors='coerce')
    df['year'] = df['publish_time'].dt.year
    df['title'] = df['title'].fillna('').astype(str)
    df['abstract'] = df['abstract'].fillna('').astype(str)
    df['title_word_count'] = df['title'].apply(lambda s: len(s.split()))
    df['abstract_word_count'] = df['abstract'].apply(lambda s: len(s.split()))
    return df

st.set_page_config(page_title="CORD-19 Data Explorer", layout="wide")
st.title("CORD-19 Data Explorer")
st.write("Simple exploration of COVID-19 research papers (metadata)")

# Load data (use nrows for faster load while developing)
df = load_data("data/metadata.csv", nrows=None)

# Sidebar controls
st.sidebar.header("Filters")
min_year = int(df['year'].min())
max_year = int(df['year'].max())
year_range = st.sidebar.slider("Select year range", min_year, max_year, (min_year, max_year))
top_n = st.sidebar.slider("Top N journals", 5, 50, 20)

# Apply filters
df_filtered = df[(df['year'] >= year_range[0]) & (df['year'] <= year_range[1])]

# Show quick metrics
col1, col2, col3 = st.columns(3)
col1.metric("Total papers", len(df_filtered))
col2.metric("Unique journals", df_filtered['journal'].nunique())
col3.metric("Sources", df_filtered['source_x'].nunique())

# Plot publications by year
year_counts = df_filtered['year'].value_counts().sort_index()
fig, ax = plt.subplots(figsize=(8,4))
ax.bar(year_counts.index.astype(int), year_counts.values)
ax.set_xlabel("Year")
ax.set_ylabel("Number of papers")
ax.set_title("Publications by year")
st.pyplot(fig)

# Top journals
top_journals = df_filtered['journal'].fillna('Unknown').value_counts().head(top_n)
fig2, ax2 = plt.subplots(figsize=(8,6))
top_journals[::-1].plot(kind='barh', ax=ax2)
ax2.set_title(f"Top {top_n} journals")
st.pyplot(fig2)

# Word cloud for titles (based on filtered data)
text = " ".join(df_filtered['title'].astype(str).tolist())
if text.strip() == "":
    st.write("No titles available for word cloud.")
else:
    wc = WordCloud(width=800, height=300, background_color='white').generate(text)
    fig3, ax3 = plt.subplots(figsize=(10,4))
    ax3.imshow(wc, interpolation='bilinear')
    ax3.axis('off')
    st.pyplot(fig3)

# Show sample of data
st.header("Sample of filtered data")
st.dataframe(df_filtered[['title','authors','journal','publish_time','source_x']].head(50))

st.write("Downloaded rows:", len(df))

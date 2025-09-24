import pandas as pd
from collections import Counter
import re
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud, STOPWORDS


# Load the metadata.csv file (make sure to update the path if it's not in the same directory)
df = pd.read_csv(r"C:\Users\SHANN\Desktop\PLP CODES\Python Assignment8\metadata.csv", nrows=5000)

# View the first 5 rows
print(df.head())

# Check basic info about the dataset
print(df.info())

# Check the shape (rows, columns)
print("Shape of dataset:", df.shape)

# Preview column names
print("Columns:", df.columns.tolist())

# Identify data types of each column
print("\nData types:")
print(df.dtypes)

# Check for missing values in important columns
important_cols = ["cord_uid", "title", "doi", "publish_time", "journal"]
print("\nMissing values in important columns:")
print(df[important_cols].isnull().sum())

# Generate basic statistics for numerical columns
print("\nDescriptive statistics (numerical columns):")
print(df.describe())

# Count missing values per column
missing = df.isnull().sum().sort_values(ascending=False)
print("Missing values per column:\n", missing.head(15))  # show top 15

# Drop columns with more than 80% missing values
threshold = 0.8 * len(df)
df_cleaned = df.dropna(axis=1, thresh=threshold)

# Drop rows missing essential fields
df_cleaned = df_cleaned.dropna(subset=["title", "publish_time"])

# Fill missing journal names with "Unknown"
if "journal" in df_cleaned.columns:
    df_cleaned["journal"] = df_cleaned["journal"].fillna("Unknown")


print("Shape after cleaning:", df_cleaned.shape)
print("Missing values after cleaning:\n", df_cleaned.isnull().sum().head(10))

df_cleaned.to_csv("metadata_cleaned.csv", index=False)


# convert publish_time to datetime format
df_cleaned["publish_time"] = pd.to_datetime(df_cleaned["publish_time"], errors="coerce")

print(df_cleaned["publish_time"].head())
print(df_cleaned["publish_time"].dtypes)

# Extract year from publication date for time-based analysis
df_cleaned["publish_year"] = df_cleaned["publish_time"].dt.year
print(df_cleaned[["publish_time", "publish_year"]].head())

# Handle missing abstracts (fill with empty string first)
df_cleaned["abstract"] = df_cleaned["abstract"].fillna("")

# Count words
df_cleaned["abstract_word_count"] = df_cleaned["abstract"].apply(lambda x: len(str(x).split()))

print(df_cleaned[["abstract", "abstract_word_count"]].head())

# Group by year and count
papers_per_year = df_cleaned.groupby("publish_year")["cord_uid"].count()

print("Papers by year:")
print(papers_per_year)

# Top 10 journals by publication count
top_journals = df_cleaned["journal"].value_counts().head(10)

print("Top Journals:")
print(top_journals)

# Filter rows where title or abstract mentions covid-19 or coronavirus
df_covid = df_cleaned[
    df_cleaned["title"].str.contains("covid|coronavirus|sars-cov-2|2019-ncov", case=False, na=False) |
    df_cleaned["abstract"].str.contains("covid|coronavirus|sars-cov-2|2019-ncov", case=False, na=False)
]

print("Shape after filtering:", df_covid.shape)

top_journals = df_covid["journal"].value_counts().head(10)
print(top_journals)

from collections import Counter
import re

# Combine all titles into one big string
all_titles = " ".join(df_cleaned["title"].dropna().astype(str))

# Split into words (lowercase, remove punctuation)
words = re.findall(r'\b\w+\b', all_titles.lower())

# Remove common stopwords (very basic list, can expand)
stopwords = {"the", "and", "of", "in", "to", "for", "a", "on", "with", "an", "by", "at", "is"}
filtered_words = [w for w in words if w not in stopwords]

# Count most common words
word_counts = Counter(filtered_words).most_common(20)

print("Most frequent words in titles:")
print(word_counts)

# Plot number of publications over time
# Count papers per year
papers_per_year = df_covid.groupby("publish_year")["cord_uid"].count().reset_index()

plt.figure(figsize=(10,5))
sns.lineplot(data=papers_per_year, x="publish_year", y="cord_uid", marker="o")
plt.title("Number of Publications Over Time")
plt.xlabel("Publication Year")
plt.ylabel("Number of Papers")
plt.grid(True, linestyle="--", alpha=0.6)

# Save the plot as a PNG file
plt.savefig("publications_over_time.png", dpi=300, bbox_inches="tight")

plt.show()

# Bar chart of top publishing journals
top_journals = df_covid["journal"].value_counts().head(10)

plt.figure(figsize=(10,6))
sns.barplot(x=top_journals.values, y=top_journals.index, palette="viridis")
plt.title("Top 10 Publishing Journals")
plt.xlabel("Number of Papers")
plt.ylabel("Journal")

plt.savefig("top_journals.png", dpi=300, bbox_inches="tight")

plt.show()

# Word cloud of paper titles

text = " ".join(df_covid["title"].dropna().astype(str).tolist())

wordcloud = WordCloud(width=1000, height=500, background_color="white",
                      stopwords=STOPWORDS, colormap="viridis").generate(text)

plt.figure(figsize=(12,6))
plt.imshow(wordcloud, interpolation="bilinear")
plt.axis("off")
plt.title("Most Frequent Words in Paper Titles", fontsize=16)

plt.savefig("Wordcloud.png", dpi=300, bbox_inches="tight")

plt.show()

# Distribution of paper counts by source
plt.figure(figsize=(12,6))
sns.countplot(y=df_covid["source_x"], order=df_covid["source_x"].value_counts().index[:10], palette="mako")
plt.title("Distribution of Paper Counts by Source (Top 10)")
plt.xlabel("Number of Papers")
plt.ylabel("Source")

plt.savefig("PaperCounts.png", dpi=300, bbox_inches="tight")

plt.show()


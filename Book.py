# Import Libraries
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans
from sklearn.preprocessing import OneHotEncoder
from scipy.sparse import hstack

# Load Dataset
df = pd.read_csv("/home/ubuntu/Audible_Catalog_Merged.csv") 
df['Description'] = df['Description'].fillna('')
df['Primary Genre'] = df['Ranks and Genre'].str.split(',').str[-1].str.strip()
df['Primary Genre'] = df['Primary Genre'].fillna('Unknown')



# NLP Feature Extraction
vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
tfidf_matrix = vectorizer.fit_transform(df['Description'])

# One-Hot Encode Genres
encoder = OneHotEncoder(sparse_output=True)
genre_matrix = encoder.fit_transform(df[['Primary Genre']])

# Combine Features for Clustering
feature_matrix = hstack([tfidf_matrix, genre_matrix])

# K-Means Clustering
num_clusters = 10
kmeans = KMeans(n_clusters=num_clusters, random_state=42)
df['Cluster'] = kmeans.fit_predict(feature_matrix)

# Cosine Similarity for Content-Based
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

# Recommendation Functions
def content_based_recommend(book_name, top_n=5):
    if book_name not in df['Book Name'].values:
        return pd.DataFrame()
    idx = df[df['Book Name'] == book_name].index[0]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:top_n+1]
    book_indices = [i[0] for i in sim_scores]
    return df.iloc[book_indices][['Book Name','Author','Primary Genre','Rating_x']]

def cluster_based_recommend(book_name, top_n=5):
    if book_name not in df['Book Name'].values:
        return pd.DataFrame()
    cluster_id = df[df['Book Name'] == book_name]['Cluster'].values[0]
    recommendations = df[(df['Cluster']==cluster_id) & (df['Book Name'] != book_name)]
    recommendations = recommendations.sort_values(['Rating_x','Number of Reviews_x'], ascending=False)
    return recommendations[['Book Name','Author','Primary Genre','Rating_x']].head(top_n)

def hybrid_recommend(book_name, top_n=5, weight_content=0.6, weight_cluster=0.4):
    if book_name not in df['Book Name'].values:
        return pd.DataFrame()
    idx = df[df['Book Name'] == book_name].index[0]
    sim_scores = list(enumerate(cosine_sim[idx]))[1:51]
    cluster_id = df.loc[idx, 'Cluster']
    cluster_books = df[df['Cluster']==cluster_id].index.tolist()
    hybrid_scores = {}
    for i, score in sim_scores:
        hybrid_scores[i] = weight_content*score + weight_cluster*(1 if i in cluster_books else 0)
    top_indices = sorted(hybrid_scores.items(), key=lambda x: x[1], reverse=True)[:top_n]
    recommended_indices = [i[0] for i in top_indices]
    return df.iloc[recommended_indices][['Book Name','Author','Primary Genre','Rating_x']]

# Streamlit UI
st.set_page_config(page_title="Audible Insights", layout="wide")
st.title("📚 Audible Insights: Intelligent Book Recommendations")
st.write("Discover personalized book recommendations and explore trends!")

# Tabs for EDA and Recommendations
tab1, tab2 = st.tabs(["EDA & Visualization", "Book Recommendations"])

# Tab 1: EDA & Visualization
with tab1:
    st.header("📊 Exploratory Data Analysis")

    # Top Genres
    genre_counts = df['Primary Genre'].value_counts().head(15)
    st.subheader("Top 15 Genres")
    st.bar_chart(genre_counts)

    # Rating Distribution
    st.subheader("Rating Distribution")
    hist_fig = plt.figure(figsize=(6,4))
    plt.hist(df['Rating_x'].dropna(), bins=20, color='skyblue', edgecolor='black')
    plt.xlabel('Rating')
    plt.ylabel('Number of Books')
    st.pyplot(hist_fig)

    # Reviews vs Rating Scatter
    st.subheader("Reviews vs Ratings")
    scatter_fig = plt.figure(figsize=(6,4))
    plt.scatter(df['Number of Reviews_x'], df['Rating_x'], alpha=0.5)
    plt.xlabel("Number of Reviews")
    plt.ylabel("Rating")
    st.pyplot(scatter_fig)

# Tab 2: Recommendations
with tab2:
    st.header("🔎 Get Personalized Recommendations")

    # Book selection
    book_choice = st.selectbox("Choose a Book", df['Book Name'].dropna().unique())

    # Recommendation Type
    rec_type = st.radio("Recommendation Type", ["Content-Based", "Cluster-Based", "Hybrid"])

    if st.button("Recommend"):
        if rec_type == "Content-Based":
            recs = content_based_recommend(book_choice)
        elif rec_type == "Cluster-Based":
            recs = cluster_based_recommend(book_choice)
        else:
            recs = hybrid_recommend(book_choice)
        
        if not recs.empty:
            st.write(f"Top Recommendations for **{book_choice}** ({rec_type}):")
            st.dataframe(recs.reset_index(drop=True))
        else:
            st.write("No recommendations found. Try another book!")

    # Genre-based exploration
    st.subheader("Or explore by Genre")
    genre_choice = st.selectbox("Select a Genre", df['Primary Genre'].dropna().unique())
    if st.button("Show Top Books by Genre"):
        genre_books = df[df['Primary Genre'] == genre_choice].sort_values(['Rating_x','Number of Reviews_x'], ascending=False).head(10)
        st.write(f"Top Books in **{genre_choice}** Genre:")
        st.dataframe(genre_books[['Book Name','Author','Rating_x','Number of Reviews_x']].reset_index(drop=True))
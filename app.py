import os
import pickle
import streamlit as st
import pandas as pd
from scipy.sparse import csr_matrix

MODEL_DIR = "recommendation_model"

st.set_page_config(page_title="Book Recommendation System", page_icon="📚", layout="wide")

@st.cache_resource
def load_assets():
    required = [
        "item_based_model.pkl",
        "rating_matrix.pkl",
        "popular_books.csv",
        "cf_book_details.csv",
    ]
    missing = [f for f in required if not os.path.exists(os.path.join(MODEL_DIR, f))]
    if missing:
        raise FileNotFoundError(
            "Missing model files: " + ", ".join(missing) +
            ". Run the model-saving cell in the notebook and copy the files "
            "into the recommendation_model folder."
        )

    with open(os.path.join(MODEL_DIR, "item_based_model.pkl"), "rb") as f:
        model = pickle.load(f)
    with open(os.path.join(MODEL_DIR, "rating_matrix.pkl"), "rb") as f:
        rating_matrix = pickle.load(f)

    popular = pd.read_csv(os.path.join(MODEL_DIR, "popular_books.csv"))
    book_details = pd.read_csv(os.path.join(MODEL_DIR, "cf_book_details.csv"))
    item_matrix = csr_matrix(rating_matrix.values).T
    isbn_to_index = {isbn: i for i, isbn in enumerate(rating_matrix.columns)}
    index_to_isbn = {i: isbn for isbn, i in isbn_to_index.items()}
    return model, item_matrix, popular, book_details, isbn_to_index, index_to_isbn

st.title("📚 Book Recommendation System")
st.write("Discover popular books or find books similar to a title you enjoy.")

try:
    model, item_matrix, popular, book_details, isbn_to_index, index_to_isbn = load_assets()
except Exception as exc:
    st.error(str(exc))
    st.info("See README.md for setup and deployment instructions.")
    st.stop()

tab1, tab2 = st.tabs(["⭐ Popular Books", "🔎 Find Similar Books"])

with tab1:
    st.subheader("Top-rated popular books")
    top_n = st.slider("Number of books", min_value=5, max_value=20, value=10)
    display_cols = [
        c for c in ["Book-Title", "Book-Author", "average_rating",
                    "rating_count", "weighted_rating"] if c in popular.columns
    ]
    st.dataframe(popular[display_cols].head(top_n), use_container_width=True, hide_index=True)

with tab2:
    st.subheader("Get recommendations based on a book")
    available = book_details[
        book_details["ISBN"].isin(list(isbn_to_index.keys()))
    ]["Book-Title"].dropna().astype(str).drop_duplicates().sort_values().tolist()

    selected_title = st.selectbox(
        "Choose a book title",
        options=available,
        index=None,
        placeholder="Select a book..."
    )
    number = st.slider("Number of recommendations", 5, 15, 10, key="similar_count")

    if st.button("Recommend books", type="primary"):
        if not selected_title:
            st.warning("Please select a book.")
        else:
            match = book_details[
                book_details["Book-Title"].astype(str) == selected_title
            ]
            if match.empty:
                st.warning("Book details were not found.")
            else:
                selected_isbn = match.iloc[0]["ISBN"]
                selected_index = isbn_to_index.get(selected_isbn)
                if selected_index is None:
                    st.warning("This book is not included in the collaborative-filtering model.")
                else:
                    k = min(number + 1, item_matrix.shape[0])
                    distances, indices = model.kneighbors(
                        item_matrix[selected_index], n_neighbors=k
                    )
                    similar_isbns = [
                        index_to_isbn[int(i)]
                        for i in indices.flatten()
                        if index_to_isbn[int(i)] != selected_isbn
                    ][:number]
                    recs = book_details[
                        book_details["ISBN"].isin(similar_isbns)
                    ].copy()
                    order = {isbn: pos for pos, isbn in enumerate(similar_isbns)}
                    recs["__order"] = recs["ISBN"].map(order)
                    recs = recs.sort_values("__order").drop(columns="__order")
                    st.success(f"Books similar to: {selected_title}")
                    st.dataframe(
                        recs[["Book-Title", "Book-Author", "Publisher"]],
                        use_container_width=True,
                        hide_index=True
                    )

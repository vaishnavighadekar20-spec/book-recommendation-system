# Book Recommendation System – Streamlit Deployment

This folder contains a Streamlit interface for the Book Recommendation System.
It provides:
- Popularity-based book recommendations.
- Item-based collaborative-filtering recommendations using cosine distance and NearestNeighbors.

## 1. Generate the model files in Google Colab

1. Open `Book_Recommendation_System_Model_Building.ipynb`.
2. Upload `Books.csv`, `Ratings.csv`, and `Users.csv` when the notebook requests them.
3. Run all notebook cells from the beginning through the model-building section.
4. Run the updated model-saving cell. It must create these files:

```text
recommendation_model/
├── item_based_model.pkl
├── rating_matrix.pkl
├── isbn_to_index.pkl
├── popular_books.csv
└── cf_book_details.csv
```

5. Download the complete `recommendation_model` folder from Colab (or zip it first).
6. Copy all five files into this project's `recommendation_model/` folder.

## 2. Run locally

Install Python 3.10 or later, open a terminal in this folder, then run:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Streamlit will show a local URL, usually `http://localhost:8501`.

## 3. Deploy online with Streamlit Community Cloud

1. Create a GitHub repository for this project.
2. Upload `app.py`, `requirements.txt`, `README.md`, and the complete `recommendation_model/` folder.
3. Open https://share.streamlit.io/ and sign in with GitHub.
4. Select **Create app**, choose your repository and branch, and set the main file path to `app.py`.
5. Deploy the app. Wait for the build to finish, then open the generated app URL.

## Important notes

- Do not deploy until the five model files have been generated and copied into the folder.
- Pickle files should only be loaded when they were created by you or another trusted source.
- The model files may be large. If GitHub rejects them because of file-size limits, use Git LFS or another appropriate artifact-storage option.
- The app uses the same trained model and data artifacts from the notebook; it does not retrain the model when a visitor opens the app.

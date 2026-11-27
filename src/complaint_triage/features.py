import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

#the router sees only the narrative; issue and sub_issue are chosen after the product on the form (Trap 1)
FEATURE_COLUMNS = ["text"]
FORBIDDEN_COLUMNS = {"issue", "sub_issue", "product", "sub_product", "product_new"}


def build_vectorizer(max_features: int) -> TfidfVectorizer:
    return TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=max_features, sublinear_tf=True, dtype=np.float32)


def feature_text(df):
    leaked = FORBIDDEN_COLUMNS & set(FEATURE_COLUMNS)
    if leaked:
        raise ValueError(f"downstream columns in the features: {sorted(leaked)}")
    return df["text"]

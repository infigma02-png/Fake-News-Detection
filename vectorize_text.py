from sklearn.feature_extraction.text import TfidfVectorizer
import joblib

def create_tfidf(X_train, X_test):
    """Converts text into TF-IDF vectors."""
    vectorizer = TfidfVectorizer(stop_words='english', max_df=0.75)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    joblib.dump(vectorizer, 'tfidf_vectorizer.pkl')
    print(" Text transformed into TF-IDF vectors and vectorizer saved.")
    return X_train_tfidf, X_test_tfidf, vectorizer

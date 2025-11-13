import joblib

# def predict_text(model,vectorizer,sample_text):
#     """Predicts label (FAKE / REAL) for a new piece of news."""
#     model = joblib.load('saved_model.pkl')
#     vectorizer = joblib.load('tfidf_vectorizer.pkl')
#     sample_text="Breaking news scientist discoverd a planet"
#     sample_vector = vectorizer.transform([sample_text])
#     prediction = model.predict(sample_vector)[0]
   
    

#     print(f" Prediction: '{prediction}' for -> {sample_text}")
#     return prediction

def predict_text(model, vectorizer, sample_text):
    """Predicts label (FAKE / REAL) for a new piece of news."""
    # Convert text to TF-IDF vector
    sample_vector = vectorizer.transform([sample_text])

    # Make prediction
    prediction = model.predict(sample_vector)[0]

    # Display result
    print(f"Prediction: '{prediction}' for -> {sample_text}")
    return prediction


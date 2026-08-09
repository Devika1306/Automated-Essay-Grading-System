from flask import Flask, render_template, request

import pandas as pd

from preprocessing import preprocess_text
from similarity import calculate_similarity
from sentiment import analyze_sentiment
from feature_engineering import extract_features

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression

app = Flask(__name__)

# Load dataset
data = pd.read_csv("dataset/ASAP2_train_sourcetexts.csv")

# Preprocess essays
data['cleaned_essay'] = data['full_text'].apply(preprocess_text)

# Features and target
X = data['cleaned_essay']
y = data['score']

# TF-IDF Vectorization
vectorizer = TfidfVectorizer(max_features=5000)

X_vectors = vectorizer.fit_transform(X)

# Train ML model
model = LinearRegression()

model.fit(X_vectors, y)
@app.route('/')
def home():
    return render_template('home.html')


@app.route('/about')
def about():
    return render_template('about.html')


@app.route('/evaluate', methods=['GET', 'POST'])
def evaluate():

    similarity_score = None
    sentiment = None
    predicted_score = None
    refined_score = None

    features = None

    grade = None
    feedback = None

    # Preserve essays after submission
    reference_essay = ""
    student_essay = ""

    if request.method == 'POST':

        # Get essays from webpage
        reference_essay = request.form['reference_essay']
        student_essay = request.form['student_essay']

        # Similarity analysis
        similarity_score = calculate_similarity(
            reference_essay,
            student_essay
        )

        # Sentiment analysis
        sentiment = analyze_sentiment(student_essay)

        # NLP Feature Engineering
        features = extract_features(student_essay)

        # Preprocess essay
        cleaned_essay = preprocess_text(student_essay)

        # Convert essay into vector
        essay_vector = vectorizer.transform([cleaned_essay])

        # Predict ML score
        predicted_score = model.predict(essay_vector)[0]

        predicted_score = round(predicted_score, 2)

        # LLM-based refinement
        # Final score
        refined_score = predicted_score

        # Grade generation
        if refined_score >= 4:

            grade = "A"

            feedback = (
                "Excellent essay with strong content and structure."
            )

        elif refined_score >= 3:

            grade = "B"

            feedback = (
                "Good essay but can be improved further."
            )

        elif refined_score >= 2:

            grade = "C"

            feedback = (
                "Average essay with limited explanation."
            )

        else:

            grade = "D"

            feedback = (
                "Essay needs improvement in clarity and content."
            )

    return render_template(
        'index.html',
        similarity_score=similarity_score,
        sentiment=sentiment,
        predicted_score=predicted_score,
        refined_score=refined_score,
        features=features,
        grade=grade,
        feedback=feedback,
        reference_essay=reference_essay,
        student_essay=student_essay
    )

if __name__ == '__main__':
    app.run(debug=True)
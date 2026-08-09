import pandas as pd

from preprocessing import preprocess_text

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Load dataset
data = pd.read_csv("dataset/ASAP2_train_sourcetexts.csv")

# Preprocess essays
data['cleaned_essay'] = data['full_text'].apply(preprocess_text)

# Features
X = data['cleaned_essay']

# Target
y = data['score']

# Convert text into TF-IDF vectors
vectorizer = TfidfVectorizer(max_features=5000)

X_vectors = vectorizer.fit_transform(X)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_vectors,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model = LinearRegression()

model.fit(X_train, y_train)

print("Model Training Completed Successfully")


# Reference Essay
reference_essay = """
Venus should be explored despite its dangerous conditions because studying the planet can provide important scientific knowledge. Scientists believe Venus may once have supported oceans and life similar to Earth.
"""

# Student Essay
student_essay = """
I think the auther supports this idea by explaining to us the things about Venus. The auther explained to us all about Venus, but Venus isn't like earth it used to be a long time ago. Venus could've had oceans and probably"""

# Preprocess essays
cleaned_reference = preprocess_text(reference_essay)
cleaned_student = preprocess_text(student_essay)

# Convert student essay into vector
student_vector = vectorizer.transform([cleaned_student])

# Predict score
predicted_score = model.predict(student_vector)

print("Predicted Score:", round(predicted_score[0], 2))
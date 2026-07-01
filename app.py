import pandas as pd

from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

# Load Dataset
df = pd.read_csv("movies_200_dataset.csv")

# Create Encoders
age_encoder = LabelEncoder()
gender_encoder = LabelEncoder()
genre_encoder = LabelEncoder()
language_encoder = LabelEncoder()
mood_encoder = LabelEncoder()

# Convert Text to Numbers
df["Age"] = age_encoder.fit_transform(df["Age"])
df["Gender"] = gender_encoder.fit_transform(df["Gender"])
df["Genre"] = genre_encoder.fit_transform(df["Genre"])
df["Language"] = language_encoder.fit_transform(df["Language"])
df["Mood"] = mood_encoder.fit_transform(df["Mood"])

# Features
X = df[["Age", "Gender", "Genre", "Language", "Mood"]]

# Target
y = df["Movie"]

# Train Model
model = DecisionTreeClassifier()
model.fit(X, y)

print("Model Trained Successfully!")

# User Input
age = input("Enter Age Group (Teen, Adult, Senior): ")
gender = input("Enter Gender (Male/Female): ")
genre = input("Enter Genre (Action,Comedy,Romance,Sci-Fi,Horror,Drama): ")
language = input("Enter Language (English/Hindi): ")
mood = input("Enter Mood (Happy,Sad,Excited,Energetic,Curious,Relaxed): ")

# Convert User Input
age_val = age_encoder.transform([age])[0]
gender_val = gender_encoder.transform([gender])[0]
genre_val = genre_encoder.transform([genre])[0]
language_val = language_encoder.transform([language])[0]
mood_val = mood_encoder.transform([mood])[0]

# Predict
prediction = model.predict([
    [age_val, gender_val, genre_val, language_val, mood_val]
])

print("\nRecommended Movie:")
print(prediction[0])
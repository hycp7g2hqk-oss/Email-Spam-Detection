import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import BernoulliNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
columns = ["Target", "ID", "Date", "Flag", "User", "Tweet"]
df = pd.read_csv(
    r"C:\PY\Projects\training.1600000.processed.noemoticon.csv",
    encoding="latin-1",
    names=["Target", "ID", "Date", "Flag", "User", "Tweet"]
)
df = df[["Target", "Tweet"]]
df["Target"] = df["Target"].replace({4: 1})
print(df.head())
df["Target"].value_counts().plot(kind="bar")
plt.title("Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Count")
plt.show()
X = df["Tweet"]
y = df["Target"]
vectorizer = CountVectorizer(binary=True, stop_words="english")
X = vectorizer.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
model = BernoulliNB()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report")
print(classification_report(y_test, y_pred))
tweet = ["I am so excited for the concert tonight!"]
tweet_vector = vectorizer.transform(tweet)
prediction = model.predict(tweet_vector)
if prediction[0] == 1:
    print("\nPrediction: Positive")
else:
    print("\nPrediction: Negative")
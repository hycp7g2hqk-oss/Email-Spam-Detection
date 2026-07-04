import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

df = pd.read_csv(r"C:\PY\Projects\spam.csv", encoding="latin-1")
df = df[['v1', 'v2']]
df.columns = ['Label', 'Message']
df['Label'] = df['Label'].map({'ham': 0, 'spam': 1})
print(df.head())
df['Label'].value_counts().plot(kind='bar')
plt.title("Spam vs Not Spam Messages")
plt.xlabel("Label (0 = Not Spam, 1 = Spam)")
plt.ylabel("Count")
plt.show()
X = df['Message']
y = df['Label']
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42)
model = MultinomialNB()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("\nAccuracy:", accuracy)
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
msg = ["Congratulations! You have won a free iPhone. Claim now."]
msg_vector = vectorizer.transform(msg)
prediction = model.predict(msg_vector)
if prediction[0] == 1:
    print("\nPrediction: Spam")
else:
    print("\nPrediction: Not Spam")
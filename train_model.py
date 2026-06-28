import pandas as pd
import pickle
from sklearn.tree import DecisionTreeClassifier

df = pd.read_csv("symptom_dataset.csv")

X = df.drop("disease", axis=1)
y = df["disease"]

model = DecisionTreeClassifier()
model.fit(X, y)

pickle.dump(model, open("disease_model.pkl", "wb"))

print("Model Saved Successfully")
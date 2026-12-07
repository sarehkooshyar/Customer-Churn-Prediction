
# -*- coding: utf-8 -*-
"""
Customer Churn Prediction Project
Machine Learning
"""

import numpy as np
import pandas as pd
import os

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from sklearn.cluster import KMeans

import matplotlib.pyplot as plt
import seaborn as sns


# READ DATA

data = pd.read_csv("Telco-Customer-Churn.csv")


# DATA PREPROCESSING

data = data.drop(columns=["customerID"])

data["TotalCharges"] = pd.to_numeric(
    data["TotalCharges"], errors="coerce"
)

data = data.dropna().copy()

data = data.replace({
    "Yes": 1,
    "No": 0
}).infer_objects(copy=False)

data = pd.get_dummies(
    data,
    drop_first=True,
    dtype=int
)


# K-MEANS CLUSTERING

X = data[["tenure", "MonthlyCharges"]].values

scaler = StandardScaler()
X = scaler.fit_transform(X)


# PLOT DATA

fig, ax = plt.subplots(3, 1, figsize=(12, 18))

ax[0].scatter(X[:, 0], X[:, 1])
ax[0].set_title("Customer Data")


# ELBOW METHOD

wcss = []

for i in range(1, 11):

    kmeans = KMeans(
        n_clusters=i,
        init="k-means++",
        random_state=10,
        n_init=10
    )

    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

print("WCSS:", wcss)

sns.set()

ax[1].plot(range(1, 11), wcss, marker="o")
ax[1].set_title("Elbow Method")
ax[1].set_xlabel("Number of Clusters")
ax[1].set_ylabel("WCSS")


# APPLY K-MEANS

kmeans = KMeans(
    n_clusters=5,
    init="k-means++",
    random_state=10,
    n_init=10
)

clusters = kmeans.fit_predict(X)


# DISPLAY CLUSTERS

for i in range(5):

    ax[2].scatter(
        X[clusters == i, 0],
        X[clusters == i, 1],
        s=50,
        label=f"Cluster {i}"
    )

ax[2].set_title("Customer Clusters")
ax[2].legend()

plt.tight_layout()
plt.show()


# SUPERVISED LEARNING - CHURN PREDICTION

X = data.drop(columns=["Churn"])
y = data["Churn"]


# TRAIN TEST SPLIT

x_train, x_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=10,
    stratify=y
)


# FEATURE SCALING

scaler = StandardScaler()

x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)


# LOGISTIC REGRESSION

model = LogisticRegression(
    max_iter=5000,
    class_weight="balanced"
)

model.fit(x_train, y_train)


# MODEL EVALUATION

y_train_predict = model.predict(x_train)
y_test_predict = model.predict(x_test)

print("Training Accuracy:",
      accuracy_score(y_train, y_train_predict))

print("Testing Accuracy:",
      accuracy_score(y_test, y_test_predict))


# CLASSIFICATION REPORT

print("\nClassification Report:")
print(classification_report(y_test, y_test_predict))


# CONFUSION MATRIX

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_test_predict))


# PREDICT ALL TEST CUSTOMERS

probabilities = model.predict_proba(x_test)
predictions = model.predict(x_test)

results_df = pd.DataFrame({
    "Customer": range(1, len(predictions) + 1),
    "Churn Prediction": [
        "Yes" if p == 1 else "No"
        for p in predictions
    ],
    "Churn Probability (%)": (
        probabilities[:, 1] * 100
    ).round(2)
})

print("\nCustomer Churn Prediction Table:")
print(results_df.to_string(index=False))


# SUMMARY TABLE

summary_counts = results_df["Churn Prediction"].value_counts()

summary_df = pd.DataFrame({
    "Churn Status": ["Yes", "No"],
    "Number of Customers": [
        summary_counts.get("Yes", 0),
        summary_counts.get("No", 0)
    ]
})

summary_df["Percentage (%)"] = (
    summary_df["Number of Customers"]
    / len(results_df) * 100
).round(2)

print("\nCustomer Churn Summary:")
print(summary_df.to_string(index=False))


# SAVE RESULTS IN EXCEL


# SAVE RESULTS AS FORMATTED EXCEL TABLE

file_name = "Customer_Churn_Final.xlsx"

with pd.ExcelWriter(
    file_name,
    engine="xlsxwriter"
) as writer:

    # PREDICTIONS SHEET
    results_df.to_excel(
        writer,
        sheet_name="Predictions",
        index=False,
        startrow=1,
        header=False
    )

    workbook = writer.book
    worksheet1 = writer.sheets["Predictions"]

    rows, cols = results_df.shape

    worksheet1.add_table(
        0, 0, rows, cols - 1,
        {
            "name": "PredictionsTable",
            "columns": [
                {"header": col}
                for col in results_df.columns
            ],
            "style": "Table Style Medium 2"
        }
    )

    worksheet1.set_column("A:A", 18)
    worksheet1.set_column("B:B", 22)
    worksheet1.set_column("C:C", 25)

    # SUMMARY SHEET
    summary_df.to_excel(
        writer,
        sheet_name="Summary",
        index=False,
        startrow=1,
        header=False
    )

    worksheet2 = writer.sheets["Summary"]

    rows2, cols2 = summary_df.shape

    worksheet2.add_table(
        0, 0, rows2, cols2 - 1,
        {
            "name": "SummaryTable",
            "columns": [
                {"header": col}
                for col in summary_df.columns
            ],
            "style": "Table Style Medium 4"
        }
    )

    worksheet2.set_column("A:A", 22)
    worksheet2.set_column("B:C", 25)


# OPEN EXCEL FILE

import os
os.startfile(os.path.abspath(file_name))


print("\nExcel file created successfully!")

# OPEN EXCEL FILE

file_path = os.path.abspath(file_name)
os.startfile(file_path)

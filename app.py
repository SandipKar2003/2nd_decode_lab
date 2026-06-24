import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

st.set_page_config(
    page_title="Credit Score Classification using KNN",
    page_icon="",
    layout="wide"
)

st.title("Credit Score Classification using KNN")
st.markdown("---")

DATA_PATH = r"D:\decode_lab\2nd\archive\Credit Score Classification Dataset.csv"

df = pd.read_csv(DATA_PATH)

st.header("Dataset Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Rows", df.shape[0])

with col2:
    st.metric("Columns", df.shape[1])

with col3:
    st.metric("Missing Values", int(df.isnull().sum().sum()))

st.subheader("Dataset Preview")

st.dataframe(df.head())

st.header("Data Types")

dtype_df = pd.DataFrame({
    "Column": df.columns,
    "Data Type": df.dtypes.astype(str)
})

st.dataframe(dtype_df)

st.header("Duplicate Analysis")

duplicate_count = df.duplicated().sum()

st.metric(
    "Total Duplicates",
    int(duplicate_count)
)

duplicates = df[df.duplicated()]

if duplicate_count > 0:
    st.subheader("Duplicate Records")

    st.dataframe(
        duplicates.head()
    )

df.drop_duplicates(inplace=True)

st.header("Label Encoding")

object_columns = df.select_dtypes(
    include='object'
).columns

encoding_info = {}

for col in object_columns:

    le = LabelEncoder()

    df[col] = le.fit_transform(
        df[col]
    )

    encoding_info[col] = {
        label: i
        for i, label in enumerate(
            le.classes_
        )
    }

for col, mapping in encoding_info.items():

    st.subheader(f"{col}")

    mapping_df = pd.DataFrame(
        mapping.items(),
        columns=["Original Value", "Encoded Value"]
    )

    st.dataframe(mapping_df)

X = df.drop(
    "Home Ownership",
    axis=1
)

y = df["Home Ownership"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

scaler = StandardScaler()

X_train = scaler.fit_transform(
    X_train
)

X_test = scaler.transform(
    X_test
)

st.header("KNN Hyperparameter Tuning")

scores = []

for k in range(1, 21):

    knn = KNeighborsClassifier(
        n_neighbors=k
    )

    knn.fit(
        X_train,
        y_train
    )

    y_pred = knn.predict(
        X_test
    )

    acc = accuracy_score(
        y_test,
        y_pred
    )

    scores.append(acc)

best_k = scores.index(
    max(scores)
) + 1

best_accuracy = max(scores)

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Best K",
        best_k
    )

with col2:
    st.metric(
        "Best Accuracy",
        round(best_accuracy, 4)
    )

fig, ax = plt.subplots(
    figsize=(8, 5)
)

ax.plot(
    range(1, 21),
    scores,
    marker='o'
)

ax.set_xlabel("K Value")
ax.set_ylabel("Accuracy")
ax.set_title(
    "KNN Hyperparameter Tuning"
)

ax.grid(True)

st.pyplot(fig)


knn = KNeighborsClassifier(
    n_neighbors=best_k
)

knn.fit(
    X_train,
    y_train
)

y_pred = knn.predict(
    X_test
)

accuracy = accuracy_score(
    y_test,
    y_pred
)



st.header("Final Model Performance")

st.success(
    f"Model Accuracy: {accuracy:.4f}"
)


st.header("Confusion Matrix")

cm = confusion_matrix(
    y_test,
    y_pred
)

cm_df = pd.DataFrame(cm)

st.dataframe(cm_df)


st.header("Classification Report")

report = classification_report(
    y_test,
    y_pred,
    output_dict=True
)

report_df = pd.DataFrame(
    report
).transpose()

st.dataframe(
    report_df
)

st.subheader("Text Format")

st.text(
    classification_report(
        y_test,
        y_pred
    )
)

st.header("Accuracy for Different K Values")

accuracy_df = pd.DataFrame({
    "K Value": list(range(1, 21)),
    "Accuracy": scores
})

st.dataframe(
    accuracy_df,
    use_container_width=True
)

st.markdown("---")
st.markdown(
    "Developed using Streamlit + Scikit-Learn + KNN Classifier"
)
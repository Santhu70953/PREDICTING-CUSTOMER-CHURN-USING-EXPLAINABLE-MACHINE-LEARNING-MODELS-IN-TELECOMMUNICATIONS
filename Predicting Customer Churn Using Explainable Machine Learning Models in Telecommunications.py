#!/usr/bin/env python
# coding: utf-8

# # Import Libraries

# In[2]:


import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    RocCurveDisplay
)

import shap


# # Load Dataset

# In[4]:


df = pd.read_csv("data.csv")

df.head()


# # Explore Dataset

# In[6]:


print(df.shape)

print(df.info())

print(df.describe())

print(df.describe(include='object'))

print(df.isnull().sum())


# ## Duplicate Records

# In[8]:


print(df.duplicated().sum())


# ## Remove duplicates

# In[10]:


df = df.drop_duplicates()


# # Data Cleaning

# ## Check datatype

# In[13]:


print(df.dtypes)


# ## Convert TotalCharges into numeric.

# In[15]:


df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")


# ## Check missing values.

# In[17]:


df.isnull().sum()


# ## Fill missing values.

# In[19]:


df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())


# ## Drop customerID

# In[21]:


df.drop("customerID", axis=1, inplace=True)


# # Exploratory Data Analysis

# ## Target Variable

# In[24]:


sns.countplot(x="Churn", data=df)

plt.title("Customer Churn Distribution")

plt.show()


# ## Gender Distribution

# In[26]:


sns.countplot(x="gender", hue="Churn", data=df)

plt.show()


# ## Contract Type

# In[28]:


plt.figure(figsize=(8,5))

sns.countplot(x="Contract", hue="Churn", data=df)

plt.show()


# ## Internet Service

# In[30]:


plt.figure(figsize=(8,5))

sns.countplot(x="InternetService", hue="Churn", data=df)

plt.show()


# ## Monthly Charges

# In[32]:


plt.figure(figsize=(8,5))

sns.histplot(df["MonthlyCharges"], bins=30)

plt.show()


# ## Tenure Distribution

# In[34]:


plt.figure(figsize=(8,5))

sns.histplot(df["tenure"], bins=30)

plt.show()


# ## Correlation Heatmap (Numerical)

# In[36]:


numeric_df = df.select_dtypes(include=np.number)

plt.figure(figsize=(8,6))

sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm")

plt.show()


# # Encode Categorical Variables

# In[38]:


label_encoder = LabelEncoder()

for column in df.columns:
    
    if df[column].dtype == "object":
        
        df[column] = label_encoder.fit_transform(df[column])


# ## Checking dataset

# In[40]:


df.head()


# # Define Features and Target

# In[42]:


X = df.drop("Churn", axis=1)

y = df["Churn"]


# # Train Test Split

# In[44]:


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# # Feature Scaling

# In[46]:


scaler = StandardScaler()

numeric_columns = ["tenure","MonthlyCharges","TotalCharges"]

X_train[numeric_columns] = scaler.fit_transform(
    X_train[numeric_columns]
)

X_test[numeric_columns] = scaler.transform(
    X_test[numeric_columns]
)


# # Logistic Regression

# ## Training the Model

# In[49]:


lr = LogisticRegression(random_state=42)

lr.fit(X_train,y_train)

lr_pred = lr.predict(X_test)


# ## Evaluation

# In[51]:


print("Accuracy:",accuracy_score(y_test,lr_pred))

print("Precision:",precision_score(y_test,lr_pred))

print("Recall:",recall_score(y_test,lr_pred))

print("F1:",f1_score(y_test,lr_pred))


# ## Classification Report

# In[53]:


print(classification_report(y_test,lr_pred))


# ## Confusion Matrix

# In[55]:


cm = confusion_matrix(y_test,lr_pred)

sns.heatmap(cm,
            annot=True,
            fmt='d',
            cmap='Blues')

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.show()


# # Random Forest

# ## Training the Model

# In[58]:


rf = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

rf.fit(X_train,y_train)

rf_pred = rf.predict(X_test)


# ## Evaluation

# In[60]:


print("Accuracy:",accuracy_score(y_test,rf_pred))

print("Precision:",precision_score(y_test,rf_pred))

print("Recall:",recall_score(y_test,rf_pred))

print("F1:",f1_score(y_test,rf_pred))


# ## Classification Report

# In[62]:


print(classification_report(y_test,rf_pred))


# # XGBoost

# ## Training the Model

# In[65]:


xgb = XGBClassifier(
    random_state=42,
    eval_metric='logloss'
)

xgb.fit(X_train,y_train)

xgb_pred = xgb.predict(X_test)


# ## Evaluation

# In[67]:


print("Accuracy:",accuracy_score(y_test,xgb_pred))

print("Precision:",precision_score(y_test,xgb_pred))

print("Recall:",recall_score(y_test,xgb_pred))

print("F1:",f1_score(y_test,xgb_pred))


# ## Classification Report

# In[69]:


print(classification_report(y_test,xgb_pred))


# # Compare Models

# In[71]:


results = pd.DataFrame({

    "Model":[
        "Logistic Regression",
        "Random Forest",
        "XGBoost"
    ],

    "Accuracy":[

        accuracy_score(y_test,lr_pred),

        accuracy_score(y_test,rf_pred),

        accuracy_score(y_test,xgb_pred)

    ],

    "Precision":[

        precision_score(y_test,lr_pred),

        precision_score(y_test,rf_pred),

        precision_score(y_test,xgb_pred)

    ],

    "Recall":[

        recall_score(y_test,lr_pred),

        recall_score(y_test,rf_pred),

        recall_score(y_test,xgb_pred)

    ],

    "F1 Score":[

        f1_score(y_test,lr_pred),

        f1_score(y_test,rf_pred),

        f1_score(y_test,xgb_pred)

    ]

})

results


# ## Visual Comparison

# In[73]:


results.set_index("Model").plot(
    kind="bar",
    figsize=(10,6)
)

plt.ylabel("Score")

plt.title("Model Comparison")

plt.show()


# # ROC Curve for 3 Models

# In[75]:


models = [lr, rf, xgb]

for model in models:

    RocCurveDisplay.from_estimator(model, X_test, y_test)

plt.show()


# # Feature Importance (Random Forest)

# In[77]:


importance = pd.DataFrame({

    "Feature":X.columns,

    "Importance":rf.feature_importances_

})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

importance


# ## Visual Feature Importance

# In[79]:


plt.figure(figsize=(10,6))

sns.barplot(
    x="Importance",
    y="Feature",
    data=importance
)

plt.show()


# # SHAP Explainability

# ## SHAP Explainer

# In[82]:


explainer = shap.TreeExplainer(xgb)

shap_values = explainer.shap_values(X_test)


# ## SHAP Summary Plot

# In[84]:


shap.summary_plot(shap_values, X_test)


# ## Bar Plot

# In[86]:


shap.summary_plot(
    shap_values,
    X_test,
    plot_type="bar"
)


# ## Explain One Customer

# In[88]:


import shap

shap.initjs()

shap.force_plot(
    explainer.expected_value,
    shap_values[0],
    X_test.iloc[0]
)


# ## Waterfall Plot

# In[90]:


shap.plots.waterfall(
    shap.Explanation(
        values=shap_values[0],
        base_values=explainer.expected_value,
        data=X_test.iloc[0],
        feature_names=X_test.columns
    )
)


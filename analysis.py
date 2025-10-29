# analysis.py - E-commerce Return Rate Reduction Analysis
# Run this in Python 3.9+ environment (Google Colab recommended)
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score
import joblib

# Load dataset
df = pd.read_csv("synthetic_orders_returns.csv")

# Basic cleaning
df['city'] = df['city'].fillna('Unknown')
df['marketing_channel'] = df['marketing_channel'].fillna('Unknown')
df['order_date'] = pd.to_datetime(df['order_date'])

# Feature engineering
df['order_month'] = df['order_date'].dt.to_period('M').astype(str)
df['high_price_flag'] = (df['price'] > 2000).astype(int)
df['multi_qty_flag'] = (df['quantity'] > 1).astype(int)

# Select features and target
features = ['category','supplier','price','quantity','marketing_channel','city','high_price_flag','multi_qty_flag']
X = df[features]
y = df['returned']

# Preprocessing pipeline
numeric_features = ['price','quantity','high_price_flag','multi_qty_flag']
numeric_transformer = Pipeline(steps=[('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())])
categorical_features = ['category','supplier','marketing_channel','city']
categorical_transformer = Pipeline(steps=[('imputer', SimpleImputer(strategy='constant', fill_value='Unknown')), ('ohe', OneHotEncoder(handle_unknown='ignore', sparse=False))])

preprocessor = ColumnTransformer(transformers=[('num', numeric_transformer, numeric_features), ('cat', categorical_transformer, categorical_features)])

# Split and train
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
model = Pipeline(steps=[('preprocessor', preprocessor), ('clf', LogisticRegression(max_iter=500))])
model.fit(X_train, y_train)

# Predictions and evaluation
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:,1]

print("Classification Report:\n", classification_report(y_test, y_pred))
print("ROC AUC:", roc_auc_score(y_test, y_proba))

# Save model
joblib.dump(model, 'return_model.joblib')

# Add risk scores back to full dataset and export high-risk products
df_full = df.copy()
probas = model.predict_proba(X)[:,1]
df_full['return_risk_score'] = probas
# Flag high-risk products (risk score > 0.5)
high_risk = df_full[df_full['return_risk_score'] >= 0.5].groupby(['product_id','category','supplier']).agg(
    total_orders=('order_id','count'), returns=('returned','sum'), avg_risk=('return_risk_score','mean')
).reset_index().sort_values(by='avg_risk', ascending=False)
high_risk.to_csv('high_risk_products.csv', index=False)
print("High-risk products saved to high_risk_products.csv")

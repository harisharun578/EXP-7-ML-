import numpy as np
import pandas as pd

from pgmpy.models import BayesianModel
from pgmpy.estimators import MaximumLikelihoodEstimator
from pgmpy.inference import VariableElimination

# Load dataset
heartDisease = pd.read_csv("heart.csv")

# Replace missing values
heartDisease = heartDisease.replace('?', np.nan)

# OUTPUT: Attributes and datatypes
print("OUTPUT:")
print("\nAttributes and datatypes")

for col in heartDisease.columns:
    print(f"{col:<12} {heartDisease[col].dtype}")

print("\nLearning CPD using Maximum likelihood estimators")
print("Inferencing with Bayesian Network:")

# Create Bayesian Model
model = BayesianModel([
    ('age', 'heartdisease'),
    ('sex', 'heartdisease'),
    ('cp', 'heartdisease'),
    ('exang', 'heartdisease'),
    ('heartdisease', 'restecg'),
    ('heartdisease', 'chol')
])

# Train model
model.fit(heartDisease, estimator=MaximumLikelihoodEstimator)

# Inference
infer = VariableElimination(model)

# -------------------------------
# Query 1 (restecg = 1)
# -------------------------------
print("\n1. Probability of HeartDisease given evidence=restecg :1\n")

q1 = infer.query(variables=['heartdisease'], evidence={'restecg': 1})

print("+----------------+------------------+")
print("| heartdisease   | phi(heartdisease)|")
print("+----------------+------------------+")

for i, val in enumerate(q1.values):
    print(f"| heartdisease({i}) | {val:.4f}           |")

print("+----------------+------------------+")

# -------------------------------
# Query 2 (cp = 2)
# -------------------------------
print("\n2. Probability of HeartDisease given evidence= cp:2\n")

q2 = infer.query(variables=['heartdisease'], evidence={'cp': 2})

print("+----------------+------------------+")
print("| heartdisease   | phi(heartdisease)|")
print("+----------------+------------------+")

for i, val in enumerate(q2.values):
    print(f"| heartdisease({i}) | {val:.4f}           |")

print("+----------------+------------------+")

# RESULT
print("\nRESULT:")
print("Thus the Python program to construct a Bayesian network considering medical data")
print("and using this model to demonstrate the diagnosis of heart patients using standard")
print("Heart Disease Data Set has been implemented and executed successfully.")
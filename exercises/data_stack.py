"""Supplementary Day 1 lab. Uses synthetic records and bundled Iris data.
Install: python -m pip install numpy pandas scikit-learn
Run: python exercises/data_stack.py
"""
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris

def main():
    a = np.arange(12).reshape(3, 4)
    print(a + np.arange(4), a[:, 1:3], a.argmax(), np.where(a > 5))
    assert a.sum() == 66
    students = pd.DataFrame({"id": [1, 2, 3], "branch": ["AI", "CS", "AI"], "score": [80, 90, 100]})
    branches = pd.DataFrame({"branch": ["AI", "CS"], "department": ["AI/ML", "Computer Science"]})
    students.info()
    print(students.describe(), students.branch.value_counts())
    print(students.score.apply(lambda x: x / 100))
    print(students.merge(branches, on="branch"))
    assert students.groupby("branch").score.mean()["AI"] == 90
    iris = load_iris(as_frame=True).frame
    print("Iris shape:", iris.shape)
    print("Class counts:", iris.target.value_counts())
    print("Missing values:", iris.isna().sum())
    print("Feature means:", iris.mean())
    print("Class means:", iris.groupby("target").mean())
    assert iris.shape == (150, 5)

if __name__ == "__main__":
    main()

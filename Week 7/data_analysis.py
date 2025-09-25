# data_analysis.py
# Data Analysis Project using Iris Dataset

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------------
# Task 1: Load and Explore Dataset
# -------------------------------

# Load dataset (replace with your own CSV file if needed)
url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv"
df = pd.read_csv(url)

# Display first few rows
print("First five rows of the dataset:")
print(df.head(), "\n")

# Dataset structure
print("Dataset Info:")
print(df.info(), "\n")

# Check missing values
print("Missing Values per Column:")
print(df.isnull().sum(), "\n")

# Clean dataset (drop missing values if any)
df = df.dropna()

# -------------------------------
# Task 2: Basic Data Analysis
# -------------------------------

# Basic statistics
print("Basic Statistics:")
print(df.describe(), "\n")

# Group by species and compute mean
grouped = df.groupby("species").mean()
print("Mean values per species:")
print(grouped, "\n")

# Example: Average sepal length per species
print("Average Sepal Length by Species:")
print(grouped["sepal_length"], "\n")

# -------------------------------
# Task 3: Data Visualization
# -------------------------------

# 1. Line chart: sepal_length over index
plt.figure(figsize=(8,5))
plt.plot(df.index, df["sepal_length"], label="Sepal Length")
plt.title("Line Chart of Sepal Length over Index")
plt.xlabel("Index")
plt.ylabel("Sepal Length")
plt.legend()
plt.tight_layout()
plt.show()

# 2. Bar chart: average petal length per species
plt.figure(figsize=(8,5))
sns.barplot(x="species", y="petal_length", data=df, estimator="mean", ci=None)
plt.title("Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length")
plt.tight_layout()
plt.show()

# 3. Histogram: sepal_width distribution
plt.figure(figsize=(8,5))
plt.hist(df["sepal_width"], bins=15, edgecolor="black")
plt.title("Distribution of Sepal Width")
plt.xlabel("Sepal Width")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

# 4. Scatter plot: sepal_length vs petal_length
plt.figure(figsize=(8,5))
sns.scatterplot(x="sepal_length", y="petal_length", hue="species", data=df)
plt.title("Sepal Length vs Petal Length")
plt.xlabel("Sepal Length")
plt.ylabel("Petal Length")
plt.tight_layout()
plt.show()

# -------------------------------
# Findings / Observations
# -------------------------------
print("Observations:")
print("- Setosa flowers tend to have smaller petal lengths compared to Versicolor and Virginica.")
print("- Sepal length and petal length are positively correlated.")
print("- Sepal width distribution is fairly normal but slightly skewed.")
print("- The species groups show clear separation in scatter plots, useful for classification tasks.")

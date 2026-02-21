import pandas as pd
import numpy as np
import math
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# 1. Download Dataset
url = "https://raw.githubusercontent.com/AnjulaMehto/Sampling_Assignment/main/Creditcard_data.csv"
df = pd.read_csv(url)
print("Original Dataset Class Distribution:")
print(df['Class'].value_counts())

# 2. Balance the dataset
X = df.drop('Class', axis=1)
y = df['Class']

smote = SMOTE(random_state=42)
X_bal, y_bal = smote.fit_resample(X, y)
df_bal = X_bal.copy()
df_bal['Class'] = y_bal
print("\nBalanced Dataset Class Distribution:")
print(df_bal['Class'].value_counts())

# Sample Size Calculation based on Z-score (95% confidence, 5% margin of error)
z = 1.96
p = 0.5
E = 0.05
sample_size = int(math.ceil((z**2 * p * (1-p)) / (E**2)))
print(f"\nCalculated Sample Size: {sample_size}")

# 3. Create 5 Samples
# S1: Simple Random Sampling
sample1 = df_bal.sample(n=sample_size, random_state=42)

# S2: Systematic Sampling
k = len(df_bal) // sample_size
start = np.random.randint(0, k)
sample2 = df_bal.iloc[start::k]

# S3: Stratified Sampling
# We ensure an equal number from each class
sample3_class0 = df_bal[df_bal['Class'] == 0].sample(n=int(sample_size/2), random_state=42)
sample3_class1 = df_bal[df_bal['Class'] == 1].sample(n=int(sample_size/2), random_state=42)
sample3 = pd.concat([sample3_class0, sample3_class1])

# S4: Cluster Sampling
# Divide into 5 clusters explicitly
clusters = [df_bal.iloc[i:i+305] for i in range(0, len(df_bal), 305)]
import random
random.seed(42)
# Pick 2 clusters to get ~610 samples (close enough to represent cluster sampling)
chosen_clusters = random.sample(clusters, 2)
sample4 = pd.concat(chosen_clusters)

# S5: Bootstrap Sampling
sample5 = df_bal.sample(n=sample_size, replace=True, random_state=42)

samples = [sample1, sample2, sample3, sample4, sample5]
sample_names = ['Sampling1', 'Sampling2', 'Sampling3', 'Sampling4', 'Sampling5']

# 4. Apply five different ML models
models = {
    'M1': LogisticRegression(max_iter=10000, random_state=42),
    'M2': DecisionTreeClassifier(random_state=42),
    'M3': RandomForestClassifier(random_state=42),
    'M4': SVC(random_state=42),
    'M5': KNeighborsClassifier()
}

results = pd.DataFrame(index=models.keys(), columns=sample_names)

for i, sample in enumerate(samples):
    X_s = sample.drop('Class', axis=1)
    y_s = sample['Class']
    
    # Using 80-20 train-test split for each sample
    X_train, X_test, y_train, y_test = train_test_split(X_s, y_s, test_size=0.2, random_state=42)
    
    for model_name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        results.loc[model_name, sample_names[i]] = acc * 100

# 5. Determine which sampling technique gives higher accuracy on which model
print("\nEvaluation Results (Accuracy %):")
print(results)
results.to_csv('results.csv')

print("\nBest Sampling Technique for each Model:")
print(results.idxmax(axis=1))

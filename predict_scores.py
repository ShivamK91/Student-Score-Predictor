import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
import matplotlib.pyplot as plt

# loading the dataset i made
df = pd.read_csv("scores.csv")
print("--- first few rows ---")
print(df.head(10))
print(f"\nTotal entries: {len(df)}")
print(df.describe())

# checking if theres any null values
missing = df.isnull().sum()
print(f"\nMissing values:\n{missing}")

# lets see the relationship between hours and scores
plt.figure(figsize=(8, 5))
plt.scatter(df['Hours'], df['Scores'], color='steelblue', edgecolors='black', s=50)
plt.title('Study Hours vs Exam Score')
plt.xlabel('Hours Studied')
plt.ylabel('Score Obtained')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("scatter_plot.png", dpi=100)
plt.show()
print("saved scatter plot")

# splitting into features and target
hrs = df[['Hours']]
marks = df['Scores']

# 80-20 split, keeping random state so results are reproducible
x_train, x_test, y_train, y_test = train_test_split(hrs, marks, test_size=0.2, random_state=42)
print(f"\nTraining samples: {len(x_train)}")
print(f"Testing samples: {len(x_test)}")

# training a simple linear regression
reg = LinearRegression()
reg.fit(x_train, y_train)

slope = reg.coef_[0]
intercept = reg.intercept_
print(f"\nModel coefficients:")
print(f"  slope (coef): {slope:.4f}")
print(f"  intercept: {intercept:.4f}")
print(f"  equation: Score = {slope:.2f} * Hours + {intercept:.2f}")

# predicting on the test set
predicted = reg.predict(x_test)

# calculating MAE
error = mean_absolute_error(y_test, predicted)
print(f"\nMean Absolute Error on test set: {error:.2f} points")

# comparison table - actual vs predicted
comparison = pd.DataFrame({
    'Actual': y_test.values,
    'Predicted': np.round(predicted, 2)
})
comparison['Diff'] = abs(comparison['Actual'] - comparison['Predicted'])
print("\n--- Actual vs Predicted ---")
print(comparison.to_string(index=False))

# plotting the regression line over training data
plt.figure(figsize=(8, 5))
plt.scatter(x_train, y_train, color='steelblue', label='Training data', edgecolors='black', s=50)
plt.scatter(x_test, y_test, color='orange', label='Test data', edgecolors='black', s=50)
plt.plot(x_train, reg.predict(x_train), color='red', linewidth=2, label='Regression line')
plt.title('Linear Regression - Study Hours vs Score')
plt.xlabel('Hours Studied')
plt.ylabel('Score')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("regression_line.png", dpi=100)
plt.show()
print("saved regression plot")

# now lets try predicting for a new student
# say someone studies for 4.5 hours
new_hrs = pd.DataFrame({'Hours': [4.5]})
new_pred = reg.predict(new_hrs)
print(f"\nPrediction for 4.5 hours of study: {new_pred[0]:.2f} marks")

# trying a few more just to see
test_hours = [1.0, 3.0, 6.5, 9.0]
for h in test_hours:
    p = reg.predict(pd.DataFrame({'Hours': [h]}))
    print(f"  {h} hrs -> {p[0]:.2f} marks")

print("\n--- done ---")

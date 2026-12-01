# Implementation-of-Decision-Tree-Regressor-Model-for-Predicting-the-Salary-of-the-Employee

## AIM:
To write a program to implement the Decision Tree Regressor Model for Predicting the Salary of the Employee.

## Equipments Required:
1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter notebook

## Algorithm

1. Import the required libraries such as Pandas, NumPy, Matplotlib and Scikit-learn.
2. Load the employee salary dataset and preprocess the data by encoding categorical variables.
3. Split the dataset into training and testing sets.
4. Create, train and evaluate the Decision Tree Regressor model to predict employee salary. 

## Program:
```

/*
Program to implement the Decision Tree Regressor Model for Predicting the Salary of the Employee.
Developed by: Jaden Samuel Abraham
RegisterNumber: 212225040138
*/
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.metrics import mean_squared_error, r2_score

data = pd.read_csv('Employee.csv')

data = pd.get_dummies(data, drop_first=True)

X = data.drop('salary', axis=1)
y = data['salary']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = DecisionTreeRegressor(random_state=42)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

plt.figure(figsize=(20, 10))
plot_tree(model, feature_names=X.columns, filled=True)
plt.title("Decision Tree Regressor for Employee Salary")
plt.show()

```

## Output:

<img width="1337" height="825" alt="image" src="https://github.com/user-attachments/assets/8ca21eb0-d124-4ec2-b70f-86afda6f7ce1" />

## Result:
Thus the program to implement the Decision Tree Regressor Model for Predicting the Salary of the Employee is written and verified using python programming.

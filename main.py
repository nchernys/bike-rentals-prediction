import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn import svm
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.svm import SVR
from scipy.stats import randint
from sklearn.preprocessing import PowerTransformer

df = pd.read_csv("SeoulBikeData.csv", encoding="latin1")

# Convert categorical variables
df = pd.get_dummies(
    df, columns=["Holiday", "Seasons", "Functioning Day"], drop_first=True
)

# Convert the Date column to a datetime format
df["Date"] = pd.to_datetime(df["Date"], format="%d/%m/%Y")

# Extract the year, month, and day from the date
df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["Day"] = df["Date"].dt.day

# Remove the original Date column
df = df.drop(columns=["Date"])

# Convert the Hour column to a cyclical format
df["Hour_sin"] = np.sin(2 * np.pi * df["Hour"] / 24)
df["Hour_cos"] = np.cos(2 * np.pi * df["Hour"] / 24)

# Remove the original Hour column
df = df.drop(columns=["Hour"])

# Save preprocessed data to file
df.to_csv("preprocessed_dataset.csv", index=False)
data = pd.read_csv("preprocessed_dataset.csv")

# Initiate data scaling using Yeo Johnson
pt = PowerTransformer(method="yeo-johnson")

# Read preprocessed data file
data = pd.read_csv("preprocessed_dataset.csv")

# Extract features
X = data
X = data.drop(columns=["Rented Bike Count"])

# Extract target
y = data["Rented Bike Count"]

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Apply a power transformation to reduce the right skewness of the bike rental counts and improve model performance
y_train_t = pt.fit_transform(y_train.values.reshape(-1, 1)).ravel()
y_test_t = pt.transform(y_test.values.reshape(-1, 1)).ravel()

# DECISION TREE REGRESSION
# Initialize a Decision Tree Regression model
model_dt = DecisionTreeRegressor(max_depth=5, min_samples_leaf=5, random_state=42)

# Train the model using features and target from the training set
model_dt.fit(X_train, y_train_t)

# Generate predictions
predictions_t = model_dt.predict(X_test)
predictions_dt = pt.inverse_transform(predictions_t.reshape(-1, 1)).ravel()
y_test_actual = pt.inverse_transform(y_test_t.reshape(-1, 1)).ravel()

# Evaluate predictions using Mean Absolute Error, Mean Squared Error (MSE), and R-squared Score
mae = mean_absolute_error(y_test_actual, predictions_dt)
mse = mean_squared_error(y_test_actual, predictions_dt)
r2 = r2_score(y_test_actual, predictions_dt)

print("\n \nDECISION TREE REGRESSION MODEL")
print("====================")
print("MAE:", mae)
print("MSE:", mse)
print("R2 Score:", r2)

# RANDOM FOREST
# Initialize a Random Forest Regression model
model_rf = RandomForestRegressor(random_state=0)
model_rf.fit(X_train, y_train_t)

# Generate predictions
predictions_t = model_rf.predict(X_test)
predictions_rf = pt.inverse_transform(predictions_t.reshape(-1, 1)).ravel()
y_test_actual = pt.inverse_transform(y_test_t.reshape(-1, 1)).ravel()


# Evaluate predictions using Mean Absolute Error, Mean Squared Error (MSE), and R-squared
mae_rf = mean_absolute_error(y_test_actual, predictions_rf)
mse_rf = mean_squared_error(y_test_actual, predictions_rf)
r2_score_rf = r2_score(y_test_actual, predictions_rf)

print("\n \nRANDOM FOREST REGRESSION MODEL")
print("====================")
print("MAE:", mae_rf)
print("MSE:", mse_rf)
print("R2 Score:", r2_score_rf)

# GRIDSEARCHCV ON RANDOM FOREST REGRESSOR
parameters_rf = {
    "n_estimators": [50, 100],
    "max_depth": [None, 5],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1],
}

# Initialize GridSearchCV with the given parameters
grid_rf = GridSearchCV(
    estimator=RandomForestRegressor(random_state=42),
    param_grid=parameters_rf,
    cv=5,
    scoring="r2",
)

# Train the Random Forest model using GridSearchCV
grid_rf.fit(X_train, y_train_t)

# Retrieve best parameters
print("\n \nGRIDSEARCHCV ON RANDOM FOREST REGRESSOR")
print("====================")
print(grid_rf.best_params_)
print(grid_rf.best_score_)
best_rf = grid_rf.best_estimator_

predictions_t = best_rf.predict(X_test)
predictions_rf = pt.inverse_transform(predictions_t.reshape(-1, 1)).ravel()
y_test_actual = pt.inverse_transform(y_test_t.reshape(-1, 1)).ravel()

# how performance metrics MAE, MSE, R-Squared
mae_rf_grid = mean_absolute_error(y_test_actual, predictions_rf)
mse_rf_grid = mean_squared_error(y_test_actual, predictions_rf)
r2_rf_grid = r2_score(y_test_actual, predictions_rf)
print(" ")
print("MAE:", mae_rf_grid)
print("MSE:", mse_rf_grid)
print("R2 Score:", r2_rf_grid)

# RANDOM FOREST: REGULARIZATION
# Initialize a Random Forest Regression model
model_rf_r = RandomForestRegressor(
    max_depth=None,
    min_samples_leaf=1,
    min_samples_split=2,
    n_estimators=100,
    random_state=0,
)

model_rf_r.fit(X_train, y_train_t)

# Generate predictions
predictions_t_r = model_rf.predict(X_test)
predictions_rf_r = pt.inverse_transform(predictions_t.reshape(-1, 1)).ravel()
y_test_actual = pt.inverse_transform(y_test_t.reshape(-1, 1)).ravel()


# Evaluate predictions using Mean Absolute Error, Mean Squared Error (MSE), and R-squared
mae_rf_r = mean_absolute_error(y_test_actual, predictions_rf_r)
mse_rf_r = mean_squared_error(y_test_actual, predictions_rf_r)
r2_score_rf_r = r2_score(y_test_actual, predictions_rf_r)

print("\n \nRANDOM FOREST REGRESSION MODEL - REGULARIZATION")
print("====================")
print("MAE:", mae_rf_r)
print("MSE:", mse_rf_r)
print("R2 Score:", r2_score_rf_r)

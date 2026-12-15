
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# 1. Load dataset
df = pd.read_csv("train.csv")

print("Dataset Shape:", df.shape)
print(df.head())

# 2. Select required features
features = [
    "GrLivArea",
    "BedroomAbvGr",
    "FullBath"
]

df = df[features + ["SalePrice"]].copy()

# 3. Data preprocessing
print("\nMissing Values:")
print(df.isnull().sum())

df = df.dropna()

# 4. Correlation heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Feature Correlation Matrix")
plt.show()

# 5. Living area vs house price
plt.scatter(df["GrLivArea"], df["SalePrice"])
plt.xlabel("Living Area (Square Feet)")
plt.ylabel("House Price ($)")
plt.title("Living Area vs House Price")
plt.show()

# 6. Separate input and output
X = df[features]
y = df["SalePrice"]

# 7. Split dataset (80% training, 20% testing)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

# 8. Create Linear Regression model
model = LinearRegression()

# 9. Train model
model.fit(X_train, y_train)

print("\nModel Training Completed!")

# 10. Display intercept and coefficients
print("\nIntercept:", model.intercept_)

for feature, coefficient in zip(features, model.coef_):
    print(f"{feature}: {coefficient:.4f}")

# 11. Display learned regression equation
print("\nRegression Equation:")

print(
    f"Price = {model.intercept_:.2f}"
    f" + ({model.coef_[0]:.2f} * Area)"
    f" + ({model.coef_[1]:.2f} * Bedrooms)"
    f" + ({model.coef_[2]:.2f} * Bathrooms)"
)

# 12. Predict test data
y_pred = model.predict(X_test)

# 13. Evaluate model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\n----- Model Performance -----")

print(f"MAE: ${mae:,.2f}")
print(f"MSE: {mse:,.2f}")
print(f"RMSE: ${rmse:,.2f}")
print(f"R2 Score: {r2:.4f}")
print(f"Variation Explained: {r2 * 100:.2f}%")

# 14. Compare actual and predicted prices
results = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": y_pred,
    "Absolute Error": np.abs(y_test.values - y_pred)
})

print("\nActual vs Predicted Prices:")
print(results.head(10))

# 15. Visualize predictions
plt.figure(figsize=(8, 6))

plt.scatter(y_test, y_pred, alpha=0.6)

minimum = min(y_test.min(), y_pred.min())
maximum = max(y_test.max(), y_pred.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    "r--",
    label="Perfect Prediction"
)

plt.xlabel("Actual House Price ($)")
plt.ylabel("Predicted House Price ($)")
plt.title("Actual vs Predicted House Prices")
plt.legend()
plt.show()

# 16. Save trained model and results
joblib.dump(model, "house_price_model.pkl")
results.to_csv("prediction_results.csv", index=False)

# 17. Take input from user
print("\n----- House Price Prediction -----")

area = float(input("Enter living area (sq. ft.): "))
bedrooms = int(input("Enter number of bedrooms: "))
bathrooms = int(input("Enter number of full bathrooms: "))

# 18. Create new house input
new_house = pd.DataFrame({
    "GrLivArea": [area],
    "BedroomAbvGr": [bedrooms],
    "FullBath": [bathrooms]
})

# 19. Predict new house price
predicted_price = model.predict(new_house)

print(f"\nEstimated House Price: ${predicted_price[0]:,.2f}")

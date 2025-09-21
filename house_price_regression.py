import pandas as pd
from sklearn.datasets import fetch_california_housing
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np
import joblib
# Load dataset
housing = fetch_california_housing(as_frame=True)

# Features (X) and target (y)
X = housing.data
y = housing.target

# Combine into a single DataFrame for easy viewing
df = X.copy()
df['MedHouseValue'] = y

# Basic info
print("\n--- Shape of dataset ---")
print(df.shape)

print("\n--- First 5 rows ---")
print(df.head())

print("\n--- Column details ---")
print(df.info())

print("\n--- Summary statistics ---")
print(df.describe())

#step 2: Exploratory Data Analysis (EDA)
print("\n--- Missing Values ---")
print(df.isnull().sum())

# Basic correlation matrix
corr = df.corr()

# Plot correlation heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()

# Distribution of target variable
plt.figure(figsize=(6,4))
sns.histplot(df['MedHouseValue'], kde=True, bins=30, color='green')
plt.title("Distribution of Median House Value")
plt.xlabel("Median House Value ($100,000s)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

# Pairplot for a few important features
sample_cols = ['MedInc', 'HouseAge', 'AveRooms', 'MedHouseValue']
sns.pairplot(df[sample_cols], diag_kind="kde")
plt.show()


#step 3: Data Preprocessing
# Separate features (X) and target (y)
X = df.drop('MedHouseValue', axis=1)
y = df['MedHouseValue']

# Split into train (80%) and test (20%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\n--- Shapes ---")
print("X_train:", X_train.shape)
print("X_test :", X_test.shape)

# Feature scaling (Standardization)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

print("\nScaling completed.")

#step 4: Model Training
# Create and train the model
model = LinearRegression()
model.fit(X_train_scaled, y_train)

print("\nModel training completed.")

# Predict on test set
y_pred = model.predict(X_test_scaled)

# Evaluate
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, y_pred)
r2  = r2_score(y_test, y_pred)

print(f"\nEvaluation Metrics:")
print(f"Mean Squared Error (MSE): {mse:.3f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.3f}")
print(f"Mean Absolute Error (MAE): {mae:.3f}")
print(f"R² Score: {r2:.3f}")

#step 5: Save the model and scaler
joblib.dump(model, "house_price_model.pkl")
print("\nModel saved as 'house_price_model.pkl'.")

# Save the scaler too
joblib.dump(scaler, "scaler.pkl")
print("Scaler saved as 'scaler.pkl'.")

# Example house features: [MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup, Latitude, Longitude]
sample_house = [[8.3252, 41, 6.984127, 1.02381, 322, 2.555556, 37.88, -122.23]]

# Scale the features
sample_scaled = scaler.transform(sample_house)

# Predict
predicted_price = model.predict(sample_scaled)[0]
print(f"\nPredicted Median House Value: ${predicted_price*100000:.2f}")
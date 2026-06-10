import pandas as pd
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import warnings

warnings.filterwarnings('ignore')

print("=" * 50)
print("   House Price Prediction Project")
print("=" * 50)

print("\n[1] Loading dataset...")

housing = fetch_california_housing()
df = pd.DataFrame(housing.data, columns=housing.feature_names)
df['Price'] = housing.target

print(f"    Dataset loaded! Shape: {df.shape}")
print(f"    Columns: {list(df.columns)}")

print("\n[2] Exploring the data...")

print("\n    First 5 rows:")
print(df.head())

print("\n    Basic stats:")
print(df.describe().round(2))

print(f"\n    Missing values: {df.isnull().sum().sum()}")

print("\n[3] Feature Engineering...")

df['RoomsPerHousehold'] = df['AveRooms'] / df['AveOccup']
df['BedroomsPerRoom'] = df['AveBedrms'] / df['AveRooms']
df['PopulationPerHouse'] = df['Population'] / df['HouseAge']

df.replace([np.inf, -np.inf], np.nan, inplace=True)
df.fillna(df.median(), inplace=True)

print(f"    New features added. Total features: {df.shape[1] - 1}")

print("\n[4] Preparing data...")

X = df.drop('Price', axis=1)
y = df['Price']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"    Training samples : {len(X_train)}")
print(f"    Testing samples  : {len(X_test)}")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\n[5] Training models...")

lr_model = LinearRegression()
lr_model.fit(X_train_scaled, y_train)

rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

print("    Both models trained!")

print("\n[6] Evaluating models...")

def evaluate_model(name, model, X_test, y_test):
    preds = model.predict(X_test)
    mse = mean_squared_error(y_test, preds)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, preds)
    accuracy = r2 * 100

    print(f"\n    [{name}]")
    print(f"      RMSE     : {rmse:.4f}")
    print(f"      R² Score : {r2:.4f}")
    print(f"      Accuracy : {accuracy:.1f}%")

    return r2

r2_lr = evaluate_model(
    "Linear Regression",
    lr_model,
    X_test_scaled,
    y_test
)

r2_rf = evaluate_model(
    "Random Forest",
    rf_model,
    X_test,
    y_test
)

print("\n[7] Cross-Validation (5-fold)...")

cv_scores = cross_val_score(
    rf_model,
    X,
    y,
    cv=5,
    scoring='r2'
)

print(f"    CV Scores   : {[round(s, 4) for s in cv_scores]}")
print(f"    Mean CV R²  : {cv_scores.mean():.4f}")
print(f"    Std Dev     : {cv_scores.std():.4f}")

print("\n[8] Top 5 Most Important Features (Random Forest):")

importances = pd.Series(
    rf_model.feature_importances_,
    index=X.columns
)

top5 = importances.sort_values(
    ascending=False
).head(5)

for i, (feat, score) in enumerate(top5.items(), 1):
    bar = "█" * int(score * 50)
    print(f"    {i}. {feat:<25} {score:.4f}  {bar}")

print("\n[9] Sample Predictions vs Actual Prices:")

sample_preds = rf_model.predict(X_test[:5])
sample_actual = y_test[:5].values

print(f"\n    {'Actual ($100k)':<20} {'Predicted ($100k)':<20} {'Diff'}")
print("    " + "-" * 55)

for actual, pred in zip(sample_actual, sample_preds):
    diff = pred - actual
    sign = "+" if diff >= 0 else ""
    print(
        f"    ${actual:.2f}               ${pred:.2f}               {sign}{diff:.2f}"
    )

best_accuracy = max(r2_lr, r2_rf) * 100

print("\n" + "=" * 50)
print("   Project Summary")
print("=" * 50)
print(f"   Best Model Accuracy : {best_accuracy:.1f}%")
print(f"   CV Mean R²          : {cv_scores.mean():.4f}")
print(f"   Features Used       : {X.shape[1]}")
print("   Feature Engineering : 3 new features created")
print("=" * 50)

print("\nProject complete!")

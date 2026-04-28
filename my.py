import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.impute import SimpleImputer
import warnings
from sklearn.model_selection import KFold
warnings.filterwarnings('ignore')

df = pd.read_csv('/content/gamesales.csv')
print("Dataset Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())
print("\nData Info:")
print(df.info())
print("\nMissing Values:")
print(df.isnull().sum())

df['Year'] = pd.to_numeric(df['Year'], errors='coerce')
df['Year'].fillna(df['Year'].median(), inplace=True)

df['Decade'] = (df['Year'] // 10) * 10

df['NA_Ratio'] = df['NA_Sales'] / (df['Global_Sales'] + 1e-6)
df['EU_Ratio'] = df['EU_Sales'] / (df['Global_Sales'] + 1e-6)

pub_counts = df['Publisher'].value_counts()
df['Publisher_Size'] = df['Publisher'].apply(lambda x: pub_counts.get(x, 0))

rare_pubs = pub_counts[pub_counts < 10].index
df['Publisher_Grouped'] = df['Publisher'].apply(lambda x: 'Other' if x in rare_pubs else x)

upper_limit = df['Global_Sales'].quantile(0.99)
df['Global_Sales'] = df['Global_Sales'].apply(lambda x: min(x, upper_limit))


feature_cols = [
    'Platform', 'Genre', 'Year', 'Decade', 'Publisher_Grouped',
    'NA_Sales', 'EU_Sales', 'JP_Sales', 'Other_Sales',
    'NA_Ratio', 'EU_Ratio', 'Publisher_Size'
]

target_col = 'Global_Sales'

X = df.loc[:, feature_cols].copy()
y = df[target_col].copy()

print("\nShape of processed features:", X.shape)
print("\nPreview of features:")
print(X.head(5))



categorical_features = ['Platform', 'Genre', 'Publisher_Grouped']
numerical_features = ['Year', 'Decade', 'NA_Sales', 'EU_Sales',
                     'JP_Sales', 'Other_Sales', 'NA_Ratio', 'EU_Ratio', 'Publisher_Size']
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features)
    ])


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\nTraining samples: {X_train.shape[0]}")
print(f"Testing samples: {X_test.shape[0]}")

kf = KFold(n_splits=5, shuffle=True, random_state=42)

scores = cross_val_score(
    pipeline,
    X_train,
    y_train,
    cv=kf,
    scoring='neg_mean_squared_error'
)

rmse_scores = np.sqrt(-scores)

print('\nCROSS VALIDATION RESULT')
print("RMSE per fold:", rmse_scores)
print(f"Mean RMSE: {rmse_scores.mean():.4f}")
print(f"Std Dev: {rmse_scores.std():.4f}")
print(f"95% CI: {rmse_scores.mean():.4f} ± {1.96 * rmse_scores.std():.4f}")


params = {
    'regressor__n_estimators': [25, 50, 75],
    'regressor__max_depth': [5, 10, 15, None],
    'regressor__min_samples_split': [2, 5, 10],
    'regressor__min_samples_leaf': [1, 2, 4],
    'regressor__max_features': ['sqrt', 'log2']
}

search = GridSearchCV(
    estimator=pipeline,
    param_grid=params,
    cv=3,
    scoring='neg_mean_squared_error',
    n_jobs=-1,
    verbose=1
)

search.fit(X_train, y_train)



print("\n HYPERPARAMETER TUNING RESULTS:")
print(f"Total combinations tested: {len(search.cv_results_['params'])}")
print(f"Best Parameters Found: {search.best_params_}")
print(f"Best CV RMSE: {np.sqrt(-search.best_score_):.4f}")

results_df = pd.DataFrame(search.cv_results_)

print("\nTop 5 Configurations:")
print(
    results_df.nsmallest(5, 'rank_test_score')
    [['params', 'mean_test_score', 'std_test_score']]
)


best_model = search.best_estimator_

print("\n BEST MODEL FROM GRID SEARCH ")
print("Best estimator selected:")
print(best_model.named_steps['regressor'])


y_pred = best_model.predict(X_test)

mse_val = mean_squared_error(y_test, y_pred)
rmse_val = np.sqrt(mse_val)
mae_val = mean_absolute_error(y_test, y_pred)
r2_val = r2_score(y_test, y_pred)

mean_actual = y_test.mean()

print("\n FINAL MODEL PERFORMANCE: ")
print(f"RMSE: {rmse_val:.4f}")
print(f"MAE:  {mae_val:.4f}")
print(f"R² Score: {r2_val:.4f}")
print(f"Mean Actual Value: {mean_actual:.4f}")
print(f"RMSE (% of mean): {(rmse_val / mean_actual) * 100:.2f}%")


cat_encoder = best_model.named_steps['preprocessor'].named_transformers_['cat']

cat_features = cat_encoder.get_feature_names_out(categorical_features)
all_features = numerical_features + list(cat_features)

feature_importances = best_model.named_steps['regressor'].feature_importances_

importance_df = pd.DataFrame({
    'feature_name': all_features,
    'importance_score': feature_importances
}).sort_values(by='importance_score', ascending=False)

print("\nTop 10 Important Features:")
print(importance_df.head(10))

cat_encoder = best_model.named_steps['preprocessor'].named_transformers_['cat']

cat_features = cat_encoder.get_feature_names_out(categorical_features)
all_features = numerical_features + list(cat_features)

feature_importances = best_model.named_steps['regressor'].feature_importances_

importance_df = pd.DataFrame({
    'feature_name': all_features,
    'importance_score': feature_importances
}).sort_values(by='importance_score', ascending=False)

print("\nTop 10 Important Features:")
print(importance_df.head(10))



import gradio as gr
import pandas as pd

def predict_sales(platform, genre, year, decade, publisher_grouped,
                  na_sales, eu_sales, jp_sales, other_sales,
                  na_ratio, eu_ratio, publisher_size):

    input_df = pd.DataFrame([{
        'Platform': platform,
        'Genre': genre,
        'Year': year,
        'Decade': decade,
        'Publisher_Grouped': publisher_grouped,
        'NA_Sales': na_sales,
        'EU_Sales': eu_sales,
        'JP_Sales': jp_sales,
        'Other_Sales': other_sales,
        'NA_Ratio': na_ratio,
        'EU_Ratio': eu_ratio,
        'Publisher_Size': publisher_size
    }])

    return best_model.predict(input_df)[0]


interface = gr.Interface(
    fn=predict_sales,
    inputs=["text","text","number","number","text",
            "number","number","number","number",
            "number","number","number"],
    outputs="number",
    title="Game Sales Predictor"
)

interface.launch

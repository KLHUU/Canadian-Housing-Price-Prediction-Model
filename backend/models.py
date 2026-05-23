import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge


OUTPUT_DIR = "../cleaned"

def run_model(df):
    print("\n" + "=" * 60)
    print("  PREDICTIVE MODELS - REGULARIZED MULTIPLE " \
    "LINEAR REGRESSION (RIDGE | PROVINCIAL)")
    print("=" * 60)

    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_absolute_error, mean_squared_error
    from sklearn.preprocessing import StandardScaler

    models = {}
    all_results = []

    for province, prov_df in df.groupby('province'):
        print(f"\n" + "-" * 60)
        print(f"  {province}")
        print("-" * 60)

        prov_df = prov_df.sort_values('date').reset_index(drop=True)

        prov_df['time_index'] = range(len(prov_df))

        exog_cols = ['immigration_count', 'housing_starts_lag', 'newly_completed_lag',
                    'employment_rate', 'time_index']

        X = prov_df[exog_cols].copy()
        y = prov_df['nhpi_value'].copy()

        X_train, X_test = X[:-12], X[-12:]
        y_train, y_test = y[:-12], y[-12:]

        print(f"Train: {prov_df['date'].iloc[0].date()} to {prov_df['date'].iloc[-13].date()} ({len(y_train)} months)")
        print(f"Test:  {prov_df['date'].iloc[-12].date()} to {prov_df['date'].iloc[-1].date()} ({len(y_test)} months)")

        # scale
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled  = scaler.transform(X_test)

        # train

        alpha_map = {
            'Ontario': 100.0,
            'Saskatchewan': 5.0,
            'Newfoundland and Labrador': 5.0,
            'Alberta': 20.0,
        }
        alpha = alpha_map.get(province, 10.0)
        mlr = Ridge(alpha=alpha)
        # mlr = LinearRegression()
        mlr.fit(X_train_scaled, y_train)

        # coefficients
        print("\nCoefficients (scaled):")
        for name, coef in zip(exog_cols, mlr.coef_):
            print(f"\t{name}: {coef:.4f}")
        print(f"\tIntercept: {mlr.intercept_:.4f}")

        # predictions
        mlr_pred_train = mlr.predict(X_train_scaled)
        mlr_pred_test  = mlr.predict(X_test_scaled)

        # metrics
        mlr_train_rmse = np.sqrt(mean_squared_error(y_train, mlr_pred_train))
        mlr_test_rmse  = np.sqrt(mean_squared_error(y_test, mlr_pred_test))
        mlr_mae        = mean_absolute_error(y_test, mlr_pred_test)
        mlr_mape       = np.mean(np.abs((y_test.values - mlr_pred_test) / y_test.values)) * 100

        print(f"\nModel Evaluation:")
        print(f"\tTrain RMSE: {mlr_train_rmse:.3f}")
        print(f"\tTest  RMSE: {mlr_test_rmse:.3f}")
        print(f"\tMAE:        {mlr_mae:.3f}")
        print(f"\tMAPE:       {mlr_mape:.2f}%")

        if mlr_test_rmse > mlr_train_rmse * 1.5:
            print("\tWARNING: possible overfitting")

        # store trained model objects
        models[province] = {
            'mlr':    mlr,
            'scaler': scaler,
            'X_test': X_test,
            'dates':  prov_df['date'].iloc[-12:].tolist(),
            'coefficients': dict(zip(exog_cols, mlr.coef_.tolist())),
            'intercept': mlr.intercept_,
            'metrics': {
                'train_rmse': round(float(mlr_train_rmse), 3),
                'test_rmse':  round(float(mlr_test_rmse), 3),
                'mae':        round(float(mlr_mae), 3),
                'mape':       round(float(mlr_mape), 2),
                'train_start': prov_df['date'].iloc[0].strftime('%Y-%m-%d'),
                'train_end':   prov_df['date'].iloc[-13].strftime('%Y-%m-%d'),
                'test_start':  prov_df['date'].iloc[-12].strftime('%Y-%m-%d'),
                'test_end':    prov_df['date'].iloc[-1].strftime('%Y-%m-%d'),
                'train_months': len(y_train),
                'overfitting': bool(mlr_test_rmse > mlr_train_rmse * 1.5),
            }
        }

        # store results for export
        for i, (pred, actual) in enumerate(zip(mlr_pred_test, y_test.values)):
            all_results.append({
                'province':      province,
                'date':          prov_df['date'].iloc[-12 + i],
                'actual':        actual,
                'mlr_predicted': pred,
            })

    # export all provinces to one csv
    results_df = pd.DataFrame(all_results)
    results_df.to_excel(os.path.join(OUTPUT_DIR, 'model_comparison.xlsx'), index=False)
    print(f"\nSaved: {OUTPUT_DIR}/model_comparison.xlsx")
    print(f"Provinces trained: {len(models)}")

    # export model metrics to xlsx
    records = []
    for province, m in models.items():
        row = {'province': province}
        row.update(m['coefficients'])
        row.update(m['metrics'])
        records.append(row)

    metrics_df = pd.DataFrame(records)
    metrics_df.to_excel(os.path.join(OUTPUT_DIR, 'model_metrics.xlsx'), index=False)
    print(f"Saved: {OUTPUT_DIR}/model_metrics.xlsx")

    return models, results_df
import mlflow
import os
os.environ["MLFLOW_TRACKING_URI"] = "/home/ubuntu/mlruns"

import numpy as np
from sklearn import datasets, metrics as sk_metrics
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import train_test_split
from scipy.stats import uniform
from sklearn.model_selection import RandomizedSearchCV

def eval_metrics(pred, actual):
    rmse = np.sqrt(sk_metrics.mean_squared_error(actual, pred))
    mae = sk_metrics.mean_absolute_error(actual, pred)
    r2 = sk_metrics.r2_score(actual, pred)
    return rmse, mae, r2

# Set the experiment name
mlflow.set_experiment("wine-quality")

# Enable auto-logging to MLflow
mlflow.sklearn.autolog()

# Load wine quality dataset
X, y = datasets.load_wine(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25)

# Start a run and train a model
with mlflow.start_run(run_name="default-params"):
    lr = ElasticNet()
    lr.fit(X_train, y_train)

    y_pred = lr.predict(X_test)
    rmse, mae, r2 = eval_metrics(y_pred, y_test)

# Define distribution to pick parameter values from
distributions = dict(
    alpha=uniform(loc=0, scale=10),     # samples from [0, 10]
    l1_ratio=uniform(loc=0, scale=1),   # samples from [0, 1]
)

# Initialize random search instance
clf = RandomizedSearchCV(
    estimator=ElasticNet(),
    param_distributions=distributions,
    scoring="neg_mean_absolute_error",
    cv=5,
    n_iter=100,
)

# Start a parent run
with mlflow.start_run(run_name="hyperparameter-tuning"):
    search = clf.fit(X_train, y_train)

    # Evaluate the best model on test dataset
    y_pred = clf.best_estimator_.predict(X_test)
    try:
        rmse, mae, r2 = eval_metrics(y_pred, y_test)
        if all(np.isfinite(val) for val in [rmse, mae, r2]):
            mlflow.log_metrics({
                "mean_squared_error_X_test": rmse,
                "mean_absolute_error_X_test": mae,
                "r2_score_X_test": r2,
            })
        else:
            print("Evaluation metrics contain NaN or inf values.")
    except Exception as e:
        print(f"Metric logging failed: {e}")
        mlflow.log_param("logging_error", str(e))
# MLOps Workshop: Wine Quality Prediction with MLflow and Scikit-learn

This project demonstrates a simple machine learning workflow using [MLflow](https://mlflow.org/) for experiment tracking and [scikit-learn](https://scikit-learn.org/) for model training and hyperparameter tuning. The example uses the Wine dataset from scikit-learn.

## Features

- Loads the Wine dataset for regression.
- Trains an ElasticNet regression model.
- Tracks experiments and metrics using MLflow.
- Performs hyperparameter tuning with `RandomizedSearchCV`.
- Logs best model metrics to MLflow.

## Requirements

- Python 3.7+
- [MLflow](https://mlflow.org/)
- [scikit-learn](https://scikit-learn.org/)
- [numpy](https://numpy.org/)
- [scipy](https://scipy.org/)

Install dependencies with:

```sh
pip install mlflow scikit-learn numpy scipy
```

## Usage

1. Set up your MLflow tracking server or use the local file-based tracking as configured in the script.
2. Run the script:

```sh
python mlo-tensorflow.py
```

3. View your experiment results:

```sh
mlflow ui --backend-store-uri /home/ubuntu/mlruns
```

Then open [http://localhost:5000](http://localhost:5000) in your browser.

## File Overview

- [`mlo-tensorflow.py`](mlo-tensorflow.py): Main script for training, evaluating, and tracking the ElasticNet model.

## Notes

- The script uses the Wine dataset bundled with scikit-learn.
- MLflow autologging is enabled for scikit-learn.
- Hyperparameter tuning is performed using `RandomizedSearchCV` over `alpha` and `l1_ratio`.

## License

MIT License
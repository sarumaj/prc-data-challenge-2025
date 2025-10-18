"""Model training and evaluation functions for the PRC Data Challenge 2025."""

# pyright: basic

import json
from functools import partial
from typing import Any, Dict, Generator, List, NamedTuple, TypeAlias

import catboost as cb
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, TimeSeriesSplit, cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tqdm import tqdm

try:
    import keras
    from scikeras.wrappers import KerasRegressor

    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False

from . import config, preprocessing


class FeatureInfo(NamedTuple):
    """Container for feature preparation results"""

    feature_cols: list[str]
    le_dict: Dict[str, LabelEncoder]
    scaler: StandardScaler | None
    X: pd.DataFrame
    y: pd.Series | None


class ModelResult(NamedTuple):
    """Container for model training results"""

    model_name: str
    model: Any
    rmse: float
    mae: float
    cv_rmse: float
    cv_std: float
    best_params: Dict[str, Any]
    feature_importances: Dict[str, float] | None

    def to_dict(self) -> Dict[str, Any]:
        """Convert ModelResult to a dictionary, excluding non-serializable fields"""
        data = self._asdict()
        data.pop("model", None)
        return data


TrainingInfo: TypeAlias = Dict[str, ModelResult]

if TENSORFLOW_AVAILABLE:

    def create_keras_model(
        input_dim: int,
        hidden_layers: list = [128, 64, 32],
        dropout_rate: float = 0.3,
        optimizer: str = "adam",
        loss: str = "mse",
        metrics: List[str] = ["mae"],
        learning_rate: float = 0.001,
    ) -> keras.Model:
        """Create a Keras neural network optimized for tabular regression

        Args:
            input_dim: Number of input features
            hidden_layers: List of hidden layer sizes
            dropout_rate: Dropout rate for regularization
            optimizer: Optimizer to use
            loss: Loss function
            metrics: List of metrics to monitor

        Returns:
            (keras.Model): Compiled Keras model
        """
        model = keras.Sequential()

        # Input layer with batch normalization
        model.add(keras.layers.Dense(hidden_layers[0], input_shape=(input_dim,)))
        model.add(keras.layers.BatchNormalization())
        model.add(keras.layers.Activation("relu"))
        model.add(keras.layers.Dropout(dropout_rate))

        # Hidden layers
        for units in hidden_layers[1:]:
            model.add(keras.layers.Dense(units))
            model.add(keras.layers.BatchNormalization())
            model.add(keras.layers.Activation("relu"))
            model.add(keras.layers.Dropout(dropout_rate))

        # Output layer
        model.add(keras.layers.Dense(1))

        optimizer_instance = None
        if optimizer.lower() == "adam":
            optimizer_instance = keras.optimizers.Adam(learning_rate=learning_rate)
        elif optimizer.lower() == "rmsprop":
            optimizer_instance = keras.optimizers.RMSprop(learning_rate=learning_rate)
        else:
            optimizer_instance = keras.optimizers.get(optimizer)
            if optimizer_instance is None:
                raise ValueError(f"Unsupported optimizer: {optimizer}")

            optimizer_instance.learning_rate.assign(learning_rate)  # pyright: ignore[reportAttributeAccessIssue]

        model.compile(optimizer=optimizer, loss=loss, metrics=metrics)
        return model


def prepare_features(df: pd.DataFrame, conf: config.ModelConfig) -> FeatureInfo:
    """Prepare features for training"""

    X, y, le_dict, scaler, feature_cols = preprocessing.prepare_features_pipeline(
        df=df, use_scaling=conf.features.use_scaling, fit_preprocessing=True
    )

    print(f"Selected {len(feature_cols)} features: {feature_cols}")
    print(f"Categorical features encoded: {list(le_dict.keys())}")

    return FeatureInfo(feature_cols, le_dict, scaler, X, y)


def train_model(
    X: pd.DataFrame,
    y: pd.Series | None,
    conf: config.ModelConfig,
    model: config.TrainableModel,
) -> ModelResult:
    """Train a single model by name

    Args:
        X: Feature matrix
        y: Target variable
        conf: Model configuration
        model: Model to train

    Returns:
        ModelResult: Training result for the specified model
    """

    if y is not None and conf.features.target_transform == "log1p":
        y_transformed = np.log1p(y.copy())
    else:
        y_transformed = y

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_transformed,
        test_size=conf.training.test_size,
        random_state=conf.training.random_state,
    )

    if TENSORFLOW_AVAILABLE:

        def create_keras_regressor(
            epochs=100,
            batch_size=32,
            validation_split=0.2,
            random_state=conf.training.random_state,
            stopping_patience=1,
            hidden_layers=None,
            dropout_rate=None,
            optimizer="adam",
            loss=None,
            metrics=None,
            learning_rate=None,
        ) -> KerasRegressor:
            return KerasRegressor(
                build_fn=partial(create_keras_model, X_train.shape[1]),
                epochs=epochs,
                batch_size=batch_size,
                validation_split=validation_split,
                random_state=random_state,
                callbacks=[
                    keras.callbacks.EarlyStopping(
                        monitor="val_loss",
                        patience=stopping_patience,
                        restore_best_weights=True,
                    )
                ],
                verbose=0,
                hidden_layers=hidden_layers,
                dropout_rate=dropout_rate,
                optimizer=optimizer,
                loss=loss,
                metrics=metrics,
                learning_rate=learning_rate,
            )

    models: Dict[config.TrainableModel, Any] = {
        config.TrainableModel.RANDOM_FOREST: RandomForestRegressor(
            random_state=conf.training.random_state,
            n_jobs=conf.training.n_jobs,
        ),
        config.TrainableModel.GRADIENT_BOOSTING: GradientBoostingRegressor(
            random_state=conf.training.random_state,
        ),
        config.TrainableModel.XGBOOST: xgb.XGBRegressor(
            random_state=conf.training.random_state,
            n_jobs=conf.training.n_jobs,
        ),
        config.TrainableModel.LIGHTGBM: lgb.LGBMRegressor(
            random_state=conf.training.random_state,
            n_jobs=conf.training.n_jobs,
            verbosity=0,
            force_col_wise=True,
        ),
        config.TrainableModel.CATBOOST: cb.CatBoostRegressor(
            random_state=conf.training.random_state,
            thread_count=conf.training.n_jobs,
            verbose=0,
        ),
    }
    if TENSORFLOW_AVAILABLE:
        models[config.TrainableModel.KERAS_REGRESSOR] = create_keras_regressor()

    if model not in models:
        raise ValueError(f"Model '{model}' not supported. Available models: {list(models.keys())}")

    param_grids = conf.param_grids
    if model not in param_grids:
        raise ValueError(f"No parameters found for {model}")

    print(f"🔄 Training {model.value}...")

    grid = (
        RandomizedSearchCV(
            estimator=models[model],
            param_distributions=param_grids[model],
            cv=TimeSeriesSplit(n_splits=conf.training.time_series_splits),
            scoring=conf.training.scoring,
            n_jobs=1 if model == config.TrainableModel.CATBOOST else conf.training.n_jobs,
            verbose=conf.training.verbose,
            random_state=conf.training.random_state,
        )
        if conf.training.random_grid_search
        else GridSearchCV(
            estimator=models[model],
            param_grid=param_grids[model],
            cv=TimeSeriesSplit(n_splits=conf.training.time_series_splits),
            scoring=conf.training.scoring,
            n_jobs=1 if model == config.TrainableModel.CATBOOST else conf.training.n_jobs,
            verbose=conf.training.verbose,
        )
    )
    grid.fit(X_train, y_train)
    best_model = grid.best_estimator_

    y_pred_trans = best_model.predict(X_test)  # pyright: ignore[reportAttributeAccessIssue]
    if conf.features.target_transform == "log1p" and y_test is not None:
        y_test_orig = np.expm1(y_test)
        y_pred_orig = np.expm1(y_pred_trans)
    else:
        y_test_orig = y_test
        y_pred_orig = y_pred_trans

    # Metrics computed on original scale
    rmse = np.sqrt(mean_squared_error(y_test_orig, y_pred_orig))
    mae = mean_absolute_error(y_test_orig, y_pred_orig)

    # Cross-validation
    # Cross-validation scores: when target is transformed, use a wrapper scorer that inverse-transforms predictions
    if conf.features.target_transform == "log1p":
        # scoring expects negative RMSE; we define a custom scorer that computes RMSE on original scale
        def rmse_on_original(estimator, X_val, y_val_transformed):
            y_pred_t = estimator.predict(X_val)
            y_pred = np.expm1(y_pred_t)
            y_true = np.expm1(y_val_transformed)
            return -np.sqrt(mean_squared_error(y_true, y_pred))

        cv_scores = cross_val_score(
            best_model,
            X_train,
            y_train,
            cv=conf.training.cv_folds,
            scoring=rmse_on_original,
        )
    else:
        cv_scores = cross_val_score(
            best_model,
            X_train,
            y_train,
            cv=conf.training.cv_folds,
            scoring=conf.training.scoring,
        )

    # Get feature importances
    feature_importances = None
    if hasattr(best_model, "feature_importances_"):
        feature_importances = best_model.feature_importances_  # pyright: ignore[reportAttributeAccessIssue]
    elif model == config.TrainableModel.CATBOOST:
        feature_importances = best_model.get_feature_importance()  # pyright: ignore[reportAttributeAccessIssue]

    result = ModelResult(
        model_name=model.value,
        model=best_model,
        rmse=float(rmse),
        mae=float(mae),
        cv_rmse=float(cv_scores.mean()),
        cv_std=float(cv_scores.std()),
        best_params={
            k: (str(v) if not isinstance(v, (int, float, bool, type(None))) else v)
            for k, v in grid.best_params_.items()
        },
        feature_importances=(
            {
                k: float(v)
                for k, v in sorted(
                    zip(X.columns, feature_importances),
                    key=lambda x: x[1],
                    reverse=True,
                )
            }
            if feature_importances is not None
            else None
        ),
    )

    print(
        f"{model.value} - RMSE: {rmse:.2f}, MAE: {mae:.2f}, "
        f"CV RMSE: {-cv_scores.mean():.2f}±{cv_scores.std():.2f}, "
        f"Best Params: {grid.best_params_}, ",
        end="",
    )

    if result.feature_importances is not None:
        print(f"Top 5 Features: {dict(tuple(result.feature_importances.items())[:5])}")
    else:
        print("Feature importances not available")

    return result


def train_models(
    X: pd.DataFrame,
    y: pd.Series | None,
    conf: config.ModelConfig,
) -> Generator[TrainingInfo | None, config.TrainableModel | None, TrainingInfo]:
    """Train multiple models and compare performance using a generator pattern

    Args:
        X: Feature matrix
        y: Target variable
        conf: Model configuration

    Yields:
        TrainingInfo - after all models are trained

    Receives:
        config.TrainableModel- to request training of a specific model

    Usage:
        trainer = train_models(X, y, conf)
        for model in TrainableModel:
            request = TrainingRequest(model=model, skip=False)  # or skip=True to skip
            trainer.send(request)
        results = trainer.send(None)  # Finalize and get results
    """

    def inner() -> Generator[TrainingInfo | None, config.TrainableModel | None, TrainingInfo]:

        results: TrainingInfo = {}
        done: Dict[config.TrainableModel, bool] = {}
        progressbar = tqdm(total=len(config.TrainableModel), desc="Training models", unit="model")

        # Initial yield to prime the generator
        request = yield None

        while request is not None:
            if request in done and done[request]:
                print(f"⚠️ Model {request.value} already processed, skipping")
                request = yield None
                continue

            progressbar.update(1)
            progressbar.set_description(f"Training {request.value}")

            if request in done:
                print(f"⚠️ Model {request.value} already trained, skipping")
                request = yield None
                continue

            try:
                result = train_model(X, y, conf, request)
                results[request.value] = result
                done[request] = True
                print(f"✅ Completed training: {request.value}")

            except Exception as e:
                done[request] = False
                print(f"❌ Failed to train {request.value}: {e}")

            finally:
                request = yield None

        progressbar.close()

        if len(done) != len(config.TrainableModel):
            raise RuntimeError("Training incomplete - not all models were processed")

        if len(results) == 0:
            raise RuntimeError("No models were trained - all were skipped or failed")

        print("✅ All models processed")
        yield results
        return results

    trainer = inner()
    next(trainer)  # Prime the generator
    return trainer


def save_best_model_artifacts(
    results: TrainingInfo,
    feature_info: FeatureInfo,
    conf: config.ModelConfig,
) -> str:
    """Save the best model and associated artifacts

    Args:
        results: TrainingInfo containing model results
        feature_info: FeatureInfo containing feature preparation details
        output_dir: Directory to save model artifacts
        submission_version: Version number for the submission

    Returns:
        str: Name of the best model
    """

    # Find best model based on configuration
    metric_key = conf.selection.primary_metric
    if metric_key == "rmse":
        best_model_name = min(results.keys(), key=lambda k: results[k].rmse)
    elif metric_key == "mae":
        best_model_name = min(results.keys(), key=lambda k: results[k].mae)
    elif metric_key == "cv_rmse":
        best_model_name = min(results.keys(), key=lambda k: results[k].cv_rmse)
    else:
        best_model_name = min(results.keys(), key=lambda k: results[k].rmse)

    best_model = results[best_model_name].model

    # Prepare output directory
    model_output_dir = conf.io.submission_dir / f"model_v{conf.io.model_version}"
    model_output_dir.mkdir(parents=True, exist_ok=True)

    # Save model and preprocessing info
    joblib.dump(best_model, model_output_dir / "best_fuel_model.pkl")
    joblib.dump(feature_info.feature_cols, model_output_dir / "feature_cols.pkl")
    joblib.dump(feature_info.le_dict, model_output_dir / "label_encoders.pkl")

    # Compute a sensible floor for predictions and save it. Use configured
    # percentile of positive targets if set.
    target_min_positive = None
    try:
        if feature_info.y is not None and len(feature_info.y) > 0:
            positive_vals = feature_info.y[feature_info.y > 0]
            if positive_vals.size > 0:
                target_min_positive = float(
                    np.percentile(positive_vals, conf.features.target_floor_percentile)
                    if conf.features.target_floor_percentile is not None
                    else float(positive_vals.min())
                )
            elif len(feature_info.y) > 0:
                target_min_positive = float(feature_info.y.min())
    except Exception as e:
        print(f"Warning: could not compute target minimum positive value: {e}")

    if target_min_positive is not None:
        joblib.dump(target_min_positive, model_output_dir / "target_min_positive.pkl")

    # Save scaler if used
    if feature_info.scaler is not None:
        joblib.dump(feature_info.scaler, model_output_dir / "feature_scaler.pkl")

    # Save target transform metadata so prediction code can inverse-transform
    target_transform = conf.features.target_transform if hasattr(conf.features, "target_transform") else "none"
    try:
        joblib.dump(target_transform, model_output_dir / "target_transform.pkl")
    except Exception:
        print("Warning: could not save target transform metadata")

    # Save configuration
    conf.save_to_toml(model_output_dir / "config.toml")

    if conf.io.save_cv_results:
        (model_output_dir / "cv_results.json").write_text(
            json.dumps(
                {k: v.to_dict() for k, v in results.items()},
                indent=4,
                skipkeys=True,
            )
        )

    print(f"Best model: {best_model_name}")
    print(f"Best RMSE: {results[best_model_name].rmse:.2f}")
    print(
        "Model artifacts saved to {paths}".format(
            paths=", ".join((str(p.relative_to(conf.io.submission_dir.parent)) for p in model_output_dir.glob("*.pkl")))
        )
    )

    return best_model_name

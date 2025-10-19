"""Model training and evaluation functions for the PRC Data Challenge 2025."""

# pyright: basic

import json
from functools import partial
from pathlib import Path
from typing import Any, Dict, Generator, List, NamedTuple, TypeAlias

import catboost as cb
import joblib
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from sklearn.base import clone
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


class OptunaSearchSpace:
    """Optuna-based hyperparameter optimization that mimics GridSearchCV/RandomizedSearchCV API"""

    def __init__(
        self,
        estimator: Any,
        param_distributions: Dict[str, List[Any]],
        cv: Any,
        scoring: str,
        n_trials: int = 100,
        verbose: int = 0,
        random_state: int | None = None,
        timeout: float | None = None,
        storage: str | None = None,
        study_name: str | None = None,
    ):
        """Initialize OptunaSearchSpace with GridSearchCV-like interface

        Args:
            estimator: The model to optimize
            param_distributions: Parameter search space (similar to GridSearchCV param_grid)
            cv: Cross-validation strategy
            scoring: Scoring metric (e.g., 'neg_mean_squared_error')
            n_trials: Number of optimization trials
            verbose: Verbosity level
            random_state: Random state for reproducibility
            timeout: Maximum time for optimization in seconds
            storage: Optional storage URL for Optuna study
            study_name: Optional name for the Optuna study
        """
        self.estimator = estimator
        self.param_distributions = param_distributions
        self.cv = cv
        self.scoring = scoring
        self.n_trials = n_trials
        self.verbose = verbose
        self.random_state = random_state
        self.timeout = timeout
        self.storage = storage
        self.study_name = study_name

        # These will be set after fitting
        self.best_estimator_: Any = None
        self.best_params_: Dict[str, Any] = {}
        self.best_score_: float = float("-inf")
        self.study_: optuna.Study | None = None

    def _suggest_params(self, trial: optuna.Trial) -> Dict[str, Any]:
        """Convert parameter distributions to Optuna suggestions"""
        params: Dict[str, Any] = {}
        for param_name, param_values in self.param_distributions.items():
            if all(isinstance(v, int) for v in param_values):
                params[param_name] = trial.suggest_int(param_name, min(param_values), max(param_values))
            elif all(isinstance(v, float) for v in param_values):
                params[param_name] = trial.suggest_float(param_name, min(param_values), max(param_values))
            else:
                params[param_name] = trial.suggest_categorical(param_name, param_values)
        return params

    def _objective(self, trial: optuna.Trial, X: pd.DataFrame, y: pd.Series | np.ndarray) -> float:
        """Objective function for Optuna optimization"""
        params = self._suggest_params(trial)

        estimator = clone(self.estimator)
        estimator.set_params(**params)

        try:
            scores = cross_val_score(estimator, X, y, cv=self.cv, scoring=self.scoring, n_jobs=1)
            return scores.mean()
        except Exception as e:
            if self.verbose > 0:
                print(f"Trial failed with params {params}: {e}")
            return float("-inf") if "neg_" in self.scoring else float("inf")

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "OptunaSearchSpace":
        """Fit the model using Optuna optimization"""

        direction = "maximize" if "neg_" in self.scoring else "minimize"
        sampler = optuna.samplers.TPESampler(seed=self.random_state)
        self.study_ = optuna.create_study(
            direction=direction,
            sampler=sampler,
            storage=self.storage,
            study_name=self.study_name,
            load_if_exists=True,
        )
        objective_with_data = lambda trial: self._objective(trial, X, y)

        if self.verbose > 0:
            print(f"Starting Optuna optimization with {self.n_trials} trials...")

        self.study_.optimize(
            objective_with_data,
            n_trials=self.n_trials,
            timeout=self.timeout,
            show_progress_bar=self.verbose > 0,
        )

        self.best_params_ = self.study_.best_params
        self.best_score_ = self.study_.best_value

        self.best_estimator_ = clone(self.estimator)
        self.best_estimator_.set_params(**self.best_params_)
        self.best_estimator_.fit(X, y)

        if self.verbose > 0:
            print(f"Best parameters: {self.best_params_}")
            print(f"Best score: {self.best_score_:.4f}")

        return self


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


def check_memory_requirements(X: pd.DataFrame, conf: config.ModelConfig, model: config.TrainableModel) -> bool:
    """Check if current configuration might cause memory issues"""

    n_samples, n_features = X.shape
    grid_size = conf.model_parameters.estimate_grid_size(model.value)
    cv_folds = conf.training.cv_folds

    # Rough estimate of memory usage
    estimated_memory_gb = (n_samples * n_features * grid_size * cv_folds * 8) / (1024**3)

    if estimated_memory_gb > 8:  # 8GB threshold
        print(f"⚠️ High memory usage estimated: {estimated_memory_gb:.1f}GB")
        print("💡 Consider using RandomizedSearchCV or reducing parameter grid size")
        return False

    return True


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

    # Check parameter grid size for memory considerations
    grid_size = conf.model_parameters.estimate_grid_size(model.value)
    if conf.training.optimization_engine == "grid_search" and grid_size > 1000:
        print(
            f"⚠️ Large parameter grid detected ({grid_size} combinations). Consider using RandomizedSearchCV or reducing grid size."
        )

    # Check memory requirements
    if not check_memory_requirements(X, conf, model):
        print("⚠️ High memory usage detected. Switching to RandomizedSearchCV with reduced iterations.")
        optimization_engine = "random_grid_search"
        n_iter = min(conf.training.optimization_trials, grid_size // 4)
    else:
        optimization_engine = conf.training.optimization_engine
        n_iter = conf.training.optimization_trials

    print(f"🔄 Training {model.value} with optimization engine {optimization_engine}...")
    print(f"📊 Parameter grid size: {grid_size} combinations")
    match optimization_engine:
        case "grid_search":
            grid = GridSearchCV(
                estimator=models[model],
                param_grid=param_grids[model],
                cv=TimeSeriesSplit(n_splits=conf.training.time_series_splits),
                scoring=conf.training.scoring,
                n_jobs=1 if model == config.TrainableModel.CATBOOST else conf.training.n_jobs,
                verbose=conf.training.verbose,
            )

        case "random_grid_search":
            grid = RandomizedSearchCV(
                estimator=models[model],
                param_distributions=param_grids[model],
                n_iter=n_iter,
                cv=TimeSeriesSplit(n_splits=conf.training.time_series_splits),
                scoring=conf.training.scoring,
                n_jobs=1 if model == config.TrainableModel.CATBOOST else conf.training.n_jobs,
                verbose=conf.training.verbose,
                random_state=conf.training.random_state,
            )

        case "optuna":
            grid = OptunaSearchSpace(
                estimator=models[model],
                param_distributions=param_grids[model],
                cv=TimeSeriesSplit(n_splits=conf.training.time_series_splits),
                scoring=conf.training.scoring,
                n_trials=n_iter,
                verbose=conf.training.verbose,
                random_state=conf.training.random_state,
                timeout=conf.training.optimization_timeout,
                storage=(f"sqlite:///optuna_study_v{conf.io.model_version}.db"),
                study_name=model.value,
            )

        case _:
            raise ValueError(f"Unsupported optimization engine: {optimization_engine}")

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
        # Define a custom scorer that computes RMSE on original scale
        # Note: sklearn's neg_root_mean_squared_error returns negative values for maximization
        def rmse_on_original(estimator, X_val, y_val_transformed):
            y_pred_t = estimator.predict(X_val)
            y_pred = np.expm1(y_pred_t)
            y_true = np.expm1(y_val_transformed)
            rmse_score = np.sqrt(mean_squared_error(y_true, y_pred))
            # Return negative RMSE to match sklearn's convention for maximization
            return -rmse_score if conf.training.scoring.startswith("neg_") else rmse_score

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

    # Get feature importances with better model support
    feature_importances = None
    try:
        if hasattr(best_model, "feature_importances_"):
            feature_importances = best_model.feature_importances_  # pyright: ignore[reportAttributeAccessIssue]
        elif model == config.TrainableModel.CATBOOST:
            feature_importances = best_model.get_feature_importance()  # pyright: ignore[reportAttributeAccessIssue]
        elif hasattr(best_model, "coef_"):
            # For linear models, use absolute coefficients as importance
            feature_importances = np.abs(best_model.coef_)  # pyright: ignore[reportAttributeAccessIssue]
        elif model == config.TrainableModel.KERAS_REGRESSOR and TENSORFLOW_AVAILABLE:
            # For neural networks, feature importance is not directly available
            print(f"Feature importances not available for {model.value}")
    except Exception as e:
        print(f"Warning: Could not extract feature importances for {model.value}: {e}")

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

            except ValueError as e:
                done[request] = False
                print(f"❌ Configuration error for {request.value}: {e}")
            except MemoryError as e:
                done[request] = False
                print(f"❌ Memory error training {request.value}: {e}")
                print("💡 Consider reducing parameter grid size or using RandomizedSearchCV")
            except Exception as e:
                done[request] = False
                print(f"❌ Unexpected error training {request.value}: {e}")
                import traceback

                print(f"🔍 Traceback: {traceback.format_exc()}")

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

    # Save performance report
    if results:
        performance_report = create_performance_report(results, conf)
        (model_output_dir / "performance_report.txt").write_text(performance_report)
        print("📋 Performance report saved")

    if conf.io.save_cv_results:
        (model_output_dir / "cv_results.json").write_text(
            json.dumps(
                {k: v.to_dict() for k, v in results.items()},
                indent=4,
                skipkeys=True,
            )
        )

    optuna_db_path = Path(f"optuna_study_v{conf.io.model_version}.db")
    if optuna_db_path.exists():
        optuna_db_path.rename(model_output_dir / optuna_db_path.name)

    print(f"Best model: {best_model_name}")
    print(f"Best RMSE: {results[best_model_name].rmse:.2f}")
    print(
        "Model artifacts saved to {paths}".format(
            paths=", ".join((str(p.relative_to(conf.io.submission_dir.parent)) for p in model_output_dir.glob("*.pkl")))
        )
    )

    return best_model_name


def create_performance_report(results: TrainingInfo, conf: config.ModelConfig) -> str:
    """Create a formatted performance report for all trained models"""

    report_lines = [
        "=" * 80,
        "🎯 MODEL PERFORMANCE REPORT",
        "=" * 80,
        "",
        f"Primary Metric: {conf.selection.primary_metric.upper()}",
        f"Target Transform: {conf.features.target_transform}",
        f"Optimization Engine: {conf.training.optimization_engine}",
        "",
        "📊 Results Summary:",
        "-" * 40,
    ]

    # Sort results by primary metric
    metric_key = conf.selection.primary_metric
    if metric_key == "rmse":
        sorted_results = sorted(results.items(), key=lambda x: x[1].rmse)
    elif metric_key == "mae":
        sorted_results = sorted(results.items(), key=lambda x: x[1].mae)
    elif metric_key == "cv_rmse":
        sorted_results = sorted(results.items(), key=lambda x: x[1].cv_rmse)
    else:
        sorted_results = sorted(results.items(), key=lambda x: x[1].rmse)

    for i, (model_name, result) in enumerate(sorted_results, 1):
        rank_icon = "🥇" if i == 1 else "🥈" if i == 2 else "🥉" if i == 3 else f"{i}."
        report_lines.extend(
            [
                f"{rank_icon} {model_name}:",
                f"   RMSE: {result.rmse:.4f}",
                f"   MAE:  {result.mae:.4f}",
                f"   CV:   {result.cv_rmse:.4f} ± {result.cv_std:.4f}",
                "",
            ]
        )

    # Add feature importance summary for best model
    best_model_name = sorted_results[0][0]
    best_result = sorted_results[0][1]

    if best_result.feature_importances:
        report_lines.extend(
            [
                f"🏆 Best Model ({best_model_name}) - Top Features:",
                "-" * 40,
            ]
        )

        top_features = list(best_result.feature_importances.items())[:10]
        for feature, importance in top_features:
            report_lines.append(f"   {feature}: {importance:.4f}")

        report_lines.append("")

    report_lines.extend(["=" * 80, ""])

    return "\n".join(report_lines)

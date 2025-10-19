"""This module defines configuration classes for the PRC Data Challenge 2025 project,
including model parameters, training settings, feature engineering options, and I/O paths."""

from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, TypeAlias

import tomli
import tomli_w
from IPython.display import JSON, DisplayHandle
from IPython.display import display as ipy_display  # pyright: ignore[reportUnknownVariableType]
from pydantic import BaseModel, Field, field_validator, model_validator
from tomli_w._writer import Context, format_inline_array, format_literal  # pyright: ignore[reportUnknownVariableType]


# monkey-patch tomli_w to format lists inline
def _format_inline_array(obj: Tuple[Any] | List[Any], ctx: Context, nest_level: int) -> str:
    if not obj:
        return "[]"
    return "[" + ", ".join(format_literal(item, ctx, nest_level=nest_level + 1) for item in obj) + "]"


format_inline_array.__code__ = _format_inline_array.__code__


Params: TypeAlias = Dict[str, List[Any]]
PrimaryMetric: TypeAlias = Literal["rmse", "mae", "cv_rmse"]
OptimizationEngine: TypeAlias = Literal["grid_search", "random_grid_search", "optuna"]
TargetTransform: TypeAlias = Literal["none", "log1p"]


class TrainableModel(str, Enum):
    CATBOOST = "CatBoost"
    GRADIENT_BOOSTING = "GradientBoosting"
    KERAS_REGRESSOR = "KerasRegressor"
    LIGHTGBM = "LightGBM"
    RANDOM_FOREST = "RandomForest"
    XGBOOST = "XGBoost"

    @classmethod
    def values(cls) -> List[str]:
        return [item.value for item in cls]


class ModelParameters(BaseModel):
    """Model parameter grids for hyperparameter tuning"""

    CatBoost: Params = Field(description="CatBoost parameters", default_factory=lambda: {})
    GradientBoosting: Params = Field(description="Gradient Boosting parameters", default_factory=lambda: {})
    KerasRegressor: Params = Field(description="Keras Regressor parameters", default_factory=lambda: {})
    LightGBM: Params = Field(description="LightGBM parameters", default_factory=lambda: {})
    RandomForest: Params = Field(description="Random Forest parameters", default_factory=lambda: {})
    XGBoost: Params = Field(description="XGBoost parameters", default_factory=lambda: {})

    def estimate_grid_size(self, model_name: str) -> int:
        """Estimate the total number of parameter combinations for a model"""
        model_params = getattr(self, model_name, {})
        if not model_params:
            return 0
        
        size = 1
        for param_values in model_params.values():
            if isinstance(param_values, list) and param_values:
                size *= len(param_values)  # type: ignore[arg-type]
        return size

    @model_validator(mode="before")
    @classmethod
    def validate_params_with_none(cls, values: Dict[str, Any]) -> Dict[str, Any]:
        """Convert 'null' strings to None in parameter lists"""
        for name, field in cls.model_fields.items():
            assert name in TrainableModel.values(), f"Unexpected model field: {field}"
            for param_key, param_values in values.get(name, {}).items():
                if isinstance(param_values, list):
                    values[name][param_key] = [
                        None if (isinstance(v, str) and v.lower().strip("\"'") == "null") else v
                        for v in param_values  # pyright: ignore[reportUnknownVariableType]
                    ]

        return values


class TrainingConfig(BaseModel):
    """Training configuration parameters"""

    cv_folds: int = Field(default=5, ge=2, le=10, description="Cross-validation folds")
    n_jobs: int = Field(default=-1, description="Number of parallel jobs")
    optimization_engine: OptimizationEngine = Field(
        default="random_grid_search", description="Hyperparameter optimization engine"
    )
    optimization_trials: int = Field(default=50, ge=10, le=500, description="Number of optimization trials")
    optimization_timeout: Optional[float] = Field(default=None, ge=60.0, description="Optimization timeout in seconds")
    random_state: int = Field(default=42, description="Random state for reproducibility")
    scoring: str = Field(default="neg_root_mean_squared_error", description="Scoring metric")
    test_size: float = Field(default=0.2, ge=0.1, le=0.5, description="Test set size")
    time_series_splits: int = Field(default=3, ge=2, le=10, description="Time series cross-validation splits")
    verbose: int = Field(default=2, ge=0, le=3, description="Verbosity level")


class FeatureConfig(BaseModel):
    """Feature engineering configuration"""

    outlier_detection: bool = Field(default=True, description="Enable outlier detection")
    outlier_threshold: float = Field(default=2.0, ge=1.0, le=5.0, description="Outlier detection threshold")
    # If set, use this percentile of the strictly-positive training targets
    # as the floor for predictions (value between 0 and 100). When `null` or
    # not set, the strict minimum positive target is used instead.
    target_floor_percentile: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=100.0,
        description="Percentile (0-100) of positive training targets to use as prediction floor",
    )
    # Target transform to apply during training. 'none' = train on raw target,
    # 'log1p' = train on np.log1p(target) and inverse-transform predictions.
    target_transform: TargetTransform = Field(
        default="none",
        description='Target transform to use for training/inference: "none" or "log1p"',
    )
    use_flight_features: bool = Field(default=True, description="Include flight-related features")
    use_scaling: bool = Field(default=True, description="Apply feature scaling")

    @field_validator("target_floor_percentile", mode="before")
    @classmethod
    def validate_target_floor_percentile(cls, v: Any) -> Any:
        """Convert 'none' or 'null' strings to None"""
        if v in ("null", "none"):
            return None
        return v


class SelectionConfig(BaseModel):
    """Model selection configuration"""

    primary_metric: PrimaryMetric = Field(default="rmse", description="Primary selection metric")


class IOConfig(BaseModel):
    """Output configuration"""

    data_dir: Path = Field(default=Path("data"), description="Directory to save data files")
    model_version: int = Field(default=1, ge=1, description="Model version number")
    save_cv_results: bool = Field(default=True, description="Save cross-validation results")
    save_predictions: bool = Field(default=True, description="Save prediction results")
    submission_dir: Path = Field(default=Path("submissions"), description="Directory to save submission files")


class ModelConfig(BaseModel):
    """Complete model configuration"""

    features: FeatureConfig = Field(default_factory=FeatureConfig)
    io: IOConfig = Field(default_factory=IOConfig)
    model_parameters: ModelParameters = Field(default_factory=ModelParameters)
    selection: SelectionConfig = Field(default_factory=SelectionConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)

    @classmethod
    def from_toml(cls, config_path: Path) -> "ModelConfig":
        """Load configuration from TOML file"""
        if not config_path.exists():
            print(f"⚠️ Config file not found: {config_path}. Using default configuration.")
            return ModelConfig()

        try:
            config_data = tomli.loads(config_path.read_text())
            print(
                f"✅ Configuration loaded from: {config_path.relative_to(Path.cwd()) if config_path.is_relative_to(Path.cwd()) else config_path}"
            )
            return ModelConfig(**config_data)
        except Exception as e:
            print(f"⚠️ Error loading config file: {e}. Using default configuration.")
            return ModelConfig()

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for compatibility with existing code"""
        return self.model_dump(mode="python")

    def display(self) -> DisplayHandle | None:
        """Display the configuration in a readable format"""
        return ipy_display(JSON(self.serialize(self.model_dump(mode="python"), None), expanded=True))

    @property
    def param_grids(self) -> Dict[TrainableModel, Dict[str, List[Any]]]:
        """Get parameter grids in the format expected by GridSearchCV"""
        return {TrainableModel(k): v for k, v in self.model_parameters.model_dump(mode="python").items()}

    @staticmethod
    def serialize(obj: Any, none_equivalent: Any = "null") -> Any:
        """Recursively replace None values with 'null' string for TOML serialization"""
        if obj is None:
            return none_equivalent
        if isinstance(obj, BaseModel):
            return ModelConfig.serialize(obj.model_dump(mode="python"), none_equivalent)
        if isinstance(obj, Enum):
            return obj.value
        if isinstance(obj, Path):
            return obj.as_posix()
        if isinstance(obj, dict):
            return {
                k: ModelConfig.serialize(v, none_equivalent)  # pyright: ignore[reportUnknownVariableType]
                for k, v in obj.items()  # pyright: ignore[reportUnknownVariableType]
            }
        if isinstance(obj, list):
            return [
                ModelConfig.serialize(item, none_equivalent)
                for item in obj  # pyright: ignore[reportUnknownVariableType]
            ]
        return obj

    def save_to_toml(self, output_path: Path):
        """Save current configuration to a TOML file"""
        try:
            output_path.write_text(tomli_w.dumps(self.serialize(self.model_dump(mode="python"))))
            print(
                f"✅ Configuration saved to: {output_path.relative_to(Path.cwd()) if output_path.is_relative_to(Path.cwd()) else output_path}"
            )
        except Exception as e:
            print(f"⚠️ Error saving config file: {e}")

    @model_validator(mode="after")
    def validate_configuration_consistency(self) -> "ModelConfig":
        """Validate that configuration settings are consistent and logical"""
        
        # Validate optimization engine compatibility
        if self.training.optimization_engine == "optuna" and self.training.optimization_trials < 10:
            raise ValueError("Optuna requires at least 10 trials for meaningful optimization")
        
        # Validate cross-validation settings
        if self.training.cv_folds > self.training.time_series_splits:
            print("⚠️ Warning: cv_folds > time_series_splits may cause issues with time series data")
        
        # Validate target transform settings
        if self.features.target_floor_percentile is not None and self.features.target_transform != "log1p":
            print("💡 Info: target_floor_percentile is most useful with log1p transform")
        
        # Check for reasonable test size
        if self.training.test_size > 0.3:
            print("⚠️ Warning: Large test size (>30%) may reduce training data effectiveness")
        
        return self

    def health_check(self) -> List[str]:
        """Run health checks on the configuration and return warnings/issues"""
        issues: List[str] = []
        
        # Check for empty parameter grids
        for model_name in TrainableModel.values():
            params = getattr(self.model_parameters, model_name, {})
            if not params:
                issues.append(f"⚠️ No parameters defined for {model_name}")
        
        # Check for reasonable parameter ranges
        grid_sizes = {
            model: self.model_parameters.estimate_grid_size(model)
            for model in TrainableModel.values()
        }
        
        large_grids = [model for model, size in grid_sizes.items() if size > 5000]
        if large_grids and self.training.optimization_engine == "grid_search":
            issues.append(f"⚠️ Very large parameter grids detected: {large_grids}")
        
        # Check timeout vs trials for Optuna
        if (self.training.optimization_engine == "optuna" and 
            self.training.optimization_timeout is not None and 
            self.training.optimization_timeout < self.training.optimization_trials * 5):
            issues.append("⚠️ Optuna timeout may be too short for the number of trials")
        
        return issues

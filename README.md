# PRC Data Challenge 2025

A Python project for machine learning with Apache Parquet data for the
[PRC Data Challenge 2025](https://ansperformance.eu/study/data-challenge/dc2025/).

**📋 Features:** Comprehensive ML pipeline with multiple optimization strategies,
ICAO-compliant outlier detection, and automated hyperparameter tuning.

**📊 Visual Documentation:** This README includes interactive Mermaid diagrams
to illustrate workflows and system architecture.

## Links

- [Datasets](https://s3-console.opensky-network.org/browser/prc-2025-datasets)
- [Submissions](https://s3-console.opensky-network.org/browser/prc-2025-zestful-volcano)

## Table of Contents

- [Quick Start](#quick-start)
  - [Prerequisites](#prerequisites)
  - [Installation](#installation)
  - [Optional: GPU Acceleration](#optional-gpu-acceleration)
- [Data Requirements](#data-requirements)
  - [Input Data Structure](#input-data-structure)
  - [Generated Outputs](#generated-outputs)
  - [Synthetic Training Data Generation](#synthetic-training-data-generation)
- [How It Works](#how-it-works)
  - [Pipeline Overview](#pipeline-overview)
  - [Supported Models](#supported-models)
- [Feature Engineering](#feature-engineering)
  - [Process Overview](#process-overview)
  - [Extracted Features](#extracted-features)
- [Project Structure](#project-structure)
  - [Key Modules](#key-modules)
- [Customization](#customization)
  - [Model Tuning](#model-tuning)
  - [Dynamic Model Parameter Grids](#dynamic-model-parameter-grids)
  - [Hyperparameter Optimization Strategies](#hyperparameter-optimization-strategies)
  - [Data Preprocessing](#data-preprocessing)
  - [Configuration Options](#configuration-options)
- [Additional Information](#additional-information)
  - [ICAO-based Outlier Detection](#icao-based-outlier-detection)
  - [Preventing Zero Predictions](#preventing-zero-predictions-minimum-positive-target-clipping)
  - [Using a log1p Target Transform](#using-a-log1p-target-transform-recommended)
- [License](#license)

## Quick Start

### Prerequisites

- Python 3.11 or higher
- pip (Python package installer)

### Installation

1. Clone the repository

   ```bash
   git clone https://github.com/sarumaj/prc-data-challenge-2025.git
   cd prc-data-challenge-2025
   git lfs pull
   ```

2. Create a virtual environment (recommended)

   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\Activate.ps1
   ```

3. Install the package in development mode

   ```bash
   pip install --extra-index-url=https://pypi.nvidia.com -e .
   ```

4. Download data from
   [Datasets](https://s3-console.opensky-network.org/browser/prc-2025-datasets)
   into [data](data) directory

   Either download manually from the web console or use the command:

   ```bash
   prc-mc --access-key YOUR_ACCESS_KEY --secret-key YOUR_SECRET_KEY download
   ```

5. Verify or set parameters in [config.toml](config.toml)

6. Execute the main pipeline

   ```bash
   jupyter notebook playbook.ipynb
   ```

7. Upload submission file to
   [Submissions](https://s3-console.opensky-network.org/browser/prc-2025-zestful-volcano)

   Either upload manually via the web console or use command

   ```bash
   prc-mc --access-key YOUR_ACCESS_KEY --secret-key YOUR_SECRET_KEY upload
   ```

Caution! `Catboost regressor` might require installation of the Rust runtime
(see [instructions](https://rust-lang.github.io/rustup/installation/other.html)).

### Optional: GPU Acceleration

For improved performance with NVIDIA GPUs, install cuML: [instructions](https://docs.rapids.ai/install/).

## Data Requirements

### Input Data Structure

Place your datasets in the following structure:

<!-- markdownlint-disable MD013 -->
```bash
data/
├── apt.parquet                   # Airport information
├── fuel_train.parquet            # Training fuel consumption data
├── flightlist_train.parquet      # Training flight information
├── fuel_rank_submission.parquet  # Evaluation fuel data
├── flightlist_rank.parquet      # Evaluation flight information
├── flights_train/                # Training trajectory data
│   └── ${flight_id}.parquet
├── flights_rank/                 # Evaluation trajectory data
│   └── ${flight_id}.parquet
│   # Document used for outlier detection
│   # Accessible at https://icec.icao.int/Methodology%20ICAO%20Carbon%20Emissions%20Calculator_v13_Final.pdf
└── Methodology ICAO Carbon Emissions Calculator_v13_Final.pdf
```
<!-- markdownlint-enable MD013 -->

### Generated Outputs

The pipeline creates these files during execution:

- `data/features_train.parquet` - Extracted features dataset
- `data/best_fuel_model.pkl` - Trained model
- `data/feature_cols.pkl` - Feature column information
- `data/label_encoders.pkl` - Categorical encoders
- `data/feature_scaler.pkl` - Feature scaling parameters
- `data/submission_v*.parquet` - Prediction results
- `data/flights_train/gen*.parquet` - Synthetic trajectory data (if enabled)
- Updated `data/flightlist_train.parquet` and `data/fuel_train.parquet` -
  Original training data augmented with synthetic records (if enabled)

### Synthetic Training Data Generation

The pipeline supports generating additional synthetic training data using the
**WRAP (Wind-Realistic Aircraft Performance) kinematic model** from the
[OpenAP](https://github.com/TUDelft-CNS-ATM/openap) aircraft performance
library. This feature augments the original training dataset with realistic
flight trajectories and fuel consumption data.

#### Configuration

Control synthetic data generation via the `aircraft_performance_records`
parameter in your `config.toml`:

```toml
[selection]
aircraft_performance_records = 2  # Number of synthetic flights
```

#### Generation Process

1. **Aircraft Selection** - Randomly selects aircraft types from OpenAP's
   comprehensive database
2. **Route Generation** - Creates realistic flight paths between random airport
   pairs from your dataset
3. **Trajectory Synthesis** - Uses OpenAP's FlightGenerator with WRAP kinematic
   modeling to create:
   - Realistic altitude profiles
   - Speed variations throughout flight phases
   - Proper climb/descent rates
   - Time-based trajectory points
4. **Fuel Modeling** - Calculates fuel consumption using OpenAP's physics-based
   fuel flow models
5. **Data Integration** - Seamlessly merges synthetic data with original
   training data

#### Generated Data Structure

Each synthetic flight produces:

- **Trajectory data** (`flights_train/gen*.parquet`) - Complete 4D flight path
  with timestamps
- **Flight records** - Added to `flightlist_train.parquet` with metadata
- **Fuel segments** - Added to `fuel_train.parquet` with consumption data

The synthetic flights are identifiable by their `gen*` flight IDs and
`"openap"` source tags.

#### Benefits

- **Data Augmentation** - Increases training dataset size for improved model
  generalization
- **Coverage Enhancement** - Adds flight scenarios not present in original data
- **Physics-Based Realism** - Uses validated aircraft performance models
- **Balanced Representation** - Includes diverse aircraft types and route
  combinations

## How It Works

### Pipeline Overview

The `playbook.ipynb` notebook executes the following steps:

1. **Data Loading & Inspection** - Load and examine datasets
2. **Synthetic Data Generation** (optional) - Generate additional training data
   using WRAP kinematic model
3. **Feature Engineering** - Extract meaningful features from trajectory data
4. **Model Training** - Train and compare multiple machine learning models
5. **Evaluation** - Select best model based on RMSE metric
6. **Prediction Generation** - Create submission files for evaluation

```mermaid
flowchart TD
    A[📁 Raw Data Files] --> B[🔍 Data Loading & Inspection]
    B --> S[🔧 Synthetic Data Generation<br/>Optional WRAP Model]
    S --> C[⚙️ Feature Engineering]
    B --> C
    C --> D[🤖 Model Training]
    D --> E[📊 Model Evaluation]
    E --> F[🎯 Best Model Selection]
    F --> G[🔮 Prediction Generation]
    G --> H[📤 Submission Files]

    subgraph "Input Data"
        A1[apt.parquet]
        A2[fuel_train.parquet]
        A3[flightlist_train.parquet]
        A4[flights_train/*.parquet]
        A5[ICAO PDF]
    end

    subgraph "Generated Artifacts"
        H1[best_fuel_model.pkl]
        H2[feature_cols.pkl]
        H3[label_encoders.pkl]
        H4[submission_v*.parquet]
    end

    A --> A1
    A --> A2
    A --> A3
    A --> A4
    A --> A5

    G --> H1
    G --> H2
    G --> H3
    G --> H4
```

### Supported Models

The project trains and compares multiple models:

- **Random Forest Regressor** - Ensemble method with decision trees
- **Gradient Boosting Regressor** - Sequential boosting algorithm
- **XGBoost Regressor** - Optimized gradient boosting framework
- **Catboost** - Gradient boosting with categorical feature handling and reduced
overfitting
- **LightGBM** (unstable) - Fast gradient boosting framework with low memory usage
- **KerasRegressor** (unstable) - Deep neural network with customizable
architecture and regularization

The models marked as _unstable_ may consume excessive computational resources,
have longer training times, and/or require careful hyperparameter tuning to
achieve optimal performance and prevent convergence issues.

The best performing model (lowest RMSE) is automatically selected and saved.

## Feature Engineering

### Process Overview

The feature extraction and preprocessing pipeline utilizes the methodology of the
[ICAO Carbon Emissions Calculator](https://www.icao.int/environmental-protection/CarbonOffset/Pages/default.aspx).
The outlier detection is based on the average fuel flow for given aircraft and
the standard deviation. If the fuel flow exceeds the double standard deviation,
it is considered an outlier
(compare [icao_methodology.py](src/prc_data_challenge_2025/icao_methodology.py)).
This ensures that feature selection and outlier detection are aligned with
internationally recognized standards for aviation emissions estimation.

The feature extraction process includes:

1. **Trajectory Processing** - Time-based interpolation and segmentation
2. **Distance Calculations** - Haversine formula for ground distances, 3D
   calculations for flight paths
3. **Temporal Features** - Flight duration and time-based segmentation
4. **Aircraft Features** - Aircraft type encoding and flight metadata
5. **ICAO Methodology Integration** - Outlier detection and validation based on
   the ICAO Carbon Emissions Calculator methodology

<!-- markdownlint-disable MD013 -->
```mermaid
flowchart LR
    subgraph "Raw Data Sources"
        A1[🛩️ flightlist_train.parquet]
        A2[🛬 apt.parquet]
        A3[🛤️ flights_train/*.parquet]
        A4[⛽ fuel_train.parquet]
        A5[📋 ICAO PDF]
    end

    subgraph "Feature Engineering Pipeline"
        B1[🔄 Trajectory Processing]
        B2[📏 Distance Calculations]
        B3[⏱️ Temporal Features]
        B4[✈️ Aircraft Features]
        B5[🚨 ICAO Outlier Detection]
    end

    subgraph "Feature Categories"
        C1[📍 Spatial Features<br/>• Ground distance<br/>• Flight distance<br/>• Altitude change]
        C2[⏳ Temporal Features<br/>• Flight duration<br/>• Segment timing]
        C3[🏷️ Categorical Features<br/>• Aircraft type<br/>• Flight metadata]
        C4[⚡ Derived Features<br/>• Fuel kg per nm<br/>• Efficiency metrics]
    end

    subgraph "Output"
        D1[📊 features_train.parquet]
    end

    A1 --> B1
    A2 --> B2
    A3 --> B1
    A3 --> B2
    A4 --> B4
    A5 --> B5

    B1 --> C2
    B2 --> C1
    B3 --> C2
    B4 --> C3
    B5 --> C4

    C1 --> D1
    C2 --> D1
    C3 --> D1
    C4 --> D1
```
<!-- markdownlint-enable MD013 -->

### Extracted Features

<!-- markdownlint-disable MD013 -->

| Feature Name                   | Description                                                          | Data Source                                                |
| ------------------------------ | -------------------------------------------------------------------- | ---------------------------------------------------------- |
| total_ground_distance          | Ground distance from origin to destination airport (nautical miles)  | `apt.parquet` & `flightlist_train.parquet`                 |
| total_actual_flight_distance   | 3D distance from origin to destination airport (nautical miles)      | `apt.parquet` & `flightlist_train.parquet`                 |
| total_altitude_change          | Total altitude change between origin and destination airports (feet) | `apt.parquet` & `flightlist_train.parquet`                 |
| segment_average_altitude       | Average altitude within trajectory segment (feet)                    | `flights_train/${flight_id}.parquet`                       |
| segment_ground_distance        | Ground distance for trajectory segment (nautical miles)              | `flights_train/${flight_id}.parquet`                       |
| segment_actual_flight_distance | Great-circle (3D) distance for trajectory segment (nautical miles)   | `flights_train/${flight_id}.parquet`                       |
| segment_altitude_change        | Total altitude change within trajectory segment (feet)               | `flights_train/${flight_id}.parquet`                       |
| flight_duration                | Duration of the trajectory segment (seconds)                         | `flights_train/${flight_id}.parquet`                       |
| fuel_kg_per_nm                 | Fuel consumption per nautical mile for the segment (kg/nm)           | Calculated as `fuel_kg` / `segment_actual_flight_distance` |

<!-- markdownlint-enable MD013 -->

## Project Structure

### Key Modules

- [`explore.py`](src/prc_data_challenge_2025/explore.py) - Data inspection utilities
- [`preprocessing.py`](src/prc_data_challenge_2025/preprocessing.py) - Feature
  preprocessing pipeline
- [`feature_extraction.py`](src/prc_data_challenge_2025/feature_extraction.py) -
  Trajectory feature engineering
- [`model.py`](src/prc_data_challenge_2025/model.py) - Model training and evaluation
- [`predict.py`](src/prc_data_challenge_2025/predict.py) - Prediction generation
  for submissions
- [`config.py`](src/prc_data_challenge_2025/config.py) - Configuration model,
  defaults and TOML load/save helpers
- [`icao_methodology.py`](src/prc_data_challenge_2025/icao_methodology.py) -
  Outlier detection and ICAO methodology helpers used by feature extraction
- [`data_generation.py`](src/prc_data_challenge_2025/data_generation.py) -
  Synthetic data generation based on the WRAP kinematic model of the Aircraft
  Performance Library

## Customization

### Model Tuning

Fine-tune the model performance by:

1. **Feature Engineering** - Modify the feature extraction process in [`feature_extraction.py`](src/prc_data_challenge_2025/feature_extraction.py)
2. **Hyper-Parameters** - Adjust parameter grids in `config.toml`
3. **Optimization Strategy** - Choose between grid search, random search, or
   Bayesian optimization (Optuna)
4. **Model Selection** - Add new models or modify existing ones

The implementation supports three hyperparameter optimization strategies:

- **Grid Search** (`grid_search`): Exhaustive search over all parameter
  combinations. Ideal for small parameter spaces.
- **Random Search** (`random_grid_search`): Random sampling from parameter
  distributions. More efficient for larger parameter spaces.
- **Bayesian Optimization** (`optuna`): Uses Tree-structured Parzen Estimator
  (TPE) for intelligent parameter search. Most efficient for complex optimization
  landscapes and limited computational budgets.

<!-- markdownlint-disable MD013 -->
```mermaid
flowchart TD
    A[📊 Features Dataset] --> B[🔄 Train/Test Split]
    B --> C[🎯 Target Transform<br/>log1p if enabled]

    C --> D{🤖 Model Selection}

    D --> D1[🌲 Random Forest]
    D --> D2[📈 Gradient Boosting]
    D --> D3[⚡ XGBoost]
    D --> D4[🐱 CatBoost]
    D --> D5[💡 LightGBM]
    D --> D6[🧠 KerasRegressor]

    D1 --> E[⚙️ Hyperparameter<br/>Optimization]
    D2 --> E
    D3 --> E
    D4 --> E
    D5 --> E
    D6 --> E

    E --> F{🔍 Optimization Engine}
    F -->|Small Space| F1[🔍 Grid Search<br/>GridSearchCV]
    F -->|Medium Space| F2[🎲 Random Search<br/>RandomizedSearchCV]
    F -->|Large Space| F3[🧠 Bayesian<br/>Optuna]

    F1 --> G[📊 Cross-Validation<br/>TimeSeriesSplit]
    F2 --> G
    F3 --> G

    G --> H[🏆 Best Model Selection<br/>by RMSE/MAE/CV-RMSE]
    H --> I[💾 Model Artifacts<br/>• best_model.pkl<br/>• feature_cols.pkl<br/>• encoders.pkl]

    subgraph "Memory Management"
        J[🧠 Memory Estimation]
        K[⚠️ Auto-Switch to<br/>Random Search if needed]
    end

    E --> J
    J --> K
    K --> F
```
<!-- markdownlint-enable MD013 -->

#### Dynamic model parameter grids

Model hyperparameter grids are configured in `config.toml` under
`[model_parameters.<ModelName>]`. Each supported model has its own subsection
with lists of candidate values. The training pipeline converts these into the
format expected by the selected optimization engine (GridSearchCV,
RandomizedSearchCV, or Optuna) and applies them during model selection.

Supported subsection names (keys in `config.toml`):

- `RandomForest`
- `GradientBoosting`
- `XGBoost`
- `LightGBM`
- `CatBoost`
- `KerasRegressor`

Example (partial `config.toml`):

```toml
[model_parameters.RandomForest]
n_estimators = [50, 100]
max_depth = [10, 15, "null"]
min_samples_split = [2, 5]

[model_parameters.LightGBM]
n_estimators = [50, 100]
learning_rate = [0.05, 0.1]
```

The string value `"null"` (or any case-insensitive variant) in lists is
interpreted as Python `None` by the configuration loader. This lets you
express options like `max_depth = None` without changing the TOML parser.

For Keras models (`KerasRegressor`) you can provide lists for `hidden_layers`,
`dropout_rate`, `batch_size`, etc. Values are passed to the scikeras
wrapper which maps them into the model constructor.

#### Hyperparameter Optimization Strategies

Choose the most appropriate optimization strategy based on your computational
resources and parameter space size:

**Grid Search** (`optimization_engine = "grid_search"`):

- Exhaustively searches all parameter combinations
- Guarantees finding the global optimum within the defined grid
- Best for small parameter spaces (< 1000 combinations)
- Deterministic results

**Random Search** (`optimization_engine = "random_grid_search"`):

- Randomly samples from parameter distributions
- More efficient than grid search for high-dimensional spaces
- Configure with `optimization_trials` parameter
- Good balance between exploration and computational cost

**Bayesian Optimization** (`optimization_engine = "optuna"`):

- Uses Tree-structured Parzen Estimator (TPE) for intelligent search
- Learns from previous trials to suggest better parameters
- Most efficient for expensive model training
- Configure with `optimization_trials` and optional `optimization_timeout`
- Supports early stopping and pruning of unpromising trials

<!-- markdownlint-disable MD013 -->
```mermaid
flowchart TD
    A[🎯 Hyperparameter Optimization] --> B{Parameter Space Size?}

    B -->|Small <br/>< 1000 combinations| C[🔍 Grid Search]
    B -->|Medium <br/>1000-10000 combinations| D[🎲 Random Search]
    B -->|Large/Expensive <br/>> 10000 combinations| E[🧠 Bayesian Optimization<br/>Optuna]

    C --> C1[✅ Exhaustive Search<br/>✅ Guaranteed Optimum<br/>✅ Deterministic<br/>❌ Computationally Expensive]

    D --> D1[✅ Efficient Sampling<br/>✅ Good for High Dimensions<br/>✅ Configurable Trials<br/>⚖️ Balanced Cost/Performance]

    E --> E1[✅ Intelligent Search<br/>✅ Learns from History<br/>✅ Early Stopping<br/>✅ Most Efficient for Complex Models]

    subgraph "Configuration Examples"
        F1["`**Grid Search**
        optimization_engine = 'grid_search'
        # Uses all combinations`"]

        F2["`**Random Search**
        optimization_engine = 'random_grid_search'
        optimization_trials = 100`"]

        F3["`**Optuna**
        optimization_engine = 'optuna'
        optimization_trials = 50
        optimization_timeout = 3600`"]
    end

    C1 --> F1
    D1 --> F2
    E1 --> F3
```
<!-- markdownlint-enable MD013 -->

Example configurations:

```toml
# For quick experimentation (small grids)
[training]
optimization_engine = "grid_search"

# For larger parameter spaces
[training]
optimization_engine = "random_grid_search"
optimization_trials = 100

# For maximum efficiency with large/expensive models
[training]
optimization_engine = "optuna"
optimization_trials = 50
optimization_timeout = 3600  # 1 hour
```

**Memory Management**: The system automatically estimates memory usage and may
switch from grid search to random search for very large parameter grids to
prevent out-of-memory errors.

### Data Preprocessing

The preprocessing pipeline includes:

- Categorical feature encoding using LabelEncoder
- Missing value imputation with median values
- Optional feature scaling with StandardScaler
- Automatic feature column selection and validation

### Configuration options

Configuration is managed via `config.toml`. Below are the main sections and
important fields you may want to change:

```mermaid
mindmap
  root)🔧 config.toml(
    🏃 training
      test_size
      random_state
      cv_folds
      time_series_splits
      optimization_engine
        grid_search
        random_grid_search
        optuna
      optimization_trials
      optimization_timeout
      scoring
      verbose
    ⚙️ features
      use_scaling
      outlier_detection
      use_flight_features
      target_transform
        none
        log1p
      target_floor_percentile
    🤖 model_parameters
      RandomForest
      GradientBoosting
      XGBoost
      LightGBM
      CatBoost
      KerasRegressor
    💾 io
      data_dir
      submission_dir
      save_cv_results
      save_predictions
      model_version
    🎯 selection
      primary_metric
        rmse
        mae
        cv_rmse
      aircraft_performance_records
```

- `[training]`

  - `test_size` (float): fraction of data reserved for the test split
  - `random_state` (int): seed for reproducibility
  - `cv_folds` (int): cross-validation folds
  - `time_series_splits` (int): number of time-series CV splits used in
    hyperparameter optimization
  - `optimization_engine` ("grid_search" | "random_grid_search" | "optuna"):
    hyperparameter optimization strategy
    - `grid_search`: exhaustive search over all parameter combinations
      (GridSearchCV)
    - `random_grid_search`: random sampling from parameter distributions
      (RandomizedSearchCV)
    - `optuna`: Bayesian optimization using TPE sampler for efficient search
  - `optimization_trials` (int): number of trials for RandomizedSearchCV and
    Optuna (ignored for grid_search)
  - `optimization_timeout` (float | null): maximum time in seconds for Optuna
    optimization
  - `scoring` (str): scoring metric for model evaluation (default:
    "neg_root_mean_squared_error")
  - `verbose` (int): verbosity level for training output (0-3)

- `[features]`

  - `use_scaling` (bool): enable StandardScaler preprocessing
  - `outlier_detection` (bool): enable ICAO-based outlier checks
  - `use_flight_features` (bool): include flight-level metadata features
  - `target_transform` ("none" | "log1p"): whether to train on a
    log1p-transformed target
  - `target_floor_percentile` (0-100 | null): optional percentile of positive
    training targets used as a floor for predictions. If `null` or not set the
    strict minimum positive target is used (if any). If no positive targets and
    no percentile configured, no clipping artifact will be saved and no
    clipping will be applied at prediction time.

- `[io]`
  - `data_dir` (path): where input and intermediate data is stored
  - `submission_dir` (path): where model artifacts and submissions are saved
  - `save_cv_results` (bool): persist CV results to the model directory
  - `save_predictions` (bool): save generated submission parquet files

- `[selection]`
  - `primary_metric` ("rmse" | "mae" | "cv_rmse"): metric used for best model
    selection
  - `aircraft_performance_records` (int): number of synthetic flight records
    to generate using OpenAP's WRAP kinematic model (0 = disabled)

Example (partial `config.toml`):

```toml
[features]
use_scaling = true
outlier_detection = true
target_transform = "log1p"
target_floor_percentile = "null"

[selection]
primary_metric = "rmse"
aircraft_performance_records = 2  # Generate 2 synthetic flights

[io]
submission_dir = "submissions"
model_version = 1
```

After changing `config.toml`, re-run the training pipeline so saved artifacts
reflect the chosen settings.

## Additional information

- **Missing trajectory files**: Some flight IDs may not have corresponding
  trajectory data
- **Memory usage**: Large datasets may require sufficient RAM (3GB+ recommended)
- **GPU acceleration**: cuML extension is optional and requires NVIDIA GPU with
  CUDA support

### ICAO-based outlier detection

The feature engineering pipeline integrates an outlier detection step based on
the ICAO Carbon Emissions Calculator methodology. This is used to flag
segments with implausible fuel burn per nautical mile (kg/nm) relative to
representative aircraft statistics from the ICAO table.

Key implementation points

- File: `src/prc_data_challenge_2025/icao_methodology.py`
  - `extract_validation_methodology_from_pdf(path: Path) -> pd.DataFrame`
    - Parses the ICAO PDF (included at `data/Methodology ICAO Carbon Emissions
      Calculator_v13_Final.pdf`) and returns a DataFrame with per-aircraft
      statistics: mean, std, min, max fuel_kg_per_nm.
  - `is_outlier(aircraft_type: str, fuel_kg_per_nm: float,
    validation_df: pd.DataFrame, threshold: float = 2.0) -> bool`
    - Returns True when the segment's `fuel_kg_per_nm` deviates from the
      ICAO mean by more than `threshold * std`.
  - `calculate_gcd_correction_factor(distance_nm: float) -> float`
    - Small helper used when computing corrected distances from the
      ICAO methodology.

How it's applied

- During feature extraction (`feature_extraction.py`) the pipeline computes
  `fuel_kg_per_nm = fuel_kg / segment_actual_flight_distance` when both
  values are available. If `conf.features.outlier_detection` is True and a
  validation DataFrame is supplied (via the `outlier_validation_df` argument
  to `create_features_from_dataframe`), the pipeline calls
  `icao_methodology.is_outlier(...)` and marks the record with an `outlier`
  boolean flag.

Configuration

- `features.outlier_detection` (bool): enable or disable ICAO outlier checks
- `features.outlier_threshold` (float): multiplier for the standard
  deviation used to detect outliers (default 2.0)

You can use the helper to extract the ICAO table programmatically:

```python
from pathlib import Path
from prc_data_challenge_2025.icao_methodology import extract_validation_methodology_from_pdf

pdf = Path('data') / 'Methodology ICAO Carbon Emissions Calculator_v13_Final.pdf'
validation_df = extract_validation_methodology_from_pdf(pdf)
# Save validation_df as parquet/csv and pass it to feature creation
validation_df.to_parquet('data/icao_validation.parquet', index=False)
```

If an aircraft type is not present in the ICAO table or the std is missing
/ zero, the code conservatively does not mark the record as an outlier.

The PDF parser uses `pymupdf`; extraction may require manual review for
complex table layouts. The repository includes the original PDF for
reproducibility.

### Preventing zero predictions (minimum-positive-target clipping)

When training the model we compute and save a small safeguard value derived
from the training targets to avoid zero (or otherwise implausibly low)
predictions at inference time. This helps in cases where the model may output
zeros for some records due to extrapolation, missing features, or model bias.

Some artifacts are being saved in the model directory (for example
`submissions/model_v1/target_min_positive.pkl`). It contains a single
floating point number: the minimum strictly positive target value observed
in the training labels (or a small epsilon fallback when no positive value
is available).

The artifact `submissions/model_v{N}/target_min_positive.pkl` is used as follows:
If present, all predictions are clipped to be no less than this value.
If the artifact is missing (for example because the training set contained
no positive targets and no percentile was configured), no clipping is applied
and raw model outputs are used.

If you find the safeguard too small or too large for your application, override
it by replacing the `target_min_positive.pkl` value with a custom float (for
example `5.0`) or modify `predict.py` to apply a different clipping rule.

This approach is intentionally conservative and non-invasive: it does not
change model training or evaluation metrics, only the final reported/persisted
predictions, providing a practical safeguard for submission generation.

### Using a log1p target transform (recommended)

You can train models on a log-transformed target to enforce positive
predictions after exponentiation. The project supports a simple built-in
option: set `target_transform = "log1p"` under the `[features]` section of
`config.toml` and retrain. The pipeline will:

- Transform targets before training: `y_train_trans = np.log1p(y_train)`
- Train models on the transformed target (GridSearchCV / CV run on transformed space)
- Save transform metadata as `target_transform.pkl` next to model artifacts
- At prediction time, inverse-transform model outputs with `np.expm1(...)`
  before any final clipping.

Config example (add to `config.toml` under `[features]`):

```toml
[features]
target_transform = "log1p"
```

- Metrics (RMSE/MAE) are computed on the original target scale by
  inverse-transforming predictions during evaluation. This keeps model
  selection consistent with submission scoring.
- We use `log1p` (not plain `log`) because training targets may include zeros.
- Keep the `target_min_positive.pkl` clipping as a final safety net; after
  using `log1p` it should be used rarely.

If you'd like, I can add an opt-in `target_floor_percentile` config option
that uses a percentile (e.g., 1st percentile) of positive training targets
instead of the strict minimum to avoid floors driven by single outliers.

You can set `target_floor_percentile` in `config.toml` under the `[features]`
section to use a percentile of positive training targets as the prediction
floor. This helps avoid extremely small floors caused by single outliers.

Example:

```toml
[features]
target_floor_percentile = 1.0
```

If `target_floor_percentile` is omitted or set to `null`, the pipeline uses
the strict minimum positive training target as the floor (or a small epsilon if
no positive targets exist).

## License

This project is licensed under the BSD 3-Clause License - see the
[LICENSE](LICENSE) file for details.

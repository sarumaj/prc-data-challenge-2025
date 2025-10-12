# PRC Data Challenge 2025

A Python project for machine learning with Apache Parquet data for the
[PRC Data Challenge 2025](https://ansperformance.eu/study/data-challenge/dc2025/).

## Links

- [Datasets](https://s3-console.opensky-network.org/browser/prc-2025-datasets)
- [Submissions](https://s3-console.opensky-network.org/browser/prc-2025-zestful-volcano)

## Quick Start

### Prerequisites

- Python 3.9 or higher
- pip (Python package installer)

### Installation

1. Clone the repository

   ```bash
   git clone https://github.com/sarumaj/prc-data-challenge-2025.git
   cd prc-data-challenge-2025
   git lfs pull
   ```

2. Download data from
   [Datasets](https://s3-console.opensky-network.org/browser/prc-2025-datasets)
   into [data](data) directory

3. Create a virtual environment (recommended)

   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\Activate.ps1
   ```

4. Install the package in development mode

   ```bash
   pip install -e .
   ```

5. Verify or set parameters in [config.toml](config.toml)

6. Execute the main pipeline

   ```bash
   jupyter notebook playbook.ipynb
   ```

7. Upload submission file to
   [Submissions](https://s3-console.opensky-network.org/browser/prc-2025-zestful-volcano)

### Optional: GPU Acceleration

For improved performance with NVIDIA GPUs, install cuML: [instructions](https://docs.rapids.ai/install/).

## Data Requirements

### Input Data Structure

Place your datasets in the following structure:

```bash
data/
├── apt.parquet                   # Airport information
├── fuel_train.parquet            # Training fuel consumption data
├── flightlist_train.parquet      # Training flight information
├── fuel_rank_submission.parquet  # Evaluation fuel data
├── flight_list_rank.parquet      # Evaluation flight information
├── flights_train/                # Training trajectory data
│   └── ${flight_id}.parquet
├── flights_rank/                 # Evaluation trajectory data
│   └── ${flight_id}.parquet
└── Methodology ICAO Carbon Emissions Calculator_v13_Final.pdf # Document used for outlier detection
```

### Generated Outputs

The pipeline creates these files during execution:

- `data/features_train.parquet` - Extracted features dataset
- `data/best_fuel_model.pkl` - Trained model
- `data/feature_cols.pkl` - Feature column information
- `data/label_encoders.pkl` - Categorical encoders
- `data/feature_scaler.pkl` - Feature scaling parameters
- `data/submission_v*.parquet` - Prediction results

## How It Works

### Pipeline Overview

The `playbook.ipynb` notebook executes the following steps:

1. **Data Loading & Inspection** - Load and examine datasets
2. **Feature Engineering** - Extract meaningful features from trajectory data
3. **Model Training** - Train and compare multiple machine learning models
4. **Evaluation** - Select best model based on RMSE metric
5. **Prediction Generation** - Create submission files for evaluation

### Supported Models

The project trains and compares multiple models:

- **Random Forest Regressor** - Ensemble method with decision trees
- **Gradient Boosting Regressor** - Sequential boosting algorithm
- **XGBoost Regressor** - Optimized gradient boosting framework
- **Catboost** - Gradient boosting with categorical feature handling and reduced overfitting
- **LightGBM** (unstable) - Fast gradient boosting framework with low memory usage
- **KerasRegressor** (unstable) - Deep neural network with customizable architecture and regularization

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

## Customization

### Model Tuning

Fine-tune the model performance by:

1. **Feature Engineering** - Modify the feature extraction process in [`feature_extraction.py`](src/prc_data_challenge_2025/feature_extraction.py)
2. **Hyper-Parameters** - Adjust parameter grids in [`model.py`](src/prc_data_challenge_2025/model.py)
3. **Model Selection** - Add new models or modify existing ones

The current implementation uses GridSearchCV for hyperparameter tuning. Consider
alternatives like RandomizedSearchCV or Bayesian optimization for larger
parameter spaces.

### Data Preprocessing

The preprocessing pipeline includes:

- Categorical feature encoding using LabelEncoder
- Missing value imputation with median values
- Optional feature scaling with StandardScaler
- Automatic feature column selection and validation

## Additional information

- **Missing trajectory files**: Some flight IDs may not have corresponding
  trajectory data
- **Memory usage**: Large datasets may require sufficient RAM (3GB+ recommended)
- **GPU acceleration**: cuML extension is optional and requires NVIDIA GPU with
  CUDA support

## License

This project is licensed under the BSD 3-Clause License - see the
[LICENSE](LICENSE) file for details.

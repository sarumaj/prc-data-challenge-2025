# PRC Data Challenge 2025

A Python project for machine learning with Apache Parquet data.

## Project Structure

```
prc-data-challenge-2025/
├── src/
│   └── prc_data_challenge/
│       ├── __init__.py
│       ├── parquet_utils.py    # Utilities for Parquet file handling
│       └── ml_utils.py          # Machine learning utilities
├── tests/
│   ├── __init__.py
│   ├── test_init.py
│   └── test_ml_utils.py
├── pyproject.toml               # Project configuration and dependencies
├── README.md
└── LICENSE
```

## Setup

### Prerequisites

- Python 3.9 or higher
- pip (Python package installer)

### Installation

1. Clone the repository:
```bash
git clone https://github.com/sarumaj/prc-data-challenge-2025.git
cd prc-data-challenge-2025
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install the package in development mode:
```bash
pip install -e .
```

4. Install development dependencies (optional):
```bash
pip install -e ".[dev]"
```

5. For deep learning capabilities (optional):
```bash
pip install -e ".[deep-learning]"
```

## Dependencies

### Core Dependencies
- **pandas**: Data manipulation and analysis
- **numpy**: Numerical computing
- **pyarrow**: Apache Parquet file support
- **scikit-learn**: Machine learning algorithms
- **xgboost**: Gradient boosting framework
- **lightgbm**: Light Gradient Boosting Machine
- **matplotlib**: Data visualization
- **seaborn**: Statistical data visualization

### Development Dependencies (optional)
- **pytest**: Testing framework
- **pytest-cov**: Code coverage
- **black**: Code formatter
- **ruff**: Fast Python linter
- **mypy**: Static type checker
- **jupyter**: Interactive notebooks

## Usage

### Reading Parquet Files

```python
from prc_data_challenge.parquet_utils import read_parquet, get_parquet_schema

# Read a Parquet file
df = read_parquet("data.parquet")

# Get schema information
schema = get_parquet_schema("data.parquet")
print(schema)
```

### Machine Learning Utilities

```python
from prc_data_challenge.ml_utils import split_data, get_feature_importance
from sklearn.ensemble import RandomForestClassifier

# Split data
X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2)

# Train a model and get feature importance
model = RandomForestClassifier()
model.fit(X_train, y_train)
importances = get_feature_importance(model, feature_names)
```

## Running Tests

```bash
# Run all tests
pytest

# Run with coverage report
pytest --cov=prc_data_challenge --cov-report=html
```

## Code Quality

```bash
# Format code with black
black src/ tests/

# Lint code with ruff
ruff check src/ tests/

# Type check with mypy
mypy src/
```

## License

This project is licensed under the BSD 3-Clause License - see the [LICENSE](LICENSE) file for details.
# PRC Data Challenge 2025

A Python project for machine learning with Apache Parquet data for the
[PRC Data Challenge 2025](https://ansperformance.eu/study/data-challenge/dc2025).

## Links

- [Datasets](https://s3-console.opensky-network.org/browser/prc-2025-datasets)
- [Submissions](https://s3-console.opensky-network.org/browser/prc-2025-zestful-volcano)

## Setup

### Prerequisites

- Python 3.9 or higher
- pip (Python package installer)

### Installation and Execution

1. Clone the repository

    ```bash
    git clone <https://github.com/sarumaj/prc-data-challenge-2025.git>
    cd prc-data-challenge-2025
    git lfs pull
    ```

2. Create a virtual environment (recommended)

    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows: venv\Scripts\Activate.ps1
    ```

3. Install the package in development mode-

    ```bash
    pip install -e .
    ```

4. Execute Playbook

    ```bash
    jupyter notebook playbook.ipynb
    ```

### Evaluation

During the execution of `playbook.ipynb`:

1. the dataset is being loaded and inspected
2. the dataset is being preprocessed
    (i.e. missing values ar being handled data features become extracted)
3. the models are trained
4. the models are being evaluated
    (e.i. predictions are being made and compared with dataset)
5. the best model is being selected based on the RMSE metric

The fine tuning of the model to improve the RMSE metric can be done by either
altering the feature extraction process or altering the model parameters.

The feature extraction process consolidates trajectory data for each fuel
consumption record by matching the time windows
(see [feature_extraction.py](src/prc_data_challenger_2025/feature_extraction.py)).

The features include:

- total_ground_distance: ground distance from origin airport to target airport
in meters
- total_actual_flight_distance: 3D-distance from origin airport to target airport
in meters
- total_altitude_change: change of altitude in meters between origin airport and
target airport
- segment_ground_distance: ground distance in meters for given trajectory fragment
- segment_actual_flight_distance: 3D-distance in meters for given trajectory fragment
- segment_altitude_change: change of altitude in meters for given trajectory fragment

For the latter, the parameter grid is being used, which can be freely customized
(see ["model.py"](src/prc_data_challenger_2025/model.py)).
At the moment GridSearchCV for Hyperparameter Tuning is being used.
Other alternatives are possible: [Hyperparameter Tuning](https://medium.com/@andrewoik99/hyperparameter-tuning-using-gridsearchcv-randomizedsearchcv-halvinggridsearchcv-and-bayessearchcv-5dc947a45e2c),

## License

This project is licensed under the BSD 3-Clause License - see the
[LICENSE](LICENSE) file for details.

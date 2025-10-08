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

## License

This project is licensed under the BSD 3-Clause License - see the
[LICENSE](LICENSE) file for details.

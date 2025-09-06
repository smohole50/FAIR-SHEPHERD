# FAIR-SHEPHERD: An Interactive System for Auditable Fairness

FAIR-SHEPHERD is an interactive, end-to-end system designed to help practitioners mitigate model bias and generate auditable proof of fairness, especially under real-world constraints where data attributes are unavailable at inference time. This unavailability typically stems from two critical challenges: (1) privacy regulations that restrict access to sensitive attributes, and (2) data fragmentation across organizational silos that prevents comprehensive attribute collection. The system uses a human-in-the-loop workflow, assisted by a Large Language Model (LLM), to guide users from bias discovery to a deployable, fair model.

## Demo Video

[![FAIR-SHEPHERD Demo](https://img.shields.io/badge/Demo-Video-red?style=for-the-badge&logo=youtube)](https://youtu.be/5z8MkMSqsls)

*Click the badge above to watch a video walkthrough of the system.*

## Key Features

- **Interactive UI**: A step-by-step web interface that guides users through the entire fairness workflow
- **Population-Grounded Oracle**: Builds a "teacher" model using external population statistics from sources like Data Commons to identify fairness-critical patterns
- **LLM-Powered Surrogate Generation**: Uses an LLM to automatically generate interpretable "surrogate" features on host-only data to mitigate bias
- **Auditable Trail**: Produces a complete JSON audit trail of the entire process, from data definition to the final model, ensuring regulatory compliance
- **Config-Driven Experiments**: Includes scripts to run baseline fairness algorithms from a configuration file for reproducible research

## Getting Started

### Prerequisites

- Python 3.8+
- An environment file (`.env`) with your `DATACOMMONS_API_KEY`

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/your-repo/fair-shepherd.git
   cd fair-shepherd
   ```

2. **Install the required Python packages:**
   ```bash
   pip install -r requirements.txt
   ```

3. **(Optional) Initialize the Data Commons cache** with a pre-defined set of variables:
   ```bash
   python initialize_dc_cache.py
   ```

## Usage

### Running the Interactive Application

To launch the web-based interactive demo:

```bash
python app.py
```

Navigate to `http://127.0.0.1:5001` in your web browser.

### Running Baseline Experiments

To run the config-driven baseline experiments (V-Fair, FairGBM, etc.) for research purposes:

```bash
python run_baselines.py
```

Results will be saved to the SQLite database specified in `baseline_experiment_config.json`.

## Ablation and Performance

### KD-Only Ablation

The system automatically runs a knowledge distillation-only ablation when building the oracle model. This is controlled by the `run_kd_ablation_on_oracle_build` flag in `app.py`:

```python
RUNTIME_CONFIG = {
    "default_oracle_tree_depth": 4,
    "run_kd_ablation_on_oracle_build": True  # Set to True for ablation
}
```

### Performance Analysis

View comprehensive performance statistics, including LLM costs and model training times:

```bash
python parse_logged_stats.py
```

Or access the raw data via the web interface at `/api/performance_stats`.

## System Architecture

- **User Interface Layer**: Manages the interactive web workflow
- **Data Model Layer**: Handles dataset persistence and ML model orchestration
- **Services Layer**: Manages external API calls for LLM integration and Data Commons connectivity

## Datasets

The system includes two pre-loaded datasets:

### UCI Adult
-  For reproducibility, the database includes a pre-processed `has_capital_gain` and `education_coarse`

### Account Opening Fraud

### Custom datasets can be uploaded in CSV format via the web interface.


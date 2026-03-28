# MLOps Batch Job — Rolling Mean Signal Pipeline

A minimal MLOps-style batch job that demonstrates **reproducibility**, **observability**, and **deployment readiness**.

---

## What It Does

1. Loads configuration from `config.yaml` (seed, window, version)
2. Reads `data.csv` — a 10,000-row OHLCV dataset
3. Computes a rolling mean on the `close` column
4. Generates a binary signal: `1` if `close > rolling_mean`, else `0`
5. Writes structured metrics to `metrics.json` and detailed logs to `run.log`

---

## Project Structure

```
mlops-task/
├── run.py           # Main pipeline script
├── config.yaml      # Configuration (seed, window, version)
├── data.csv         # Input OHLCV dataset (10,000 rows)
├── requirements.txt # Python dependencies
├── Dockerfile       # Container definition
├── README.md        # This file
├── metrics.json     # Sample output from a successful run
└── run.log          # Sample log from a successful run
```

---

## Local Run Instructions

### Prerequisites
- Python 3.9+
- pip

### Steps

```bash
# 1. Clone the repo
git clone <your-repo-url>
cd mlops-task

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the pipeline
python run.py \
  --input data.csv \
  --config config.yaml \
  --output metrics.json \
  --log-file run.log

# 4. View output
cat metrics.json
cat run.log
```

---

## Docker Build & Run

```bash
# Build the image
docker build -t mlops-task .

# Run the container
docker run --rm mlops-task
```

The container will:
- Run the full pipeline
- Print the final `metrics.json` to stdout
- Exit with code `0` on success, non-zero on failure

---

## Configuration (`config.yaml`)

| Field     | Type   | Description                          |
|-----------|--------|--------------------------------------|
| `seed`    | int    | Random seed for reproducibility      |
| `window`  | int    | Rolling mean window size             |
| `version` | string | Pipeline version tag                 |

---

## Example `metrics.json` (Success)

```json
{
  "version": "v1",
  "rows_processed": 9996,
  "metric": "signal_rate",
  "value": 0.4991,
  "latency_ms": 21,
  "seed": 42,
  "status": "success"
}
```

> **Note:** `rows_processed` is 9996 (not 10000) because the first `window-1 = 4` rows have no rolling mean yet and are excluded from signal computation — this is by design and documented behavior.

## Example `metrics.json` (Error)

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Required column 'close' not found. Columns present: ['open', 'high']"
}
```

---

## Signal Logic

- Rolling mean is computed over the `close` column with the configured `window`
- The first `window - 1` rows produce `NaN` rolling mean values and are **excluded** from signal computation (not filled)
- For all valid rows: `signal = 1 if close > rolling_mean else 0`
- `signal_rate = mean(signal)` over all valid rows

---

## Reproducibility

Setting `numpy.random.seed(seed)` from the config ensures deterministic results across all runs with the same config and input data.

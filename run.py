"""
MLOps Batch Job - Rolling Mean Signal Pipeline
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


# ─────────────────────────────────────────────
# 1. ARGUMENT PARSING
# ─────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(description="MLOps Rolling Mean Signal Pipeline")
    parser.add_argument("--input",    required=True, help="Path to input CSV file")
    parser.add_argument("--config",   required=True, help="Path to YAML config file")
    parser.add_argument("--output",   required=True, help="Path to output metrics JSON file")
    parser.add_argument("--log-file", required=True, help="Path to log file")
    return parser.parse_args()


# ─────────────────────────────────────────────
# 2. LOGGING SETUP
# ─────────────────────────────────────────────
def setup_logging(log_file: str) -> logging.Logger:
    logger = logging.getLogger("mlops_pipeline")
    logger.setLevel(logging.DEBUG)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # File handler
    fh = logging.FileHandler(log_file, mode="w")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(formatter)

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


# ─────────────────────────────────────────────
# 3. LOAD & VALIDATE CONFIG
# ─────────────────────────────────────────────
def load_config(config_path: str, logger: logging.Logger) -> dict:
    logger.info(f"Loading config from: {config_path}")

    if not Path(config_path).exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict):
        raise ValueError("Config file is empty or invalid YAML structure.")

    # Validate required fields
    required_fields = {"seed": int, "window": int, "version": str}
    for field, expected_type in required_fields.items():
        if field not in config:
            raise KeyError(f"Missing required config field: '{field}'")
        if not isinstance(config[field], expected_type):
            raise TypeError(
                f"Config field '{field}' must be {expected_type.__name__}, "
                f"got {type(config[field]).__name__}"
            )

    if config["window"] < 1:
        raise ValueError(f"'window' must be >= 1, got {config['window']}")

    logger.info(
        f"Config validated — seed={config['seed']}, "
        f"window={config['window']}, version={config['version']}"
    )
    return config


# ─────────────────────────────────────────────
# 4. LOAD & VALIDATE DATASET
# ─────────────────────────────────────────────
def load_dataset(input_path: str, logger: logging.Logger) -> pd.DataFrame:
    logger.info(f"Loading dataset from: {input_path}")

    if not Path(input_path).exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    try:
        df = pd.read_csv(input_path)
    except Exception as e:
        raise ValueError(f"Failed to parse CSV file: {e}")

    if df.empty:
        raise ValueError("Input CSV is empty (zero rows).")

    if "close" not in df.columns:
        raise ValueError(
            f"Required column 'close' not found. "
            f"Columns present: {list(df.columns)}"
        )

    # Check for usable close values
    if df["close"].isnull().all():
        raise ValueError("Column 'close' contains only NaN values.")

    logger.info(f"Dataset loaded — {len(df)} rows, columns: {list(df.columns)}")
    return df


# ─────────────────────────────────────────────
# 5. PROCESSING
# ─────────────────────────────────────────────
def compute_rolling_mean(df: pd.DataFrame, window: int, logger: logging.Logger) -> pd.DataFrame:
    logger.info(f"Computing rolling mean with window={window}")

    df = df.copy()
    df["rolling_mean"] = df["close"].rolling(window=window).mean()

    nan_count = df["rolling_mean"].isnull().sum()
    logger.info(
        f"Rolling mean computed — "
        f"first {nan_count} rows have NaN (excluded from signal)"
    )
    return df


def compute_signal(df: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    logger.info("Generating binary signal: 1 if close > rolling_mean, else 0")

    df = df.copy()
    # Only compute signal where rolling_mean is not NaN
    df["signal"] = np.nan
    valid_mask = df["rolling_mean"].notna()
    df.loc[valid_mask, "signal"] = (
        df.loc[valid_mask, "close"] > df.loc[valid_mask, "rolling_mean"]
    ).astype(int)

    valid_signals = df.loc[valid_mask, "signal"]
    signal_rate = float(valid_signals.mean())
    logger.info(
        f"Signal generation complete — "
        f"{valid_mask.sum()} valid rows, signal_rate={signal_rate:.4f}"
    )
    return df, signal_rate


# ─────────────────────────────────────────────
# 6. WRITE METRICS JSON
# ─────────────────────────────────────────────
def write_metrics(output_path: str, payload: dict, logger: logging.Logger):
    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2)
    logger.info(f"Metrics written to: {output_path}")


# ─────────────────────────────────────────────
# 7. MAIN
# ─────────────────────────────────────────────
def main():
    args = parse_args()

    # Set up logging first so we can log everything
    logger = setup_logging(args.log_file)
    logger.info("=" * 60)
    logger.info("MLOps Pipeline Job STARTED")
    logger.info("=" * 60)

    job_start = time.time()
    version = "v1"  # fallback before config loads

    try:
        # ── Load config ──
        config = load_config(args.config, logger)
        version = config["version"]
        seed    = config["seed"]
        window  = config["window"]

        # ── Set seed for reproducibility ──
        np.random.seed(seed)
        logger.info(f"Random seed set to: {seed}")

        # ── Load dataset ──
        df = load_dataset(args.input, logger)
        rows_total = len(df)

        # ── Rolling mean ──
        df = compute_rolling_mean(df, window, logger)

        # ── Signal ──
        df, signal_rate = compute_signal(df, logger)

        # ── Timing ──
        latency_ms = round((time.time() - job_start) * 1000)

        # ── Rows processed = rows with valid signal ──
        rows_processed = int(df["signal"].notna().sum())

        # ── Metrics payload ──
        metrics = {
            "version":        version,
            "rows_processed": rows_processed,
            "metric":         "signal_rate",
            "value":          round(signal_rate, 4),
            "latency_ms":     latency_ms,
            "seed":           seed,
            "status":         "success"
        }

        write_metrics(args.output, metrics, logger)

        logger.info("-" * 60)
        logger.info("METRICS SUMMARY")
        for k, v in metrics.items():
            logger.info(f"  {k}: {v}")
        logger.info("-" * 60)
        logger.info("MLOps Pipeline Job COMPLETED — status: success")
        logger.info("=" * 60)

        # Print final JSON to stdout (required by Docker spec)
        print(json.dumps(metrics, indent=2))
        sys.exit(0)

    except Exception as exc:
        latency_ms = round((time.time() - job_start) * 1000)
        logger.error(f"Pipeline FAILED: {exc}", exc_info=True)

        error_metrics = {
            "version":       version,
            "status":        "error",
            "error_message": str(exc)
        }

        # Always write metrics even on failure
        try:
            write_metrics(args.output, error_metrics, logger)
        except Exception as write_err:
            logger.error(f"Could not write error metrics: {write_err}")

        logger.info("MLOps Pipeline Job COMPLETED — status: error")
        logger.info("=" * 60)

        print(json.dumps(error_metrics, indent=2))
        sys.exit(1)


if __name__ == "__main__":
    main()

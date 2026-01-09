import json
import os
from typing import List, Dict
from app.utils.logger import setup_logger

logger = setup_logger(__name__)

SEED_DATA_DIR = os.path.join(os.path.dirname(__file__), "seed_data")


def load_json(filename: str) -> List[Dict]:
    filepath = os.path.join(SEED_DATA_DIR, filename)

    if not os.path.exists(filepath):
        logger.error(f"File not found: {filepath}")
        raise FileNotFoundError(f"Could not find {filename} in {SEED_DATA_DIR}")

    try:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        logger.info(f"Loaded {len(data)} records from {filename}")
        return data
    except json.JSONDecodeError as e:
        logger.error(f"Invalid JSON in {filename}: {e}")
        raise ValueError(f"Invalid JSON format in {filename}: {e}")
    except Exception as e:
        logger.error(f"Error loading {filename}: {e}")
    raise


def load_help_content() -> List[Dict]:
    return load_json("help_content.json")

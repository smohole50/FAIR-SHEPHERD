import os
import json
import pandas as pd
import sqlite3
from pathlib import Path
from dotenv import load_dotenv

RUNTIME_CONFIG = {
    "SPEC_PATH": "dc_query_spec.json",
    "CACHE_DB_PATH": "data/dc_cache.db",
    "TABLE_NAME": "dc_observations"
}


def initialize_client():
    try:
        from datacommons_client.client import DataCommonsClient
    except ImportError:
        raise ImportError("Please run 'pip install datacommons-client'")

    load_dotenv()
    api_key = os.getenv("DATACOMMONS_API_KEY")
    if not api_key: print("Warning: DATACOMMONS_API_KEY not found in .env.")
    return DataCommonsClient(api_key=api_key)


def main():
    cfg = RUNTIME_CONFIG
    spec = json.loads(Path(cfg["SPEC_PATH"]).read_text())
    client = initialize_client()

    print(f"Fetching {len(spec['stat_vars'])} vars for {len(spec['places'])} places...")
    df = client.observations_dataframe(
        variable_dcids=spec["stat_vars"],
        entity_dcids=spec["places"],
        date=spec["date"]  
    )

    df_to_save = df[['entity', 'variable', 'value']].rename(columns={
        'entity': 'place_dcid', 'variable': 'variable_name'
    })

    with sqlite3.connect(cfg["CACHE_DB_PATH"]) as conn:
        df_to_save.to_sql(cfg["TABLE_NAME"], conn, if_exists='replace', index=False)

    print(f"Cached {len(df)} observations to {cfg['CACHE_DB_PATH']}")


if __name__ == "__main__":
    main()
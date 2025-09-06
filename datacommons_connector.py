import sqlite3
import pandas as pd
from flask import current_app
import os
from dotenv import load_dotenv

CACHE_DB_PATH = "data/dc_cache.db"

_COUNTRY_MAP = {"United-States": "country/USA", "Canada": "country/CAN", "Mexico": "country/MEX",
                "India": "country/IND"}
_STATE_MAP = {1: "geoId/01", 2: "geoId/02", 4: "geoId/04", 5: "geoId/05", 6: "geoId/06", 8: "geoId/08", 9: "geoId/09",
              10: "geoId/10", 11: "geoId/11", 12: "geoId/12", 13: "geoId/13", 15: "geoId/15", 16: "geoId/16",
              17: "geoId/17", 18: "geoId/18", 19: "geoId/19", 20: "geoId/20", 21: "geoId/21", 22: "geoId/22",
              23: "geoId/23", 24: "geoId/24", 25: "geoId/25", 26: "geoId/26", 27: "geoId/27", 28: "geoId/28",
              29: "geoId/29", 30: "geoId/30", 31: "geoId/31", 32: "geoId/32", 33: "geoId/33", 34: "geoId/34",
              35: "geoId/35", 36: "geoId/36", 37: "geoId/37", 38: "geoId/38", 39: "geoId/39", 40: "geoId/40",
              41: "geoId/41", 42: "geoId/42", 44: "geoId/44", 45: "geoId/45", 46: "geoId/46", 47: "geoId/47",
              48: "geoId/48", 49: "geoId/49", 50: "geoId/50", 51: "geoId/51", 53: "geoId/53", 54: "geoId/54",
              55: "geoId/55", 56: "geoId/56"}


def _initialize_dc_client():
    try:
        from datacommons_client.client import DataCommonsClient
    except ImportError:
        raise ImportError("datacommons-client is not installed.")
    load_dotenv()
    return DataCommonsClient(api_key=os.getenv("DATACOMMONS_API_KEY"))

def _resolve_place_dcids(df, place_config):
    if place_config['resolver'] == "country_name_to_dcid":
        return df[place_config['feature']].map(_COUNTRY_MAP)
    if place_config['resolver'] == "state_fips_to_dcid":
        return df[place_config['feature']].map(_STATE_MAP)
    return pd.Series(index=df.index)


def get_cached_data_summary():
    with sqlite3.connect(CACHE_DB_PATH) as conn:
        try:
            df = pd.read_sql_query("SELECT place_dcid, variable_name FROM dc_observations", conn)
        except Exception:
            return {"cached_variables": [], "row_count": 0, "place_count": 0}
    return {"cached_variables": sorted(df['variable_name'].unique().tolist()),
            "row_count": int(len(df)), "place_count": int(df['place_dcid'].nunique())}


def get_data_from_datacommons(df, place_config, variables):
    if not place_config or not variables: return df

    with sqlite3.connect(CACHE_DB_PATH) as conn:
        dc_df = pd.read_sql_query("SELECT * FROM dc_observations", conn)

    cached_vars = dc_df['variable_name'].unique()
    missing_vars = [v for v in variables if v not in cached_vars]

    if missing_vars:
        current_app.logger.info(f"DC variables not in cache, fetching live: {missing_vars}")
        df['place_dcid'] = _resolve_place_dcids(df, place_config)
        places = df['place_dcid'].dropna().unique().tolist()

        client = _initialize_dc_client()
        live_df_wide = client.observations_dataframe(variable_dcids=missing_vars, entity_dcids=places, date='latest')

        if not live_df_wide.empty:
            df_to_melt = live_df_wide.reset_index().rename(columns={'index': 'place_dcid'})
            temp_val_name = '_temp_dc_value_'
            live_df_long = df_to_melt.melt(id_vars='place_dcid', var_name='variable_name',
                                           value_name=temp_val_name).dropna()
            live_df_long = live_df_long.rename(columns={temp_val_name: 'value'})

            with sqlite3.connect(CACHE_DB_PATH) as conn:
                live_df_long.to_sql('dc_observations', conn, if_exists='append', index=False)
            dc_df = pd.concat([dc_df, live_df_long], ignore_index=True)

    pivot = dc_df.pivot_table(index='place_dcid', columns='variable_name', values='value', aggfunc='first')
    available_vars = [v for v in variables if v in pivot.columns]
    if not available_vars: return df

    if 'place_dcid' not in df.columns: df['place_dcid'] = _resolve_place_dcids(df, place_config)
    aug = df.merge(pivot[available_vars], on='place_dcid', how='left')
    aug[available_vars] = aug[available_vars].fillna(aug[available_vars].median())
    return aug.drop(columns=['place_dcid'])
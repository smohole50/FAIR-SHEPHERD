import sqlite3
import pandas as pd
import json
import numpy as np

DB_CONFIG = {
    'uci': {'db_file': 'data/uci_adult.db', 'table_name': 'income_data'},
    'aof': {'db_file': 'data/aof_data.db', 'table_name': 'aof_data'}
}

CUSTOM_DB_PATH = 'data/custom_data.db'

def _parse_logic(df, logic):
    if not logic or not logic.get('conditions'):
        return pd.Series(True, index=df.index)

    mask = pd.Series(True, index=df.index)
    for cond in logic.get('conditions', []):
        col, op, val = cond['column'], cond.get('op', 'eq'), cond.get('value')
        if col not in df.columns: continue
        s = df[col]

        if op == 'eq': m = (s == val)
        elif op == 'ne': m = (s != val)
        elif op == 'gt': m = (s > val)
        elif op == 'ge': m = (s >= val)
        elif op == 'lt': m = (s < val)
        elif op == 'le': m = (s <= val)
        elif op == 'isin': m = s.isin(val)
        elif op in ('nin', 'notin'): m = ~s.isin(val)
        elif op == 'gt_q': m = s > s.quantile(val)
        else: raise ValueError(f"Unsupported op: {op}")
        mask &= m
    return mask

def load_ui_config():
    with open('ui_config.json', 'r') as f:
        return json.load(f)

def _normalize_marginals(marginals):
    out = {}
    for col, dist in (marginals or {}).items():
        s = float(sum(dist.values()))
        if s > 0: out[col] = {k: v / s for k, v in dist.items()}
    return out

def compute_ipf_weights(df, marginals):
    mg = _normalize_marginals(marginals)
    w = np.ones(len(df), dtype=float)
    for _ in range(30):
        w0 = w.copy()
        for col, dist in (mg or {}).items():
            for k, p in dist.items():
                m = (df[col].astype(str) == str(k))
                s = w[m].sum()
                if s > 0: w[m] *= (p * len(df) / s)
        if np.max(np.abs(w - w0)) < 1e-6: break
    return pd.Series(w * (len(w) / w.sum()), index=df.index)

def list_custom_datasets():
    try:
        with sqlite3.connect(CUSTOM_DB_PATH) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
            tables = [row[0] for row in cursor.fetchall()]
            return tables
    except sqlite3.OperationalError:
        return []  


def import_csv_to_db(csv_path, table_name):
    df = pd.read_csv(csv_path)
    
    df.columns = df.columns.str.replace(r'[^A-Za-z0-9_]+', '', regex=True)

    with sqlite3.connect(CUSTOM_DB_PATH) as conn:
        df.to_sql(table_name, conn, if_exists='replace', index=False)
    return {"status": "success", "rows": len(df), "table": table_name}



def get_dataset_schema(dataset_key, is_custom=False):
    if is_custom:
        cfg = {'db_file': CUSTOM_DB_PATH, 'table_name': dataset_key}
    else:
        cfg = DB_CONFIG.get(dataset_key)
        if not cfg: raise ValueError(f"Unknown dataset key: {dataset_key}")

    with sqlite3.connect(cfg['db_file']) as conn:
        df = pd.read_sql_query(f"SELECT * FROM `{cfg['table_name']}` LIMIT 1", conn)

    schema = {col: str(dtype) for col, dtype in df.dtypes.items()}
    return {'schema': schema}


def load_and_prep_data(dataset_key, definition, is_custom=False):
    if is_custom:
        cfg = {'db_file': CUSTOM_DB_PATH, 'table_name': dataset_key}
    else:
        cfg = DB_CONFIG.get(dataset_key)

    with sqlite3.connect(cfg['db_file']) as conn:
        df = pd.read_sql_query(f"SELECT * FROM `{cfg['table_name']}`", conn)

    df = df[_parse_logic(df, definition.get('row_filter_logic'))].copy()
    y = _parse_logic(df, definition['target_column_logic']).astype(int)

    A = df[definition['sensitive_cols']]
    X_host = pd.get_dummies(df[definition['host_features']], drop_first=True)
    return X_host, y, A, df
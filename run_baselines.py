import numpy as np
import pandas as pd
import sqlite3
import torch
import torch.nn as nn
import torch.optim as optim
import json
import lightgbm as lgb

from fairgbm import FairGBMClassifier
from fairlearn.reductions import ExponentiatedGradient, EqualizedOdds
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import TensorDataset, DataLoader
from utils import FairnessMetrics
CONFIG_PATH = "baseline_experiment_config.json"


def get_calibrated_predictions(y_prob, cfg):
    calib = cfg.get("calibration", {})
    if calib.get("enable_calib"):
        rate = calib.get("target_pos_rate", 0.05)
        if 0 < rate < 1:
            threshold = pd.Series(y_prob).quantile(1 - rate)
            return (y_prob > threshold).astype(int)
    return (y_prob > 0.5).astype(int)


class BaselineNN(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.layer = nn.Sequential(nn.Linear(input_dim, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        return self.layer(x).squeeze(-1)


def _parse_target_logic(df, logic):
    mask = pd.Series(True, index=df.index)
    if logic.get('type') == 'boolean_and':
        for cond in logic.get('conditions', []):
            col, op, val = cond['column'], cond.get('op', 'eq'), cond.get('value')
            if col not in df.columns: continue
            s = df[col]
            if op == 'eq':
                m = (s == val)
            elif op == 'ne':
                m = (s != val)
            elif op == 'gt':
                m = (s > val)
            elif op == 'ge':
                m = (s >= val)
            elif op == 'lt':
                m = (s < val)
            elif op == 'le':
                m = (s <= val)
            elif op == 'isin':
                m = s.isin(val)
            elif op in ('nin', 'notin'):
                m = ~s.isin(val)
            else:
                raise ValueError(f"Unsupported op: {op}")
            mask &= m
    return mask.astype(int)


def apply_row_filter(df, logic):
    if not logic or logic.get("type") != "boolean_and": return df
    mask = pd.Series(True, index=df.index)
    for c in logic.get("conditions", []):
        if c["column"] not in df.columns:
            print(f"[WARN] Row filter column missing: {c['column']}. Skipping this condition.");
            continue
        col, op, val = df[c["column"]], c.get("op", "eq"), c.get("value")

        if op == "eq":
            m = (col == val)
        elif op == "ne":
            m = (col != val)
        elif op == "gt":
            m = (col > val)
        elif op == "ge":
            m = (col >= val)
        elif op == "lt":
            m = (col < val)
        elif op == "le":
            m = (col <= val)
        elif op == "isin":
            m = col.isin(val)
        elif op in ("nin", "notin"):
            m = ~col.isin(val)
        elif op == "gt_q":
            m = col > col.quantile(val)   
        else:
            m = (col == val)
        mask &= m
    return df[mask]


def load_and_prep_data(full_cfg):
    db = full_cfg['db_info'];
    con = sqlite3.connect(db['db_file'])
    df = pd.read_sql_query(f"SELECT * FROM {db['table_name']}", con);
    con.close()
    if 'capital_gain' in df.columns: df['has_capital_gain'] = (df['capital_gain'] > 0).astype(int)
    if 'education' in df.columns:
        b = ['Bachelors', 'Masters', 'Doctorate', 'Prof-school'];
        df['education_coarse'] = 'HS_or_less'
        df.loc[df['education'].isin(b), 'education_coarse'] = 'Bachelor_or_higher'
    df = apply_row_filter(df, full_cfg.get('row_filter_logic', {}))
    y = _parse_target_logic(df, full_cfg['target_column_logic'])
    A = pd.DataFrame({c: (df[c].isin(['Male', 'White']).astype(int) if df[c].dtype == 'O' else df[c].astype(int))
                      for c in full_cfg['sensitive_cols']}, index=df.index)
    H = [c for c in full_cfg['host_features'] if c in df.columns];
    missH = set(full_cfg['host_features']) - set(H)
    if missH: print(f"[WARN] Missing host cols dropped: {sorted(missH)}")
    XH = pd.get_dummies(df[H], drop_first=True) if H else pd.DataFrame(index=df.index)
    R = full_cfg.get('remotes', {}).get('privileged_data', {}).get('features', [])
    Rp = [c for c in R if c in df.columns];
    missR = set(R) - set(Rp)
    if missR: print(f"[WARN] Missing remote cols dropped: {sorted(missR)}")
    XR = pd.get_dummies(df[Rp], drop_first=True) if Rp else pd.DataFrame(index=df.index)
    XT = pd.concat([XH, XR], axis=1)
    return train_test_split(XH, XT, y, A, test_size=full_cfg['test_size'],
                            random_state=full_cfg['random_state'], stratify=y)



def run_vanilla_lgbm(Xtr_H, ytr, Xte_H, yte, Ate, cfg):
    model = lgb.LGBMClassifier(random_state=cfg['random_state'], verbosity=-1).fit(Xtr_H, ytr)
    y_prob = model.predict_proba(Xte_H)[:, 1]
    y_pred = get_calibrated_predictions(y_prob, cfg)
    fm = FairnessMetrics(yte, y_pred, Ate)
    print(fm.get_summary())


def run_vfair_baseline(Xtr_H, ytr, Xte_H, yte, Ate, cfg):
    scaler = StandardScaler().fit(Xtr_H)
    Xtr_s = torch.tensor(scaler.transform(Xtr_H), dtype=torch.float32)
    ytr_t = torch.tensor(ytr.values, dtype=torch.float32).unsqueeze(1)
    loader = DataLoader(TensorDataset(Xtr_s, ytr_t), batch_size=cfg['batch_size'], shuffle=True)

    model = BaselineNN(Xtr_s.shape[1])
    optimizer = optim.Adam(model.parameters(), lr=cfg['learning_rate'])
    model.train()

    beta = float(cfg.get('vfair_beta', 0.99))
    mu_ema = torch.tensor(0.0) 

    eps = 1e-8
    lambda_cap = float(cfg.get('vfair_lambda_cap', 3))

    bce_logits = nn.BCEWithLogitsLoss(reduction='none')

    for _ in range(cfg['epochs']):
        for X_b, y_b in loader:
            optimizer.zero_grad(set_to_none=True)

            logits = model(X_b)
            losses = bce_logits(logits, y_b.squeeze(1))

            mu_batch = losses.mean()

            with torch.no_grad():
                mu_ema = beta * mu_ema + (1.0 - beta) * mu_batch.detach()

          
            centered = losses - mu_ema
            sigma = torch.sqrt(centered.pow(2).mean() + eps)  

            grad_mu = torch.autograd.grad(mu_batch, model.parameters(),
                                          retain_graph=True, allow_unused=True)
            grad_sig = torch.autograd.grad(sigma, model.parameters(),
                                           retain_graph=True, allow_unused=True)

            gmu = [g.reshape(-1) for g in grad_mu if g is not None]
            gsg = [g.reshape(-1) for g in grad_sig if g is not None]
            if len(gmu) == 0 or len(gsg) == 0:
                (mu_batch).backward()
                optimizer.step()
                continue

            gmu = torch.cat(gmu)
            gsg = torch.cat(gsg)

            gmu_norm2 = (gmu * gmu).sum()
            if gmu_norm2.item() < 1e-12:
                lambda1 = 0.0
            else:
                lambda1 = (1.0 - torch.clamp((gmu @ gsg) / (gmu_norm2 + eps), min=-1e6, max=1e6)).item()

            lambda2 = float(mu_ema.item() / (sigma.item() + eps))

            lambda_dyn = max(lambda1, lambda2, 0.0)
            lambda_dyn = min(lambda_dyn, lambda_cap)

            total_loss = (lambda_dyn * mu_batch) + sigma
            total_loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        y_prob = torch.sigmoid(model(torch.tensor(scaler.transform(Xte_H), dtype=torch.float32))).numpy().flatten()
    y_pred = get_calibrated_predictions(y_prob, cfg)

    fm = FairnessMetrics(yte, y_pred, Ate)
    print(fm.get_summary())


def run_chai_kd_baseline(Xtr_H, ytr, Xte_H, yte, Ate, cfg):
    print("\n--- Running: Chai et al. KD  ---")
    teacher = lgb.LGBMClassifier(n_estimators=500, num_leaves=64, max_depth=15, random_state=cfg['random_state'],
                                 verbosity=-1).fit(Xtr_H, ytr)
    soft_labels = teacher.predict_proba(Xtr_H)[:, 1]
    student = lgb.LGBMRegressor(n_estimators=100, num_leaves=31, max_depth=-1, random_state=cfg['random_state'],
                                verbosity=-1).fit(Xtr_H, soft_labels)
    y_prob = np.clip(student.predict(Xte_H), 0, 1)
    y_pred = get_calibrated_predictions(y_prob, cfg)
    fm = FairnessMetrics(yte, y_pred, Ate)
    print(fm.get_summary())


def run_fairlearn_kd_baseline(Xtr_H, ytr, Atr, Xte_H, yte, Ate, cfg):
    print("\n--- Running: FairLearn-KD ---")
    atr_1d_H = Atr[cfg['sensitive_cols'][0]]
    teacher_base = lgb.LGBMClassifier(verbosity=-1, random_state=cfg['random_state'])
    teacher = ExponentiatedGradient(teacher_base, EqualizedOdds())
    teacher.fit(Xtr_H, ytr, sensitive_features=atr_1d_H)
    soft_labels = teacher._pmf_predict(Xtr_H)[:, 1]
    student = lgb.LGBMRegressor(random_state=cfg['random_state'], verbosity=-1).fit(Xtr_H, soft_labels)
    y_prob = np.clip(student.predict(Xte_H), 0, 1)
    y_pred = get_calibrated_predictions(y_prob, cfg)
    fm = FairnessMetrics(yte, y_pred, Ate)
    print(fm.get_summary())


def run_fairgbm_baseline(Xtr_H, ytr, Atr, Xte_H, yte, Ate, cfg):
    

    s = Atr[cfg['sensitive_cols'][0]].values

    model_params = dict(
        random_state=cfg['random_state'],
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        multiplier_learning_rate=0.1,
    )

    calib_cfg = cfg.get("calibration", {})
    if calib_cfg.get("enable_calib"):
        neg_count = int((ytr == 0).sum());
        pos_count = int((ytr == 1).sum())
        if pos_count > 0:
            weight = neg_count / max(pos_count, 1)
            model_params.update({
                "constraint_type": "FPR",
                "constraint_fpr_tolerance": 0.01,
                "global_constraint_type": "FPR",
                "global_target_fpr": 0.05,
                "scale_pos_weight": weight,
            })
    else:
        model_params.update({
            "constraint_type": "FNR",
            "constraint_fnr_tolerance": 0.01,
        })

    model = FairGBMClassifier(**model_params)
    model.fit(Xtr_H, ytr, constraint_group=s)

    y_prob = model.predict_proba(Xte_H)[:, 1]
    y_pred = get_calibrated_predictions(y_prob, cfg)

    fm = FairnessMetrics(yte, y_pred, Ate)

    print(fm.get_summary())



def main():
    with open(CONFIG_PATH, 'r') as f:
        config = json.load(f)
    for ds_name, ds in config.get('datasets', {}).items():
        for exp_name, exp_cfg in ds['experiments'].items():
            print(f"\n{'=' * 16} DATASET: {ds_name} | EXP: {exp_name} {'=' * 16}")
            current = {**config['runtime_config'], **exp_cfg, 'db_info': ds['db_info'],
                       'name': f"{ds_name}:{exp_name}", 'results_table': ds['results_table_baselines']}
            Xtr_H, Xte_H, Xtr_T, Xte_T, ytr, yte, Atr, Ate = load_and_prep_data(current)
            baselines = [
                ('Vanilla LightGBM', lambda: run_vanilla_lgbm(Xtr_H, ytr, Xte_H, yte, Ate, current)),
                ('FairLearn-KD', lambda: run_fairlearn_kd_baseline(Xtr_H, ytr, Atr, Xte_H, yte, Ate, current)),
                ('V-Fair', lambda: run_vfair_baseline(Xtr_H, ytr, Xte_H, yte, Ate, current)),
                ('Chai-KD', lambda: run_chai_kd_baseline(Xtr_H, ytr, Xte_H, yte, Ate, current)),
                ('FAIRGBM', lambda: run_fairgbm_baseline(Xtr_H, ytr, Xte_H, yte, Ate, current))
            ]
            for name, fn in baselines:
                try:
                    fn()
                except Exception:
                    print(f"\n--- ERROR running baseline '{name}' ---");
                    import traceback;
                    traceback.print_exc();
                    print("-" * 20)


if __name__ == '__main__':
    main()

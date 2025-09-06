import time
from itertools import chain, combinations
import re
import lightgbm as lgb
import numpy as np
import pandas as pd
from flask import current_app
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text
import json
import data_manager
import datacommons_connector as dc
import exec_sandbox
from utils import FairnessMetrics
RUNTIME_CONFIG = {
   "max_groups_to_test": 3
}


def _find_pareto_frontier(results):
   frontier = []
   for r in sorted(results, key=lambda x: x['metrics']['accuracy'], reverse=True):
       if not any(f['metrics']['accuracy'] >= r['metrics']['accuracy'] and
                  f['metrics']['eopp_gap'] < r['metrics']['eopp_gap'] for f in frontier):
           frontier.append(r)
   return frontier




def log_model_time(model_type):


   def decorator(func):
       def wrapper(*args, **kwargs):
           start = time.time()
           result = func(*args, **kwargs)
           elapsed_ms = int((time.time() - start) * 1000)
           current_app.logger.info(f"Model Training: {model_type} completed in {elapsed_ms}ms")
           return result


       return wrapper


   return decorator




def _surrogate_cols(df, prefix='s_'):
   return [c for c in df.columns if c.startswith(prefix)]




def _get_calibrated_predictions(y_prob, definition):
   calib = definition.get("calibration", {})
   if calib.get("enable_calib", False):
       rate = calib.get("target_pos_rate", 0.05)
       if 0 < rate < 1:
           threshold = np.quantile(y_prob, 1 - rate)
           return (y_prob >= threshold).astype(int)
   return (y_prob > 0.5).astype(int)




def _train_and_eval(X, y, A, definition, sample_weight=None):
   arrays = [X, y, A] + ([sample_weight] if sample_weight is not None else [])
   splits = train_test_split(*arrays, test_size=0.3, random_state=42, stratify=y)
   X_tr, X_te, y_tr, y_te, A_tr, A_te = splits[:6]
   w_tr = splits[6] if len(splits) > 6 else None


   model = lgb.LGBMClassifier(random_state=42, verbosity=-1)
   model.fit(X_tr, y_tr, sample_weight=w_tr)


   y_prob = model.predict_proba(X_te)[:, 1]
   y_pred = _get_calibrated_predictions(y_prob, definition)


   fm = FairnessMetrics(y_te, y_pred, A_te)
   return fm.get_summary(), model, X_tr, y_tr




@log_model_time('baseline')
def run_baseline_model(dataset_key, definition, is_custom=False):
   X_host, y, A, _ = data_manager.load_and_prep_data(dataset_key, definition, is_custom)
   metrics, _, _, _ = _train_and_eval(X_host, y, A, definition)
   return {'metrics': metrics}




def _parse_surrogate_groups(surrogate_cols):
   groups = {}
   fallback_id = 1000  


   for col in surrogate_cols:
       match = re.match(r"s_g(\d+)_", col)
       if match:
           group_id = match.group(1)
       else:
           group_id = str(fallback_id)
           fallback_id += 1


       if group_id not in groups:
           groups[group_id] = []
       groups[group_id].append(col)
   return groups




@log_model_time('oracle_with_kd_ablation')
def run_oracle_model(dataset_key, definition, is_custom=False, dc_variables=None, tree_depth=4, run_kd_ablation=False):
   X_host, y, A, df = data_manager.load_and_prep_data(dataset_key, definition, is_custom)
   ui = data_manager.load_ui_config().get(dataset_key, {})
   df_aug = dc.get_data_from_datacommons(df, ui.get('host_to_place'), dc_variables or [])


   host_feats = [c for c in definition['host_features'] if c in df_aug.columns]
   dc_feats = [v for v in (dc_variables or []) if v in df_aug.columns]
   X_teacher = pd.get_dummies(df_aug[host_feats + dc_feats], drop_first=True, dummy_na=True)


   X_tr_h, X_te_h, X_tr_t, X_te_t, y_tr, y_te, A_tr, A_te = train_test_split(
       X_host, X_teacher, y, A, test_size=0.3, random_state=42, stratify=y)


   weights = data_manager.compute_ipf_weights(df_aug, ui.get('population_marginals'))
   w_tr = weights.reindex(X_tr_t.index).fillna(1.0) if weights is not None else None
   teacher = lgb.LGBMClassifier(random_state=42, verbosity=-1).fit(X_tr_t, y_tr, sample_weight=w_tr)


   metrics_t, _, _, _ = _train_and_eval(X_teacher, y, A, definition, sample_weight=weights)
   dt = DecisionTreeClassifier(max_depth=tree_depth).fit(X_tr_t, teacher.predict(X_tr_t))
   rules = export_text(dt, feature_names=list(X_teacher.columns))


   kd_ablation_metrics = {}
   if run_kd_ablation:
       soft_labels = teacher.predict_proba(X_tr_t)[:, 1]
       student = lgb.LGBMRegressor(random_state=42, verbosity=-1).fit(X_tr_h, soft_labels)
       y_prob_s = np.clip(student.predict(X_te_h), 0, 1)
       y_pred_s = _get_calibrated_predictions(y_prob_s, definition)
       metrics_s = FairnessMetrics(y_te, y_pred_s, A_te).get_summary()
       current_app.logger.info(f"KD-Only Ablation Metrics: {json.dumps(metrics_s)}")
       kd_ablation_metrics = metrics_s


   return {'metrics': metrics_t, 'rules': rules, 'kd_ablation_metrics': kd_ablation_metrics}




@log_model_time('cure')
def run_cure_model(dataset_key, definition, surrogate_code, is_custom=False):
   X_host, y, A, df = data_manager.load_and_prep_data(dataset_key, definition, is_custom)
   df_surrogates = exec_sandbox.run_surrogate_code(df, surrogate_code, definition['host_features'])
   surrogate_cols = _surrogate_cols(df_surrogates)


   if not surrogate_cols:
       return {'metrics': {}, 'pareto_choice': {}}


   groups = _parse_surrogate_groups(surrogate_cols)
   group_ids = list(groups.keys())


   limit = RUNTIME_CONFIG['max_groups_to_test']
   if len(group_ids) > limit:
       current_app.logger.warning(f"Found {len(group_ids)} groups; limiting to first {limit} for performance.")
       group_ids = group_ids[:limit]


   all_results = []
   combo_list = list(chain.from_iterable(combinations(group_ids, r) for r in range(1, len(group_ids) + 1)))
   total_combos = len(combo_list)


   for i, id_subset in enumerate(combo_list):
       current_app.logger.info(f"Cure Model: Running combination {i + 1}/{total_combos} -> Groups: {id_subset}")
       s_subset_list = [col for group_id in id_subset for col in groups[group_id]]
       X_cure = pd.concat([X_host, df_surrogates[s_subset_list]], axis=1)
       X_cure = X_cure.loc[:, ~X_cure.columns.duplicated()]


       metrics, _, _, _ = _train_and_eval(X_cure, y, A, definition)
       all_results.append({'metrics': metrics, 'surrogates_used': s_subset_list})


   if not all_results: return {'metrics': {}, 'pareto_choice': {}}


   pareto_front = _find_pareto_frontier(all_results)
   best_model = min(pareto_front, key=lambda x: x['metrics']['eopp_gap'])
   return {'metrics': best_model['metrics'], 'pareto_choice': {'surrogates_used': best_model['surrogates_used']}}


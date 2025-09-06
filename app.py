import json
import logging
import os
from logging import FileHandler

from flask import Flask, render_template, request, jsonify, Response

import data_manager
import datacommons_connector
import llm_connector
import model_manager
import parse_logged_stats

if not os.path.exists('logs'):
    os.mkdir('logs')
file_handler = FileHandler('logs/app.log')
file_handler.setFormatter(logging.Formatter(
    '%(asctime)s %(levelname)s: %(message)s [in %(pathname)s:%(lineno)d]'))
file_handler.setLevel(logging.INFO)


app = Flask(__name__)
app.logger.addHandler(file_handler)
app.logger.setLevel(logging.INFO)

DATA_DIR = 'data'
if not os.path.exists(DATA_DIR):
    os.mkdir(DATA_DIR)
app.config['MAX_CONTENT_LENGTH'] = 5 * 1024 * 1024
RUNTIME_CONFIG = {
    "default_oracle_tree_depth": 4,
    "run_kd_ablation_on_oracle_build": True
}

@app.before_request
def log_request_info():
    if request.path.startswith('/api/'):
        body = request.get_json(silent=True) or {}
        app.logger.info(f"Request: {request.method} {request.path} | Body: {body}")


@app.after_request
def log_response_info(response):
    if request.path.startswith('/api/'):
        response_data = response.get_data(as_text=True)
        app.logger.info(f"Response: {response.status_code} | Body: {response_data[:500]}...")
    return response


@app.route('/')
def index():
    return render_template('interface.html')



@app.route('/api/dataset_schema/<dataset_key>', methods=['GET'])
def get_schema(dataset_key):
    try:
        is_custom = request.args.get('is_custom', 'false').lower() == 'true'
        schema_data = data_manager.get_dataset_schema(dataset_key, is_custom)
        return jsonify(schema_data)
    except Exception as e:
        app.logger.error(f"Error in get_schema for {dataset_key}: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@app.route('/api/llm_stats', methods=['GET'])
def get_llm_stats_endpoint():
    return jsonify(llm_connector.get_llm_stats())


@app.route('/api/get_dc_suggestions', methods=['POST'])
def get_dc_suggestions_endpoint():
    payload = request.json
    cached_summary = datacommons_connector.get_cached_data_summary()

    suggestions = llm_connector.get_datacommons_queries_with_cache_preference(
        payload['definition'], cached_summary['cached_variables']
    )
    return jsonify({**cached_summary, **suggestions})


@app.route('/api/run_baseline', methods=['POST'])
def run_baseline_endpoint():
    p = request.json
    out = model_manager.run_baseline_model(p['dataset_key'], p['definition'], p.get('is_custom', False))
    return jsonify(out)


@app.route('/api/get_process_map', methods=['POST'])
def get_process_map_endpoint():
    p = request.json
    return jsonify(llm_connector.get_process_map_suggestions(p['definition']))


@app.route('/api/build_oracle', methods=['POST'])
def build_oracle_endpoint():
    p = request.json
    depth = RUNTIME_CONFIG["default_oracle_tree_depth"]
    dc_vars = p.get('selected_dc_vars', []) or []
    run_ablation = RUNTIME_CONFIG.get("run_kd_ablation_on_oracle_build", False)

    oracle = model_manager.run_oracle_model(
        p['dataset_key'], p['definition'], p.get('is_custom', False), dc_vars,
        depth, run_kd_ablation=run_ablation
    )
    schema = data_manager.get_dataset_schema(p['dataset_key'], p.get('is_custom', False))
    prompt = llm_connector.build_surrogate_prompt(oracle['rules'], schema, p['definition'])
    return jsonify({**oracle, **prompt})


@app.route('/api/suggest_surrogates', methods=['POST'])
def suggest_surrogates_endpoint():
    payload = request.json
    return jsonify(llm_connector.get_surrogate_suggestions(payload['llm_prompt']))


@app.route('/api/run_cure_model', methods=['POST'])
def run_cure_model_endpoint():
    p = request.json
    out = model_manager.run_cure_model(p['dataset_key'], p['definition'], p['surrogate_code'],
                                       p.get('is_custom', False))
    return jsonify(out)

@app.route('/api/custom_datasets', methods=['GET'])
def get_custom_datasets():
    return jsonify(data_manager.list_custom_datasets())


@app.route('/api/upload_dataset', methods=['POST'])
def upload_dataset_endpoint():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part in the request'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    if file and file.filename.endswith('.csv'):
        table_name = "".join(c for c in file.filename if c.isalnum() or c in ('_')).rstrip()
        file_path = os.path.join(DATA_DIR, file.filename)
        file.save(file_path)
        result = data_manager.import_csv_to_db(file_path, table_name)
        return jsonify(result)
    else:
        return jsonify({'error': 'Invalid file type, please upload a CSV'}), 400

@app.route('/api/performance_stats', methods=['GET'])
def get_performance_stats():
    stats = parse_logged_stats.parse_comprehensive_stats()
    return jsonify(stats)


if __name__ == '__main__':
    app.run(debug=True, port=5001)

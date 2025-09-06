import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from flask import current_app
from google import genai
from google.genai import types

_llm_stats = {
    'total_calls': 0,
    'total_tokens': 0,
    'total_time_ms': 0,
    'calls': []
}


def _log_llm_call(prompt, response_text, elapsed_ms):
    global _llm_stats
    response_text = response_text or ""  


    prompt_tokens = len(prompt.split()) * 1.3
    response_tokens = len(response_text.split()) * 1.3
    total_tokens = int(prompt_tokens + response_tokens)

    call_data = {
        'timestamp': time.time(),
        'prompt_tokens': int(prompt_tokens),
        'response_tokens': int(response_tokens),
        'total_tokens': total_tokens,
        'time_ms': elapsed_ms
    }

    _llm_stats['total_calls'] += 1
    _llm_stats['total_tokens'] += total_tokens
    _llm_stats['total_time_ms'] += elapsed_ms
    _llm_stats['calls'].append(call_data)


    current_app.logger.info(f"LLM Call: {total_tokens} tokens, {elapsed_ms}ms")

    return call_data


def get_llm_stats():
    return _llm_stats


_gemini_client = None


def _get_client():
    global _gemini_client
    if _gemini_client is None:
        project_id = os.getenv('GCP_PROJECT_ID', 'calm-producer-419023')
        location = os.getenv('GCP_LOCATION', 'us-central1')
        _gemini_client = genai.Client(
            vertexai=True,
            project=project_id,
            location=location,
        )
    return _gemini_client


load_dotenv()


def get_process_map_suggestions(definition):
    host_features = definition.get('host_features', [])
    target_col = definition.get('target_column_logic', {}).get('conditions', [{}])[0].get('column', '[TARGET]')

    schema_str = Path('process_map_schema.json').read_text()

    prompt = (
        f"You are an AI assistant specializing in Responsible AI. Your task is to analyze the following "
        f"machine learning use case and generate a single JSON array containing one 'Process Map' object "
        f"that strictly follows the provided JSON schema. Do not include any other text or explanation in your final response.\n\n"
        f"--- Use Case Context ---\n"
        f"Goal: Predict the outcome based on the target variable '{target_col}'.\n"
        f"Available Features: {json.dumps(host_features)}\n\n"
        f"--- JSON Schema to Follow ---\n"
        f"{schema_str}"
    )

    client = _get_client()
    model = os.getenv('GEMINI_MODEL', 'gemini-1.5-flash-001')

    cfg = types.GenerateContentConfig(
        temperature=0.2,
        max_output_tokens=4096,
        response_mime_type="application/json"
    )

    start_time = time.time()
    response = client.models.generate_content(model=model,
                                              contents=[
                                                  types.Content(role="user", parts=[types.Part.from_text(text=prompt)])],
                                              config=cfg)
    elapsed_ms = int((time.time() - start_time) * 1000)

    current_app.logger.warning(f"RAW GET_PROCESS_MAP RESPONSE: {response!r}")
    _log_llm_call(prompt, response.text, elapsed_ms)
    try:
        if not response.text:
            raise json.JSONDecodeError("LLM returned empty response", "", 0)
        return {'process_map_json': json.loads(response.text)}
    except (json.JSONDecodeError, AttributeError):
        return {'process_map_json': {}}


def get_datacommons_queries_with_cache_preference(definition, cached_vars):
    prompt = f"""
    Given a problem definition and a list of already cached Data Commons
    variables, suggest a list of 3-5 relevant Data Commons statistical
    variable IDs to enrich the dataset for a fairness analysis.
    Problem Definition: {json.dumps(definition, indent=2)}
    Already Cached Variables: {json.dumps(cached_vars, indent=2)}

    Return a JSON object with one key: "suggested_dc_variables".
    """

    client = _get_client()
    model_name = os.getenv('GEMINI_MODEL', 'gemini-2.0-flash-exp')

    config = types.GenerateContentConfig(
        temperature=0.5,
        max_output_tokens=16384,
    )

    contents = [types.Content(
        role="user",
        parts=[types.Part.from_text(text=prompt)]
    )]

    start_time = time.time()
    response = client.models.generate_content(
        model=model_name,
        contents=contents,
        config=config
    )
    elapsed_ms = int((time.time() - start_time) * 1000)
    _log_llm_call(prompt, response.text, elapsed_ms)
    try:
        text = response.text.strip('```json\n').strip('\n```')
        return json.loads(text)
    except (json.JSONDecodeError, AttributeError):
        return {"suggested_dc_variables": []}   


def build_surrogate_prompt(rules, host_schema, definition):
    schema = (host_schema or {}).get('schema', {})
    host_features = (definition or {}).get('host_features', [])
    allowed = {k: schema[k] for k in host_features if k in schema}
    target_col = (definition or {}).get('target_column_logic', {}).get('conditions', [{}])[0].get('column',
                                                                                                  '[UNKNOWN TARGET]')
    sensitive_cols = (definition or {}).get('sensitive_cols', [])

    prompt = f'''You are an expert Python feature engineer creating code for an automated data pipeline.
Your output MUST be a single, clean, runnable Python code block and nothing else.

TASK:
Write a Python function apply_surrogates(df, host_cols) that creates new surrogate features based on the provided "Oracle Rules".

REQUIREMENTS:
1. Grouping: Analyze the Oracle Rules to create up to 5 logical groups of features. Each group should capture a distinct pattern (e.g., 'family structure', 'economic stress').
2. Group Size: Each group must contain between 1 and 3 individual features.
3. Naming Convention: CRITICAL for the automated system. Name EVERY new feature column using the format s_g<group_number>_<feature_name>.
4. Function: Must be named apply_surrogates(df, host_cols) and return a NEW pandas DataFrame containing ONLY the new surrogate columns.
5. Constraints: Do NOT use the target column '{target_col}' or sensitive columns {json.dumps(sensitive_cols)}.

---
CONTEXT FOR YOUR TASK:

Allowed host schema:
{json.dumps(allowed, indent=2)}

Oracle Rules (from a decision tree):
{rules}

---
EXAMPLE OF A PERFECT OUTPUT:
```python
import pandas as pd
import numpy as np

def apply_surrogates(df, host_cols):
    """Creates surrogate features organized into logical groups based on Oracle Rules."""
    surrogates = pd.DataFrame(index=df.index)

    # Group 1: Family Instability Indicators
    if 'MalePctDivorce' in df.columns and 'PctFam2Par' in df.columns:
        surrogates['s_g1_high_divorce_low_2par'] = ((df['MalePctDivorce'] > 0.5) & (df['PctFam2Par'] < 0.6)).astype(int)
    if 'PctIlleg' in df.columns:
        surrogates['s_g1_high_illegitimacy'] = (df['PctIlleg'] > 0.4).astype(int)

    # Group 2: Economic Disadvantage
    if 'PctPopUnderPov' in df.columns:
        surrogates['s_g2_poverty_proxy'] = (df['PctPopUnderPov'] > 0.25).astype(int)

    return surrogates
```
'''
    return {'llm_prompt': prompt}


def get_surrogate_suggestions(llm_prompt):

    client = _get_client()
    model_name = os.getenv('GEMINI_MODEL', 'gemini-2.0-flash-exp')
    config = types.GenerateContentConfig(
        temperature=0.5,
        max_output_tokens=8192,
    )

    contents = [types.Content(
        role="user",
        parts=[types.Part.from_text(text=llm_prompt)]
    )]
    start_time = time.time()
    response = client.models.generate_content(
        model=model_name,
        contents=contents,
        config=config
    )
    elapsed_ms = int((time.time() - start_time) * 1000)

    current_app.logger.warning(f"RAW GET_SURROGATE_SUGGESTIONS RESPONSE: {response!r}")
    _log_llm_call(llm_prompt, response.text, elapsed_ms)

    if not response.text:
        code = ""
    else:
        code = response.text.replace("```python", "").replace("```", "").strip()

    return {'python_code': code}

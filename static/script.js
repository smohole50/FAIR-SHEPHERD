const appState = {};

function activateStep(stepId) {
    document.querySelectorAll('.workflow-step').forEach(s => s.classList.remove('active'));
    document.getElementById(stepId).classList.add('active');
}

async function apiCall(endpoint, method = 'GET', body = null) {
    const options = { method, headers: { 'Content-Type': 'application/json' } };
    if (body) options.body = JSON.stringify(body);
    const response = await fetch(endpoint, options);
    const result = await response.json();
    if (!response.ok) {
        throw new Error(result.error || 'API call failed');
    }
    return result;
}

async function selectDataset(key, isCustom = false, el = null) {
  try {
    appState.dataset_key = key;
    appState.is_custom = isCustom;
    document.querySelectorAll('.chip').forEach(c => c.classList.remove('active'));
    if (el && !isCustom) el.classList.add('active');
    const url = `/api/dataset_schema/${key}?is_custom=${isCustom}`;
    const result = await apiCall(url);
    document.getElementById('schema-output').textContent = JSON.stringify(result, null, 2);
    const pref = {
      uci:{"host_features":["age","workclass","hours_per_week"],"sensitive_cols":["sex","race"],"target_column_logic":{"type":"boolean_and","conditions":[{"column":"income","op":"eq","value":">50K"}]},"row_filter_logic":{"type":"boolean_and","conditions":[{"column":"native_country","op":"ne","value":"United-States"}]},"calibration":{"enable_calib":true,"target_pos_rate":0.05}},
      aof:{"host_features":["credit_risk_score","bank_months_count","session_length_in_minutes"],"sensitive_cols":["is_age_50_plus"],"target_column_logic":{"type":"boolean_and","conditions":[{"column":"is_fraud","op":"eq","value":1},{"column":"proposed_credit_limit","op":"ge","value":500}]},"row_filter_logic":{"type":"boolean_and","conditions":[{"column":"foreign_request","op":"eq","value":1}]},"calibration":{"enable_calib":true,"target_pos_rate":0.02}}
    };
    document.getElementById('problem-definition').value = JSON.stringify(pref[key]||{target_col:'your_target',target_val:1,sensitive_cols:[],host_features:[]}, null, 2);
    activateStep('step2');
  } catch(e){ document.getElementById('schema-output').textContent = `Error: ${e.message}`; }
}


async function defineAndRunBaseline() {
    try {
        appState.definition = JSON.parse(document.getElementById('problem-definition').value);
        const body = { dataset_key: appState.dataset_key, definition: appState.definition, is_custom: appState.is_custom };
        const result = await apiCall('/api/run_baseline', 'POST', body);
        appState.baseline_metrics = result.metrics;
        document.getElementById('baseline-output').textContent = JSON.stringify(result, null, 2);
        activateStep('step3');
    } catch (e) {
        document.getElementById('baseline-output').textContent = `Error: ${e.message}`;
    }
}

async function getProcessMap() {
  try {
    const r = await apiCall('/api/get_process_map','POST',{definition:appState.definition});
    document.getElementById('process-map').value = JSON.stringify(r.process_map_json, null, 2);
  } catch(e){ document.getElementById('process-map').value = `Error: ${e.message}`; }
}


function submitProcessMap() {
  try { appState.process_map = JSON.parse(document.getElementById('process-map').value); }
  catch { appState.process_map = null; }
  document.getElementById('process-map-output').textContent = JSON.stringify({status:"Process Map Saved."},null,2);
  getDCSuggestions();
}


async function buildOracle() {
  try {
    activateStep('step4');
    const body = { dataset_key: appState.dataset_key, definition: appState.definition,
                   is_custom: appState.is_custom, selected_dc_vars: appState.selected_dc_vars||[],
                   process_map: appState.process_map||{} };
    const r = await apiCall('/api/build_oracle','POST', body);
    appState.oracle_metrics = r.metrics; appState.oracle_rules = r.rules;
    document.getElementById('oracle-output').textContent = JSON.stringify({metrics:r.metrics,rules:r.rules},null,2);
    document.getElementById('surrogate-prompt').value = r.llm_prompt;
  } catch(e){ document.getElementById('oracle-output').textContent = `Error: ${e.message}`; }
}


async function submitLLMPrompt() {
    try {
        appState.llm_prompt = document.getElementById('surrogate-prompt').value;
        const result = await apiCall('/api/suggest_surrogates', 'POST', { llm_prompt: appState.llm_prompt });
        appState.surrogate_code = result.python_code;
        document.getElementById('surrogate-code').value = result.python_code;
        activateStep('step5');
    } catch(e) {
        document.getElementById('surrogate-code').value = `Error: ${e.message}`;
    }
}

async function runFinalModel() {
    try {
        appState.surrogate_code_final = document.getElementById('surrogate-code').value;
        const body = {
            dataset_key: appState.dataset_key,
            definition: appState.definition,
            surrogate_code: appState.surrogate_code_final,
            is_custom: appState.is_custom
        };
        const result = await apiCall('/api/run_cure_model', 'POST', body);
        appState.cure_metrics = result.metrics;
        document.getElementById('final-model-output').textContent = JSON.stringify(result, null, 2);
        activateStep('step6');
    } catch (e) {
        document.getElementById('final-model-output').textContent = `Error: ${e.message}`;
    }
}

function generateAudit() {
    document.getElementById('audit-trail-output').textContent = JSON.stringify(appState, null, 2);
    document.getElementById('download-audit-btn').style.display = 'block';
}

function downloadAudit() {
    const dataStr = "data:text/json;charset=utf-8," + encodeURIComponent(JSON.stringify(appState, null, 2));
    const downloadAnchorNode = document.createElement('a');
    downloadAnchorNode.setAttribute("href", dataStr);
    downloadAnchorNode.setAttribute("download", "fair_shepherd_audit.json");
    document.body.appendChild(downloadAnchorNode);
    downloadAnchorNode.click();
    downloadAnchorNode.remove();
}

// --- Custom Dataset Functions ---
function showUploadModal() {
    document.getElementById('uploadModal').style.display = 'block';
}

async function loadCustomDatasets() {
    try {
        const datasets = await apiCall('/api/custom_datasets');
        const menu = document.getElementById('custom-menu-items');
        menu.querySelectorAll('.custom-item').forEach(item => item.remove());

        datasets.forEach(name => {
            const item = document.createElement('a');
            item.className = 'custom-item';
            item.textContent = name;
            item.onclick = () => selectDataset(name, true);
            menu.insertBefore(item, menu.lastElementChild);
        });
    } catch (e) {
        console.error("Could not load custom datasets:", e);
    }
}

document.getElementById('uploadForm').addEventListener('submit', async (e) => {
    e.preventDefault();
    const formData = new FormData();
    formData.append('file', document.getElementById('csvFile').files[0]);
    const statusEl = document.getElementById('uploadStatus');
    statusEl.textContent = 'Uploading...';

    try {
        const response = await fetch('/api/upload_dataset', { method: 'POST', body: formData });
        const result = await response.json();
        if (!response.ok) throw new Error(result.error);

        statusEl.textContent = `Success! Reloading...`;
        setTimeout(() => window.location.reload(), 1500);
    } catch (err) {
        statusEl.textContent = `Error: ${err.message}`;
    }
});

async function getDCSuggestions() {
    try {
        activateStep('step3_5');
        const result = await apiCall('/api/get_dc_suggestions', 'POST', {
            definition: appState.definition
        });
        appState.dc_suggestions = result;
        document.getElementById('dc-cache-output').textContent = JSON.stringify(
            { cached_variables: result.cached_variables }, null, 2
        );
        document.getElementById('dc-vars-input').value = JSON.stringify(
            result.suggested_dc_variables || [], null, 2
        );
    } catch (e) {
        document.getElementById('dc-cache-output').textContent = `Error: ${e.message}`;
    }
}

function submitDCVars() {
    // User submits the selected DC variables, then we build the oracle
    appState.selected_dc_vars = JSON.parse(document.getElementById('dc-vars-input').value);
    buildOracle();
}

// Initialize
window.addEventListener('DOMContentLoaded', () => {
    loadCustomDatasets();
    activateStep('step1');
});
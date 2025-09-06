import json
import re
from datetime import datetime
from pathlib import Path

RUNTIME_CONFIG = {
    'log_file': 'logs/app.log',
    'cost_per_1k_tokens': 0.002,  
    'include_model_times': True
}


def parse_comprehensive_stats():
    stats = {
        'llm': {
            'total_calls': 0,
            'total_tokens': 0,
            'total_time_ms': 0,
            'estimated_cost': 0,
            'calls': []
        },
        'models': {
            'baseline': {'time_ms': 0, 'count': 0},
            'oracle': {'time_ms': 0, 'count': 0},
            'cure': {'time_ms': 0, 'count': 0},
            'total_time_ms': 0
        }
    }

    if not Path(RUNTIME_CONFIG['log_file']).exists():
        return stats

    with open(RUNTIME_CONFIG['log_file'], 'r') as f:
        for line in f:
            if 'LLM Call:' in line:
                match = re.search(r'LLM Call: (\d+) tokens, (\d+)ms', line)
                if match:
                    tokens = int(match.group(1))
                    time_ms = int(match.group(2))
                    stats['llm']['total_calls'] += 1
                    stats['llm']['total_tokens'] += tokens
                    stats['llm']['total_time_ms'] += time_ms

            elif 'Model Training:' in line:
                match = re.search(r'Model Training: (\w+) completed in (\d+)ms', line)
                if match:
                    model_type = match.group(1).lower()
                    time_ms = int(match.group(2))
                    if model_type in stats['models']:
                        stats['models'][model_type]['time_ms'] += time_ms
                        stats['models'][model_type]['count'] += 1
                        stats['models']['total_time_ms'] += time_ms

    stats['llm']['estimated_cost'] = (stats['llm']['total_tokens'] / 1000) * RUNTIME_CONFIG['cost_per_1k_tokens']

    print(json.dumps(stats, indent=2))
    return stats




if __name__ == "__main__":
    parse_comprehensive_stats()
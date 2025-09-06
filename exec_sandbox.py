import pandas as pd
import numpy as np


def run_surrogate_code(df, code_string, host_cols):
    if not code_string: return pd.DataFrame(index=df.index)

   
    env = {
        'pd': pd,
        'np': np
    }

    exec(code_string, env)

    fn = env.get('apply_surrogates')
    if not callable(fn): raise ValueError("Must define apply_surrogates(df, host_cols).")
    return fn(df.copy(), host_cols)
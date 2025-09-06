import pandas as pd
from sklearn.metrics import accuracy_score


class FairnessMetrics:

    def __init__(self, y_true, y_pred, sensitive_features_df):
        df_data = pd.DataFrame({
            'true': y_true.values, 'pred': y_pred
        }, index=y_true.index)
        self.df = df_data.join(sensitive_features_df)
        self.sensitive_cols = sensitive_features_df.columns

    def _get_tpr(self, df_slice):
        pos_mask = df_slice['true'] == 1
        if pos_mask.sum() == 0: return 0.0
        return (df_slice['pred'][pos_mask] == 1).sum() / pos_mask.sum()

    def get_summary(self):
        group_tprs = [self._get_tpr(group_df)
                      for col in self.sensitive_cols
                      for _, group_df in self.df.groupby(col)]

        eopp_gap = max(group_tprs) - min(group_tprs) if group_tprs else 0.0

        accuracy = accuracy_score(self.df['true'], self.df['pred'])

        return {'accuracy': accuracy, 'eopp_gap': eopp_gap}
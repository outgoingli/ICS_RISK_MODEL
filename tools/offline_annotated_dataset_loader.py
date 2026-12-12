"""NumPy-backed dataset interface; no training or collection on import.

Duck-types torch Dataset, so torch DataLoader may consume it. Explicitly use
the target-aware nine-column action, not the old LevelSP-only a[2] transform.
"""
from pathlib import Path
import numpy as np

FILES={'train':'训练集.npz','validation':'验证集.npz','test':'测试集.npz'}

class OfflineRiskDataset:
    def __init__(self,directory,split='train',history_seconds=5):
        if split not in FILES:raise ValueError('split must be train/validation/test')
        if history_seconds not in (5,30,120):raise ValueError('history must be5/30/120 process seconds')
        self.path=Path(directory)/FILES[split]
        with np.load(self.path,allow_pickle=False) as z:self.arrays={k:z[k].copy() for k in z.files}
        self.suffix={5:'_5s',30:'_30s',120:''}[history_seconds]
        self.trial_ids=self.arrays['trial_ids'].tolist()  # audit metadata, not a network feature
    def __len__(self):return len(self.trial_ids)
    def __getitem__(self,index):
        a=self.arrays;s=self.suffix
        mask=a['X_mask'+s][index].astype(np.float32);age_mask=a['X_age_mask'+s][index].astype(np.float32)
        values=np.where(mask>0,a['X_plc_scaled'+s][index],0.)
        ages=np.where(age_mask>0,a['X_age_seconds'+s][index],0.)
        if not np.all(np.isfinite(ages)) or np.any(ages<0):raise ValueError('invalid recorded reply capture age')
        history=np.concatenate([values,mask,np.log1p(ages),age_mask],axis=-1).astype(np.float32)
        return {'history':history,'action':a['action_model'][index].astype(np.float32),
            'target_one_hot':a['target_one_hot'][index].astype(np.float32),
            'future':a['Y_plc_scaled'][index].astype(np.float32),'future_mask':a['Y_mask'][index].astype(np.float32),
            'constraint_labels':a['constraint_violation_labels'][index].astype(np.int64),
            'constraint_mask':a['constraint_violation_mask'][index].astype(np.float32),
            'physical_risk_label':a['physical_risk_labels'][index].astype(np.int64),
            'physical_risk_mask':a['physical_risk_mask'][index].astype(np.float32),
            'conditional_risk_label':a['conditional_risk_labels'][index].astype(np.int64),
            'conditional_risk_mask':a['conditional_risk_mask'][index].astype(np.float32),
            'cci_components':a['score_components'][index].astype(np.float32),
            'cci_components_mask':a['score_components_mask'][index].astype(np.float32)}

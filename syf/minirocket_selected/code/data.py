"""Read named 400-point signals. Physical columns are never arbitrary time points."""
from pathlib import Path
import numpy as np,pandas as pd
FILES={'seq_angle_rel':['angle_rel_x','angle_rel_y','angle_rel_z'],'seq_axis_projection':['axis_proj'],'seq_gyro':['gyro_x','gyro_y','gyro_z'],'seq_gyro_rate':['gyro_rate_x','gyro_rate_y','gyro_rate_z','gyro_rate_mag'],'seq_jerk':['jerk_x','jerk_y','jerk_z','jerk_mag'],'seq_lin_acc':['lin_acc_x','lin_acc_y','lin_acc_z'],'seq_magnitude':['lin_acc_mag','gyro_mag']}

def load_raw(folder,channels=None,require_labels=True):
    folder=Path(folder);signals={};labels=None
    required=list(channels) if channels is not None else [c for v in FILES.values() for c in v]
    for fn,cs in FILES.items():
        use=[c for c in cs if c in required]
        if not use:continue
        columns=[f'{c}_{i:04d}' for c in use for i in range(400)]
        d=pd.read_csv(folder/(fn+'.csv'),skip_blank_lines=True,usecols=lambda c:c=='MovementId' or c in columns)
        if 'MovementId' in d:
            this=d.MovementId.to_numpy(dtype=int)
            if labels is not None and not np.array_equal(labels,this):raise ValueError('CSV labels/rows not aligned')
            labels=this
        elif require_labels:raise ValueError('Missing MovementId in training data')
        for c in use:signals[c]=d[[f'{c}_{i:04d}' for i in range(400)]].to_numpy(dtype=np.float32)
    masks=pd.read_csv(folder/'seq_masks.csv',skip_blank_lines=True)
    active=masks[[f'active_mask_{i:04d}' for i in range(400)]].to_numpy()
    loss=masks[[f'loss_mask_{i:04d}' for i in range(400)]].to_numpy()
    raw=np.stack([signals[c] for c in required],axis=1)
    if raw.shape[0]!=len(masks) or not np.isfinite(raw).all():raise ValueError('Bad input size/nonfinite values')
    if labels is not None and 'MovementId' in masks and not np.array_equal(labels,masks.MovementId.to_numpy()):raise ValueError('Mask labels/rows not aligned')
    return raw,required,labels,active,loss

def preprocess(raw,active,loss,length=128,normalization='rms'):
    """Row-local crop, interpolation, per-channel RMS; no population fitting."""
    raw=np.asarray(raw,dtype=np.float32)
    if raw.ndim!=3 or raw.shape[2]!=400:raise ValueError('Expected (N,C,400) signal values')
    if np.shape(active)!=(len(raw),400) or np.shape(loss)!=(len(raw),400):raise ValueError('Expected (N,400) masks')
    if not np.isfinite(raw).all():raise ValueError('Nonfinite signal')
    out=np.empty((len(raw),raw.shape[1],length),dtype=np.float32)
    for i in range(len(raw)):
        valid=np.flatnonzero((loss[i]==0)&(active[i]>0))
        if len(valid)<2:valid=np.flatnonzero(loss[i]==0)
        if len(valid)<2:valid=np.arange(400)
        grid=np.linspace(valid[0],valid[-1],length)
        for j in range(raw.shape[1]):out[i,j]=np.interp(grid,np.arange(400),raw[i,j])
    if normalization=='rms':
        scale=np.sqrt(np.mean(out.astype(np.float64)**2,axis=2,keepdims=True))
        out=np.asarray(out/np.maximum(scale,1e-8),dtype=np.float32)
    elif normalization!='none':raise ValueError(normalization)
    return np.ascontiguousarray(out)

"""Load one fitted MiniRocket; read only its selected physical signal channels."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(k,'1')
os.environ.setdefault('NUMBA_NUM_THREADS','4')
import argparse,time,json
import numpy as np,pandas as pd,joblib
from numba import set_num_threads
from data import load_raw,preprocess

def predict_window(bundle,signals,active_mask,loss_mask):
    """signals maps selected names to (N,400) arrays; masks are (N,400).
    Values must use the same denoising, gravity removal, units and windowing as training.
    """
    channels=bundle['config']['channels']
    raw=np.stack([np.asarray(signals[c],dtype=np.float32) for c in channels],axis=1)
    X=preprocess(raw,np.asarray(active_mask),np.asarray(loss_mask),length=bundle['config']['aligned_points'],normalization=bundle['config']['normalization'])
    return bundle['model'].predict(X)

def predict_csv(bundle,folder):
    channels=bundle['config']['channels']
    raw,names,y,active,loss=load_raw(folder,channels=channels,require_labels=False)
    return predict_window(bundle,{n:raw[:,i] for i,n in enumerate(names)},active,loss)

def main():
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--features-dir',required=True);p.add_argument('--output',default='predictions.csv');p.add_argument('--threads',type=int,default=1);args=p.parse_args()
    set_num_threads(args.threads);t=time.perf_counter();bundle=joblib.load(args.model);labels=predict_csv(bundle,args.features_dir)
    pd.DataFrame({'row_id':np.arange(len(labels)),'predicted_MovementId':labels}).to_csv(args.output,index=False)
    print(json.dumps({'channels':bundle['config']['channels'],'samples':len(labels),'seconds_including_read':time.perf_counter()-t,'output':args.output},ensure_ascii=False))
if __name__=='__main__':main()

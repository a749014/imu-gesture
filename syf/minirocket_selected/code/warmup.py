"""Compile/cache MiniRocket functions before timing live inference."""
import os
os.environ.setdefault('NUMBA_NUM_THREADS','4')
from pathlib import Path
import time
start=time.perf_counter()
import numpy as np,joblib
from numba import set_num_threads
from predict import predict_window
set_num_threads(1)
b=joblib.load(Path(__file__).resolve().parents[1]/'models/minirocket.joblib')
signals={c:np.zeros((1,400),dtype=np.float32) for c in b['config']['channels']}
predict_window(b,signals,np.ones((1,400),dtype=np.float32),np.zeros((1,400),dtype=np.float32))
print(f'MiniRocket ready; import/compilation/load/warmup: {time.perf_counter()-start:.3f} seconds')

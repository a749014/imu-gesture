"""One genuine upstream multivariate MiniRocket + one ridge classification head."""
import numpy as np
from numba import njit,set_num_threads
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeClassifier
from threadpoolctl import threadpool_limits
import minirocket_multivariate as mr

@njit(cache=True)
def _seed_numba(seed):
    np.random.seed(seed)

class SingleMiniRocket:
    def __init__(self, channels, num_features=9996, alpha=100., seed=42):
        self.channels=list(channels);self.num_features=int(num_features);self.alpha=float(alpha);self.seed=int(seed)
    def fit_transform(self,X):
        X=np.ascontiguousarray(X,dtype=np.float32)
        if X.shape[1]!=len(self.channels):raise ValueError('Channel count mismatch')
        np.random.seed(self.seed);_seed_numba(self.seed)
        self.parameters_=mr.fit(X,num_features=self.num_features)
        return mr.transform(X,self.parameters_)
    def transform(self,X):
        return mr.transform(np.ascontiguousarray(X,dtype=np.float32),self.parameters_)
    def fit(self,X,y):
        Z=self.fit_transform(X)
        self.scaler_=StandardScaler(with_mean=False).fit(Z)
        with threadpool_limits(limits=1):self.classifier_=RidgeClassifier(alpha=self.alpha).fit(self.scaler_.transform(Z),y)
        self.classes_=self.classifier_.classes_
        return self
    def predict(self,X):
        return self.classifier_.predict(self.scaler_.transform(self.transform(X)))

import numpy as np
import torch
from torch import nn
from model_registry import LABELS

def features(window, channels):
    x=np.asarray(window,dtype=np.float32)
    if channels==6:
        return x.T
    a,w=x[:,:3],x[:,3:]
    centered=a-a.mean(0)
    axis=np.linalg.eigh(centered.T@centered)[1][:,-1]
    projection=centered@axis
    if projection[np.argmax(abs(projection))]<0:
        projection=-projection
    norm=lambda v: np.linalg.norm(v,axis=1)
    return np.column_stack([x,norm(a),norm(w),projection,norm(np.gradient(a,.005,axis=0)),norm(np.gradient(w,.005,axis=0))]).T.astype('f')

class MultiScale(nn.Module):
    def __init__(self,channels):
        super().__init__()
        self.short=nn.Conv1d(channels,32,5,padding=2)
        self.long=nn.Conv1d(channels,32,21,padding=10)
        self.merge=nn.Sequential(nn.BatchNorm1d(64),nn.ReLU(),nn.MaxPool1d(4))
        self.gru=nn.GRU(64,64,bidirectional=True,batch_first=True)
        self.head=nn.Sequential(nn.Dropout(.25),nn.Linear(256,10))
    def forward(self,x):
        fused=self.merge(torch.cat((self.short(x),self.long(x)),1))
        seq,h=self.gru(fused.transpose(1,2))
        return self.head(torch.cat([h[0],h[1],seq.mean(1)],1))

class Adapter:
    labels=LABELS
    def __init__(self,spec,root):
        ck=torch.load(root/spec['path'],map_location='cpu',weights_only=True)
        self.channels=ck['channels']
        self.model=MultiScale(self.channels)
        self.model.load_state_dict(ck['state'])
        self.model.eval()
        self.mean,self.std=ck['mean'],ck['std']
    @torch.inference_mode()
    def predict_proba(self,samples):
        x=torch.from_numpy(features(samples,self.channels))[None]
        return self.model((x-self.mean)/self.std).softmax(1)[0].numpy()

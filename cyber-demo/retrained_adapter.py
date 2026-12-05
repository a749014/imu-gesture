from pathlib import Path
import torch
from torch import nn
from imu_gesture.model import build_model
import numpy as np
import json
ROOT=Path(__file__).resolve().parent
def network(kind):
    if kind=='gru':
        return nn.Sequential(nn.AvgPool1d(4),build_model(10))
    return nn.Sequential(nn.Conv1d(6,32,9,stride=4,padding=4),nn.BatchNorm1d(32),nn.ReLU(),nn.MaxPool1d(2),nn.Conv1d(32,48,7,padding=3),nn.BatchNorm1d(48),nn.ReLU(),nn.AdaptiveAvgPool1d(5),nn.Flatten(),nn.Dropout(.3),nn.Linear(240,10))
class Adapter:
    def __init__(self,spec,root):
        ck=torch.load(root/spec['path'],map_location='cpu',weights_only=True)
        self.net=network(ck['kind'])
        self.net.load_state_dict(ck['state']);self.net.eval()
        self.mean,self.std=ck['mean'],ck['std']
        self.labels=[g['label'] for g in json.loads((root/'run/config_used.json').read_text(encoding='utf8'))['gestures']]
    @torch.no_grad()
    def predict_proba(self,samples):
        x=torch.as_tensor(samples,dtype=torch.float32).T[None]
        return self.net((x-self.mean)/self.std).softmax(1)[0].numpy()

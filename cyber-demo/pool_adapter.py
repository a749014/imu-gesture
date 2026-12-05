import torch
from torch import nn
from torch.nn import functional as F
from retrained_adapter import Adapter as Base, network

class PoolNet(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.encoder = network('gru')
        self.kind = kind
        self.head = nn.Sequential(nn.Flatten(), nn.LayerNorm(256), nn.Dropout(.25), nn.Linear(256,10))

    def encode(self,x):
        core=self.encoder[1]
        features=core.features(self.encoder[0](x)).transpose(1,2)
        return core.gru(features)[0]

    def summarize(self,seq):
        if self.kind=='mean_peak':
            return torch.cat([seq.mean(1),seq.amax(1)],1)
        if self.kind=='mean_std':
            return torch.cat([seq.mean(1),seq.std(1,unbiased=False)],1)
        if self.kind=='two_halves':
            return F.adaptive_avg_pool1d(seq.transpose(1,2),2).flatten(1)
        return torch.cat([seq[:,-1,:64],seq[:,0,64:],seq.mean(1)],1)

    def forward(self,x):
        return self.head(self.summarize(self.encode(x)))

class Adapter(Base):
    def __init__(self,spec,root):
        import json
        ck=torch.load(root/spec['path'],map_location='cpu',weights_only=True)
        self.net=PoolNet(ck['kind'])
        self.net.load_state_dict(ck['state'])
        self.net.eval()
        self.mean,self.std=ck['mean'],ck['std']
        self.labels=[g['label'] for g in json.loads((root/'run/config_used.json').read_text(encoding='utf8'))['gestures']]

import numpy as np
from member_ver2.dxz.infer import GestureClassifier
from model_registry import LABELS

class Adapter:
    def __init__(self,spec,root):
        self.model=GestureClassifier(root/spec['path'],device='cpu')
        ids=[int(i) for i in self.model.class_ids]
        assert sorted(ids)==list(range(1,11)) and not self.model.use_global
        self.labels=[LABELS[i-1] for i in ids]

    def predict_proba(self,samples):
        # Mirror infer.sequence_from_raw on the already sampled 200 Hz grid.
        a=samples[:,:3].astype(float)/9.80665
        a-=a.mean(axis=0)
        w=np.rad2deg(samples[:,3:].astype(float))
        am=np.linalg.norm(a,axis=1)
        wm=np.linalg.norm(w,axis=1)
        active=(am>max(.02,.15*np.percentile(am,95)))|(wm>max(3,.15*np.percentile(wm,95)))
        if active.sum()<8: active[:]=True
        centered=a-a[active].mean(0)
        projection=centered@np.linalg.svd(centered[active],full_matrices=False)[2][0]
        if projection[np.argmax(abs(projection))]<0: projection=-projection
        seq=np.column_stack((a,w,am,wm,projection,np.linalg.norm(np.gradient(a,.005,axis=0),axis=1),np.linalg.norm(np.gradient(w,.005,axis=0),axis=1)))
        scores={p['label']:p['proba'] for p in self.model.predict_features(seq,topk=10)['topk']}
        return [scores[k] for k in self.model.classes]

import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(k,'1')
os.environ.setdefault('NUMBA_NUM_THREADS','4')
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np,pandas as pd,joblib
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import accuracy_score,f1_score,recall_score,classification_report,confusion_matrix
from threadpoolctl import threadpool_limits
from numba import set_num_threads
from data import load_raw,preprocess
from model import SingleMiniRocket

OUT=Path(__file__).resolve().parents[1]
ALPHAS=[10.,100.,1000.]

def experiment(X,y,indices,folds,names,num_features=2016):
    peralpha={a:{'accuracy':[],'f1':[],'recall':[],'train':[]} for a in ALPHAS};timing=[]
    for k,(tr,va) in enumerate(folds):
        t=time.perf_counter();m=SingleMiniRocket(names,num_features=num_features,seed=42+k)
        ztr=m.fit_transform(X[indices[tr]]);zva=m.transform(X[indices[va]])
        sc=StandardScaler(with_mean=False).fit(ztr);ztr=sc.transform(ztr);zva=sc.transform(zva)
        for a in ALPHAS:
            with threadpool_limits(limits=1):
                c=RidgeClassifier(alpha=a).fit(ztr,y[indices[tr]]);p=c.predict(zva)
            peralpha[a]['accuracy'].append(accuracy_score(y[indices[va]],p))
            peralpha[a]['f1'].append(f1_score(y[indices[va]],p,average='macro'))
            peralpha[a]['recall'].append(recall_score(y[indices[va]],p,labels=np.arange(1,11),average=None,zero_division=0).tolist())
            peralpha[a]['train'].append(accuracy_score(y[indices[tr]],c.predict(ztr)))
        timing.append(time.perf_counter()-t)
    best=max(ALPHAS,key=lambda a:np.mean(peralpha[a]['f1']))
    r={'channels':names,'n_channels':len(names),'num_features':num_features,'alpha':best,'cv_accuracy':float(np.mean(peralpha[best]['accuracy'])),'cv_std':float(np.std(peralpha[best]['accuracy'])),'cv_macro_f1':float(np.mean(peralpha[best]['f1'])),'train_accuracy':float(np.mean(peralpha[best]['train'])),'fold_accuracies':peralpha[best]['accuracy'],'per_class_recall':np.mean(peralpha[best]['recall'],axis=0).tolist(),'seconds':sum(timing),'alpha_scores':{str(a):float(np.mean(peralpha[a]['f1'])) for a in ALPHAS}}
    return r

def save_records(records,path):
    rows=[]
    for r in records:
        d=dict(r)
        for k,v in d.items():
            if isinstance(v,(dict,list)):d[k]=json.dumps(v,ensure_ascii=False)
        rows.append(d)
    pd.DataFrame(rows).to_csv(path,index=False)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',required=True);args=ap.parse_args();set_num_threads(4)
    raw,names,y,active,loss=load_raw(args.data);X=preprocess(raw,active,loss)
    g=np.cumsum(np.r_[True,y[1:]!=y[:-1]])-1
    dev,test=next(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(X,y,g))
    folds=list(StratifiedGroupKFold(3,shuffle=True,random_state=71).split(X[dev],y[dev],g[dev]))
    manifest=pd.DataFrame({'row_id':np.arange(len(y)),'MovementId':y,'proxy_run_id':g,'split':['test' if i in set(test) else 'development' for i in range(len(y))]});manifest.to_csv(OUT/'results/split_manifest.csv',index=False)
    records=[];cache={}
    def run(channels,phase,nf=2016,cvfolds=folds):
        key=(tuple(channels),nf,len(cvfolds))
        if key in cache:return cache[key]
        xx=np.ascontiguousarray(X[:,[names.index(c) for c in channels],:]);r=experiment(xx,y,dev,cvfolds,channels,nf);r['phase']=phase
        records.append(r);cache[key]=r;save_records(records,OUT/'results/all_channel_trials.csv')
        print(phase,channels,'features',nf,'accuracy',round(r['cv_accuracy'],4),'f1',round(r['cv_macro_f1'],4),'sec',round(r['seconds'],1),flush=True)
        return r
    singles=[run([n],'single_channel') for n in names]
    singles.sort(key=lambda r:r['cv_macro_f1'],reverse=True);save_records(singles,OUT/'results/single_channel_ranking.csv')
    # Include channels that specifically recognise a class, not just global winners.
    pool=[r['channels'][0] for r in singles[:8]]
    for k in range(10):
        best=max(singles,key=lambda r:r['per_class_recall'][k])['channels'][0]
        if best not in pool:pool.append(best)
    (OUT/'results/candidate_pool.json').write_text(json.dumps(pool,indent=2))
    current=singles[0];greedy=[current]
    for size in [2,3,4]:
        candidates=[run(current['channels']+[c],'forward_selection') for c in pool if c not in current['channels']]
        nxt=max(candidates,key=lambda r:r['cv_macro_f1'])
        greedy.append(nxt)
        # Do not add another channel when no meaningful complement appears.
        if nxt['cv_macro_f1']<current['cv_macro_f1']+.003:break
        current=nxt
    save_records(greedy,OUT/'results/greedy_path.csv')
    shortlist=sorted(greedy,key=lambda r:r['cv_macro_f1'],reverse=True)[:3]
    confirm=[]
    f5=list(StratifiedGroupKFold(5,shuffle=True,random_state=117).split(X[dev],y[dev],g[dev]))
    for s in shortlist:
        confirm.append(run(s['channels'],'confirmation_5fold',9996,f5))
    # Smallest channel set within 1 percentage point of best five-fold macro F1.
    best=max(r['cv_macro_f1'] for r in confirm)
    eligible=[r for r in confirm if r['cv_macro_f1']>=best-.01]
    chosen=min(eligible,key=lambda r:(r['n_channels'],-r['cv_macro_f1']))
    frozen={'channels':chosen['channels'],'num_features':9996,'alpha':chosen['alpha'],'cv5_accuracy':chosen['cv_accuracy'],'cv5_std':chosen['cv_std'],'cv5_macro_f1':chosen['cv_macro_f1'],'normalization':'rms','aligned_points':128,'seed':42,'selection_rule':'smallest channel count within 0.01 of best 5-fold macro F1','single_minirocket_transform':True}
    (OUT/'results/frozen_selection.json').write_text(json.dumps(frozen,indent=2));save_records(confirm,OUT/'results/finalists_5fold.csv')
    # Only now evaluate the frozen model on the same comparison holdout as v3.
    xx=np.ascontiguousarray(X[:,[names.index(c) for c in chosen['channels']],:])
    m=SingleMiniRocket(chosen['channels'],9996,chosen['alpha'],42).fit(xx[dev],y[dev])
    pred=m.predict(xx[test]);trainp=m.predict(xx[dev]);bundle={'model':m,'config':frozen,'training_rows':dev.tolist(),'training_scope':'development_only'}
    joblib.dump(bundle,OUT/'models/evaluation.joblib',compress=3)
    reloaded=joblib.load(OUT/'models/evaluation.joblib');assert np.array_equal(reloaded['model'].predict(xx[test]),pred)
    pd.DataFrame({'row_id':test,'MovementId':y[test],'prediction':pred,'proxy_run_id':g[test]}).to_csv(OUT/'results/heldout_predictions.csv',index=False)
    timings=[];set_num_threads(1)
    for i in test[:50]:
        t=time.perf_counter();one=preprocess(raw[i:i+1,[names.index(c) for c in chosen['channels']]],active[i:i+1],loss[i:i+1]);m.predict(one);timings.append((time.perf_counter()-t)*1000)
    set_num_threads(4)
    metrics={'n_samples':len(y),'n_dev':len(dev),'n_test':len(test),'n_proxy_groups':len(np.unique(g)),'n_candidate_channels':len(names),'selected':frozen,'test_accuracy':accuracy_score(y[test],pred),'test_correct':int((pred==y[test]).sum()),'test_macro_f1':f1_score(y[test],pred,average='macro'),'development_train_accuracy':accuracy_score(y[dev],trainp),'classification_report':classification_report(y[test],pred,output_dict=True,zero_division=0),'confusion_matrix':confusion_matrix(y[test],pred,labels=np.arange(1,11)).tolist(),'single_window_preprocess_transform_predict_median_ms':float(np.median(timings)),'single_window_preprocess_transform_predict_p95_ms':float(np.percentile(timings,95)),'holdout_note':'Same 515-row comparison set as previous round. Not newly acquired unseen data. Current channel/alpha selection used development CV only.'}
    (OUT/'results/metrics.json').write_text(json.dumps(metrics,indent=2))
    # One deployed model, refit on all data after evaluation; evaluation file is archival.
    final=SingleMiniRocket(chosen['channels'],9996,chosen['alpha'],42).fit(xx,y)
    joblib.dump({'model':final,'config':frozen,'training_rows':list(range(len(y))),'training_scope':'all_data_refit'},OUT/'models/minirocket.joblib',compress=3)
    print('FINAL',chosen['channels'],metrics['test_accuracy'],metrics['single_window_preprocess_transform_predict_median_ms'],flush=True)
if __name__=='__main__':main()

from train_v3 import *

def run_checks():
    d=data()
    full=['sites','mentions','late_sites','last_hour','concentration','blogspot']+[f'h{i}' for i in range(6)]+['hour','weekday']+[c for prefix in ['t_',('x_','m_'),'s_','g_'] for c in d if c.startswith(prefix)]
    logs=[]
    for start in pd.date_range('2008-10-01','2009-01-01',freq='MS'):
        train,v,test=split(d,start)
        both=pd.concat([v,test])
        models=[LGBMClassifier(n_estimators=150,learning_rate=.045,num_leaves=19,min_child_samples=50,
                        reg_lambda=4,random_state=42,n_jobs=2,verbosity=-1),
                CatBoostClassifier(iterations=200,depth=6,learning_rate=.06,thread_count=2,
                verbose=False,random_seed=42,allow_writing_files=False),
                XGBClassifier(n_estimators=150,max_depth=5,learning_rate=.055,min_child_weight=8,
                n_jobs=2,random_state=42,tree_method='hist')]
        if start.month==10:
            fixed=train
            hold=d[d.id.isin(pd.read_csv('outputs/v2/scores.csv').id)]
            both=pd.concat([v,hold])
        p=np.mean([m.fit(train[full],train.y).predict_proba(both[full])[:,1] for m in models],axis=0)
        a,b=p[:len(v)],p[len(v):]
        if start.month==10:
            f=threshold(v.y,a)
            logs.append(dict(month='fixed_august',threshold=f,**measure(hold.y,b,f)))
            b=b[:len(test)]
        precision,recall,t=precision_recall_curve(v.y,a)
        valid=np.flatnonzero((precision[:-1]>=.70)&(recall[:-1]>.01))
        cut=t[valid[0]] if len(valid) else 1.
        logs.append(dict(month=str(start)[:7],threshold=cut,**measure(test.y,b,cut)))
        print(logs[-1],flush=True)
    pd.DataFrame(logs).to_csv(out/'sensitivity.csv',index=False)
if __name__=='__main__': run_checks()

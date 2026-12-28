from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve,roc_auc_score,average_precision_score,confusion_matrix,brier_score_loss
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from xgboost import XGBClassifier

out=Path('outputs/v3')
out.mkdir(exist_ok=True,parents=True)

def threshold(y,p):
    a,b,c=precision_recall_curve(y,p)
    return c[np.argmax((2*a*b/(a+b+1e-12))[:-1])]

def measure(y,p,t):
    tn,fp,fn,tp=confusion_matrix(y,p>=t,labels=[0,1]).ravel()
    return dict(precision=tp/max(1,tp+fp),recall=tp/(tp+fn),f1=2*tp/(2*tp+fp+fn),
        auc=roc_auc_score(y,p),ap=average_precision_score(y,p),brier=brier_score_loss(y,p),
        tn=tn,fp=fp,fn=fn,tp=tp)

def data():
    d=pd.read_csv('data/processed/cascades_v2.csv',parse_dates=['start'],keep_default_na=False)
    for source in ['events','history']:
        d=d.merge(pd.read_csv(f'data/processed/{source}_v3.csv.gz',keep_default_na=False),on='id',validate='1:1')
    assert len(d)==71568
    d['y']=(d.new_sites>=10).astype(int)
    d['hour']=d.start.dt.hour
    d['weekday']=d.start.dt.weekday
    return d.sort_values('start')

def split(d,start):
    val=start-pd.DateOffset(months=1)
    end=d.start+pd.Timedelta(hours=48)
    return (d[end<=val],d[(d.start>=val)&(end<=start)],
            d[(d.start>=start)&(d.start<start+pd.DateOffset(months=1))&(end<='2009-02-01')])

def run():
    d=data()
    base=['sites','mentions','late_sites','last_hour','concentration','blogspot']+[f'h{i}' for i in range(6)]
    timing=base+['hour','weekday']+[c for c in d if c.startswith('t_')]
    content=timing+[c for c in d if c.startswith(('x_','m_'))]
    sources=content+[c for c in d if c.startswith('s_')]
    full=sources+[c for c in d if c.startswith('g_')]
    logs,results,importance=[],[],[]
    for start in pd.date_range('2008-10-01','2009-01-01',freq='MS'):
        tr,v,te=split(d,start)
        month=str(start)[:7]
        print(month,len(tr),len(v),len(te),flush=True)
        both=pd.concat([v,te])
        scores={}
        def fit(name,cols,model=None,train=tr):
            if model is None:
                model=LGBMClassifier(n_estimators=150,learning_rate=.045,num_leaves=19,min_child_samples=50,
                        reg_lambda=4,random_state=42,n_jobs=2,verbosity=-1)
            model.fit(train[cols],train.y)
            scores[name]=model.predict_proba(both[cols])[:,1]
            if name=='cat':
                from catboost import Pool
                shap=model.get_feature_importance(Pool(te[cols].iloc[:500]),type='ShapValues',thread_count=2)
                importance.extend(dict(month=month,feature=c,mean_abs_shap=x) for c,x in zip(cols,np.abs(shap[:,:-1]).mean(0)))
        for name,cols in zip(['activity','timing','content','sources','graph'],[base,timing,content,sources,full]):
            fit(name,cols)
        fit('trim',full,train=tr[tr.start>='2008-08-08'])
        fit('cat',full,CatBoostClassifier(iterations=200,depth=6,learning_rate=.06,thread_count=2,
                verbose=False,random_seed=42,allow_writing_files=False))
        fit('xgb',full,XGBClassifier(n_estimators=150,max_depth=5,learning_rate=.055,min_child_weight=8,
                n_jobs=2,random_state=42,tree_method='hist'))
        vec=TfidfVectorizer(min_df=4,ngram_range=(1,2),max_features=30000,sublinear_tf=True)
        text=LogisticRegression(C=3,max_iter=300).fit(vec.fit_transform(tr.text),tr.y)
        scores['words']=text.predict_proba(vec.transform(both.text))[:,1]
        scores['ensemble']=np.mean([scores[k] for k in ['cat','graph','xgb']],axis=0)
        scores['blend']=.85*scores['ensemble']+.15*scores['words']
        scores['always']=np.ones(len(both))
        frame=te[['id','start','y']].copy()
        for name,p in scores.items():
            a,b=p[:len(v)],p[len(v):]
            t=threshold(v.y,a)
            logs.append(dict(month=month,model=name,n_train=len(tr) if name!='trim' else sum(tr.start>='2008-08-08'),
                 n_valid=len(v),n_test=len(te),threshold=t,val_f1=measure(v.y,a,t)['f1'],**measure(te.y,b,t)))
            frame[name]=b
            frame[name+'_flag']=(b>=t).astype(int)
        results.append(frame)
        pd.DataFrame(logs).to_csv(out/'months.csv',index=False)
        pd.DataFrame(importance).to_csv(out/'shap.csv',index=False)
        pd.concat(results).to_csv(out/'predictions.csv',index=False)
if __name__=='__main__': run()

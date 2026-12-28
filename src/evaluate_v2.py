from pathlib import Path
from collections import Counter, defaultdict
import os
os.environ.setdefault('OMP_NUM_THREADS','2')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (precision_recall_curve, roc_auc_score, average_precision_score,
                             confusion_matrix, brier_score_loss)
import sklearn
import hashlib

def history(train, other):
    sources, pairs, successes = Counter(), Counter(), Counter()
    graph = defaultdict(set)
    records = list(train.itertuples())
    cursor = 0
    for frame in [train, other]:
        rows = []
        for r in frame.itertuples():
            while cursor < len(records) and records[cursor].start + pd.Timedelta(hours=48) <= r.start:
                old = records[cursor]
                cursor += 1
                nodes = old.path.split()
                if nodes:
                    sources[nodes[0]] += 1
                    successes[nodes[0]] += int(old.y)
                    for a,b in zip(nodes,nodes[1:]):
                        pairs[a,b] += 1
                        graph[a].add(b)
            nodes = r.path.split()
            s = nodes[0] if nodes else None
            rows.append([sources[s],len(graph.get(s,())),
                         max((pairs[e] for e in zip(nodes,nodes[1:])),default=0),
                         (successes[s]+5)/(sources[s]+10)])
        frame[['frequency','degree','support','source_rate']] = rows
    return pairs

def metrics(y,p,t):
    tn,fp,fn,tp = confusion_matrix(y,p>=t,labels=[0,1]).ravel()
    return dict(threshold=t,precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),
                f1=2*tp/max(1,2*tp+fp+fn),auc=roc_auc_score(y,p),
                AP=average_precision_score(y,p),brier=brier_score_loss(y,p),
                tn=tn,fp=fp,fn=fn,tp=tp)

def run(file,out):
    out = Path(out)
    out.mkdir(parents=True,exist_ok=True)
    d = pd.read_csv(file,parse_dates=['start'],keep_default_na=False)
    d['pilot'] = np.arange(len(d))%10==0
    d = d.sort_values('start')
    d['y'] = (d.new_sites>=10).astype(int)
    hourly = [f'h{i}' for i in range(6)]
    assert d.id.is_unique and (d[hourly].sum(axis=1)==d.mentions).all()
    assert (d.sites>0).all() and (d.new_sites>=0).all()
    end = d.start + pd.Timedelta(hours=48)
    train = d[end<='2008-09-01'].copy()
    later = d[(d.start>='2008-09-01') & (end<='2009-02-01')].copy()
    pairs = history(train,later)
    pd.DataFrame([(a,b,n) for (a,b),n in pairs.most_common() if n>=5],
                 columns=['source','next','count']).to_csv(out/'pairs.csv',index=False)
    valid = later[end.loc[later.index]<='2008-10-01']
    test = later[later.start>='2008-10-01'].copy()
    groups = {'train':train,'validation':valid,'test':test}
    assert train.start.max()+pd.Timedelta(hours=48)<=valid.start.min()
    assert valid.start.max()+pd.Timedelta(hours=48)<=test.start.min()
    audit = pd.DataFrame({k:[len(x),x.y.mean(),x.mentions.median(),x.sites.median(),
                              (x.path=='').mean(),(x.frequency==0).mean()] for k,x in groups.items()},
                         index=['rows','positive_rate','median_mentions','median_sites','empty_path','zero_source_count'])
    audit.to_csv(out/'audit.csv')
    print(audit)
    base = ['mentions','sites']
    time = base+hourly+['late_sites','last_hour','concentration','blogspot']
    graph = ['frequency','degree','support']
    specs = {'RF_counts':base,'GB_counts':base,'GB_activity':time,
             'GB_patterns':time+graph,'GB_history':time+graph+['source_rate']}
    scores = {}
    for name,cols in specs.items():
        model = (RandomForestClassifier(n_estimators=200,min_samples_leaf=5,random_state=42,n_jobs=2)
                 if name.startswith('RF') else HistGradientBoostingClassifier(max_iter=120,
                 max_leaf_nodes=15,learning_rate=.06,l2_regularization=2,early_stopping=False,random_state=42))
        model.fit(train[cols],train.y)
        scores[name] = model.predict_proba(valid[cols])[:,1]
        test.loc[:,name] = model.predict_proba(test[cols])[:,1]
    grid = np.arange(1,100)/100
    tuning = []
    for name,p in scores.items():
        prec,rec,thr = precision_recall_curve(valid.y,p)
        idx = np.minimum(np.searchsorted(thr,grid),len(thr))
        f = 2*prec[idx]*rec[idx]/np.maximum(prec[idx]+rec[idx],1e-12)
        tuning.append(dict(model=name,**metrics(valid.y,p,grid[f.argmax()])))
    table = pd.DataFrame(tuning).set_index('model')
    table.to_csv(out/'validation.csv')
    winner = table.f1.idxmax()
    print('Validation selection',winner)
    test = test.copy()
    test['all_positive'] = 1.
    test['RF_default'] = test.RF_counts
    thresholds = dict(table.threshold,all_positive=.5,RF_default=.5)
    results = []
    for group,x in [('all',test),('unseen',test[~test.pilot]),('pilot',test[test.pilot]),
                    *test.groupby(test.start.dt.strftime('%Y-%m'))]:
        for name,t in thresholds.items():
            results.append(dict(group=group,model=name,**metrics(x.y,x[name],t)))
    report = pd.DataFrame(results)
    print(report[report.group=='all'].round(4).to_string(index=False))
    report.to_csv(out/'metrics.csv',index=False)
    test[['id','start','pilot','y',*specs]].to_csv(out/'scores.csv',index=False)
    # Resample whole weeks together so the comparisons use identical time blocks.
    rng = np.random.default_rng(42)
    weekly = list(test.groupby(test.start.dt.to_period('W')))
    sample = rng.integers(len(weekly),size=(2000,len(weekly)))
    def bootstrap(name):
        counts = np.array([confusion_matrix(x.y,x[name]>=thresholds[name],labels=[0,1]).ravel()
                           for _,x in weekly])
        tn,fp,fn,tp = counts[sample].sum(axis=1).T
        return 2*tp/np.maximum(1,2*tp+fp+fn)
    intervals = []
    for a,b in [(winner,'RF_counts'),(winner,'all_positive'),('GB_patterns','GB_activity'),
                ('GB_history','GB_patterns')]:
        low,high = np.quantile(bootstrap(a)-bootstrap(b),[.025,.975])
        intervals.append(dict(model=a,reference=b,lower=low,upper=high))
    pd.DataFrame(intervals).to_csv(out/'paired_f1.csv',index=False)
    fig,axes = plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
    for name in specs:
        p,r,_ = precision_recall_curve(test.y,test[name])
        axes[0].plot(r,p,label=name,alpha=.85)
    axes[0].axhline(test.y.mean(),ls=':',color='grey')
    axes[0].set(xlabel='Recall',ylabel='Precision',title='Test precision and recall',ylim=(0,1.05))
    axes[0].legend(fontsize=8)
    monthly = report[report.group.str.startswith('20')].pivot(index='group',columns='model',values='f1')
    monthly[list(dict.fromkeys([winner,'RF_counts','RF_default','all_positive']))].plot(ax=axes[1],marker='o')
    axes[1].set(xlabel='Month',ylabel='F1',title='Fixed validation thresholds',ylim=(0,1))
    fig.savefig(out/'evaluation.png',dpi=180)
    plt.close(fig)
    fig,axes = plt.subplots(1,2,figsize=(11,4),layout='constrained')
    d.groupby(d.start.dt.to_period('M')).y.mean().plot.bar(ax=axes[0],rot=30,color='#147d79')
    axes[0].set(title='Observed viral fraction by start month',ylabel='Fraction',xlabel='')
    for k,x in groups.items():
        axes[1].hist(np.log10(x.mentions),bins=np.arange(0,5,.2),density=True,histtype='step',label=k)
    axes[1].set(xlabel='log10 of early mentions',ylabel='Density',title='Early activity across splits')
    axes[1].legend()
    fig.savefig(out/'activity.png',dpi=180)
    plt.close(fig)
    (out/'run.txt').write_text(f'Winner {winner}\nRows {len(d)}\nSHA256 {hashlib.sha256(Path(file).read_bytes()).hexdigest()}\nsklearn {sklearn.__version__}\npandas {pd.__version__}\nnumpy {np.__version__}\n')

if __name__ == '__main__':
    run('data/processed/cascades_v2.csv','outputs/v2')

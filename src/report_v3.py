from train_v3 import *
import matplotlib.pyplot as plt

def report():
    d=pd.read_csv(out/'predictions.csv',parse_dates=['start'])
    v2=pd.read_csv('outputs/v2/scores.csv',parse_dates=['start'])
    d=d.merge(v2[['id','start','y','GB_history']],on=['id','start','y'],validate='1:1')
    assert len(d)==len(v2)==16639
    d['V2']=d.GB_history
    d['V2_flag']=(d.V2>=.23).astype(int)
    models=[c[:-5] for c in d if c.endswith('_flag')]
    metrics=[]
    weeks=d.start.dt.to_period('W')
    rng=np.random.default_rng(42)
    draws=rng.integers(weeks.nunique(),size=(3000,weeks.nunique()))
    boot={}
    for m in models:
        row=measure(d.y,d[m],.5)
        flag=d[m+'_flag']
        row.update({k:x for k,x in measure(d.y,flag,.5).items() if k not in ['auc','ap','brier']})
        metrics.append(dict(model=m,**row))
        totals=pd.DataFrame(dict(tp=flag*d.y,alerts=flag,positive=d.y)).groupby(weeks).sum().values
        tp,a,b=totals[draws].sum(axis=1).T
        boot[m]=2*tp/(a+b)
    table=pd.DataFrame(metrics).set_index('model')
    print(table.round(4).to_string())
    table.to_csv(out/'summary.csv')
    intervals=[]
    for a,b in [('ensemble','V2'),('ensemble','always'),('timing','activity'),('content','timing'),
                ('sources','content'),('graph','sources'),('blend','ensemble'),('trim','graph')]:
        lo,hi=np.quantile(boot[a]-boot[b],[.025,.975])
        intervals.append(dict(model=a,reference=b,delta=table.loc[a,'f1']-table.loc[b,'f1'],low=lo,high=hi))
    pd.DataFrame(intervals).to_csv(out/'intervals.csv',index=False)
    fig,ax=plt.subplots(1,3,figsize=(15,4.5),layout='constrained')
    months=[]
    for name,color in [('V2','#64748b'),('activity','#d97706'),('ensemble','#00796b')]:
        p,r,_=precision_recall_curve(d.y,d[name])
        ax[0].plot(r,p,label=name,color=color)
        ax[0].scatter(table.loc[name,'recall'],table.loc[name,'precision'],color=color)
        monthly=[]
        for k,x in d.groupby(d.start.dt.strftime('%Y-%m')):
            auc=roc_auc_score(x.y,x[name])
            monthly.append(auc)
            months.append(dict(month=k,model=name,auc=auc,viral_rate=x.y.mean(),
                f1=measure(x.y,x[name+'_flag'],.5)['f1']))
        ax[1].plot(['Oct','Nov','Dec','Jan'],monthly,color=color,marker='o',label=name)
    pd.DataFrame(months).to_csv(out/'drift.csv',index=False)
    ax[0].set(xlabel='Recall',ylabel='Precision',title='Test alerts',ylim=(.3,1.02))
    ax[0].legend()
    ax[1].set(title='Ranking through time',ylabel='AUROC')
    ax[1].legend()
    shap=pd.read_csv(out/'shap.csv').groupby('feature').mean(numeric_only=True).mean_abs_shap.nlargest(10)
    shap.sort_values().plot.barh(ax=ax[2],color='#00796b')
    ax[2].set(title='CatBoost feature importance',xlabel='Mean absolute SHAP (log odds)',ylabel='')
    fig.savefig(out/'analysis.png',dpi=160)
if __name__=='__main__': report()

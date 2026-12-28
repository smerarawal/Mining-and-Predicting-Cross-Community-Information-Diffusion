from train_v3 import *
from sklearn.metrics import f1_score

def audit():
    d=data()
    p=pd.read_csv(out/'predictions.csv')
    v=pd.read_csv('outputs/v2/scores.csv')
    z=p.merge(v[['id','GB_history']],on='id').merge(d[['id','hosts','text','times','sites']],on='id')
    assert len(z)==16639
    recent=z.hosts.str.contains(r'(?:^| )us\.rd\.yahoo\.com(?: |$)')
    duplicate=z.text.isin(d.loc[d.start<'2008-10-01','text'])
    tied=z.times.astype(str).str.split().apply(lambda t:len(t)!=len(set(t)))
    rows=[]
    for key,mask in [('redirect',recent),('prior_phrase',duplicate),('tied_times',tied),('single_site',z.sites==1)]:
        for flag in [True,False]:
            x=z[mask==flag]
            if x.y.nunique()!=2: continue
            rows.append(dict(group=key,present=flag,n=len(x),prevalence=x.y.mean(),
                V2_auc=roc_auc_score(x.y,x.GB_history),V3_auc=roc_auc_score(x.y,x.ensemble),
                V2_f1=f1_score(x.y,x.GB_history>=.23),V3_f1=f1_score(x.y,x.ensemble_flag)))
    pd.DataFrame(rows).to_csv(out/'subgroups.csv',index=False)
    d.groupby(d.start.dt.strftime('%Y-%m')).agg(rows=('y','size'),viral_rate=('y','mean'),
        sites=('sites','median'),words=('x_words','median'),variants=('x_variants','mean')).to_csv(out/'population.csv')
if __name__=='__main__': audit()

"""Descriptive mining on the initial training period only."""
import pandas as pd
from collections import Counter
from itertools import permutations
from prefixspan import PrefixSpan
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import fpgrowth
from history_v3 import graph,ordered

def mine():
    base=pd.read_csv('data/processed/cascades_v2.csv',parse_dates=['start'])
    train=base[base.start+pd.Timedelta(hours=48)<='2008-09-01']
    d=train.merge(pd.read_csv('data/processed/events_v3.csv.gz',dtype={'times':str}),on='id')
    baskets,paths=[],[]
    freq,edges=Counter(),Counter()
    for r in d.itertuples():
        h,t=r.hosts.split(),r.times.split()
        counts=Counter(t)
        paths.append([a for a,b in zip(h,t) if counts[b]==1])
        baskets.append(h)
        freq.update(h)
        edges.update(ordered(h,t))
    rank,bridge,group=graph(freq,edges)
    pd.DataFrame([dict(host=h,clusters=freq[h],pagerank=rank[h],bridge=bridge[h],community=group[h])
        for h in rank]).sort_values('pagerank',ascending=False).to_csv('outputs/v3/network.csv',index=False)
    ps=PrefixSpan(paths)
    ps.minlen=2
    ps.maxlen=3
    seq=ps.frequent(30)
    pd.DataFrame([dict(count=n,support=n/len(d),sequence=' > '.join(p)) for n,p in seq]).sort_values(
        'count',ascending=False).to_csv('outputs/v3/sequences.csv',index=False)
    baskets=[[h for h in row if freq[h]>=30] for row in baskets]
    enc=TransactionEncoder()
    mat=enc.fit_transform(baskets,sparse=True)
    df=pd.DataFrame.sparse.from_spmatrix(mat,columns=enc.columns_)
    sets=fpgrowth(df.sparse.to_dense(),min_support=30/len(d),use_colnames=True,max_len=2)
    rules=[]
    for r in sets.itertuples():
        if len(r.itemsets)!=2: continue
        for a,b in permutations(sorted(r.itemsets)):
            confidence=r.support*len(d)/freq[a]
            rules.append(dict(source=a,target=b,support=r.support,confidence=confidence,
                             lift=confidence*len(d)/freq[b]))
    pd.DataFrame(rules).sort_values('support',ascending=False).to_csv('outputs/v3/rules.csv',index=False)
if __name__=='__main__': mine()

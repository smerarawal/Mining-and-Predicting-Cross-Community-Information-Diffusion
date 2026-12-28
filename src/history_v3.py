from collections import Counter
from itertools import combinations
import networkx as nx
import pandas as pd

def graph(freq,edges):
    core=dict(freq.most_common(300))
    g=nx.DiGraph()
    g.add_nodes_from(core)
    g.add_weighted_edges_from((a,b,n) for (a,b),n in edges.items() if a in core and b in core)
    if not g.size(): return {},{},{}
    communities=nx.community.louvain_communities(g,seed=42)
    return (nx.pagerank(g),nx.betweenness_centrality(g,k=min(len(g),32),seed=42),
            {h:i for i,c in enumerate(communities) for h in c})

def ordered(h,t):
    # Only isolated timestamps give an unambiguous adjacent transition.
    counts=Counter(t)
    return [(a,b) for a,b,x,y in zip(h,h[1:],t,t[1:]) if counts[x]==counts[y]==1]

def history(d):
    records=list(d.itertuples())
    freq,hits,edges,co=Counter(),Counter(),Counter(),Counter()
    j=0
    week=None
    out=[]
    horizon=pd.Timedelta(hours=48)
    for r in records:
        while j<len(records) and records[j].start+horizon<=r.start:
            old=records[j]
            hs=old.hosts.split()
            freq.update(hs)
            if old.y: hits.update(hs)
            edges.update(ordered(hs,old.times.split()))
            co.update(combinations(sorted(hs[:12]),2))
            j+=1
        if r.start.isocalendar()[:2]!=week:
            week=r.start.isocalendar()[:2]
            rank,bridge,group=graph(freq,edges)
        hosts=r.hosts.split()
        rates=[(hits[h]+2)/(freq[h]+6) for h in hosts]
        support=[edges[e] for e in ordered(hosts,r.times.split())] or [0]
        pairs=list(combinations(sorted(hosts[:12]),2))
        clusters=[group[h] for h in hosts if h in group]
        out.append(dict(id=r.id,s_source=rates[0],s_avg=sum(rates)/len(hosts),s_max=max(rates),
            s_min=min(rates),s_seen=sum(freq[h]>0 for h in hosts)/len(hosts),
            s_freq=max(freq[h] for h in hosts),s_first=freq[hosts[0]],
            g_rank=max(rank.get(h,0) for h in hosts),g_first=rank.get(hosts[0],0),
            g_bridge=max(bridge.get(h,0) for h in hosts),g_groups=len(set(clusters)),
            g_cross=sum(a!=b for a,b in zip(clusters,clusters[1:])),
            g_support=max(support),g_repeat=sum(x>0 for x in support)/len(support),
            g_co=max([co[p] for p in pairs] or [0]),
            g_conf=max([co[a,b]/max(1,min(freq[a],freq[b])) for a,b in pairs] or [0])))
    return pd.DataFrame(out)

if __name__=='__main__':
    d=pd.read_csv('data/processed/cascades_v2.csv',parse_dates=['start'],keep_default_na=False)
    d=d.merge(pd.read_csv('data/processed/events_v3.csv.gz',keep_default_na=False,dtype={'times':str}),on='id',validate='1:1')
    d['y']=(d.new_sites>=10).astype(int)
    d=d.sort_values('start')
    hist=history(d)
    hist.to_csv('data/processed/history_v3.csv.gz',index=False)
    print(hist.shape)

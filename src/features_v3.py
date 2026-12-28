import csv,gzip,math,itertools,statistics
from collections import Counter
import pandas as pd

def entropy(counts):
    n=sum(counts)
    return -sum(v/n*math.log(v/n) for v in counts if v)

def describe(events):
    events=sorted(events,key=lambda r:int(r['seconds']))
    first={}
    phrases,media,weights,hours=Counter(),Counter(),Counter(),Counter()
    for e in events:
        h,t,n=e['host'],int(e['seconds']),int(e['count'])
        assert 0<=t<21600
        first.setdefault(h,t)
        phrases[e['phrase']]+=n
        media[e['media']]+=n
        weights[h]+=n
        hours[t//900]+=n
    ts=list(first.values())
    gaps=[b-a for a,b in zip(ts,ts[1:])] or [21600]
    avg=sum(gaps)/len(gaps)
    sd=statistics.pstdev(gaps)
    words=' '.join(phrases).split()
    urls={e['url'] for e in events}
    bins=Counter(t//3600 for t in ts)
    n=sum(weights.values())
    top=phrases.most_common(1)[0][0]
    return dict(id=int(events[0]['id']),hosts=' '.join(first),times=' '.join(map(str,ts)),text=top,
        t_gap=avg,t_sd=sd,t_burst=(sd-avg)/(sd+avg+1),t_second=ts[1] if len(ts)>1 else 21600,
        t_last=ts[-1],t_recent=21600-max(int(e['seconds']) for e in events),
        t_accel=bins[5]-bins[4],t_velocity=bins[5],t_growth=(bins[4]+bins[5]+1)/(bins[0]+bins[1]+1),
        t_entropy=entropy(hours.values()),t_active=len(hours),t_sync=1-len(set(ts))/len(ts),
        t_peak=max(hours.values())/n,t_tail=hours[23],t_site_entropy=entropy(weights.values()),
        m_main=media['M']/n,m_first=int(events[0]['media']=='M'),m_urls=len(urls),
        m_repeats=n/len(urls),m_query=sum('?' in u for u in urls)/len(urls),
        m_yahoo=sum('yahoo.com' in h for h in first),m_paths=sum(u.count('/') for u in urls)/len(urls),
        m_domains=len({'.'.join(h.split('.')[-2:]) for h in first}),
        x_variants=len(phrases),x_entropy=entropy(phrases.values()),x_major=phrases[top]/n,
        x_length=len(top),x_words=len(top.split()),x_diversity=len(set(words))/max(len(words),1),
        x_digits=sum(c.isdigit() for c in top),x_question=int('?' in top))

if __name__=='__main__':
    with gzip.open('early.csv.gz','rt') as f:
        rows=[describe(list(g)) for _,g in itertools.groupby(csv.DictReader(f),lambda e:e['id'])]
    d=pd.DataFrame(rows)
    assert d.id.is_unique and len(d)==71568
    d.to_csv('data/processed/events_v3.csv.gz',index=False)
    print(d.shape)

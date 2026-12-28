"""Read every cluster. Use V2 start as an index, then independently verify it and labels."""
import gzip, csv, sys
from datetime import datetime,timedelta
from urllib.parse import urlsplit

def extract(archive,index,target):
    with open(index) as f:
        rows={r['id']:r for r in csv.DictReader(f)}
    seen=set()
    with gzip.open(archive,'rt',errors='replace') as f, gzip.open(target,'wt',compresslevel=2) as out:
        w=csv.writer(out)
        w.writerow('id seconds host count media phrase url'.split())
        key=None
        def check():
            if key:
                assert earliest==str(start) and len(early)==int(r['sites']) and mentions==int(r['mentions'])
                assert len(hosts-early)==int(r['new_sites'])
        for line in f:
            a=line.rstrip('\r\n').split('\t')
            if a[0].isdigit():
                check()
                key=a[-1]
                assert key not in seen
                seen.add(key)
                r=rows[key]
                start=datetime.fromisoformat(r['start'])
                end=str(start+timedelta(hours=48))
                early,hosts,mentions,earliest=set(),set(),0,end
            elif key and len(a)>2 and a[1]:
                phrase=a[3]
            elif key and len(a)>=6 and a[2]<end:
                ts,n,m,url=a[2:6]
                host=urlsplit(url).hostname
                if not host: continue
                host=host.removeprefix('www.')
                hosts.add(host)
                earliest=min(earliest,ts)
                sec=int((datetime.fromisoformat(ts)-start).total_seconds())
                if sec<21600:
                    early.add(host)
                    mentions+=int(n)
                    w.writerow([key,sec,host,n,m,phrase,url])
        check()
        assert seen==rows.keys()
        print(len(seen),'clusters verified')

if __name__=='__main__':
    extract(sys.argv[1],'data/processed/cascades_v2.csv','early.csv.gz')

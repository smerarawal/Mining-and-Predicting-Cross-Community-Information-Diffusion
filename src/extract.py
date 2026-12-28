import csv
import gzip
from datetime import datetime, timedelta
from urllib.parse import urlsplit

EARLY = timedelta(hours=6)
END = timedelta(hours=48)


def clusters(lines, stride):
    key = None
    index = 0
    for line in lines:
        parts = line.rstrip('\r\n').split('\t')
        if parts[0].isdigit():
            if key and events:
                yield key, events
            key = parts[-1] if index % stride == 0 else None
            index += 1
            events = []
        elif key and line.startswith('\t\t'):
            time, count, _, url = parts[2:6]
            host = urlsplit(url).hostname
            if host:
                events.append((datetime.fromisoformat(time), host.removeprefix('www.'), int(count)))
    if key and events:
        yield key, events


def summarize(events):
    start = min(t for t, _, _ in events)
    first = {}
    mentions = 0
    for t, site, count in sorted(events):
        if t >= start + END:
            break
        first.setdefault(site, t)
        if t < start + EARLY:
            mentions += count
    early = [(site, t) for site, t in first.items() if t < start + EARLY]
    path = []
    for i, (site, t) in enumerate(early):
        if i and t == early[i-1][1]:
            break  # stop before assigning an arbitrary order to tied adoptions
        if i+1 < len(early) and t == early[i+1][1]:
            break
        path.append(site)
        if len(path) == 5:
            break
    return start, mentions, len(early), ' '.join(path), len(first)-len(early)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--stride', type=int, default=10)
    args = parser.parse_args()
    with gzip.open('clusters.gz', 'rt', errors='replace') as source, open('features.csv', 'w') as out:
        writer = csv.writer(out)
        writer.writerow(['id','start','mentions','sites','path','new_sites'])
        for key, events in clusters(source, args.stride):
            writer.writerow([key, *summarize(events)])

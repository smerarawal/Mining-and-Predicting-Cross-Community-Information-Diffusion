from collections import Counter, defaultdict
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score

SPLIT = pd.Timestamp('2008-10-01')
STOP = pd.Timestamp('2009-02-01')
HORIZON = pd.Timedelta(hours=48)
BASE = ['mentions', 'sites']
EXTRA = ['source_frequency', 'out_degree', 'pair_support']


def mine(train, test):
    sources, pairs = Counter(), Counter()
    links = defaultdict(set)
    for frame in (train, test):
        features = []
        for path in frame.path:
            nodes = path.split()
            edges = list(zip(nodes, nodes[1:]))
            source = nodes[0] if nodes else None
            features.append([sources[source], len(links.get(source, ())),
                             max((pairs[e] for e in edges), default=0)])
            if frame is train and source:
                sources[source] += 1
                pairs.update(edges)
                for a, b in edges:
                    links[a].add(b)
        frame[EXTRA] = features
    return pairs


def run():
    data = pd.read_csv('features.csv', parse_dates=['start'], keep_default_na=False).sort_values('start')
    data['viral'] = data.new_sites >= 10
    train = data[data.start + HORIZON <= SPLIT].copy()
    test = data[(data.start >= SPLIT) & (data.start + HORIZON <= STOP)].copy()
    pairs = mine(train, test)
    pd.DataFrame([(a,b,n) for (a,b),n in pairs.most_common() if n >= 2],
                 columns=['from','to','clusters']).to_csv('pairs.csv', index=False)
    print('Train, test, test positives', len(train), len(test), test.viral.sum())
    for name, cols in [('baseline', BASE), ('augmented', BASE + EXTRA)]:
        model = RandomForestClassifier(n_estimators=200, min_samples_leaf=5, random_state=42)
        model.fit(train[cols], train.viral)
        prob = model.predict_proba(test[cols])[:,1]
        test[name] = prob
        print(name, {m.__name__: round(m(test.viral, prob >= .5, zero_division=0),4)
                     for m in (precision_score, recall_score, f1_score)},
              'AUROC', round(roc_auc_score(test.viral, prob),4))
    test.to_csv('predictions.csv', index=False)


if __name__ == '__main__':
    run()

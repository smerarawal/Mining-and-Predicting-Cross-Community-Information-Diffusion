import unittest
from datetime import datetime, timedelta
import pandas as pd
from extract import summarize, clusters
from train import mine


class Pipeline(unittest.TestCase):
    def test_windows(self):
        start = datetime(2008, 9, 1)
        events = [(start + timedelta(hours=h), site, 1)
                  for h, site in [(48,'d'),(6,'b'),(0,'a'),(2,'a'),(7,'a'),(47,'c')]]
        self.assertEqual(summarize(events), (start,2,1,'a',2))

    def test_parser(self):
        lines = ['1\t2\tphrase\t42\n','\t2\t1\tphrase\t3\n',
                 '\t\t2008-08-01 00:00:00\t2\tB\thttp://www.example.org/x\n']
        key, events = next(clusters(lines,1))
        self.assertEqual((key,events[0][1:]), ('42',('example.org',2)))

    def test_frozen_history(self):
        train = pd.DataFrame({'path':['a b','a b']})
        test = pd.DataFrame({'path':['a b','a b']})
        mine(train, test)
        self.assertEqual(train.pair_support.tolist(), [0,1])
        self.assertEqual(test.pair_support.tolist(), [2,2])

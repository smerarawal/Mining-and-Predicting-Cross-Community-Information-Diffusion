import unittest
import pandas as pd
from features_v3 import describe
from history_v3 import history,ordered
from train_v3 import split,threshold

class TestV3(unittest.TestCase):
    def test_cutoff(self):
        row=dict(id='1',seconds=21599,count=1,host='a',phrase='test',media='M',url='http://a')
        self.assertEqual(describe([row])['t_recent'],1)
        with self.assertRaises(AssertionError):
            describe([{**row,'seconds':21600}])

    def test_ties(self):
        self.assertEqual(ordered(list('abcde'),[0,1,1,2,3]),[('d','e')])

    def test_maturity(self):
        x=pd.DataFrame(dict(id=[1,2,3],hosts=['a b']*3,times=['0 2']*3,
            start=pd.to_datetime(['2008-08-01 00:00','2008-08-02 23:59','2008-08-03 00:00']),y=[1,0,1]))
        self.assertEqual(history(x).s_first.tolist(),[0,0,1])
        self.assertEqual(history(x).g_support.tolist(),[0,0,1])

    def test_split(self):
        x=pd.DataFrame(dict(start=pd.date_range('2008-08-01','2008-12-01',freq='h')))
        a,b,c=split(x,pd.Timestamp('2008-10-01'))
        self.assertLessEqual(a.start.max()+pd.Timedelta(hours=48),b.start.min())
        self.assertLessEqual(b.start.max()+pd.Timedelta(hours=48),c.start.min())
        self.assertEqual(threshold([0,0,1,1],[.1,.2,.3,.4]),.3)

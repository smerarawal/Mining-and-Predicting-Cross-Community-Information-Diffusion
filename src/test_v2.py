from extract_v2 import row
from evaluate_v2 import history
from datetime import datetime,timedelta
import pandas as pd
import unittest

class Check(unittest.TestCase):
    def test_horizon(self):
        events = [(datetime(2008,8,1)+timedelta(hours=i),str(i),1) for i in (0,3,6,48)]
        self.assertEqual(row(events)[1:5],[2,2,'0 3',1])
        self.assertEqual(row(events)[5:],[1,0,0,1,0,0,1,3,.5,0])

    def test_no_future(self):
        x = pd.DataFrame(dict(start=pd.date_range('2008-08-01',periods=5),path=['a b']*5,y=[1]*5))
        train, later = x.iloc[:3].copy(),x.iloc[3:].copy()
        history(train,later)
        self.assertEqual(train.support.tolist(),[0,0,1])
        self.assertEqual(later.frequency.tolist(),[2,3])
        self.assertEqual(train.source_rate.tolist(),[.5,.5,6/11])

import unittest
from pathlib import Path
import numpy as np
from optimizer import *

class Tests(unittest.TestCase):
    def test_grid(self):
        g=simplex_grid()
        self.assertEqual(len(g),1326)
        np.testing.assert_allclose(g.sum(1),1)
        self.assertTrue((g>=0).all())
    def test_es_fractional(self):
        self.assertAlmostEqual(fractional_es([1,2,3,4,5],.7), (5+.5*4)/1.5)
    def test_es_worst(self):
        self.assertAlmostEqual(fractional_es([1,3],.95),3)
    def test_risk_parity_diagonal(self):
        cov=np.diag([1.,4.,9.])
        w=risk_parity(cov)
        np.testing.assert_allclose(w,np.array([1.,.5,1/3])/(1+.5+1/3),rtol=1e-7)
    def test_risk_parity_correlated(self):
        cov=np.array([[.03,.01,.002],[.01,.04,.003],[.002,.003,.01]])
        w=risk_parity(cov)
        contrib=w*(cov@w)
        np.testing.assert_allclose(contrib/contrib.sum(),[1/3]*3,rtol=1e-7)
    def test_bl_view(self):
        cov=np.eye(3)*.03
        mu=black_litterman(cov)
        self.assertAlmostEqual(mu[0]-mu[1],.005)
    def test_source_data(self):
        d,r=load_fx(Path(__file__).parent/"data"/"fred_fx_2024_2025.csv")
        self.assertEqual(r.shape,(500,3))
        self.assertAlmostEqual(r[0,2],141.89/143.55-1)
        self.assertEqual(sum(x.year==2025 for x in d),250)
    def test_backtest_no_lookahead(self):
        d,r=load_fx(Path(__file__).parent/"data"/"fred_fx_2024_2025.csv")
        a,w=backtest(d,r)
        r[d.index(next(x for x in d if x.year==2025)):]*=1.3
        b,v=backtest(d,r)
        self.assertEqual(w[:4],v[:4])
        self.assertEqual(len(a),1000)
        self.assertEqual(len(w),48)
    def test_transaction_costs_lower_wealth(self):
        d,r=load_fx(Path(__file__).parent/"data"/"fred_fx_2024_2025.csv")
        free=summarize(backtest(d,r,cost_bps=0)[0])
        paid=summarize(backtest(d,r,cost_bps=5)[0])
        self.assertTrue(all(y[2]<x[2] for x,y in zip(free,paid)))
    def test_cost_and_drawdown(self):
        rs=[("a","x",-.1,.9,.2),("b","x",.2,1.08,.1)]
        out=summarize(rs)[0]
        self.assertAlmostEqual(out[2],.08)
        self.assertAlmostEqual(out[4],-.1)
        self.assertAlmostEqual(out[6],.3)

if __name__=="__main__":
    unittest.main()


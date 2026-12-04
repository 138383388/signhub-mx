import unittest
from types import SimpleNamespace
import torch
from scale_quant import ScaleQuantizer, FACTORS
from run_scale_ablation import eval_ppl

class TestQuant(unittest.TestCase):
    def setUp(self): self.q=ScaleQuantizer('cpu')
    def test_ties(self):
        x=torch.tensor([.25,.75,1.25,1.75,2.5,3.5,5.])
        torch.testing.assert_close(self.q.rne(x,torch.tensor(1.)),torch.tensor([0.,1.,1.,2.,2.,4.,4.]))
    def test_baseline_and_selection(self):
        x=torch.tensor([[4.]*8+[.25]*8+[0.]*16]); b,s=self.q.rows(x,None)
        self.assertEqual(s.selected,0);self.assertEqual(s.subgroups,4)
        y,s=self.q.rows(x,.5);self.assertEqual(s.selected,1)
        torch.testing.assert_close(y,x); self.assertEqual(s.selected_sse,0)
    def test_all_factors(self):
        torch.manual_seed(42); x=torch.randn(15,63)
        b,base=self.q.rows(x,None)
        for f in FACTORS:
            y,s=self.q.rows(x,f)
            self.assertEqual(y.shape,x.shape);self.assertEqual(s.elements,945);self.assertEqual(s.subgroups,120)
            self.assertLessEqual(s.selected_sse,base.selected_sse)
            self.assertAlmostEqual(s.original_sse,base.original_sse,places=9)
    def test_padding_and_zero(self):
        x=torch.zeros(2,9);y,s=self.q.rows(x,1.75)
        self.assertEqual(s.subgroups,4);self.assertEqual(s.elements,18);self.assertEqual(s.selected,0);self.assertTrue(torch.equal(y,x))
    def test_chunk_independence(self):
        torch.manual_seed(1);m=torch.nn.Sequential(torch.nn.Linear(65,9,bias=False)); n=torch.nn.Sequential(torch.nn.Linear(65,9,bias=False));n.load_state_dict(m.state_dict())
        a,_=self.q.quantize_linear(m,1.25,65);b,_=self.q.quantize_linear(n,1.25,9999)
        self.assertTrue(torch.equal(m[0].weight,n[0].weight));self.assertEqual(a['selected'],b['selected'])
    def test_head_and_embedding(self):
        m=torch.nn.Module();m.emb=torch.nn.Embedding(16,32);m.lm_head=torch.nn.Linear(32,16,bias=False);m.lm_head.weight=m.emb.weight;m.inner=torch.nn.Linear(32,8)
        old=m.emb.weight.clone();_,l=self.q.quantize_linear(m,.5)
        self.assertEqual(len(l),1);self.assertTrue(torch.equal(old,m.emb.weight))
    def test_ppl_coverage(self):
        class Mock:
            def __call__(self,**kwargs):return SimpleNamespace(loss=torch.tensor(2.))
        for n in [2,7,8,9,21]:
            r=eval_ppl(Mock(),torch.ones(1,n,dtype=torch.long),'cpu',8,4)
            self.assertEqual(r['evaluated_tokens'],n-1);self.assertAlmostEqual(r['nll'],2.)
if __name__=='__main__':unittest.main()

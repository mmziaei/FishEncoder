"""CPU-only orchestration/report tests. Not a real ConvNeXt/CUDA training test."""
import contextlib,io,json,sys,tempfile,unittest,types,random
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import reviewer_reports as R
import run_reviewer_three_seeds as M

class Reports(unittest.TestCase):
    def setUp(self):
        self.seeds=(42,123,2026);self.folds=tuple(range(1,6));self.vs=('fresh_replay','fresh_replay_distillation','fresh_only','joint_all')
        self.rows=[dict(variant=v,seed=seed,fold=f,source_session=s,query_session=t,image_mapr=.85+i*.01+f*.001,image_rank1=.95,mean_score_rank1=.97) for seed in self.seeds for f in self.folds for i,v in enumerate(self.vs) for s,t in sorted(R.pairs('CST'))]
    def test_complete_and_lock_selection(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            agg=R.summarize(self.rows,'CST',self.seeds,self.folds,self.vs,Path(tmp))
            self.assertEqual(len(agg),20)
            self.assertTrue(all(v['winner']=='fresh_replay_distillation' for v in R.select(agg,self.folds,self.vs[:2]).values()))
            self.assertEqual(len(R.readc(Path(tmp)/'by_seed_fold_percent.csv')),60)
            self.assertTrue((Path(tmp)/'paper_table.tex').is_file())
            self.assertTrue((Path(tmp)/'paired_contrasts_by_seed.csv').is_file())
    def test_missing_and_duplicate_rejected(self):
        for rows in (self.rows[:-1],self.rows+[self.rows[0]]):
            with self.assertRaises(RuntimeError):R.fold_scores(rows,'CST',self.seeds,self.folds,self.vs)
    def test_reference(self):
        M.REF=R.readj(M.ROOT/'reviewer_reference.json');roles,ids=M.identities_from_ref();self.assertEqual(len(ids),311)
        self.assertEqual(len(M.REF['pst_configs']),24);self.assertEqual(len(M.REF['cst_configs']),6)
    def test_resume(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'fold_01';key={'test':'mock'}
            self.assertFalse(M.checkpoint_complete(p,key));(p/'best_checkpoint.pt').write_bytes(b'fake');R.writej(p/'training_summary.json',{'best_epoch':30});M.finish(p,key)
            self.assertTrue(M.checkpoint_complete(p,key))
            with self.assertRaises(RuntimeError):M.checkpoint_complete(p,{'different':True})
            (p/'best_checkpoint.pt').write_bytes(b'changed')
            with self.assertRaises(RuntimeError):M.checkpoint_complete(p,key)

class S8(unittest.TestCase):
    def test_runtime_early_exit(self):
        import torch,copy
        import reviewer_s8 as S
        from torch import nn
        class Info:
            def __init__(self,ix=(0,1,2)):self.ix=ix
            def reduction(self):return [[4,8,16][i] for i in self.ix]
            def from_other(self,out_indices):return Info(tuple(out_indices))
        class FeatureListNet(nn.Module):
            def __init__(self):
                super().__init__();self.a=nn.Conv2d(3,4,1);self.b=nn.Conv2d(4,4,1);self.c=nn.Conv2d(4,4,1);self.return_layers={'a':'0','b':'1','c':'2'};self.feature_info=Info()
            def forward(self,x):
                rr=[]
                for k,l in self._modules.items():
                    x=l(x)
                    if k in self.return_layers:rr.append(x)
                return rr
        class Toy(nn.Module):
            def __init__(self):super().__init__();self.backbone=FeatureListNet();self.feature_level='s8';self.tgt_idx=1;self.head=nn.Linear(4,4)
            def forward(self,x):return self.head(self.backbone(x)[1].mean((2,3)))
        a=Toy();b=S.shorten(copy.deepcopy(a));c=copy.deepcopy(b);self.assertIs(c.backbone.forward.__self__,c.backbone)
        x=torch.rand(4,3,5,5);self.assertTrue(torch.equal(a(x),b(x)));self.assertEqual(list(a.state_dict()),list(b.state_dict()));b.load_state_dict(a.state_dict(),strict=True)
        a(x).sum().backward();b(x).sum().backward()
        for (_,p),(_,q) in zip(a.named_parameters(),b.named_parameters()):
            self.assertEqual(p.grad is None,q.grad is None)
            if p.grad is not None:self.assertTrue(torch.equal(p.grad,q.grad))
        self.assertIsNone(b.backbone.c.weight.grad)
        self.assertEqual(len(b.backbone(x)),2)

if __name__=='__main__':unittest.main(verbosity=2)

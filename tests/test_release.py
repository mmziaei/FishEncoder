"""CPU-only public-interface tests; never load a trained checkpoint or train."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from _release.common import ROOT, ARCHIVE, ADOPTED, CST, sha, protected_out
from _release.weights import load_index, select_files, contract, collection_plan, copy_verified, verified_file
from _release.evaluation import select_jobs, references, evaluate_pairs


class Catalogue(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.index=load_index()
    def test_profile_counts_and_unique_sources(self):
        expected={'main':240,'cst':540,'encoder':660,'external':660,'plateau':724,'all':2104}
        for p,n in expected.items(): self.assertEqual(len(select_files(self.index,p)),n)
        files=self.index['files']
        self.assertEqual(len({f['original_path'] for f in files}),len(files))
        self.assertFalse(any('kd06_decay30' in f['original_path'] for f in files))
    def test_cst_shared_stages_and_no_unreported_candidate(self):
        j=select_jobs(self.index,'cst','validation')
        self.assertEqual(set(x['variant'] for x in j),set(CST))
        self.assertEqual(len(j),405)
        self.assertEqual(len({x['model_path'] for x in j}),390)
        a=select_jobs(self.index,'cst','validation','kd_age_reliable_decay',42,1,'S04')[0]
        b=select_jobs(self.index,'cst','validation','kd_reliable_decay',42,1,'S04')[0]
        self.assertEqual(a['model_path'],b['model_path'])
        with self.assertRaises(RuntimeError): select_jobs(self.index,'cst','validation','kd06_decay30')
        with self.assertRaises(RuntimeError): select_jobs(self.index,'cst','test','kd_original')
    def test_frozen_plan_and_reference_rows(self):
        for exp,phase,variant,n,m in [('pst','test','all',60,150),('cst','validation','all',405,810),('cst','test','matched',225,450),('encoder','validation','all',480,1200),('encoder','test','all',480,1200),('external','test','all',570,1290),('plateau','test','all',709,2836)]:
            with self.subTest(exp=exp,phase=phase):
                j=select_jobs(self.index,exp,phase,variant)
                self.assertEqual(len(j),n)
                self.assertEqual(sum(map(len,references(j,exp,phase).values())),m)
    def test_original_locks_present_in_archive(self):
        files=[f for f in self.index['files'] if not f.get('marker_kind') or (ARCHIVE/f['marker_path']).is_file()]
        self.assertGreater(len(files),100)
        for r in files:
            info=contract(r,ARCHIVE,source=True)
            if r['sha256']: self.assertEqual(info['sha256'],r['sha256'])


class SafeCopy(unittest.TestCase):
    def test_original_file_preserved_and_existing_copy_verified(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d); a=base/'a'; b=base/'target'/'b'; a.write_bytes(b'original checkpoint fixture')
            h=sha(a);self.assertTrue(copy_verified(a,b,h,a.stat().st_size));self.assertFalse(copy_verified(a,b,h))
            self.assertNotEqual(a.stat().st_ino,b.stat().st_ino)
            self.assertEqual(sha(a),h);self.assertEqual(sha(b),h)
            b.write_bytes(b'conflict')
            with self.assertRaises(RuntimeError):copy_verified(a,b,h)
            self.assertEqual(b.read_bytes(),b'conflict')
    def test_bad_hash_does_not_publish(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d); a=base/'a';b=base/'b';a.write_bytes(b'fixture')
            with self.assertRaises(RuntimeError):copy_verified(a,b,'0'*64)
            self.assertFalse(b.exists());self.assertEqual(list(base.iterdir()),[a])
    def test_marker_locked_and_preflight(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d);s=base/'source';t=base/'target';s.mkdir();t.mkdir();a=s/'best.pt';a.write_bytes(b'fixture');m=s/'marker.json'
            m.write_text(json.dumps({'checkpoint_sha256':sha(a),'key':{'config_hash':'a'*64}}))
            r=dict(path='test/best.pt',original_path='best.pt',bytes=a.stat().st_size,sha256=sha(a),epoch=50,marker_kind='reviewer',marker_path='marker.json',marker_destination='test/marker.json',marker_sha256=sha(m))
            ready,markers=collection_plan([r],s,t);self.assertEqual(len(ready),1);self.assertEqual(len(markers),1)
            self.assertEqual(list(t.iterdir()),[])
            with self.assertRaises(RuntimeError):collection_plan([r],s,s/'weights')
            with self.assertRaises(RuntimeError):collection_plan([r],s,ROOT/'results'/'weights')
            m.write_text('{}')
            with self.assertRaises(RuntimeError):collection_plan([r],s,t)
            self.assertEqual(list(t.iterdir()),[])
    def test_protect_archived_output(self):
        for p in (ROOT,ROOT/'results'/'new',ARCHIVE/'new',ROOT/'models'/'new',ROOT/'data'/'new'):
            with self.assertRaises(RuntimeError):protected_out(p)


class EvaluationInterface(unittest.TestCase):
    def test_validation_gallery_never_contains_test_identities(self):
        # Fake native embedding/metric APIs: tests the wrapper's routing only.
        roles={'train':['train'],'validation':['val'],'test':['test']};calls=[]
        class R:
            ROLES={'1':roles}; IDS=['train','val','test']; PST=object();BASE=object()
            TORCH=SimpleNamespace(inference_mode=contextlib.nullcontext)
            @staticmethod
            def embedding(api,cfg,model,session,split,ids,gallery=False):
                calls.append((session,split,tuple(ids)))
                return SimpleNamespace(identities=[x for x in ids for _ in range(5)])
            @staticmethod
            def metric(*args):return dict(image_map5=.5,image_mapr=.5,image_rank1=.6,mean_score_rank1=.7,num_queries=5,num_identities=1),[],[]
        B=SimpleNamespace(subset_embeddings=lambda r,g,ids:SimpleNamespace(identities=[x for x in g.identities if x in ids]))
        cfg=SimpleNamespace(gallery_split='pool',query_split='support')
        j=dict(experiment='cst',variant=ADOPTED,source_session='S06',seed=42,fold=1,selected_epoch=50,regime='')
        ref=[dict(query_session='S07',n_gallery_identities='1',n_query_identities='1',image_mapr='.5',image_rank1='.6',mean_score_rank1='.7')]
        with contextlib.redirect_stdout(io.StringIO()): rows,deltas=evaluate_pairs(R,B,j,None,cfg,'validation',ref,'a'*64)
        self.assertEqual(calls,[('S06','pool',('train','val')),('S07','support',('val',))]);self.assertEqual(rows[0]['n_gallery_identities'],1);self.assertEqual(deltas[0]['image_mapr_delta_pp'],0.)


if __name__=='__main__':unittest.main()

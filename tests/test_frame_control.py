"""CPU-only regression tests for the separate video-control integration."""
import ast
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import importlib.util
from _release.common import ROOT, ARCHIVE, sha, readj
from _release.weights import load_index
from experiments.frame_control import integration as integ


class ControlIntegration(unittest.TestCase):
    def test_control_integrity_and_unchanged_scientific_functions(self):
        self.assertEqual(integ.verify_control_sources(),8)
        folder=ROOT/'experiments/frame_control'
        original=ast.parse((folder/'original/run_automatic_frame_control.py').read_text())
        adapted=ast.parse((folder/'run_automatic_frame_control.py').read_text())
        original_funcs={n.name:n for n in original.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
        adapted_funcs={n.name:n for n in adapted.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
        for name,node in original_funcs.items():
            if name=='ReID':
                methods={m.name:m for m in adapted_funcs[name].body if isinstance(m,ast.FunctionDef)}
                for m in node.body:
                    if isinstance(m,ast.FunctionDef) and m.name!='__init__':
                        self.assertEqual(ast.dump(m),ast.dump(methods[m.name]),m.name)
            else:
                self.assertEqual(ast.dump(node),ast.dump(adapted_funcs[name]),name)
        self.assertEqual((folder/'original/test_frame_control_synthetic.py').read_bytes(),(folder/'test_frame_control_synthetic.py').read_bytes())

    def test_frozen_cst_catalogue_has_exact_hashes_and_unique_physical_match(self):
        idx=load_index(); entries=[e for e in idx['entries'] if e['experiment']=='cst']
        self.assertEqual(len(entries),405)
        self.assertEqual(len({e['model_path'] for e in entries}),390)
        files={r['path']:r for r in idx['files']}; hashes={}
        for e in entries:
            h=e['checkpoint_sha256']; self.assertEqual(len(h),64)
            self.assertEqual(h,files[e['model_path']]['sha256'])
            self.assertEqual(hashes.setdefault(h,e['model_path']),e['model_path'])

    def test_explicit_checkpoint_hash_and_catalogue_mapping(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'best_checkpoint.pt';p.write_bytes(b'fake checkpoint, not a torch payload')
            h=sha(p)
            with self.assertRaises(RuntimeError):integ.verify_reid(p)
            with self.assertRaises(RuntimeError):integ.verify_reid(p,'0'*64)
            self.assertFalse(integ.verify_reid(p,h)['catalogued'])
            e=dict(experiment='cst',variant='kd06_replay_mean_decay50',checkpoint_sha256=h,bytes=p.stat().st_size,model_path='CST/example/best_checkpoint.pt',seed=42,fold=1,source_session='S06',selected_epoch=92)
            rec=dict(path=e['model_path'],sha256=h,epoch=92,config_hash='')
            with patch.object(integ,'load_index',return_value={'entries':[e],'files':[rec]}):
                info=integ.verify_reid(p)
            self.assertTrue(info['catalogued']);self.assertEqual(info['source_session'],'S06')
            self.assertEqual(info['variants'],['kd06_replay_mean_decay50'])
            a=SimpleNamespace(reid_model=p,publication_control={'reid':info})
            roles=readj(ROOT/'data/identity_roles.json')['1']; mapping={v:i for i,v in enumerate(sorted(roles['train']))}
            ck=dict(config={'seed':42},fold=1,adaptation_session='S06',epoch=92,train_identity_to_label=mapping,**{r+'_identities':roles[r] for r in roles})
            integ.validate_checkpoint_metadata(ck,a)
            ck['epoch']=93
            with self.assertRaises(RuntimeError):integ.validate_checkpoint_metadata(ck,a)

    def test_original_gallery_manifest_scope(self):
        rows=integ.readc(ARCHIVE/'outputs/reviewer_three_seeds_parallel/dataset_manifest.csv')
        expected=[r for r in rows if Path(r['path']).parts[0] in integ.GALLERY_SESSIONS]
        self.assertEqual(len(expected),12440)
        self.assertEqual(len([r for r in expected if Path(r['path']).parts[1]=='pool']),6220)

    @unittest.skipUnless(all(importlib.util.find_spec(m) for m in ('cv2','numpy','pandas')),'Optional video-control dependencies unavailable')
    def test_public_launcher_preflight_and_safety(self):
        import automatic_frame_control as launcher
        with tempfile.TemporaryDirectory() as td:
            base=Path(td); videos=base/'videos';videos.mkdir();(videos/'x.mp4').write_bytes(b'fixture')
            gallery=base/'gallery';gallery.mkdir();out=base/'out'
            paths={k:base/(k+'.pt') for k in ('obb','eye','reid')}
            for k,p in paths.items():p.write_text(k+' fixture')
            args=['--videos',str(videos),'--gallery-root',str(gallery),'--output',str(out),'--preflight-only','--reid-sha256',sha(paths['reid'])]
            for k,p in paths.items():args+=['--'+k+'-model',str(p)]
            with self.assertRaises(RuntimeError):launcher.main(args)
            with contextlib.redirect_stdout(io.StringIO()) as log:launcher.main(args+['--trust-checkpoints'])
            self.assertIn('[PASS]',log.getvalue());self.assertFalse(out.exists())
            a=launcher.parser().parse_args(args+['--trust-checkpoints','--output',str(gallery/'new')])
            with self.assertRaises(RuntimeError):integ.preflight(a)
            a=launcher.parser().parse_args(args+['--trust-checkpoints','--obb-sha256','0'*64])
            with self.assertRaises(RuntimeError):integ.preflight(a)
            self.assertFalse(out.exists())

    @unittest.skipUnless(all(importlib.util.find_spec(m) for m in ('cv2','numpy','pandas')),'Optional video-control dependencies unavailable')
    def test_supplied_synthetic_video_against_integrated_script(self):
        p=ROOT/'experiments/frame_control/test_frame_control_synthetic.py'
        result=subprocess.run([sys.executable,str(p)],cwd=ROOT,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=60)
        self.assertEqual(result.returncode,0,result.stdout)
        self.assertIn('PASS: synthetic geometry',result.stdout)


if __name__=='__main__':unittest.main()

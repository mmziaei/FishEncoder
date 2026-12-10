"""Tests for the additive release tools. All model/video bytes here are fixtures."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
import release_package as P
from release_tools import control_audit as C
from _release.common import ROOT,readc,readj,sha


def write_csv(path,rows,fields=None):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)


class FullReleasePlan(unittest.TestCase):
    def test_complete_plan(self):
        for level,jobs,rows in [('smoke',44,136),('full',2929,7936)]:
            plan=P.evaluation_plan(level)
            self.assertEqual(sum(r['model_jobs'] for r in plan),jobs)
            self.assertEqual(sum(r['rows'] for r in plan),rows)
            self.assertTrue(all('train' not in x['options'] for x in plan))
    def test_existing_control_checkpoint_is_reused(self):
        _,records=P.index_records()
        r=next(r for r in records if r['path']==C.REID_REL)
        self.assertEqual(r['sha256'],C.PROVENANCE['reid_sha256'])
        self.assertEqual(len(records),2104)
    def test_saved_settings_are_used(self):
        from release_tools import control_native_original as native
        a=native.parser().parse_args(P.control_arguments(Path('/video'),Path('/new'), 'cuda:0'))
        for k,v in C.SETTINGS.items():
            if k not in C.PATH_KEYS:self.assertEqual(getattr(a,k),v,k)
        self.assertEqual(a.gallery_sessions,['S03','S04','S05','S06'])
        self.assertEqual(a.gallery_splits,['pool','support'])
        self.assertEqual(a.eye_class,0)
        self.assertEqual(a.batch_size,64)
    def test_reject_original_project_as_destination(self):
        with self.assertRaises(RuntimeError):P.outside(ROOT/'data')
    def test_source_file_hash_and_conflicting_destination(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'fixture';p.write_bytes(b'original fixture')
            r=P.item(p,'release_assets/fixture',sha(p),'fixture')
            self.assertEqual(r['sha256'],sha(p));self.assertTrue(r['original_hash_locked'])
            with self.assertRaises(RuntimeError):P.item(p,'release_assets/fixture','0'*64,'fixture')


class RawControlAudit(unittest.TestCase):
    def fixture(self,root):
        name=C.VIDEO_NAMES[1];ident=sorted(C.KNOWN)[0];root=Path(root);root.mkdir(exist_ok=True)
        for f in C.TABLES:(root/f).write_text('fixture\n')
        (root/'videos').mkdir();(root/'videos'/f'000_{Path(name).stem}_annotated.mp4').write_bytes(b'fixture only')
        s=dict(C.SETTINGS);s['gallery_root']=str(ROOT/'data')
        (root/'run_settings.json').write_text(json.dumps(s))
        prov=dict(C.PROVENANCE);prov['videos']=[r for r in C.PROVENANCE['videos'] if r['name']==name]
        (root/'run_provenance.json').write_text(json.dumps(prov))
        (root/'native_checkpoint_info.json').write_text(json.dumps(dict(seed=42,fold=1,stage='S05',fast_s8=True,strict_state_dict=True)))
        gallery=[];gkeys=set()
        for r in readc(ROOT/'data/manifest.csv'):
            p=Path(r['path']);ss,sp,i=p.parts[:3]
            if ss not in C.SETTINGS['gallery_sessions']:continue
            gallery.append(dict(session=ss,split=sp,identity=i,path=str(ROOT/'data'/p),sha256=r['sha256'],included=True));gkeys.add((ss,sp,i))
        write_csv(root/'gallery_manifest.csv',gallery)
        write_csv(root/'gallery_counts.csv',[dict(session=ss,split=sp,identity=i,size=5,sum=5) for ss,sp,i in sorted(gkeys)])
        roles=readj(ROOT/'data/identity_roles.json')['1'];write_csv(root/'known_id_checkpoint_roles.csv',[dict(identity=i,role=k) for k,ids in roles.items() for i in ids if i in C.KNOWN])
        frames=[dict(video=name,frame=i,has_detection=True,has_left=True,detections=1,eye_detections=1,accepted_left_rois=1) for i in range(1,6)]
        write_csv(root/'frames.csv',frames)
        det=[dict(video=name,frame=i,detection=1,track=1,status='accepted',predicted_id=ident,centroid_id=ident,in_set=True,centroid_in_set=True,det_conf=.8,eye_conf=.9,roi_width=100,roi_height=40,roi_area=4000) for i in range(1,6)]
        write_csv(root/'detections.csv',det)
        write_csv(root/'eye_detections.csv',[dict(video=name,frame=i,eye=1) for i in range(1,6)])
        write_csv(root/'fusion_groups.csv',[dict(video=name,group=1,track=1,frames='1;2;3;4;5',first_frame=1,last_frame=5,predicted_id=ident,in_set=True,single_hits=5,centroid_single_hits=5)])
        write_csv(root/'direction_audit_template.csv',[],['image'])
        write_csv(root/'video_decode_audit.csv',[dict(video=name,decoded_frames=5)])
        quality=[]
        for v in (name,'ALL'):
            for sub in ('all','accepted'):
                for variable in ('det_conf','eye_conf','roi_width','roi_height','roi_area'):
                    x=det[0][variable];quality.append(dict(video=v,subset=sub,variable=variable,min=x,max=x,mean=x,sd=0))
        write_csv(root/'confidence_and_roi_summary.csv',quality)
        metrics=dict(frames=5,frames_with_detection=5,frames_with_left_accepted=5,frames_not_accepted=0,detections=5,accepted_left_rois=5,image_known_set_hits=5,centroid_single_known_set_hits=5,fusion_groups=1,fusion_known_set_hits=1,matched_group_single_hits=5,matched_group_centroid_single_hits=5,
                     image_known_set_pct=100,fusion_known_set_pct=100,matched_group_centroid_single_known_set_pct=100,frame_rejection_pct=0,frame_acceptance_pct=100,centroid_single_known_set_pct=100,matched_group_single_known_set_pct=100)
        for f in ('summary.csv','reviewer_table.csv'):write_csv(root/f,[dict(video=v,**metrics) for v in (name,'ALL')])
        (root/'summary_total.json').write_text(json.dumps(dict(video='ALL',**metrics)))
        return name,det
    def test_recalculate_raw_tables_and_reject_corruption(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);name,det=self.fixture(root)
            result=C.audit_run(root,names=(name,))
            self.assertEqual(result['gallery_entries'],12440)
            self.assertEqual(result['metrics']['ALL']['fusion_known_set_pct'],100)
            # Wrong flag despite unchanged reported aggregate must be rejected.
            det[0]['in_set']=False;write_csv(root/'detections.csv',det)
            with self.assertRaises(RuntimeError):C.audit_run(root,names=(name,))
            det[0]['in_set']=True;write_csv(root/'detections.csv',det)
            # Do not silently include incomplete outputs.
            (root/'INCOMPLETE').touch()
            with self.assertRaises(RuntimeError):C.audit_run(root,names=(name,))

class ReportPortability(unittest.TestCase):
    def compare(self, a, b, relative='05_computational_efficiency/cst_training_cost_summary.csv'):
        with tempfile.TemporaryDirectory() as d:
            x, y = Path(d)/'a.csv', Path(d)/'b.csv'
            x.write_text(a, encoding='utf-8'); y.write_text(b, encoding='utf-8')
            result = P.compare_report_file(x, y, relative)
            self.assertEqual(x.read_text(), a)
            self.assertEqual(y.read_text(), b)
            return result

    def test_rounding_only(self):
        a = ',mean_epoch_sec,peak_allocated_gib\nstd,3.468974931962976,0.00041354824152014423\n'
        b = ',mean_epoch_sec,peak_allocated_gib\nstd,3.468974931962977,0.00041354824152014418\n'
        r = self.compare(a, b)
        self.assertEqual(r['status'], 'FLOAT_EQUIVALENT')
        self.assertEqual(r['differing_float_cells'], 2)
        self.assertNotEqual(r['reference_sha256'], r['regenerated_sha256'])
        self.assertEqual(self.compare(a, a)['status'], 'BYTE_IDENTICAL')

    def test_material_numeric_change(self):
        self.assertEqual(self.compare('mean_epoch_sec\n3.46897\n',
            'mean_epoch_sec\n3.46898\n')['status'], 'FAIL')

    def test_discrete_and_missing_values(self):
        rel='04_pst_temporal_performance/raw_selected.csv'
        a='seed,fold,image_mapr,variant,n_query_identities\n42,1,0.8,v,63\n'
        for b in (a.replace('42,1','43,1'), a.replace(',63',',62'),
                  a.replace(',v,',',w,'), a.replace('0.8',''),
                  a.replace('0.8','nan'), a.replace('seed,fold','fold,seed'),
                  a+a.splitlines()[1]+'\n', a.splitlines()[0]+'\n'):
            self.assertEqual(self.compare(a,b,rel)['status'],'FAIL',b)

    def test_archived_evidence_remains_byte_locked(self):
        a='image_mapr\n0.8\n';b='image_mapr\n0.8000000000000001\n'
        self.assertEqual(self.compare(a,b,'09_checkpoint_sensitivity/all_temporal_epochs.csv')['status'],'FAIL')
        self.assertEqual(self.compare(a,b,'11_roi_statistics/Table_R5_M3_session_statistics.csv')['status'],'FAIL')


if __name__=='__main__':unittest.main()

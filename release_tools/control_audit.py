"""Audit the completed separate three-video control, without executing weights."""
from collections import Counter, defaultdict
from pathlib import Path
import math
import statistics
from _release.common import ROOT, need, readc, readj, safe_join, sha

HERE=Path(__file__).resolve().parent
SETTINGS=readj(HERE/'control_original_settings.json')
PROVENANCE=readj(HERE/'control_original_provenance.json')
KNOWN=set(PROVENANCE['known_ids'])
VIDEO_NAMES=tuple(v['name'] for v in PROVENANCE['videos'])
CONTROL_MODELS=ROOT/'models/frame_control'
CONTROL_VIDEOS=ROOT/'data/frame_control/videos'
CONTROL_RESULTS=ROOT/'results/14_automatic_frame_control/original_run'
REID_REL='CST/kd06_replay_mean_decay50/seed_0042/fold_01/S05/best_checkpoint.pt'
TABLES=('frames.csv','detections.csv','eye_detections.csv','fusion_groups.csv',
        'direction_audit_template.csv','gallery_manifest.csv','gallery_counts.csv',
        'known_id_checkpoint_roles.csv','video_decode_audit.csv','summary.csv',
        'summary_total.json','reviewer_table.csv','confidence_and_roi_summary.csv',
        'predicted_id_counts.csv','rejection_reasons.csv','run_settings.json',
        'run_provenance.json','effective_reid_config.json','native_checkpoint_info.json')
ANCHORS={'frames':28016,'frames_with_detection':22861,'frames_with_left_accepted':11982,
         'frames_not_accepted':16034,'detections':34616,'accepted_left_rois':14103,
         'image_known_set_hits':13129,'centroid_single_known_set_hits':12554,
         'fusion_groups':138,'fusion_known_set_hits':134,'matched_group_single_hits':666,
         'matched_group_centroid_single_hits':645}
PER_VIDEO=dict(zip(VIDEO_NAMES,[(7236,3647,22),(2576,870,4),(18204,9586,112)]))
PATH_KEYS={'videos','obb_model','eye_model','reid_model','repo_root','gallery_root','output','reid_device','det_device'}


def as_bool(v):
    s=str(v).lower()
    need(s in ('true','false','1','0'),'Invalid boolean in control table: '+str(v))
    return s in ('true','1')


def run_assets(folder, names=VIDEO_NAMES):
    folder=Path(folder).resolve()
    need(folder.is_dir(),f'Missing original control run: {folder}')
    need(not (folder/'INCOMPLETE').exists(),'Control output is marked INCOMPLETE')
    files=list(TABLES)
    for i,name in enumerate(names):
        files.append(f'videos/{i:03d}_{Path(name).stem}_annotated.mp4')
    for row in readc(folder/'direction_audit_template.csv'):
        rel=row['image'];need(Path(rel).parts[0]=='audit_frames' and Path(rel).suffix.lower()=='.png','Unexpected audit image path')
        files.append(rel)
    if (folder/'DECODE_WARNING.txt').exists():files.append('DECODE_WARNING.txt')
    need(len(files)==len(set(files)),'Duplicate control output path')
    for rel in files:
        p=safe_join(folder,rel);need(p.is_file() and p.stat().st_size>0,f'Missing/empty control output: {p}')
    return sorted(files)


def compare_numeric(actual, expected, label):
    for k,v in expected.items():
        need(k in actual,f'{label} lacks {k}')
        try: ok=math.isclose(float(actual[k]),float(v),rel_tol=0,abs_tol=1e-8)
        except (ValueError,TypeError):ok=actual[k]==v
        need(ok,f'{label}: {k} differs ({actual[k]} vs {v})')


def gallery_audit(folder, settings):
    original=readc(ROOT/'data/manifest.csv')
    expected={r['path']:r['sha256'] for r in original if Path(r['path']).parts[0] in SETTINGS['gallery_sessions']}
    rows=readc(folder/'gallery_manifest.csv'); actual={}
    root=Path(settings['gallery_root'])
    for r in rows:
        path=Path(r['path'])
        if path.is_absolute():
            need(path.is_relative_to(root),f'Gallery path outside recorded root: {path}')
            path=path.relative_to(root)
        elif not (path.parts and path.parts[0] in SETTINGS['gallery_sessions']):
            # Some native data loaders serialize a root-relative path prefixed by data/.
            need(len(path.parts)>=4 and path.parts[-4] in SETTINGS['gallery_sessions'],'Unrecognized gallery path')
            path=Path(*path.parts[-4:])
        rel=path.as_posix()
        need(rel not in actual and as_bool(r['included']),'Gallery row duplicated or excluded')
        need(tuple(path.parts[:3])==(r['session'],r['split'],r['identity']),'Gallery identity or split mismatch')
        actual[rel]=r['sha256']
    need(len(rows)==12440 and actual==expected,'Gallery paths or hashes differ from the original four-session manifest')
    counts=readc(folder/'gallery_counts.csv')
    need(len(counts)==4*2*311 and {(r['session'],r['split'],r['identity']) for r in counts}=={tuple(Path(k).parts[:3]) for k in expected} and all(int(r['size'])==int(r['sum'])==5 for r in counts),'Gallery counts differ')
    roles=readj(ROOT/'data/identity_roles.json')['1']
    expected_roles={i:k for k,ids in roles.items() if k in ('train','validation','test') for i in ids if i in KNOWN}
    actual_roles={r['identity']:r['role'] for r in readc(folder/'known_id_checkpoint_roles.csv')}
    need(actual_roles==expected_roles,'Control known-ID checkpoint roles differ')
    return len(rows)


def audit_run(folder, *, original=False, names=VIDEO_NAMES):
    folder=Path(folder).resolve(); names=tuple(names)
    files=run_assets(folder,names)
    settings=readj(folder/'run_settings.json');prov=readj(folder/'run_provenance.json')
    if original:
        need(settings==SETTINGS,'Saved control settings differ from the supplied original run record')
        need(prov==PROVENANCE,'Saved control provenance differs from the supplied original run record')
    else:
        for k,v in SETTINGS.items():
            if k not in PATH_KEYS:need(settings.get(k)==v,f'Control setting changed: {k}')
        for k in ('obb_sha256','eye_sha256','reid_sha256','known_ids','gallery_sessions','gallery_splits'):
            need(prov[k]==PROVENANCE[k],f'Control provenance mismatch: {k}')
        expected_videos={v['name']:v['sha256'] for v in PROVENANCE['videos'] if v['name'] in names}
        need({v['name']:v['sha256'] for v in prov['videos']}==expected_videos,'Video provenance differs')
    gallery_count=gallery_audit(folder,settings)
    cp=readj(folder/'native_checkpoint_info.json')
    need(int(cp['seed'])==42 and int(cp['fold'])==1 and cp['stage']=='S05' and cp['fast_s8'] is True and cp['strict_state_dict'] is True,'Unexpected native control checkpoint metadata')
    frames=readc(folder/'frames.csv'); detections=readc(folder/'detections.csv'); fusion=readc(folder/'fusion_groups.csv')
    fc=defaultdict(Counter); dcounts=Counter(); acounts=Counter(); eye_counts=Counter(); frame_keys=set(); group_keys=set()
    for r in frames:
        v=r['video'];n=int(r['frame']);need(v in names and (v,n) not in frame_keys,'Duplicate/unexpected decoded frame');frame_keys.add((v,n))
        c=fc[v];c['frames']+=1;c['frames_with_detection']+=as_bool(r['has_detection']);c['frames_with_left_accepted']+=as_bool(r['has_left']);c['frames_not_accepted']+=not as_bool(r['has_left'])
        dcounts[v,n]=int(r['detections']);acounts[v,n]=int(r['accepted_left_rois']);eye_counts[v,n]=int(r['eye_detections'])
        need(as_bool(r['has_detection'])==(dcounts[v,n]>0) and as_bool(r['has_left'])==(acounts[v,n]>0),'Frame acceptance flags disagree with counts')
    for v in names:need(fc[v]['frames']>0 and {n for x,n in frame_keys if x==v}==set(range(1,fc[v]['frames']+1)),f'Decoded frame sequence not contiguous: {v}')
    rawd=Counter(); rawa=Counter(); accepted_track={}; used_samples=set()
    for r in detections:
        v=r['video'];k=v,int(r['frame']);need(k in frame_keys,'Detection without decoded frame');rawd[k]+=1;fc[v]['detections']+=1
        if r['status']=='accepted':
            rawa[k]+=1;fc[v]['accepted_left_rois']+=1
            need(r['predicted_id']!='' and r['centroid_id']!='','Accepted ROI without predictions')
            hit=r['predicted_id'] in KNOWN;chit=r['centroid_id'] in KNOWN
            need(as_bool(r['in_set'])==hit and as_bool(r['centroid_in_set'])==chit,'Known-set flags disagree with predicted IDs')
            fc[v]['image_known_set_hits']+=hit;fc[v]['centroid_single_known_set_hits']+=chit
            tk=(v,int(r['frame']),r['track']);need(tk not in accepted_track,'Duplicate accepted track in one frame');accepted_track[tk]=(hit,chit)
    need(all(rawd[k]==dcounts[k] and rawa[k]==acounts[k] for k in frame_keys),'Raw detections disagree with frame table')
    eyes=Counter((r['video'],int(r['frame'])) for r in readc(folder/'eye_detections.csv'))
    need(set(eyes)<=frame_keys and all(eyes[k]==eye_counts[k] for k in frame_keys),'Eye detections disagree with frame table')
    for r in fusion:
        v=r['video'];g=r['group'];need(v in names and (v,g) not in group_keys,'Duplicate/unexpected fusion group');group_keys.add((v,g))
        ff=[int(x) for x in r['frames'].split(';')];need(len(ff)==5 and ff==sorted(set(ff)) and all((v,n) in frame_keys for n in ff),'Invalid five-frame group')
        need(ff[0]==int(r['first_frame']) and ff[-1]==int(r['last_frame']),'Fusion group frame boundaries differ')
        hit=r['predicted_id'] in KNOWN;need(as_bool(r['in_set'])==hit,'Fused known-set flag differs')
        sh=int(r['single_hits']);ch=int(r['centroid_single_hits']);need(0<=sh<=5 and 0<=ch<=5,'Invalid fusion-group single-hit counts')
        samples={(v,n,r['track']) for n in ff};need(samples<=accepted_track.keys() and not samples & used_samples,'Fusion uses missing or reused track samples');used_samples.update(samples)
        need(sum(accepted_track[k][0] for k in samples)==sh and sum(accepted_track[k][1] for k in samples)==ch,'Fusion group single-hit counts differ from accepted detections')
        c=fc[v];c['fusion_groups']+=1;c['fusion_known_set_hits']+=hit;c['matched_group_single_hits']+=sh;c['matched_group_centroid_single_hits']+=ch
    fc['ALL']=sum((fc[v] for v in names),Counter())
    # Counter drops explicit zero values on addition: restore the defined schema.
    metrics={v:{k:int(fc[v][k]) for k in ANCHORS} for v in (*names,'ALL')}
    def pct(n,d):return 100*n/d if d else None
    for v,c in metrics.items():
        c.update(image_known_set_pct=pct(c['image_known_set_hits'],c['accepted_left_rois']),
            fusion_known_set_pct=pct(c['fusion_known_set_hits'],c['fusion_groups']),
            matched_group_centroid_single_known_set_pct=pct(c['matched_group_centroid_single_hits'],5*c['fusion_groups']),
            frame_rejection_pct=pct(c['frames_not_accepted'],c['frames']),
            frame_acceptance_pct=pct(c['frames_with_left_accepted'],c['frames']),
            centroid_single_known_set_pct=pct(c['centroid_single_known_set_hits'],c['accepted_left_rois']),
            matched_group_single_known_set_pct=pct(c['matched_group_single_hits'],5*c['fusion_groups']))
    # A legitimate zero-denominator metric is null/blank, not a made-up zero.
    for filename in ('summary.csv','reviewer_table.csv'):
        table={r['video']:r for r in readc(folder/filename)}
        need(set(table)==set(metrics),f'{filename}: video rows differ')
        for v,c in metrics.items():
            keys=set(c) & set(table[v]);expected={k:c[k] for k in keys if c[k] is not None};compare_numeric(table[v],expected,filename+'/'+v)
            need(all(table[v][k] in ('','nan','NaN',None) for k in keys if c[k] is None),'Nonblank zero-denominator metric')
    compare_numeric(readj(folder/'summary_total.json'),{k:v for k,v in metrics['ALL'].items() if v is not None},'summary_total.json')
    decode={r['video']:r for r in readc(folder/'video_decode_audit.csv')};need(set(decode)==set(names),'Decode audit video rows differ')
    for v in names:need(int(decode[v]['decoded_frames'])==metrics[v]['frames'],'Decode count differs')
    # Recompute the published population-SD ROI/confidence statistics, not just counts.
    quality=readc(folder/'confidence_and_roi_summary.csv');qmap={(r['video'],r['subset'],r['variable']):r for r in quality}
    variables=('det_conf','eye_conf','roi_width','roi_height','roi_area')
    need(len(quality)==len(qmap)==(len(names)+1)*2*len(variables),'Confidence/ROI summary cardinality differs')
    for v in (*names,'ALL'):
        for subset in ('all','accepted'):
            chosen=[r for r in detections if (v=='ALL' or r['video']==v) and (subset=='all' or r['status']=='accepted')]
            for variable in variables:
                values=[float(r[variable]) for r in chosen if r.get(variable,'') not in ('','nan','NaN',None)]
                row=qmap[v,subset,variable]
                if values:
                    calculated=dict(min=min(values),max=max(values),mean=statistics.fmean(values),sd=statistics.pstdev(values))
                    # Small floating-point reduction differences are expected.
                    for k,x in calculated.items():need(math.isclose(float(row[k]),x,rel_tol=1e-10,abs_tol=1e-8),f'ROI statistic differs: {v}/{subset}/{variable}/{k}')
                else:need(all(row[k] in ('','nan','NaN',None) for k in ('min','max','mean','sd')),'Empty ROI statistic is not blank')
    if original:
        compare_numeric(metrics['ALL'],ANCHORS,'Original manuscript control anchors')
        for v,(nf,na,ng) in PER_VIDEO.items():compare_numeric(metrics[v],dict(frames=nf,accepted_left_rois=na,fusion_groups=ng),v)
    return {'metrics':metrics,'gallery_entries':gallery_count,'files':files,'decode_warning':(folder/'DECODE_WARNING.txt').exists(),
            'note':'Known-set consistency, not exact individual identification accuracy. Geometry/track continuity still require visual review.'}


def check_video_weights(model_root,video_root):
    model_root=Path(model_root);video_root=Path(video_root)
    for p,h in [(model_root/'frame_control/obb_best.pt',PROVENANCE['obb_sha256']),
                (model_root/'frame_control/eye_best.pt',PROVENANCE['eye_sha256']),
                (model_root/REID_REL,PROVENANCE['reid_sha256'])]:
        need(p.is_file() and sha(p)==h,f'Control weight missing or differs: {p}')
    # Do not silently include unrelated videos in the control run.
    extensions={'.mp4','.avi','.mov','.mkv','.mts','.m4v','.wmv','.mpg','.mpeg'}
    actual={p.relative_to(video_root).as_posix() for p in video_root.rglob('*') if p.is_file() and p.suffix.lower() in extensions}
    need(actual==set(VIDEO_NAMES),'Collected video scope differs from original three recordings')
    for r in PROVENANCE['videos']:
        p=safe_join(video_root,r['name']);need(p.is_file() and sha(p)==r['sha256'],f'Original video differs: {p}')

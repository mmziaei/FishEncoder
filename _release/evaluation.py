"""Evaluate frozen, hash-verified checkpoints using the unchanged native modules.

New evaluations are written outside the archived results and compared to their
specific historical records. This is inference, not checkpoint selection or training.
"""
from pathlib import Path
from collections import defaultdict, Counter
from types import SimpleNamespace
import argparse
import gc
import importlib
import json
import math
import os
import shutil
import sys
import tempfile
from .common import (ROOT, ARCHIVE, MODELS, CST, ADOPTED, ENCODER, ENCODERS, RESNETS,
                     CONTROLS, SEEDS, FOLDS, SESSIONS, DAYS, need, readc, readj, writec,
                     writej, sha, safe_join, protected_out, native_env, verify_archive,
                     verify_data, reproduce)
from .weights import load_index, contract, verified_file

METRICS=('image_mapr','image_rank1','mean_score_rank1')
FUSION=('rank1_single_query_individual_gallery','rank1_single_query_centroid_gallery',
        'rank1_five_query_individual_gallery','rank1_five_query_centroid_gallery')
O=ARCHIVE/'outputs'
REPORT_DIRS={
    'pst': ('04_pst_temporal_performance',),
    'cst': ('06_cst_validation','07_matched_pst_cst','08_query_gallery_fusion'),
    'encoder': ('01_encoder_ablation','02_training_diagnostics'),
    'external': ('10_external_baselines',),
    'plateau': ('09_checkpoint_sensitivity',),
}


def select_jobs(index, experiment, phase, variant='all', seed=None, fold=None,
                source=None, regime=None, epoch=None):
    """Only permit combinations represented in the manuscript-facing record."""
    effective=experiment
    if experiment=='pst':
        need(phase=='test' and variant in ('all','selected_pst',ENCODER),'PST supports the recorded full-gallery forward test')
        variants=('selected_pst',)
    elif experiment=='cst':
        if phase=='validation':
            variants=CST if variant=='all' else (variant,)
            need(set(variants)<=set(CST),'Validation is restricted to the nine reported CST configurations')
        else:
            need(phase=='test','Unknown CST phase')
            effective='matched'
            variants=(ADOPTED,'fresh_replay','pst_matched',*CONTROLS) if variant=='matched' else ((ADOPTED,'fresh_replay') if variant=='all' else (variant,))
            need(set(variants)<={ADOPTED,'fresh_replay','pst_matched',*CONTROLS},'Only the adopted CST, replay and reported matched controls can be tested here; use validation for other variants')
    elif experiment=='encoder':
        need(phase in ('validation','test'),'Encoder phase differs')
        variants=ENCODERS if variant=='all' else (variant,)
        need(set(variants)<=set(ENCODERS),'Unknown encoder configuration')
    elif experiment=='external':
        need(phase=='test','External interface reproduces the reported forward test comparison only')
        allowed=RESNETS+('fishencoder_pst','fishencoder_replay','fishencoder_replay_restricted_kd')
        variants=allowed if variant=='all' else (variant,)
        need(set(variants)<=set(allowed),'Unknown external configuration')
    elif experiment=='plateau':
        need(phase=='test' and variant in ('all',ENCODER),'Plateau is a frozen diagnostic test, not a selection run')
        variants=(ENCODER,)
    else:raise RuntimeError('Unknown experiment')
    jobs=[j for j in index['entries'] if j['experiment']==effective and j['variant'] in variants
          and (seed is None or j['seed']==seed) and (fold is None or j['fold']==fold)
          and (source is None or j['source_session']==source)
          and (regime is None or j['regime']==regime)
          and (epoch is None or j['selected_epoch']==epoch)]
    need(bool(jobs),'No checkpoint matches the requested recorded scope')
    return sorted(jobs,key=lambda j:(j['regime'],j['variant'],j['seed'],j['fold'],j['source_session'],j['selected_epoch']))


def archived_rows(experiment,phase):
    base=O/'reviewer_three_seeds_parallel/reports/final_test'
    if experiment=='pst': return readc(base/'pst_raw.csv')
    if experiment=='cst' and phase=='validation':
        return [r for r in readc(O/'study8_cst_refinement_test_v1/reports/validation/raw.csv') if r['variant'] in CST]
    if experiment=='cst' and phase=='test':
        return ([r for r in readc(base/'cst_matched_raw.csv') if r['variant'] in ('pst_matched',*CONTROLS)]
                +[r for r in readc(O/'study8_cst_refinement_test_v1/reports/common_runtime_raw.csv') if r['variant'] in (ADOPTED,'fresh_replay')])
    if experiment=='encoder':
        return [r for r in readc(O/f'encoder_selection_three_seeds_v2/reports/{phase}/raw.csv')
                if r['source_session']!=r['query_session'] and r['gallery_scope']==('validation' if phase=='validation' else 'full_test')]
    if experiment=='external':return readc(O/'external_reid_three_seeds_v1/reports/comparison/raw_with_references.csv')
    if experiment=='plateau':
        return [dict(r,variant=ENCODER,selected_epoch=r['epoch'],gallery_scope='full_test')
                for r in readc(O/'r5_m2_plateau_sensitivity_s03/reports/all_temporal_epochs.csv')]
    raise RuntimeError('Unknown report source')


def row_key(r,experiment):
    return (r.get('regime','') if experiment=='external' else '',r['variant'],int(r['seed']),int(r['fold']),
            r['source_session'],int(r.get('selected_epoch') or r.get('best_epoch') or r['epoch']) if experiment=='plateau' else 0)


def job_key(j,experiment):
    return (j['regime'] if experiment=='external' else '',j['variant'],j['seed'],j['fold'],j['source_session'],
            j['selected_epoch'] if experiment=='plateau' else 0)


def references(jobs,experiment,phase):
    groups=defaultdict(list)
    for r in archived_rows(experiment,phase):groups[row_key(r,experiment)].append(r)
    result={}
    for j in jobs:
        key=job_key(j,experiment); rows=sorted(groups.get(key,[]),key=lambda r:r['query_session'])
        need([r['query_session'] for r in rows]==list(SESSIONS[SESSIONS.index(j['source_session'])+1:]),f'Incomplete or duplicate archived pairs: {key}')
        need(all(int(r.get('selected_epoch') or r.get('best_epoch') or r.get('epoch'))==j['selected_epoch'] for r in rows),f'Archived epoch mismatch: {key}')
        result[key]=rows
    return result


def report_subset(experiment,out):
    """Use the already verified full report engine, retain only the selected sections."""
    out=protected_out(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.publication-report-',dir=out.parent) as temp:
        result=Path(temp)/'reproduced'
        reproduce(result)
        stage=Path(temp)/'selected'; stage.mkdir()
        for name in REPORT_DIRS[experiment]:shutil.move(str(result/name),str(stage/name))
        shutil.copyfile(result/'REPORT_COMPLETE.json',stage/'FULL_REPORT_VERIFICATION.json')
        shutil.copyfile(result/'numerical_anchor_checks.csv',stage/'numerical_anchor_checks.csv')
        need(not out.exists(),'Output appeared during report generation')
        stage.rename(out)
    print(f'Archived {experiment} reports regenerated at {out}. No models loaded.')


def runtime(device,data,out,cache_gib,allow_difference):
    native_env()
    for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
        os.environ[k]='1'
    os.environ['MPLBACKEND']='Agg'
    import torch, torchvision, numpy, PIL, cv2, timm
    import run_reviewer_three_seeds as R
    import run_distillation_two_studies as B
    import src.augmentations as aug
    torch.set_num_threads(1)
    try:torch.set_num_interop_threads(1)
    except RuntimeError:pass
    cv2.setNumThreads(1)
    dev=torch.device(device)
    need(dev.type in ('cuda','cpu'),'Choose cuda:N or cpu')
    need(dev.type!='cuda' or torch.cuda.is_available(),'CUDA unavailable in this environment')
    need(aug._HAS_CV2,'Original CLAHE requires OpenCV')
    R.ROOT=ARCHIVE;R.OUT=out;R.DATA_ROOT=data;R.DEVICE=device
    R.TRAIN_WORKERS=2;R.EVAL_WORKERS=0;R.CACHE_EVAL_GIB=cache_gib;R.FAST_S8=True
    R.SEEDS=SEEDS;R.FOLDS=FOLDS;R.REF=readj(ARCHIVE/'reviewer_reference.json')
    R.ROLES,R.IDS=R.identities_from_ref()
    need(R.ROLES==readj(ROOT/'data/identity_roles.json'),'Frozen role assignment differs')
    R.init_modules()
    need(Path(R.__file__).resolve()==ARCHIVE/'run_reviewer_three_seeds.py','Wrong native runner loaded')
    need(Path(R.PST.__file__).resolve()==ARCHIVE/'src/causal_identity_disjoint_temporal_cv_rankme.py','Wrong native PST module')
    need(Path(R.CST.__file__).resolve()==ARCHIVE/'src/main_continual_identity_disjoint_temporal_cv_sixway_ablation_rerun.py','Wrong native CST module')
    need(R.AB.MixStyle is aug.MixStyle,'Native MixStyle fallback detected')
    versions=dict(torch=torch.__version__,torchvision=torchvision.__version__,numpy=numpy.__version__,
                  pillow=PIL.__version__,opencv=cv2.__version__,timm=timm.__version__)
    original=readj(O/'reviewer_three_seeds_parallel/experiment_design.json')
    gpu=torch.cuda.get_device_name(dev) if dev.type=='cuda' else 'CPU'
    match=versions==original['versions'] and gpu==original['device_name']
    need(match or allow_difference,
         f'Runtime differs from original: {versions}, {gpu}. Use original environment or explicitly pass --allow-runtime-difference for a new (not exact) evaluation.')
    info=dict(versions=versions,device=str(dev),gpu=gpu,cuda=torch.version.cuda,
              cudnn=torch.backends.cudnn.version(),original_versions=original['versions'],original_gpu=original['device_name'],
              versions_and_gpu_match=match,benchmark=False,amp_native=dev.type=='cuda',cache_gib=cache_gib,
              note='New benchmark-off evaluation of frozen checkpoints; even matching hardware and packages do not establish bit-identical replay.')
    return R,B,info


def set_runtime(R,j):
    R.PST.set_seed(j['seed']+j['fold'])
    # The locked common-runtime comparison, encoder and external diagnostic runners use benchmark=False.
    # Older archived PST/control rows may differ slightly; differences are retained, never silently accepted.
    R.TORCH.backends.cudnn.benchmark=False


def checkpoint_config(R,B,j,record,info,path,data,kind):
    # Only use hash-matched checkpoints from a trusted publication. The CLI requires explicit trust.
    ck=R.TORCH.load(path,map_location='cpu',weights_only=False)
    B.check_roles(ck,R,j['seed'],j['fold'],j['source_session'] if kind=='CST' else None)
    need(int(ck['epoch'])==j['selected_epoch'] and int(ck['epoch'])==info['epoch'],'Unexpected checkpoint epoch')
    if info.get('config_hash'):
        need(R.objhash(ck['config'])==info['config_hash'],'Frozen checkpoint config hash differs')
    if kind=='PST':need(ck['config']['source_session']==j['source_session'],'Wrong source session in PST checkpoint')
    else:
        expected=j['variant'] if j['experiment']=='external' and j['variant'] in RESNETS else ENCODER
        need(ck['config']['encoder_variant']==expected,'Wrong CST encoder in checkpoint')
    cls=R.PST.Config if kind=='PST' else R.CST.Config
    cfg=R.cfg_from(cls,ck['config'],data_root=str(data))
    need(cfg.img_size==128 and cfg.gallery_images_per_identity==5 and cfg.top_k==5
         and cfg.gallery_split=='pool' and cfg.query_split=='support' and cfg.test_gallery_scope=='full'
         and cfg.batch_size==128 and cfg.num_workers_eval==0 and bool(cfg.amp),'Archived inference protocol differs')
    need(int(ck['epoch'])>=cfg.min_epochs,'Checkpoint selected before native minimum epoch')
    return ck,cfg


def model_type(j):
    if j['experiment'] in ('pst','encoder','plateau') or j['variant'] in ('pst_matched','fishencoder_pst'):
        return 'PST'
    if j['experiment']=='external' and j['regime']=='pst':return 'PST'
    return 'CST'


def encoder_factory(R,j,cfg):
    E=importlib.import_module('run_encoder_selection_three_seeds_v2')
    need(E.ROLES==R.ROLES and E.IDS==R.IDS,'Encoder selection identity roles differ')
    rt=(R.TORCH,R.PST,R.AB,R.S8,R.DEVICE_OBJ,{})
    return E.model_for(rt,dict(variant=j['canonical_variant'],fold=j['fold']),cfg,False,True)


def external_factory(R,j,cfg):
    import torch.nn as nn
    import torch.nn.functional as F
    E=importlib.import_module('run_external_reid_three_seeds')
    # Original official upstream snapshot is SHA-verified by verify_archive().
    # No pretrained weights or Git checkout are needed for this strict load of a trained model.
    official,losses=E.load_upstream({'upstream':ARCHIVE/'external/reid-strong-baseline'})
    rt=SimpleNamespace(torch=R.TORCH,nn=nn,F=F,official=official,losses=losses,ab=R.AB,state=None,
                       pst=R.PST,cst=R.CST,device=R.DEVICE_OBJ,roles=R.ROLES,ids=R.IDS)
    need(cfg.emb_dim==E.VARIANTS[j['variant']]['dim'],'External embedding dimension differs')
    return E.create_model(rt,j['variant'],len(R.ROLES[str(j['fold'])]['train']),False)


def load_model(R,B,j,record,model_root,data,cache):
    path,info=verified_file(record,model_root,cache)
    kind=model_type(j)
    ck,cfg=checkpoint_config(R,B,j,record,info,path,data,kind)
    if j['experiment']=='external' and j['variant'] in RESNETS:
        m=external_factory(R,j,cfg)
    elif j['experiment']=='encoder' or j['variant']=='fishencoder_pst':
        m=encoder_factory(R,j,cfg)
    else:
        need(cfg.emb_dim==512,'FishEncoder embedding dimension differs')
        m=R.architecture(ENCODER,len(R.ROLES[str(j['fold'])]['train']),cfg.emb_dim,False,kind,True)
    m.load_state_dict(ck['model'],strict=True)
    need(all(bool(R.TORCH.isfinite(x).all()) for x in m.state_dict().values() if x.is_floating_point()),'Nonfinite checkpoint tensor')
    del ck
    return m.to(R.DEVICE_OBJ).eval(),cfg,info['sha256']


class PlateauLoader:
    """Keep the native anchor and model for a single frozen seed/fold run."""
    def __init__(self):self.current=None;self.model=None;self.cfg=None;self.anchor=None
    def load(self,R,B,j,rec,files,model_root,data,cache):
        P=importlib.import_module('run_r5_m2_plateau_sensitivity')
        p=Path(rec['path']);base=p.parent.parent
        if self.current!=str(base):
            self.model=None;self.anchor=None;gc.collect()
            if R.DEVICE_OBJ.type=='cuda':R.TORCH.cuda.empty_cache()
            official=files[(base/'best_checkpoint.pt').as_posix()]
            path,info=verified_file(official,model_root,cache)
            jo=dict(j,selected_epoch=official['epoch'])
            ck,cfg=checkpoint_config(R,B,jo,official,info,path,data,'PST')
            self.model=encoder_factory(R,j,cfg).to(R.DEVICE_OBJ).eval();self.cfg=cfg
            self.model.load_state_dict(ck['model'],strict=True)
            marker=readj(safe_join(model_root,rec['marker_destination']))
            anchor=files[(base/'temporary_snapshots'/marker['snapshots'][0]['file']).as_posix()]
            ap,ai=verified_file(anchor,model_root,cache)
            self.anchor=R.TORCH.load(ap,map_location='cpu',weights_only=True)
            need(self.anchor['kind']=='anchor' and self.anchor['epoch']==ai['epoch'],'Unexpected snapshot anchor')
            self.current=str(base)
            del ck
        path,info=verified_file(rec,model_root,cache)
        payload=R.TORCH.load(path,map_location='cpu',weights_only=True)
        need(int(payload['epoch'])==j['selected_epoch'],'Snapshot epoch mismatch')
        self.model.load_state_dict(P.reconstruct(R.TORCH,self.anchor,payload),strict=True)
        self.model.eval()
        return self.model,self.cfg,info['sha256']


def evaluate_pairs(R,B,j,model,cfg,phase,reference,checkpoint_sha):
    kind=model_type(j); api=R.PST if kind=='PST' else R.BASE
    role=R.ROLES[str(j['fold'])]; source=j['source_session']; seed=j['seed']; fold=j['fold']
    query_ids=role['validation'] if phase=='validation' else role['test']
    scope='validation' if phase=='validation' else 'full_test'
    # Old archived CST controls evaluated the validation gallery directly.
    # Study 5/7/8 and encoder ablation embedded the train+validation gallery
    # and selected its validation-only subset. Reuse those exact native helpers.
    subset=(phase=='validation' and (j['experiment']=='encoder' or
            (j['experiment']=='cst' and j['variant'] not in ('fresh_replay','kd_original'))))
    gallery_ids=sorted(role['train']+role['validation']) if subset else (query_ids if phase=='validation' else R.IDS)
    rows=[]; deltas=[]
    with R.TORCH.inference_mode():
        gallery=R.embedding(api,cfg,model,source,cfg.gallery_split,gallery_ids,True)
        if subset:
            if j['experiment']=='encoder':
                E=importlib.import_module('run_encoder_selection_three_seeds_v2')
                gallery=E.subset((R.TORCH,R.PST,R.AB,R.S8,R.DEVICE_OBJ,{}),gallery,query_ids)
            else:gallery=B.subset_embeddings(R,gallery,query_ids)
        for ref in reference:
            t=ref['query_session'];q=R.embedding(api,cfg,model,t,cfg.query_split,query_ids)
            m,_,_=R.metric(api,cfg,gallery,q,fold,source,t,phase)
            if phase=='test' and j['experiment'] in ('pst','matched'):
                m.update(R.factorial(api,gallery,q,m,role))
            n_gallery=len(set(gallery.identities));n_query=len(set(q.identities))
            need(n_gallery==int(ref['n_gallery_identities']) and n_query==int(ref['n_query_identities']),'Gallery/query count differs from original row')
            need(Counter(q.identities)==Counter({i:5 for i in query_ids}),'Query identity cardinality differs')
            need(n_gallery==(len(query_ids) if phase=='validation' else 311),'Incorrect evaluation gallery scope')
            need(abs(float(m['image_map5'])-float(m['image_mapr']))<1e-6,'Five-shot AP definition differs')
            meta=dict(variant=j['variant'],seed=seed,fold=fold,source_session=source,query_session=t,
                      selected_epoch=j['selected_epoch'],gallery_scope=scope,regime=j['regime'],
                      n_gallery_identities=n_gallery,n_query_identities=n_query,
                      elapsed_days=DAYS[t]-DAYS[source],horizon=SESSIONS.index(t)-SESSIONS.index(source),
                      checkpoint_sha256=checkpoint_sha,evaluation_origin='publication_frozen_checkpoint_reevaluation')
            rows.append(dict(**meta,**m))
            delta=dict(**meta)
            for k in (*METRICS,*FUSION):
                old=ref.get(k)
                if k=='image_mapr' and not old:old=ref.get('image_map5')
                if old not in ('',None) and k in m:
                    before=float(old);after=float(m[k]);need(math.isfinite(after) and 0<=after<=1,'Invalid metric')
                    delta[k+'_archived']=before;delta[k+'_reevaluated']=after;delta[k+'_delta_pp']=100*(after-before)
            deltas.append(delta)
            print(f'[{phase.upper()}] {j["variant"]} seed={seed} fold={fold} {source}->{t} mAP@5={100*m["image_mapr"]:.4f}% (delta {delta["image_mapr_delta_pp"]:+.4f} pp)',flush=True)
    return rows,deltas


def job_output(out,j):
    parts=[j['regime']] if j['regime'] else []
    parts += [j['variant'],f'seed_{j["seed"]:04d}',f'fold_{j["fold"]:02d}',j['source_session']]
    if j['experiment']=='plateau':parts+=[f'epoch_{j["selected_epoch"]:04d}']
    return out.joinpath('by_checkpoint',*parts)


def summarize_complete_grids(out,rows,experiment,phase):
    """Do not manufacture fold SDs from incomplete smoke/filtered runs."""
    if experiment=='plateau':return []
    native_env()
    import pandas as pd
    from reporting.reproduce_publication import select,summarize,contrasts,ALL_PAIRS,MATCHED
    groups=defaultdict(list)
    for r in rows:groups[(r.get('regime',''),r['variant'])].append(r)
    summaries=[]
    for (regime,variant),rr in groups.items():
        pairs=MATCHED if experiment=='cst' or regime=='replay' else ALL_PAIRS
        expected={(s,f,a,b) for s in SEEDS for f in FOLDS for a,b in pairs}
        observed={(r['seed'],r['fold'],r['source_session'],r['query_session']) for r in rr}
        if len(rr)!=len(expected) or observed!=expected:continue
        scope='validation' if phase=='validation' else 'full_test'
        table=select(pd.DataFrame(rr),variant,pairs,scope)
        target=out/'summaries'/regime/variant if regime else out/'summaries'/variant
        summarize(table,target)
        summaries.append(str(target.relative_to(out)))
    return summaries


def run_evaluation(index,jobs,experiment,phase,data,model_root,out,device,cache_gib,allow_difference,trust):
    need(trust,'Pass --trust-checkpoints only if you trust the original publication/model archive. Native .pt files may use pickle.')
    data=Path(data).expanduser().resolve();model_root=Path(model_root).expanduser().resolve()
    out=protected_out(out,(data,model_root))
    verify_archive();native_env()
    from reporting.reproduce_publication import verify
    n=verify(ARCHIVE)
    print(f'[EVIDENCE] {n} original collected files verified')
    print(f'[DATA] {verify_data(data)} ROI entries verified')
    files={r['path']:r for r in index['files']};cache={}; refs=references(jobs,experiment,phase)
    missing=[];requested={j['model_path'] for j in jobs}
    if experiment=='plateau':
        for j in jobs:
            p=Path(j['model_path']);base=p.parent.parent
            requested.add((base/'best_checkpoint.pt').as_posix())
            marker=contract(files[j['model_path']],model_root,cache=cache)
            m=readj(safe_join(model_root,files[j['model_path']]['marker_destination']))
            requested.add((base/'temporary_snapshots'/m['snapshots'][0]['file']).as_posix())
    for key in sorted(requested):
        rec=files[key]
        try:
            p=safe_join(model_root,key)
            need(p.is_file() and p.stat().st_size==int(rec['bytes']),f'Missing/changed-size model: {p}')
            contract(rec,model_root,cache=cache)
        except (RuntimeError,OSError,KeyError,ValueError) as e:missing.append(str(e))
    need(not missing,f'{len(missing)} model preflight failures. No inference started.\n'+'\n'.join(missing[:20]))
    R,B,rt=runtime(device,data,out,cache_gib,allow_difference)
    out.mkdir(parents=True)
    writej(out/'RUN_STARTED.json',dict(experiment=experiment,phase=phase,runtime=rt,model_jobs=len(jobs),
           expected_pair_rows=sum(len(v) for v in refs.values()),source_index_sha256=sha(MODELS/'model_index.json'),
           data_manifest_sha256=sha(ROOT/'data/manifest.csv'),training=False,optimizer_steps=0,checkpoint_reselection=False,
           status='STARTED_NOT_COMPLETE',note='Archived outputs remain immutable. A RUN_COMPLETE.json is written only after every requested job finishes.'))
    all_rows=[];all_deltas=[];plateau=PlateauLoader()
    for i,j in enumerate(jobs,1):
        rec=files[j['model_path']];set_runtime(R,j)
        if experiment=='plateau':model,cfg,digest=plateau.load(R,B,j,rec,files,model_root,data,cache)
        else:model,cfg,digest=load_model(R,B,j,rec,model_root,data,cache)
        expected=refs[job_key(j,experiment)]
        rr,dd=evaluate_pairs(R,B,j,model,cfg,phase,expected,digest)
        folder=job_output(out,j);folder.mkdir(parents=True,exist_ok=False)
        writec(folder/'reevaluated_raw.csv',rr);writec(folder/'reference_comparison.csv',dd)
        writej(folder/'COMPLETE.json',dict(files={p.name:sha(p) for p in (folder/'reevaluated_raw.csv',folder/'reference_comparison.csv')},checkpoint_sha256=digest,rows=len(rr)))
        all_rows.extend(rr);all_deltas.extend(dd)
        if experiment!='plateau':
            del model;gc.collect()
            if R.DEVICE_OBJ.type=='cuda':R.TORCH.cuda.empty_cache()
        print(f'[CHECKPOINTS] {i}/{len(jobs)} complete',flush=True)
    need(len(all_rows)==sum(len(v) for v in refs.values()),'Incorrect number of new metric rows')
    writec(out/'reevaluated_raw.csv',all_rows);writec(out/'reference_comparison.csv',all_deltas)
    summaries=summarize_complete_grids(out,all_rows,experiment,phase)
    max_delta={k:max(abs(float(r[k+'_delta_pp'])) for r in all_deltas if k+'_delta_pp' in r) for k in METRICS}
    exact=all(x<=1e-8 for x in max_delta.values())
    writej(out/'RUN_COMPLETE.json',dict(status='REEVALUATION_COMPLETE',all_requested_jobs_complete=True,model_jobs=len(jobs),rows=len(all_rows),
           runtime=rt,archived_reference_comparison_max_abs_pp=max_delta,numerically_equal_within_1e_minus_8_pp=exact,
           summaries=summaries,training=False,optimizer_steps=0,checkpoint_reselection=False,
           note='New inference results, not a substitute for the immutable reported values. Runtime/metric differences are retained.'))
    print(f'Completed {len(all_rows)} forward rows. Maximum differences (pp): {max_delta}. Results: {out}')


def cli(experiment):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('report','plan','evaluate'),default='report')
    p.add_argument('--phase',choices=('validation','test') if experiment in ('cst','encoder') else ('test',),
                   default='validation' if experiment in ('cst','encoder') else 'test')
    p.add_argument('--variant',default='all',help='CST: all nine for validation; adopted + replay for test; matched for all five matched methods')
    p.add_argument('--seed',type=int,choices=SEEDS);p.add_argument('--fold',type=int,choices=FOLDS)
    p.add_argument('--source',choices=SESSIONS[:-1],help='Dataset session S03-S06 (manuscript S1-S4)')
    if experiment=='external':p.add_argument('--regime',choices=('pst','replay'))
    if experiment=='plateau':p.add_argument('--epoch',type=int)
    p.add_argument('--data-root',type=Path,default=ROOT/'data')
    p.add_argument('--models-root',type=Path,default=MODELS)
    p.add_argument('--out',type=Path)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--cache-gib',type=float,default=3.)
    p.add_argument('--allow-runtime-difference',action='store_true')
    p.add_argument('--trust-checkpoints',action='store_true')
    a=p.parse_args()
    if a.mode=='report':
        need(a.variant=='all' and a.seed is None and a.fold is None and a.source is None and getattr(a,'regime',None) is None and getattr(a,'epoch',None) is None,
             'Report mode regenerates the entire archived study; filters are for plan/evaluate')
        report_subset(experiment,a.out or ROOT/'runs'/f'{experiment}_archived_report');return
    index=load_index();jobs=select_jobs(index,experiment,a.phase,a.variant,a.seed,a.fold,a.source,getattr(a,'regime',None),getattr(a,'epoch',None))
    refs=references(jobs,experiment,a.phase)
    print(f'{experiment}/{a.phase}: {len(jobs)} model entries, {len({j["model_path"] for j in jobs})} distinct checkpoint paths, {sum(len(x) for x in refs.values())} forward pair rows.')
    if experiment=='cst':print('Configurations:',', '.join(dict.fromkeys(j['variant'] for j in jobs)))
    if a.mode=='plan':print('PLAN ONLY. No inference or training.');return
    need(a.cache_gib>=0,'Cache size must be nonnegative')
    run_evaluation(index,jobs,experiment,a.phase,a.data_root,a.models_root,a.out or ROOT/'runs'/f'{experiment}_{a.phase}_reevaluated',
                   a.device,a.cache_gib,a.allow_runtime_difference,a.trust_checkpoints)

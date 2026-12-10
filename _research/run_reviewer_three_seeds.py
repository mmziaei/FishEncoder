#!/usr/bin/env python3
"""Run directly in PyCharm. Training/validation and locked final testing are separate.
Original trainers are reused; only runtime architecture selection, a safe early
exit, joint-training loader and reporting/orchestration are added.
"""
from __future__ import annotations
import copy, hashlib, json, math, os, sys, time, shutil
from collections import Counter, defaultdict
from dataclasses import asdict, fields
from pathlib import Path
import reviewer_reports as R

# ========================= PYCHARM SETTINGS =========================
ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT/'data' if (ROOT/'data'/'S03').is_dir() else Path(r'C:\Users\matlab\Desktop\Madi\train_support_pool_all_311_AUG')
OUT = ROOT/'outputs'/'reviewer_three_seeds'
MODE = 'train_validate'  # plan | audit | train_validate | test
SEEDS = (42,123,2026)
FOLDS = (1,2,3,4,5)
DEVICE = 'cuda:0'
FAST_S8 = True  # mandatory local equivalence audit; False = unchanged backbone
TRAIN_WORKERS = 32
EVAL_WORKERS = 0  # avoid Windows repeated worker spawn; identical for all candidates
CACHE_EVAL_GIB = 3.0  # optional deterministic eval-only RAM cache; 0 disables
HASH_DATA_BYTES = True
# All four manuscript Table S2 candidates. Optional two fusion variants below.
INCLUDE_FUSION_VARIANTS = False
# Training+validation gallery is sensitivity analysis; never used to select winners.
GALLERY_SCOPES = ('validation','train_validation')
# The original six CST variants are the selection candidates. Two additional
# controls are evaluated, but are not called CST configurations.
# For each fold, CST uses the encoder chosen by strict PST temporal validation.
# If the encoder is not the manuscript S8 variant, this is a revised pipeline.
CST_ENCODER_POLICY = "validation_selected"  # or "fixed_s8" for conditional original-encoder analysis
KEEP_CST_FINAL_CHECKPOINT = False
# Fixed diagnostic subset: first seed, proposed CST, all three stages/five folds.
# Save epochs 30 and 60 only if same-session mAP@5 >=99%; test only after lock.
PLATEAU_EPOCHS = (30,60)
# Final test mode is a deliberate second step. No outer-test queries before lock.
# External ResNet comparison intentionally excluded.
# ====================================================================

SESSIONS = R.SESSIONS
PST_VARIANTS = ('s8_mixstyle_gem_bn',)
CST_VARIANTS = ('fresh_replay','fresh_replay_distillation')
CONTROLS = ('fresh_only','joint_all')
ALL_CST = CST_VARIANTS + CONTROLS
LABELS = {'orig_gap':'Deepest extracted feature + GAP','orig_gem_bn':'Deepest extracted feature + GeM + BNNeck','s8_gem_bn':'ConvNeXt-S8 + GeM + BNNeck','s8_mixstyle_gem_bn':'ConvNeXt-S8 + MixStyle + GeM + BNNeck','s8_fusion_gem_bn':'ConvNeXt-S8 + fusion + GeM + BNNeck','fishencoder_full':'S8 + fusion + MixStyle + GeM + BNNeck','sequential_only':'Sequential only','sequential_replay':'Sequential + replay','sequential_distillation':'Sequential + distillation','full_cst':'Sequential + replay + distillation','fresh_replay':'Fresh + replay','fresh_replay_distillation':'Fresh + replay + distillation','fresh_only':'Fresh current-session pool only','joint_all':'Fresh joint all labelled images','selected_cst':'Validation-selected CST','selected_pst':'Validation-selected PST','pst_matched':'PST (matched six pairs)'}
need=R.need; readj=R.readj;writej=R.writej;readc=R.readc;writec=R.writec

# These are importable module names from the actual uploaded repository.
sys.path.insert(0,str(ROOT/'src'))
TORCH=PST=AB=CST=BASE=S8=None
DEVICE_OBJ=None
REF=None
ROLES=None
IDS=None
SOURCE_HASHES=None
CACHE_STATS=None


def digest(p,normalized=False):
    h=hashlib.sha256()
    if normalized:h.update(Path(p).read_bytes().replace(b'\r\n',b'\n'))
    else:
        with Path(p).open('rb') as f:
            for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def objhash(o):return hashlib.sha256(json.dumps(o,sort_keys=True,default=str,separators=(',',':')).encode()).hexdigest()


def cfg_from(cls,archived,**changes):
    d=copy.deepcopy(archived);known={f.name for f in fields(cls)}
    need(not(set(d)-known),'Archived config keys not supported: '+str(set(d)-known))
    for k,v in list(d.items()):
        if isinstance(v,list):d[k]=tuple(v)
    d.update(changes);return cls(**d)


def init_modules():
    global TORCH,PST,AB,CST,BASE,S8,DEVICE_OBJ,CACHE_STATS
    import torch as t
    import causal_identity_disjoint_temporal_cv_rankme as p
    import encoder_ablation_identity_disjoint_cv_runner_allsessiontests as a
    import main_continual_identity_disjoint_temporal_cv_sixway_ablation_rerun as c
    import reviewer_s8 as s
    TORCH,PST,AB,CST,BASE,S8=t,p,a,c,c.baseline,s
    DEVICE_OBJ=t.device(DEVICE)
    need(DEVICE_OBJ.type!='cuda' or t.cuda.is_available(),'CUDA unavailable: choose your original GPU environment')
    need(c.EMBEDDING_DISTILL_API_VERSION=='2026-08-24-v2','Unexpected CST API')
    need(a.MixStyle.__module__=='src.augmentations','PST silently fell back to no-op MixStyle; fix imports')
    need(CACHE_EVAL_GIB==0 or EVAL_WORKERS==0,'Eval RAM cache requires EVAL_WORKERS=0')
    import reviewer_eval_cache
    CACHE_STATS=reviewer_eval_cache.install((PST,BASE),CACHE_EVAL_GIB)
    if DEVICE_OBJ.type=='cuda':
        t.cuda.set_device(DEVICE_OBJ);print('[GPU]',t.cuda.get_device_name(DEVICE_OBJ),'torch',t.__version__,flush=True)


def plan_counts():
    p=len(SEEDS)*len(FOLDS)*4*len(PST_VARIANTS);c=len(SEEDS)*len(FOLDS)*3*len(ALL_CST)
    print('[PLAN]',len(SEEDS),'seeds; fixed original identity assignments; no external model')
    print(f'[PLAN] PST {p} training runs, CST/control {c} training runs, total {p+c}')
    print(f'[PLAN] validation pairs per gallery: PST {len(SEEDS)*len(FOLDS)*10*len(PST_VARIANTS)}, CST {len(SEEDS)*len(FOLDS)*6*len(ALL_CST)}')
    print('[PLAN] strict validation-only mAP@5 selects encoder and CST independently inside each outer fold. Test phase separate.')


def dataset_manifest():
    rows=[];counts=[]
    for s in SESSIONS:
        for split in ('pool','support'):
            folder=DATA_ROOT/s/split
            need(folder.is_dir(),f'Missing {folder}')
            actual=sorted(p.name for p in folder.iterdir() if p.is_dir())
            need(actual==IDS,f'Identity set differs in {folder}')
            for identity in IDS:
                fs=sorted(p for p in (folder/identity).iterdir() if p.is_file() and p.suffix.lower() in ('.jpg','.jpeg','.png','.bmp','.tif','.tiff','.webp'))
                need(len(fs)>=5,f'Fewer than five images: {folder/identity}')
                if split=='support':need(len(fs)==5,f'Query split must contain five images: {folder/identity}')
                counts.append(dict(session=s,split=split,identity=identity,num_images=len(fs)))
                if len(fs)!=5:print('[IMAGE COUNT WARNING]',s,split,identity,len(fs),'(all training images retained; gallery first five)',flush=True)
                for p in fs:
                    row=dict(path=p.relative_to(DATA_ROOT).as_posix(),size=p.stat().st_size)
                    if HASH_DATA_BYTES:row['sha256']=digest(p)
                    else:row['mtime_ns']=p.stat().st_mtime_ns
                    rows.append(row)
    return rows,counts


def identities_from_ref():
    roles=REF['roles'];ids=sorted(roles['1']['train']+roles['1']['validation']+roles['1']['test'])
    need(len(ids)==len(set(ids))==311,'Wrong original identity count')
    for f in range(1,6):
        r=roles[str(f)];need(sorted(r['train']+r['validation']+r['test'])==ids,'Wrong identity assignment')
    need(sorted(x for f in range(1,6) for x in roles[str(f)]['test'])==ids,'Outer test fold coverage wrong')
    return roles,ids


def pst_dir(seed,v,s,f):return OUT/f'seed_{seed:04d}'/'pst'/f'train_{s}_val_{s}'/v/f'fold_{f:02d}'
def cst_dir(seed,v,s,f):return OUT/f'seed_{seed:04d}'/'cst'/v/f'{SESSIONS[SESSIONS.index(s)-1]}_to_{s}'/f'fold_{f:02d}'


def pst_cfg(seed,v,s,f):
    d=REF['pst_configs'][f'train_{s}_val_{s}/{v}']
    return cfg_from(PST.Config,d,data_root=str(DATA_ROOT),output_root=str(pst_dir(seed,v,s,f).parent),seed=seed,folds_to_run=(f,),test_sessions=(),test_every=0,num_workers_train=TRAIN_WORKERS,num_workers_eval=EVAL_WORKERS,plot_every=0,save_plot_pdf=False,plots_only=False,overwrite=False)


def cst_cfg(seed,v,enc,f):
    d=REF['cst_configs'][v if v in CST_VARIANTS else 'fresh_replay']
    ch=dict(data_root=str(DATA_ROOT),output_root=str(OUT/f'seed_{seed:04d}'/'cst'/v),baseline_output_root=str(pst_dir(seed,enc,'S03',f).parent),seed=seed,folds_to_run=(f,),test_every=0,num_workers_train=TRAIN_WORKERS,num_workers_eval=EVAL_WORKERS,plot_every=0,save_plot_pdf=False,plots_only=False,overwrite=False,encoder_variant=enc)
    kw=AB.variant_map()[enc].encoder_kwargs
    for k in ('feature_level','use_highres_fusion','use_mixstyle_high','use_mixstyle_s8','use_gem','use_bnneck','use_global_context'):
        if k in kw:ch[k]=kw[k]
    if v in CONTROLS:ch.update(use_sequential_initialization=False,distill_emb_alpha=0.,replay_per_session=0)
    if v=='joint_all':ch['train_splits']=('pool','support')
    return cfg_from(CST.Config,d,**ch)


def architecture(v,num,dim,pretrained,kind,fast):
    kw=dict(AB.variant_map()[v].encoder_kwargs)
    if kind=='CST' and v=='s8_mixstyle_gem_bn':
        # Exact original CST architecture (different class from PST ablation wrapper).
        from src.model import FishEncoder
        m=FishEncoder(num_classes=num,out_dim=dim,model_name='convnext_small.fb_in22k_ft_in1k',pretrained=pretrained,feature_level='s8',use_highres_fusion=False,use_mixstyle_high=False,use_mixstyle_s8=True,use_gem=True,use_bnneck=True,use_slow_stem=False,mixstyle_p=.5,mixstyle_alpha=.3)
    else:
        # If validation chooses another encoder, use its exact PST class in CST.
        m=AB.AblationFishEncoder(num_classes=num,out_dim=dim,model_name='convnext_small.fb_in22k_ft_in1k',pretrained=pretrained,mixstyle_p=.5,mixstyle_alpha=.3,**kw)
    if kind=='CST':m.classifier.requires_grad_(False)
    if fast and m.feature_level=='s8':m=S8.shorten(m)
    return m


def build_pst(v):
    def factory(n,cfg,device):return architecture(v,n,cfg.emb_dim,True,'PST',FAST_S8).to(device)
    PST.build_model=factory


def build_cst(enc):
    def factory(cfg,n,device):return architecture(enc,n,cfg.emb_dim,True,'CST',FAST_S8).to(device)
    CST.build_selected_encoder=factory


def preflight():
    if not FAST_S8:return {'status':'DISABLED','reason':'original full computation'}
    reports=[];f=FOLDS[0];seed=SEEDS[0];ids=ROLES[str(f)]['train'];cfg=pst_cfg(seed,'s8_mixstyle_gem_bn','S03',f);cfg.num_workers_eval=0
    # A real deterministic sample from training identities, not the outer test.
    loader=PST.make_eval_loader(cfg,'S03','pool',ids[:4],max_images_per_identity=2)
    x,y,_,_=next(iter(loader));x=x.to(DEVICE_OBJ);y=y.to(DEVICE_OBJ)
    for v in PST_VARIANTS:
        if AB.variant_map()[v].encoder_kwargs['feature_level']!='s8':continue
        cfg=pst_cfg(seed,v,'S03',f)
        reports.append(S8.audit(lambda:architecture(v,len(ids),cfg.emb_dim,True,'PST',False),PST,cfg,x,y,DEVICE_OBJ,label='PST/'+v))
        cfg=cst_cfg(seed,'fresh_replay_distillation',v,f)
        reports.append(S8.audit(lambda:architecture(v,len(ids),cfg.emb_dim,True,'CST',False),BASE,cfg,x,y,DEVICE_OBJ,cmod=CST,label='CST/'+v))
    print('[AUDIT PASS]',len(reports),'encoder/trainer paths',flush=True)
    return {'status':'PASS','reports':reports,'limitation':'Finite sampled-step equivalence, not proof of an identical full training trajectory.'}


def load_ck(path,kind,cfg,enc,f,seed,s):
    ck=TORCH.load(path,map_location='cpu',weights_only=False)  # trusted own research checkpoints
    need(ck['config']['seed']==seed,f'{path}: seed differs')
    if kind=='PST':need(ck['config']['source_session']==s,f'{path}: source differs')
    else:need(ck['adaptation_session']==s and ck['fold']==f and ck['config']['encoder_variant']==enc,f'{path}: stage/fold/encoder differs')
    need({r:sorted(map(str,ck[r+'_identities'])) for r in ('train','validation','test')}==ROLES[str(f)],f'{path}: identity roles differ')
    need(objhash(ck['config'])==objhash(asdict(cfg)),f'{path}: config mismatch')
    need(int(ck['epoch'])>=cfg.min_epochs,f'{path}: invalid best epoch')
    return ck


def load_inference(path,kind,cfg,enc,f,seed,s,verify=True):
    ck=load_ck(path,kind,cfg,enc,f,seed,s) if verify else TORCH.load(path,map_location='cpu',weights_only=False)
    m=architecture(enc,len(ROLES[str(f)]['train']),cfg.emb_dim,False,kind,FAST_S8)
    m.load_state_dict(ck['model'],strict=True);return m.to(DEVICE_OBJ).eval(),ck


def done_key(kind,seed,v,s,f,cfg,encoder,dependencies):
    return dict(study=kind,seed=seed,variant=v,source_session=s,fold=f,encoder=encoder,config_hash=objhash(asdict(cfg)),dependencies=dependencies)


def checkpoint_complete(folder,key):
    marker=folder/'reviewer_complete.json';p=folder/'best_checkpoint.pt'
    if marker.is_file():
        m=readj(marker);need(m['key']==key,f'Resume settings changed at {folder}; use new OUT')
        need(p.is_file() and (folder/'training_summary.json').is_file() and digest(p)==m['checkpoint_sha256'],f'Checkpoint changed/missing: {folder}')
        return True
    # Never silently use an interrupted or historic run. Rename partial directory.
    if folder.exists():
        target=folder.with_name(folder.name+f'.incomplete_{time.time_ns()}');folder.rename(target);print('[PARTIAL RETAINED]',target,flush=True)
    folder.mkdir(parents=True);return False


def finish(folder,key):
    p=folder/'best_checkpoint.pt';need(p.is_file() and (folder/'training_summary.json').is_file(),'Missing completed training outputs')
    writej(folder/'reviewer_complete.json',dict(key=key,checkpoint_sha256=digest(p)))


def embedding(api,cfg,m,session,split,ids,gallery=False):
    loader=api.make_eval_loader(cfg,session,split,ids,max_images_per_identity=cfg.gallery_images_per_identity if gallery else None)
    e=api.collect_embeddings(m,loader,DEVICE_OBJ,cfg);ct=Counter(e.identities)
    need(set(ct)==set(ids) and all(n==5 for n in ct.values()),f'{session}/{split}: expected exactly five per identity')
    need(bool(TORCH.isfinite(e.embeddings).all()),'Nonfinite retrieval embeddings')
    return e


def metric(api,cfg,g,q,f,s,t,phase):
    kw={}
    if api is PST:kw=dict(trajectory_remove_outliers=cfg.trajectory_remove_outliers,trajectory_min_frames_for_removal=cfg.trajectory_min_frames_for_removal)
    res,qr,ir=api.evaluate_reid(g,q,f,phase,s,t,cfg.top_k,**kw);m=asdict(res)
    need(abs(m['image_map5']-m['image_mapr'])<1e-6,'mAP@R != mAP@5 with five references')
    need(all(math.isfinite(m[k]) and 0<=m[k]<=1 for k in R.METRICS),'Invalid metric')
    return m,qr,ir


def factorial(api,g,q,metrics,roles):
    """The fourth Rank-1 cell: mean query-to-individual-reference cosine scores,
    take the top individual gallery image. Existing other three metrics retained.
    """
    import torch.nn.functional as F
    a=F.normalize(q.embeddings.float(),dim=1);b=F.normalize(g.embeddings.float(),dim=1);sim=a@b.T
    ids=sorted(set(q.identities));hits=[];wrong=Counter();margin=[]
    for identity in ids:
        ix=[i for i,x in enumerate(q.identities) if x==identity];score=sim[ix].mean(0);j=int(score.argmax());hits.append(g.identities[j]==identity)
    pred=sim.argmax(1).tolist();role={x:k for k,v in roles.items() for x in v}
    for i,j in enumerate(pred):
        if q.identities[i]!=g.identities[j]:wrong[role[g.identities[j]]]+=1
        same=[j for j,v in enumerate(g.identities) if v==q.identities[i]];other=[j for j,v in enumerate(g.identities) if v!=q.identities[i]]
        if same and other:margin.append(float(sim[i,same].max()-sim[i,other].max()))
    total=sum(wrong.values())
    return dict(rank1_single_query_individual_gallery=metrics['image_rank1'],rank1_single_query_centroid_gallery=metrics['proto_rank1'],rank1_five_query_individual_gallery=sum(hits)/len(hits),rank1_five_query_centroid_gallery=metrics['mean_score_rank1'],image_rank1_wrong=total,wrong_to_train=wrong['train'],wrong_to_validation=wrong['validation'],wrong_to_test=wrong['test'],mean_true_vs_impostor_margin=sum(margin)/len(margin) if margin else None)


def evaluate_job(kind,seed,v,enc,s,f,cfg,folder,phase='validation',alias=None,diagnostic_path=None):
    ckpath=diagnostic_path or folder/'best_checkpoint.pt'; tag=alias or v
    api=PST if kind=='PST' else BASE
    scope_list=GALLERY_SCOPES if phase=='validation' else ('full_test',)
    target=folder/'reviewer_temporal' if phase=='validation' else OUT/'locked_test_details'/kind/tag/f'seed_{seed:04d}'/f'fold_{f:02d}'/s
    if diagnostic_path:target=OUT/'plateau_test_details'/f'seed_{seed:04d}'/f'fold_{f:02d}'/s/diagnostic_path.stem
    key=dict(checkpoint_sha256=digest(ckpath),scope=list(scope_list),phase=phase,seed=seed,fold=f,source=s,variant=tag,encoder=enc)
    if (target/'complete.json').is_file():
        marker=readj(target/'complete.json');need(marker['key']==key and marker['raw_sha256']==digest(target/'raw.csv'),'Evaluation cache mismatch');rows=readc(target/'raw.csv')
        for row in rows:
            for k in ('seed','fold','best_epoch','n_gallery_identities','n_query_identities'):row[k]=int(row[k])
        need(len(rows)==(4-SESSIONS.index(s))*len(scope_list),'Incomplete cached temporal evaluation')
        return rows
    target.mkdir(parents=True,exist_ok=True)
    model,ck=load_inference(ckpath,kind,cfg,enc,f,seed,s,verify=diagnostic_path is None)
    roles=ROLES[str(f)];tr,va,te=(roles[r] for r in ('train','validation','test'));tv=sorted(tr+va)
    query_ids=va if phase=='validation' else te
    galleries={'validation':va,'train_validation':tv,'full_test':IDS}; rows=[];queries=[];individuals=[]
    with TORCH.inference_mode():
        gg={sc:embedding(api,cfg,model,s,cfg.gallery_split,galleries[sc],True) for sc in scope_list}
        if phase=='validation':
            # Reproduce archived selected same-session validation using exact new checkpoint.
            audit_g=gg.get('train_validation')
            if audit_g is None:audit_g=embedding(api,cfg,model,s,cfg.gallery_split,tv,True)
            q0=embedding(api,cfg,model,s,cfg.query_split,va);same,_,_=metric(api,cfg,audit_g,q0,f,s,s,'same_session_check')
            diff={k:100*(same[k]-float(ck['validation_metrics'][k])) for k in R.METRICS}
            writej(target/'same_session_reproduction.json',{'difference_pp':diff,'recomputed':{k:same[k] for k in R.METRICS}})
            need(all(abs(x)<=0.2 for x in diff.values()),f'{ckpath}: same-session reproduction failed {diff}')
        if phase=='test' and diagnostic_path is None:
            q0=embedding(api,cfg,model,s,cfg.query_split,te);m0,_,_=metric(api,cfg,gg['full_test'],q0,f,s,s,'same_session_test_diagnostic')
            writec(target/'same_session_test_diagnostic.csv',[dict(study=kind,variant=tag,encoder=enc,seed=seed,fold=f,source_session=s,query_session=s,best_epoch=int(ck['epoch']),**m0,**factorial(api,gg['full_test'],q0,m0,roles))])
        for t in SESSIONS[SESSIONS.index(s)+1:]:
            q=embedding(api,cfg,model,t,cfg.query_split,query_ids)
            for sc,g in gg.items():
                m,qr,ir=metric(api,cfg,g,q,f,s,t,phase)
                row=dict(study=kind,variant=tag,encoder=enc,seed=seed,fold=f,source_session=s,query_session=t,gallery_scope=sc,best_epoch=int(ck['epoch']),n_gallery_identities=len(set(g.identities)),n_query_identities=len(set(q.identities)),**m)
                if phase!='validation':
                    row.update(factorial(api,g,q,m,roles));meta={k:row[k] for k in ('variant','encoder','seed','fold','source_session','query_session','gallery_scope','best_epoch')};queries.extend({**x,**meta} for x in qr);individuals.extend({**x,**meta} for x in ir)
                rows.append(row);print(f'[{phase.upper()}] {seed}/{f}/{tag} {s}->{t} {sc}: mAP@5={100*m["image_mapr"]:.3f}%',flush=True)
    writec(target/'raw.csv',rows)
    if phase!='validation':writec(target/'query_results.csv',queries);writec(target/'identity_results.csv',individuals)
    writej(target/'complete.json',{'key':key,'raw_sha256':digest(target/'raw.csv')});writej(OUT/'eval_cache_stats.json',CACHE_STATS);del model,ck,gg
    if DEVICE_OBJ.type=='cuda':TORCH.cuda.empty_cache()
    return rows


def train_pst():
    rows=[];jobs=0
    for v in PST_VARIANTS:
        build_pst(v)
        for seed in SEEDS:
            for s in SESSIONS[:4]:
                for f in FOLDS:
                    jobs+=1;cfg=pst_cfg(seed,v,s,f);folder=pst_dir(seed,v,s,f);r=ROLES[str(f)];key=done_key('PST',seed,v,s,f,cfg,v,{})
                    print('[PST]',jobs,seed,v,s,f,flush=True)
                    if not checkpoint_complete(folder,key):
                        rec=PST.collect_records(DATA_ROOT,[s],cfg.train_splits,r['train']);writej(folder/'training_access.json',dict(n_train_identities=len(r['train']),n_training_images=len(rec),counts_by_session_split={f'{a}/{b}':n for (a,b),n in Counter((x.session,x.split) for x in rec).items()}))
                        PST.train_one_fold(cfg,f,r['train'],r['validation'],r['test'],IDS,folder,DEVICE_OBJ);finish(folder,key)
                    rows.extend(evaluate_job('PST',seed,v,v,s,f,cfg,folder))
    return rows


def joint_loader(cfg,adaptation,train_ids,replay_items):
    # All labelled images through current session, fresh model; same CST optimizer,
    # freeze schedule, epoch limit, PK sampler and augmentation. More image access
    # intentionally defines this upper-data-access comparator.
    mapping={x:i for i,x in enumerate(sorted(train_ids))}
    records=BASE.collect_records(Path(cfg.data_root),SESSIONS[:SESSIONS.index(adaptation)+1],('pool','support'),train_ids)
    ds=BASE.FishDataset(records,mapping,BASE.build_train_transform(cfg.img_size,style_dir=cfg.style_dir),return_metadata=False)
    sampler=BASE.PKBatchSampler(ds.targets,P=cfg.pk_P,K=cfg.pk_K)
    return TORCH.utils.data.DataLoader(ds,batch_sampler=sampler,num_workers=cfg.num_workers_train,pin_memory=TORCH.cuda.is_available(),persistent_workers=cfg.num_workers_train>0),mapping


def teacher_compat(seed,enc,f):
    # Check the actual newly trained teacher state against CST's class before training.
    cfg=pst_cfg(seed,enc,'S03',f);path=pst_dir(seed,enc,'S03',f)/'best_checkpoint.pt'
    p,ck=load_inference(path,'PST',cfg,enc,f,seed,'S03');c=architecture(enc,len(ROLES[str(f)]['train']),cfg.emb_dim,False,'CST',FAST_S8).to(DEVICE_OBJ).eval();c.load_state_dict(ck['model'],strict=True)
    a=copy.deepcopy(cfg);a.num_workers_eval=0;ids=ROLES[str(f)]['train'][:4];x,_,_,_=next(iter(PST.make_eval_loader(a,'S03','pool',ids,max_images_per_identity=2)));x=x.to(DEVICE_OBJ)
    with TORCH.inference_mode(),TORCH.amp.autocast(device_type=DEVICE_OBJ.type,enabled=bool(cfg.amp and DEVICE_OBJ.type=='cuda')):
        diff=S8.close(p.forward_embed_bn(x),c.forward_embed_bn(x),'Actual PST -> CST teacher compatibility',rtol=1e-4,atol=1e-6)
    del p,c,ck;return diff


def encoder_for_fold(pst_selected,f):
    return pst_selected[str(f)]['winner'] if CST_ENCODER_POLICY=='validation_selected' else 's8_mixstyle_gem_bn'


def train_cst(pst_selected):
    rows=[];original_loader=CST.make_train_loader;checks=[]
    for seed in SEEDS:
        for f in FOLDS:
            enc=encoder_for_fold(pst_selected,f);checks.append(dict(seed=seed,fold=f,encoder=enc,max_abs=teacher_compat(seed,enc,f)))
    writec(OUT/'reports'/'pst_to_cst_teacher_compatibility.csv',checks)
    jobs=0
    for seed in SEEDS:
        for f in FOLDS:
            enc=encoder_for_fold(pst_selected,f);r=ROLES[str(f)];train=r['train'];build_cst(enc)
            first=pst_dir(seed,enc,'S03',f)/'best_checkpoint.pt'
            for v in ALL_CST:
                cfg=cst_cfg(seed,v,enc,f);last=first
                replay=CST.seed_replay_from_source(cfg,'S03',train) if cfg.replay_per_session else []
                CST.make_train_loader=joint_loader if v=='joint_all' else original_loader
                CST.REVIEWER_PLATEAU_EPOCHS=PLATEAU_EPOCHS if v=='fresh_replay_distillation' and seed==SEEDS[0] else ()
                try:
                    for prev,s in zip(SESSIONS[:3],SESSIONS[1:4]):
                        jobs+=1;folder=cst_dir(seed,v,s,f);p=folder/'best_checkpoint.pt'
                        initial=last if cfg.use_sequential_initialization else None;teacher=last if cfg.distill_emb_alpha else None
                        deps={k:digest(x) for k,x in [('initial',initial),('teacher',teacher)] if x is not None}
                        deps['replay_manifest_hash']=objhash([(Path(x.path).relative_to(DATA_ROOT).as_posix(),x.identity,x.session) for x in replay])
                        key=done_key('CST',seed,v,s,f,cfg,enc,deps)
                        print('[CST]',jobs,seed,v,enc,s,f,flush=True)
                        if not checkpoint_complete(folder,key):
                            if v=='joint_all':records=BASE.collect_records(DATA_ROOT,SESSIONS[:SESSIONS.index(s)+1],('pool','support'),train)
                            else:records=BASE.collect_records(DATA_ROOT,[s],cfg.train_splits,train)+CST.replay_to_records(replay)
                            writej(folder/'training_access.json',dict(n_train_identities=len(train),n_training_images=len(records),n_replay_images=len(replay),counts_by_session_split={f'{a}/{b}':n for (a,b),n in Counter((x.session,x.split) for x in records).items()},teacher=str(teacher) if teacher else None,initial=str(initial) if initial else 'fresh'))
                            CST.run_transition_fold(cfg,f,train,r['validation'],r['test'],IDS,prev,s,s,(),initial,teacher,replay,folder,DEVICE_OBJ)
                            finish(folder,key)
                            if not KEEP_CST_FINAL_CHECKPOINT:(folder/'final_checkpoint.pt').unlink(missing_ok=True)
                        replay=CST.load_replay(folder/'replay_memory.json');need(all(x.identity in train and SESSIONS.index(x.session)<=SESSIONS.index(s) and Path(x.path).is_file() for x in replay),'Invalid replay manifest')
                        expected_replay=[item for seen in SESSIONS[:SESSIONS.index(s)+1] for item in CST.seed_replay_from_source(cfg,seen,train)] if cfg.replay_per_session else []
                        need({(x.path,x.identity,x.session) for x in replay}=={(x.path,x.identity,x.session) for x in expected_replay} and len(replay)==len(expected_replay),'Replay differs from the fixed sorted training-only plan')
                        last=p
                        rows.extend(evaluate_job('CST',seed,v,enc,s,f,cfg,folder))
                finally:
                    CST.make_train_loader=original_loader;CST.REVIEWER_PLATEAU_EPOCHS=()
    return rows


def validation_reports(rows,kind,variants):
    primary=None
    for scope in GALLERY_SCOPES:
        rr=[x for x in rows if x['gallery_scope']==scope];d=OUT/'reports'/kind/'validation'/scope;writec(d/'temporal_validation_raw.csv',rr)
        ff=R.summarize(rr,kind,SEEDS,FOLDS,variants,d,LABELS)
        if scope=='validation':primary=ff
    need(primary is not None,'Strict validation-only gallery required')
    selected=R.select(primary,FOLDS,PST_VARIANTS if kind=='PST' else CST_VARIANTS)
    writej(OUT/'reports'/kind/'validation_selection.json',selected);return selected


def selection_audit():
    rows=[]
    for f in sorted(OUT.glob('seed_*/**/reviewer_complete.json')):
        folder=f.parent;m=readj(f);key=m['key'];summary=readj(folder/'training_summary.json');hist=readc(folder/'training_history.csv');epochs=[r for r in hist if float(r.get('val_image_mapr',0))>=.99 and int(r['epoch'])>=30];chosen=str(summary.get('selection_reason',''))
        rows.append(dict(**{k:key[k] for k in ('study','seed','variant','encoder','fold','source_session')},best_epoch=summary['best_epoch'],selected_reason=chosen,selected_by_tiebreak=int('tie' in chosen),eligible_plateau_epochs=len(epochs),n_epochs=len(hist),best_val_map5=summary['best_val_image_mapr'],plateau_snapshot_epochs=';'.join(p.stem.split('_')[-1] for p in sorted(folder.glob('plateau_epoch_*.pt')))))
    writec(OUT/'reports'/'checkpoint_selection_audit.csv',rows)
    writej(OUT/'reports'/'checkpoint_selection_summary.json',dict(n_checkpoints=len(rows),selected_by_tiebreak=sum(r['selected_by_tiebreak'] for r in rows),n_with_plateau=sum(r['eligible_plateau_epochs']>0 for r in rows),plateau_definition='epoch>=30 and same-session mAP@5>=0.99'))
    writec(OUT/'reports'/'training_data_access.csv',[{**readj(mark)['key'],**readj(mark.parent/'training_access.json')} for mark in OUT.glob('seed_*/**/reviewer_complete.json')])


def test_phase(lock):
    ps,cs=lock['pst_selection'],lock['cst_selection'];pstrows=[];matched_pst=[];cstrows=[];plateau=[]
    # Predeclared test candidates: selected CST, two top design comparators,
    # current-only and all-labelled joint controls; only one evaluation per
    # underlying checkpoint/forward pair. Aliases duplicate report rows, not inference.
    for seed in SEEDS:
        for f in FOLDS:
            pst_enc=ps[str(f)]['winner'];enc=encoder_for_fold(ps,f);choice=cs[str(f)]['winner']
            for s in SESSIONS[:4]:
                cfg=pst_cfg(seed,pst_enc,s,f);rr=evaluate_job('PST',seed,pst_enc,pst_enc,s,f,cfg,pst_dir(seed,pst_enc,s,f),'test',alias='selected_pst');pstrows.extend(rr)
                if s in SESSIONS[1:4]:
                    if enc!=pst_enc:
                        cfg2=pst_cfg(seed,enc,s,f);rr=evaluate_job('PST',seed,enc,enc,s,f,cfg2,pst_dir(seed,enc,s,f),'test',alias='matched_pst_encoder')
                    matched_pst.extend({**row,'variant':'pst_matched'} for row in rr)
            for v in dict.fromkeys(('fresh_replay','fresh_replay_distillation','fresh_only','joint_all',choice)):
                for s in SESSIONS[1:4]:
                    cfg=cst_cfg(seed,v,enc,f);folder=cst_dir(seed,v,s,f);rr=evaluate_job('CST',seed,v,enc,s,f,cfg,folder,'test')
                    if v in ('fresh_replay','fresh_replay_distillation','fresh_only','joint_all'):cstrows.extend(rr)
                    if v==choice:cstrows.extend({**r,'variant':'selected_cst'} for r in rr)
                    if v=='fresh_replay_distillation' and seed==SEEDS[0]:
                        if float(readj(folder/'training_summary.json')['best_val_image_mapr'])>=.99:
                            plateau.extend({**row,'diagnostic_checkpoint':'best_checkpoint.pt','same_as_selected_epoch':True} for row in rr)
                        for p in sorted(folder.glob('plateau_epoch_*.pt')):
                            # The chosen epoch is already represented above when it is on the plateau.
                            if int(p.stem.split('_')[-1])==int(rr[0]['best_epoch']):continue
                            plateau.extend({**row,'diagnostic_checkpoint':p.name,'same_as_selected_epoch':False} for row in evaluate_job('CST',seed,v,enc,s,f,cfg,folder,'test',diagnostic_path=p))
    out=OUT/'reports'/'final_test';writec(out/'pst_raw.csv',pstrows);R.summarize(pstrows,'PST',SEEDS,FOLDS,('selected_pst',),out/'PST',LABELS)
    cstrows.extend(matched_pst);writec(out/'cst_matched_raw.csv',cstrows)
    variants=('pst_matched','selected_cst','fresh_replay','fresh_replay_distillation','fresh_only','joint_all');R.summarize(cstrows,'CST',SEEDS,FOLDS,variants,out/'CST',LABELS)
    fact=[]
    for v in variants:
        rr=[r for r in cstrows if r['variant']==v];ks=['rank1_single_query_individual_gallery','rank1_single_query_centroid_gallery','rank1_five_query_individual_gallery','rank1_five_query_centroid_gallery'];z={'variant':v}
        for k in ks:z[k+'_percent']=100*sum(float(r[k]) for r in rr)/len(rr)
        for k in ('image_rank1_wrong','wrong_to_train','wrong_to_validation','wrong_to_test'):z[k]=sum(int(r[k]) for r in rr)
        z['mean_true_vs_impostor_margin']=sum(float(r['mean_true_vs_impostor_margin']) for r in rr)/len(rr);fact.append(z)
    writec(out/'rank1_four_combinations_and_error_roles.csv',fact)
    writec(out/'same_session_test_diagnostic_raw.csv',[r for p in OUT.glob('locked_test_details/**/same_session_test_diagnostic.csv') for r in readc(p)])
    # Report differences and relative deficit reduction per session pair and horizon.
    p={ (r['seed'],r['fold'],r['source_session'],r['query_session']):float(r['image_mapr']) for r in cstrows if r['variant']=='pst_matched'};h=[]
    for v in variants[1:]:
        for horizon in (1,2,3):
            rr=[r for r in cstrows if r['variant']==v and SESSIONS.index(r['query_session'])-SESSIONS.index(r['source_session'])==horizon];a=100*sum(p[r['seed'],r['fold'],r['source_session'],r['query_session']] for r in rr)/len(rr);b=100*sum(float(r['image_mapr']) for r in rr)/len(rr);h.append(dict(variant=v,horizon=horizon,pst_map5=a,cst_map5=b,gain_pp=b-a,relative_deficit_reduction_percent=100*(b-a)/(100-a) if a<100 else None))
    writec(out/'gain_and_relative_deficit_by_horizon.csv',h)
    pp=[]
    for v in variants[1:]:
        for source,target in sorted(R.pairs('CST')):
            rr=[row for row in cstrows if row['variant']==v and row['source_session']==source and row['query_session']==target]
            a=100*sum(p[row['seed'],row['fold'],source,target] for row in rr)/len(rr);b=100*sum(float(row['image_mapr']) for row in rr)/len(rr)
            pp.append(dict(variant=v,source_session=source,query_session=target,elapsed_days=R.DAYS[target]-R.DAYS[source],pst_map5=a,cst_map5=b,gain_pp=b-a,relative_deficit_reduction_percent=100*(b-a)/(100-a) if a<100 else None))
    writec(out/'gain_and_relative_deficit_by_pair.csv',pp)
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7.4,4.5))
    for v in ('pst_matched','selected_cst','fresh_replay','fresh_replay_distillation'):
        xx=[row for row in cstrows if row['variant']==v];by=defaultdict(list)
        for row in xx:by[R.DAYS[row['query_session']]-R.DAYS[row['source_session']]].append(100*float(row['image_mapr']))
        x=sorted(by);y=[sum(by[t])/len(by[t]) for t in x];ax.plot(x,y,marker='o',label=LABELS[v])
    ax.set(xlabel='Elapsed days',ylabel='mAP@5 (%)',title='Matched forward test pairs (three seeds)');ax.legend(fontsize=8);ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/'matched_temporal_map5_vs_days.png',dpi=220);plt.close(fig)
    writec(out/'plateau_diagnostic_raw.csv',plateau)
    if plateau:
        g=defaultdict(list)
        for r in plateau:g[r['fold'],r['source_session'],r['query_session']].append(float(r['image_mapr'])*100)
        writec(out/'plateau_checkpoint_test_spread.csv',[dict(fold=f,source_session=s,query_session=t,n_diagnostic_epochs=len(x),min_map5=min(x),max_map5=max(x),range_pp=max(x)-min(x)) for (f,s,t),x in g.items()])
    writej(out/'COMPLETE.json',{'status':'COMPLETE','selection_lock_sha256':digest(OUT/'selection_lock.json'),'historical_dataset_previously_examined':True,'cst_encoder_policy':CST_ENCODER_POLICY,'external_resnet':'deferred','plateau_diagnostics_used_for_selection':False})


def main():
    global REF,ROLES,IDS,SOURCE_HASHES,DATA_ROOT,OUT
    need(MODE in ('plan','audit','train_validate','test'),'Invalid MODE');need(len(SEEDS)==len(set(SEEDS))==3,'Exactly three distinct training seeds required');need(tuple(FOLDS)==(1,2,3,4,5),'Full five-fold protocol required');need('validation' in GALLERY_SCOPES,'Strict validation gallery required');need(CST_ENCODER_POLICY in ('validation_selected','fixed_s8'),'Invalid CST encoder policy')
    plan_counts();REF=readj(ROOT/'reviewer_reference.json');ROLES,IDS=identities_from_ref()
    if MODE=='plan':return
    init_modules();DATA_ROOT=DATA_ROOT.resolve();OUT=OUT.resolve();need(DATA_ROOT.is_dir(),'Set DATA_ROOT to your existing dataset')
    OUT.mkdir(parents=True,exist_ok=True);SOURCE_HASHES={p.relative_to(ROOT).as_posix():digest(p,True) for p in sorted([*ROOT.glob('src/*.py'),ROOT/'run_reviewer_three_seeds.py',ROOT/'reviewer_s8.py',ROOT/'reviewer_reports.py',ROOT/'reviewer_eval_cache.py',ROOT/'reviewer_reference.json'])}
    # Avoid expensive dataset hashing only in plan mode; all real runs verify current data.
    data_rows,counts=dataset_manifest()
    import timm, numpy, torchvision, PIL, cv2
    design=dict(seeds=list(SEEDS),folds=list(FOLDS),split_seed=42,pst_candidates=list(PST_VARIANTS),cst_candidates=list(CST_VARIANTS),controls=list(CONTROLS),primary='strict validation-only mean mAP@5 over forward pairs and three seeds within each fold',gallery_scopes=list(GALLERY_SCOPES),fast_s8=FAST_S8,train_workers=TRAIN_WORKERS,eval_workers=EVAL_WORKERS,device=DEVICE,device_name=TORCH.cuda.get_device_name(DEVICE_OBJ) if DEVICE_OBJ.type=='cuda' else 'cpu',versions={'torch':TORCH.__version__,'timm':timm.__version__,'torchvision':torchvision.__version__,'numpy':numpy.__version__,'pillow':PIL.__version__,'opencv':cv2.__version__},data_root=str(DATA_ROOT.resolve()),dataset_digest=objhash(data_rows),data_bytes_hashed=HASH_DATA_BYTES,source_hashes=SOURCE_HASHES,roles_hash=objhash(ROLES),teacher='seed-specific S03 PST checkpoint under CST encoder policy',cst_encoder_policy=CST_ENCODER_POLICY,cache_eval_gib=CACHE_EVAL_GIB,plateau_epochs=list(PLATEAU_EPOCHS),keep_cst_final_checkpoint=KEEP_CST_FINAL_CHECKPOINT,external_resnet='deferred')
    # MODE changes are expected; hash the runner with only its editable MODE line normalized.
    src=(ROOT/'run_reviewer_three_seeds.py').read_text(encoding='utf-8');import re
    design['source_hashes']['run_reviewer_three_seeds.py']=hashlib.sha256(re.sub(r"(?m)^MODE\s*=.*$","MODE = '<phase>'",src).encode()).hexdigest()
    manifest=OUT/'experiment_design.json'
    if manifest.exists():need(readj(manifest)==design,'Experiment design/environment/data changed. Use a new OUT or restore settings (MODE may change).')
    else:
        need(MODE!='test','No existing validation experiment');writej(manifest,design);writec(OUT/'dataset_manifest.csv',data_rows);writec(OUT/'dataset_image_counts.csv',counts);writej(OUT/'identity_roles.json',ROLES)
    lockpath=OUT/'selection_lock.json'
    if MODE=='test':
        need(lockpath.is_file(),'Run train_validate before test');lock=readj(lockpath);need(lock['design_hash']==objhash(design),'Selection lock design mismatch')
        for rel,h in lock['selected_artifact_hashes'].items():need(digest(OUT/rel)==h,'Locked validation artifact or checkpoint changed: '+rel)
        if (OUT/'reports'/'final_test'/'COMPLETE.json').is_file():print('[ALREADY COMPLETE] locked test results exist; no new test queries');return
        test_phase(lock);print('[TEST COMPLETE]',OUT,flush=True);return
    need(not lockpath.exists(),'Configuration already locked; use MODE=test, not retraining')
    ap=OUT/'stride8_equivalence_audit.json'
    if ap.exists():audit=readj(ap);need(audit['design_hash']==objhash(design) and audit['audit']['status'] in ('PASS','DISABLED'),'Previous audit not valid')
    else:
        audit=dict(design_hash=objhash(design),audit=preflight());writej(ap,audit)
    if MODE=='audit':print('[AUDIT COMPLETE]',ap);return
    pstrows=train_pst();ps=validation_reports(pstrows,'PST',PST_VARIANTS)
    print('[PST SELECTION LOCKED FOR CST]',{f:x['winner'] for f,x in ps.items()},flush=True)
    if any(x['winner']!='s8_mixstyle_gem_bn' for x in ps.values()):print('[NOTICE] Some folds selected a different encoder; CST encoder policy:',CST_ENCODER_POLICY,flush=True)
    cs=validation_reports(train_cst(ps),'CST',ALL_CST);selection_audit()
    # Lock all completed training and validation artifacts BEFORE opening test mode.
    hashes={};markers=list(OUT.glob('seed_*/**/reviewer_complete.json'))
    expected=len(SEEDS)*len(FOLDS)*(4*len(PST_VARIANTS)+3*len(ALL_CST))
    need(len(markers)==expected,'Training completeness failed')
    files=[*OUT.glob('reports/*/validation/*/temporal_validation_raw.csv'),*OUT.glob('reports/*/validation_selection.json')]
    for mark in markers:
        p=mark.parent/'best_checkpoint.pt';need(digest(p)==readj(mark)['checkpoint_sha256'],'Completed checkpoint changed')
        files.extend([p,mark,*mark.parent.glob('plateau_epoch_*.pt')])
    for p in sorted(files):hashes[p.relative_to(OUT).as_posix()]=digest(p)
    writej(lockpath,dict(status='LOCKED_BEFORE_NEW_TEST',design_hash=objhash(design),pst_selection=ps,cst_selection=cs,selected_artifact_hashes=hashes,n_training_runs=expected,outer_test_queries_evaluated=False))
    print('[VALIDATION COMPLETE] Set MODE = "test" only after reviewing the locked validation report. No outer-test queries evaluated.',OUT,flush=True)


if __name__=='__main__':main()

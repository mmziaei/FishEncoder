#!/usr/bin/env python3
"""Read-only reproduction of publication tables from archived evaluation records.

No model imports, training, inference, checkpoint loading, or selection changes.
Run from any directory. Writes only to a new directory supplied with --out.
"""
import argparse
import hashlib
import json
from pathlib import Path
import itertools
import shutil
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
SEEDS=(42,123,2026)
FOLDS=(1,2,3,4,5)
SESSIONS=('S03','S04','S05','S06','S07')
DAYS=dict(zip(SESSIONS,(0,29,59,101,122)))
ALL_PAIRS=tuple(itertools.combinations(SESSIONS,2))
MATCHED=tuple(p for p in ALL_PAIRS if p[0]!='S03')
ADOPTED='kd06_replay_mean_decay50'
REPLAY='fresh_replay'
RESTRICTED=('fresh_replay','kd_original','kd_decay','kd_reliable_decay',
            'kd_age_reliable_decay','kd_cross_session_decay','kd_low_strength_decay',
            'kd04_decay50',ADOPTED)
ENCODERS=('orig_gap','orig_gem_bn','s8_gap','s8_gap_bn','s8_gem_bn','s8_mixstyle_gem_bn',
          's8_fusion_gem_bn','fishencoder_full')
RESNET=('bot_resnet50_k4','bot_resnet50_k2','resnet50_s16_proto','resnet50_s8_matched')
METRICS=('image_rank1','image_mapr','mean_score_rank1')
FUSION=('rank1_single_query_individual_gallery','rank1_single_query_centroid_gallery',
        'rank1_five_query_individual_gallery','rank1_five_query_centroid_gallery')
TC=2.7764451051977987
def require(cond,msg):
    if not cond:
        raise ValueError(msg)
def load(root,rel):
    return pd.read_csv(root/'outputs'/rel,low_memory=False)
def verify(root):
    table=pd.read_csv(root/'reproducibility/collected_file_mapping.csv')
    for row in table.itertuples(index=False):
        file=root/row.repository_path
        require(file.is_file(),f'Missing collected evidence: {row.repository_path}')
        require(hashlib.sha256(file.read_bytes()).hexdigest()==row.sha256,
                f'Changed collected evidence: {row.repository_path}')
    return len(table)
def select(df,variant,pairs,scope,metrics=METRICS):
    x=df[df.variant==variant].copy()
    require(len(x)>0,f'No records for {variant}')
    require(set(x.gallery_scope)=={scope},f'Unexpected gallery scope for {variant}')
    keys=['seed','fold','source_session','query_session']
    expected={(s,f,a,b) for s in SEEDS for f in FOLDS for a,b in pairs}
    found=set(x[keys].itertuples(index=False,name=None))
    require(len(x)==len(expected) and found==expected,
            f'Missing or duplicate seed-fold-pair records for {variant}: {len(x)} expected {len(expected)}')
    require(np.isfinite(x[list(metrics)].to_numpy()).all(),f'Nonfinite metric: {variant}')
    require(((x[list(metrics)]>=0)&(x[list(metrics)]<=1)).all().all(),f'Metric outside [0,1]: {variant}')
    if 'image_map5' in x and 'image_mapr' in x:
        both=x.image_mapr.notna() & x.image_map5.notna()
        require(np.allclose(x.loc[both,'image_map5'],x.loc[both,'image_mapr'],atol=1e-10,rtol=0),f'mAP@5 / mAP@R mismatch: {variant}')
    sizes=x.fold.map({1:63,2:62,3:62,4:62,5:62})
    # Validation roles rotate: use the actual identity count, rather than assuming test fold sizes.
    if scope=='full_test':
        require((x.n_gallery_identities==311).all() and (x.n_query_identities==sizes).all(),
                f'Incorrect full-gallery counts for {variant}')
    elif scope=='validation':
        require(x.n_gallery_identities.isin([62,63]).all() and
                (x.n_gallery_identities==x.n_query_identities).all(),
                f'Incorrect validation-gallery counts for {variant}')
    x['horizon']=x.query_session.map(SESSIONS.index)-x.source_session.map(SESSIONS.index)
    x['elapsed_days']=x.query_session.map(DAYS)-x.source_session.map(DAYS)
    return x
def fold_metrics(x,metrics=METRICS):
    # First average the three seeds, per fold and source-query pair.
    return x.groupby(['variant','fold','source_session','query_session','horizon','elapsed_days'])[list(metrics)].mean().mul(100).reset_index()
def aggregate(x,keys,metrics=METRICS):
    # Inputs here must contain one value per fold for each reported unit.
    require(not x.duplicated(keys+['fold']).any(),'Duplicate fold aggregate')
    require((x.groupby(keys).size()==5).all(),'Missing fold aggregate')
    y=x.groupby(keys)[list(metrics)].agg(['mean','std'])
    y.columns=['_'.join(k) for k in y.columns]
    return y.reset_index()
def summarize(x,out,metrics=METRICS):
    out.mkdir(parents=True,exist_ok=True)
    x.to_csv(out/'raw_selected.csv',index=False)
    pair=fold_metrics(x,metrics)
    pair.to_csv(out/'fold_by_pair.csv',index=False)
    aggregate(pair,['variant','source_session','query_session','elapsed_days'],metrics).to_csv(out/'by_pair.csv',index=False)
    h=pair.groupby(['variant','fold','horizon'])[list(metrics)].mean().reset_index()
    h.to_csv(out/'fold_by_horizon.csv',index=False)
    aggregate(h,['variant','horizon'],metrics).to_csv(out/'by_horizon.csv',index=False)
    hb=h.groupby(['variant','fold'])[list(metrics)].mean().reset_index()
    ep=pair.groupby(['variant','fold'])[list(metrics)].mean().reset_index()
    for name,d in [('horizon_balanced',hb),('equal_pair',ep)]:
        d.to_csv(out/(name+'_by_fold.csv'),index=False)
        aggregate(d,['variant'],metrics).to_csv(out/(name+'.csv'),index=False)
    return pair,h,hb,ep
def contrasts(h,hb,ep,comparisons,metrics=METRICS):
    rows=[]
    for name,t in [('horizon',h),('horizon_balanced',hb),('equal_pair',ep)]:
        levels=sorted(t.horizon.unique()) if name=='horizon' else [None]
        for level in levels:
            u=t[t.horizon==level] if level is not None else t
            for a,b in comparisons:
                va=u[u.variant==a].set_index('fold')
                vb=u[u.variant==b].set_index('fold')
                require(set(va.index)==set(vb.index)==set(FOLDS),f'Unmatched folds: {a} versus {b}')
                for m in metrics:
                    diff=va[m]-vb[m];mean=diff.mean();sd=diff.std(ddof=1);half=TC*sd/np.sqrt(5)
                    rows.append(dict(scope=name,horizon=level,method=a,reference=b,metric=m,
                        delta_pp=mean,sd_pp=sd,ci95_low_pp=mean-half,ci95_high_pp=mean+half,
                        positive_folds=int((diff>0).sum()),negative_folds=int((diff<0).sum()),
                        **{f'fold_{i}_delta_pp':diff.loc[i] for i in FOLDS}))
    return pd.DataFrame(rows)
def anchor(checks,name,actual,expected,decimals=2):
    tol=0.5*10**(-decimals)+1e-8
    require(abs(actual-expected)<=tol,f'{name}: {actual} not consistent with {expected}')
    checks.append(dict(check=name,recalculated=float(actual),manuscript=expected,decimal_places=decimals,status='MATCH'))
def one(t,v,h=None,m='image_mapr_mean'):
    x=t[t.variant==v]
    if h is not None:x=x[x.horizon==h]
    require(len(x)==1,f'Nonunique result for {v}, {h}')
    return float(x[m].iloc[0])
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--out',type=Path,required=True,help='New directory, must not already exist')
    args=p.parse_args()
    root=args.root.resolve();out=args.out.resolve()
    require(not out.exists(),'Refusing to overwrite an existing output directory')
    require(out!=root and root not in out.parents or (root in out.parents and out.relative_to(root).parts[0] not in ('outputs','src','external','reproducibility','docs','data')), 'Refusing to write inside protected evidence or source directory')
    n=verify(root)
    out.mkdir(parents=True)
    checks=[]
    base='reviewer_three_seeds_parallel/reports/final_test/'
    s8='study8_cst_refinement_test_v1/reports/'
    enc='encoder_selection_three_seeds_v2/reports/'
    ext='external_reid_three_seeds_v1/reports/comparison/'
    pst=select(load(root,base+'pst_raw.csv'),'selected_pst',ALL_PAIRS,'full_test')
    controls=load(root,base+'cst_matched_raw.csv')
    native=load(root,s8+'common_runtime_raw.csv')
    matched=pd.concat([select(controls,v,MATCHED,'full_test') for v in ('pst_matched','fresh_only','joint_all')]
                     +[select(native,v,MATCHED,'full_test') for v in (REPLAY,ADOPTED)],ignore_index=True)
    pp,ph,phb,pep=summarize(pst,out/'04_pst_temporal_performance')
    pair_means=aggregate(pp,['variant','source_session','query_session','elapsed_days'])
    trends=[]
    for m in METRICS:
        x=pair_means.elapsed_days.to_numpy();y=pair_means[m+'_mean'].to_numpy()
        slopes=[(y[j]-y[i])/(x[j]-x[i]) for i,j in itertools.combinations(range(len(x)),2) if x[j]!=x[i]]
        trends.append(dict(metric=m,spearman_rho=pd.Series(x).rank().corr(pd.Series(y).rank()),
                          theil_sen_pp_per_30_days=np.median(slopes)*30,ols_r_squared=np.corrcoef(x,y)[0,1]**2))
    pd.DataFrame(trends).to_csv(out/'04_pst_temporal_performance'/'temporal_trend.csv',index=False)
    ps=aggregate(ph,['variant','horizon'])
    for h,v in enumerate([96.67,86.22,60.82,42.72],1):
        anchor(checks,f'PST H{h} mAP@5',one(ps,'selected_pst',h),v)
    cp,ch,chb,cep=summarize(matched,out/'07_matched_pst_cst')
    co=contrasts(ch,chb,cep,[(ADOPTED,'pst_matched'),(ADOPTED,REPLAY),(REPLAY,'pst_matched'),
                             ('joint_all','pst_matched'),('fresh_only','pst_matched')])
    co.to_csv(out/'07_matched_pst_cst'/'paired_contrasts.csv',index=False)
    cs=aggregate(ch,['variant','horizon']);cb=aggregate(chb,['variant'])
    for v,hb,long in [('pst_matched',81.94,65.00),('fresh_only',79.69,62.06),('joint_all',86.08,72.16),(REPLAY,87.54,73.94),(ADOPTED,87.84,74.74)]:
        anchor(checks,f'{v} HB',one(cb,v),hb);anchor(checks,f'{v} 93 days',one(cs,v,3),long)
    gains=[]
    for h in (1,2,3):
        a,b=one(cs,ADOPTED,h),one(cs,'pst_matched',h)
        gains.append(dict(horizon=h,pst_map5=b,cst_map5=a,gain_pp=a-b,relative_deficit_reduction_percent=100*(a-b)/(100-b)))
    pd.DataFrame(gains).to_csv(out/'07_matched_pst_cst'/'relative_deficit_reduction.csv',index=False)
    # Strict validation-only selection; never use the test records to select configurations.
    val=load(root,s8+'validation/raw.csv')
    vx=pd.concat([select(val,v,MATCHED,'validation') for v in RESTRICTED])
    _,vh,vhb,vep=summarize(vx,out/'06_cst_validation')
    vs=aggregate(vep,['variant']).sort_values('image_mapr_mean',ascending=False)
    vs.to_csv(out/'06_cst_validation'/'restricted_validation_ranking.csv',index=False)
    require(vs.iloc[0].variant==ADOPTED,'Archived restricted validation ranking is inconsistent with adopted configuration')
    anchor(checks,'CST restricted EP validation',one(vs,ADOPTED),94.663,3)
    anchor(checks,'CST restricted HB validation',one(aggregate(vhb,['variant']),ADOPTED),91.820,3)
    # Preserve the full selection history in outputs; the reporting filter is not a new experiment.
    fusion=select(native,ADOPTED,MATCHED,'full_test',FUSION)
    _,fh,fb,_=summarize(fusion,out/'08_query_gallery_fusion',FUSION)
    diff=fh.copy()
    diff['fusion_gain_pp']=diff[FUSION[3]]-diff[FUSION[1]]
    diff.to_csv(out/'08_query_gallery_fusion'/'fixed_centroid_fusion_gain_by_fold_horizon.csv',index=False)
    fusion_hb=(fb[FUSION[3]]-fb[FUSION[1]]).mean()
    anchor(checks,'Five-frame fusion gain HB',fusion_hb,1.78)
    for phase in ('validation','test'):
        x=load(root,enc+phase+'/raw.csv')
        scope='validation' if phase=='validation' else 'full_test'
        x=x[(x.source_session!=x.query_session)&(x.gallery_scope==scope)]
        x=pd.concat([select(x,v,ALL_PAIRS,scope) for v in ENCODERS])
        _,eh,ehb,eep=summarize(x,out/'01_encoder_ablation'/phase)
        pairs=[('s8_gap','orig_gap'),('s8_gap_bn','s8_gap'),('s8_gem_bn','s8_gap_bn'),
               ('s8_gem_bn','orig_gem_bn'),('s8_mixstyle_gem_bn','s8_gem_bn')]
        contrasts(eh,ehb,eep,pairs).to_csv(out/'01_encoder_ablation'/phase/'paired_component_contrasts.csv',index=False)
        em=aggregate(eep,['variant'])
        targets=([20.21,62.46,43.26,52.10,82.12,86.08] if phase=='validation' else [12.28,53.79,31.20,41.53,75.24,80.97])
        for v,target in zip(ENCODERS,targets):anchor(checks,f'encoder {phase} {v}',one(em,v),target)
    # External comparisons retain their own reevaluated FishEncoder PST reference.
    ex=load(root,ext+'raw_with_references.csv')
    external_metrics=('image_rank1','image_map5','mean_score_rank1')
    both=ex.image_mapr.notna()
    require(np.allclose(ex.loc[both,'image_mapr'],ex.loc[both,'image_map5'],atol=1e-10,rtol=0),'External mAP alias mismatch')
    for regime,variants,pairs in [('pst',RESNET+('fishencoder_pst',),ALL_PAIRS),
                                  ('replay',RESNET+('fishencoder_replay','fishencoder_replay_restricted_kd'),MATCHED)]:
        x=pd.concat([select(ex[ex.regime==regime],v,pairs,'full_test',external_metrics) for v in variants])
        _,eh,ehb,eep=summarize(x,out/'10_external_baselines'/regime,external_metrics)
        ref='fishencoder_pst' if regime=='pst' else 'fishencoder_replay'
        contrasts(eh,ehb,eep,[(ref,v) for v in RESNET],external_metrics).to_csv(out/'10_external_baselines'/regime/'paired_contrasts.csv',index=False)
        em=aggregate(eh,['variant','horizon'],external_metrics)
        values=(10.01,21.67,42.78) if regime=='pst' else (34.85,43.05,73.94)
        for v,target in zip(('bot_resnet50_k4','resnet50_s8_matched',ref),values):
            anchor(checks,f'external {regime} longest {v}',one(em,v,4 if regime=='pst' else 3,m='image_map5_mean'),target)
    # Other publication evidence: preserve the recorded results, not a reconstruction from manuscript numbers.
    copies={
      '02_training_diagnostics':('encoder_selection_three_seeds_v2/reports/checkpoint_selection_audit.csv',
          'encoder_selection_three_seeds_v2/reports/checkpoint_selection_by_variant.csv',
          'reviewer_three_seeds_parallel/reports/checkpoint_selection_audit.csv'),
      '05_computational_efficiency':('locked_s8_efficiency/model_complexity.json','locked_s8_efficiency/inference_latency.csv','locked_s8_efficiency/gallery_search_latency.csv'),
      '09_checkpoint_sensitivity':('r5_m2_plateau_sensitivity_s03/reports/checkpoint_type_summary.csv',
          'r5_m2_plateau_sensitivity_s03/reports/plateau_spread_summary.csv','r5_m2_plateau_sensitivity_s03/reports/paired_contrasts.csv',
          'r5_m2_plateau_sensitivity_s03/reports/all_temporal_epochs.csv'),
      '11_roi_statistics':('revision_R5_M3_roi_statistics/run_20261205_223534_687372/Table_R5_M3_session_statistics.csv',
          'revision_R5_M3_roi_statistics/run_20261205_223534_687372/Table_R2_5_stored_ROI_dimensions.csv',
          'revision_R5_M3_roi_statistics/run_20261205_223534_687372/Fig_R5_M3_roi_session_statistics.png'),
      '12_identity_margins_PROVISIONAL':('revision_P08_study8_replay_restricted_margins_v9/PROVISIONAL_REVIEW_REQUIRED/Fig6_stage_statistics.csv',
          'revision_P08_study8_replay_restricted_margins_v9/PROVISIONAL_REVIEW_REQUIRED/Fig6_matched_stepwise_identity_margins.png',
          'revision_P08_study8_replay_restricted_margins_v9/PROVISIONAL_REVIEW_REQUIRED/error_gallery_roles_all_six_pairs.csv',
          'revision_P08_study8_replay_restricted_margins_v9/PROVISIONAL_REVIEW_REQUIRED/DO_NOT_USE_IN_MANUSCRIPT_YET.txt',
          'revision_P08_study8_replay_restricted_margins_v9/archive_drift_by_pair.csv',
          'revision_P08_study8_replay_restricted_margins_v9/archive_review_required.csv',
          'revision_P08_study8_replay_restricted_margins_v9/metric_reproduction_audit.csv')
    }
    for folder,paths in copies.items():
        target=out/folder;target.mkdir(exist_ok=True)
        for rel in paths:
            src=root/'outputs'/rel
            name=src.name
            if (target/name).exists():name=rel.split('/')[0]+'_'+name
            shutil.copyfile(src,target/name)
    histories=[]
    for path in sorted((root/'outputs'/'study8_cst_refinement_v1'/'runs').glob(f'seed_*/{ADOPTED}/fold_*/S*/training_history.csv')):
        x=pd.read_csv(path)
        histories.append(dict(run=str(path.relative_to(root)),epoch_training_min=x.epoch_time_sec.sum()/60,
                              mean_epoch_sec=x.epoch_time_sec.mean(),peak_allocated_gib=x.peak_memory_mb.max()/1024))
    require(len(histories)==45,'Expected 45 adopted CST training histories')
    times=pd.DataFrame(histories)
    times.to_csv(out/'05_computational_efficiency'/'cst_training_cost_by_run.csv',index=False)
    times.iloc[:,1:].agg(['mean','std']).to_csv(out/'05_computational_efficiency'/'cst_training_cost_summary.csv')
    anchor(checks,'CST update cost minutes',times.epoch_training_min.mean(),31.76)
    # S3 requires its original single-seed six-way result archive. Do not substitute newer test data.
    for folder,msg in [('03_historical_cst_ablation','Original single-seed six-way result files were not in the supplied evidence; see reproducibility/OPEN_ITEMS.md.'),
                       ('13_retrieval_examples','Original final seven-row composite and selection manifest not supplied. The archived V9/compact examples retain their provisional status. See reproducibility/OPEN_ITEMS.md.')]:
        (out/folder).mkdir();(out/folder/'README.md').write_text(msg+'\n',encoding='utf-8')
    pd.DataFrame(checks).to_csv(out/'numerical_anchor_checks.csv',index=False)
    (out/'REPORT_COMPLETE.json').write_text(json.dumps({'verified_collected_files':n,'anchor_checks':len(checks),
        'status':'REPRODUCED_AVAILABLE_TABLES_WITH_OPEN_ITEMS','training_performed':False,
        'adopted_cst':ADOPTED,'original_selection_record_modified':False,
        'provisional_diagnostics_retained':True},indent=2)+'\n',encoding='utf-8')
    print(f'Verified {n} collected files; {len(checks)} numerical anchors matched. Reports: {out}')
if __name__=='__main__':main()

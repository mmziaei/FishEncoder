"""Pure-Python reporting; folds (not pairs/seeds) are the uncertainty unit."""
import csv,json,math,statistics as st
from collections import defaultdict
from pathlib import Path
METRICS=('image_rank1','image_mapr','mean_score_rank1')
SESSIONS=('S03','S04','S05','S06','S07')
DAYS=dict(zip(SESSIONS,(0,29,59,101,122)))


def need(ok,msg):
    if not ok:raise RuntimeError(msg)


def writej(path,obj):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(obj,indent=2,sort_keys=True,default=str,allow_nan=False),encoding='utf-8');t.replace(p)


def readj(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def writec(path,rows):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    if not rows:return
    t=p.with_suffix(p.suffix+'.tmp')
    with t.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
    t.replace(p)


def readc(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def pairs(study):
    return {(s,t) for s in (SESSIONS[:4] if study=='PST' else SESSIONS[1:4]) for t in SESSIONS[SESSIONS.index(s)+1:]}


def mean_rows(rr):return {k:100*st.mean(float(r[k]) for r in rr) for k in METRICS}


def fold_scores(rows,study,seeds,folds,variants):
    g=defaultdict(list);out=[];exp=pairs(study)
    for r in rows:g[r['variant'],int(r['seed']),int(r['fold'])].append(r)
    need(set(g)=={(v,s,f) for v in variants for s in seeds for f in folds},'Missing/unexpected variant/seed/fold combinations')
    for v in variants:
        for s in seeds:
            for f in folds:
                rr=g[v,s,f];need(len(rr)==len(exp) and {(r['source_session'],r['query_session']) for r in rr}==exp,f'Missing/duplicate pairs {v}/{s}/{f}')
                out.append(dict(variant=v,seed=s,fold=f,n_pairs=len(exp),**mean_rows(rr)))
    return out


def aggregate_folds(ff,seeds,folds,variants):
    return [dict(variant=v,fold=f,n_seeds=len(seeds),**{k:st.mean(r[k] for r in ff if r['variant']==v and r['fold']==f) for k in METRICS}) for v in variants for f in folds]


def select(ff,folds,candidates):
    out={}
    for f in folds:
        rr=[r for r in ff if r['fold']==f and r['variant'] in candidates];need(len(rr)==len(candidates),'Missing candidate for fold')
        # Predeclared exact-tie policy: earlier (simpler) candidate wins.
        best=max(r['image_mapr'] for r in rr)
        winner=next(v for v in candidates if any(r['variant']==v and abs(r['image_mapr']-best)<=1e-12 for r in rr))
        out[str(f)]={'winner':winner,'validation_map5_percent':best,'scores':{r['variant']:r['image_mapr'] for r in rr}}
    return out


def ci(values):
    xs=list(values);n=len(xs);m=st.mean(xs);sd=st.stdev(xs) if n>1 else None
    t={2:12.706204736,3:4.30265273,4:3.182446305,5:2.776445105}.get(n)
    half=t*sd/math.sqrt(n) if t is not None else None
    return dict(n_folds=n,mean_delta_pp=m,sd_pp=sd,nominal_95ci_low_pp=m-half if half is not None else None,nominal_95ci_high_pp=m+half if half is not None else None,positive_folds=sum(x>0 for x in xs))


def summarize(rows,study,seeds,folds,variants,folder,labels=None):
    folder=Path(folder);labels=labels or {};ff=fold_scores(rows,study,seeds,folds,variants);agg=aggregate_folds(ff,seeds,folds,variants)
    writec(folder/'by_seed_fold_percent.csv',ff);writec(folder/'by_fold_percent.csv',agg)
    writec(folder/'by_seed_percent.csv',[dict(variant=v,seed=seed,**{k:st.mean(r[k] for r in ff if r['variant']==v and r['seed']==seed) for k in METRICS}) for v in variants for seed in seeds])
    ranks=[];summ=[]
    for f in folds:
        rr=[r for r in agg if r['fold']==f]
        for r in rr:
            z=dict(r)
            for k in METRICS:
                vals=[x[k] for x in rr];v=r[k];z[k+'_rank']=1+sum(x>v+1e-12 for x in vals)+(sum(abs(x-v)<=1e-12 for x in vals)-1)/2;z[k+'_win']=int(abs(v-max(vals))<=1e-12)
            ranks.append(z)
    writec(folder/'fold_rankings.csv',ranks)
    for v in variants:
        rr=[r for r in ranks if r['variant']==v];z=dict(variant=v,label=labels.get(v,v),n_seeds=len(seeds),n_folds=len(folds))
        for k in METRICS:
            xs=[r[k] for r in rr];z[k+'_mean_percent']=st.mean(xs);z[k+'_sd_pp']=st.stdev(xs) if len(xs)>1 else None;z[k+'_mean_rank']=st.mean(r[k+'_rank'] for r in rr);z[k+'_fold_wins']=sum(r[k+'_win'] for r in rr)
        summ.append(z)
    writec(folder/'summary.csv',summ)
    best={k:max(r[k+'_mean_percent'] for r in summ) for k in METRICS}
    flags={'sequential_only':('Yes','No','No'),'sequential_replay':('Yes','Yes','No'),'sequential_distillation':('Yes','No','Yes'),'full_cst':('Yes','Yes','Yes'),'fresh_replay':('No','Yes','No'),'fresh_replay_distillation':('No','Yes','Yes'),'fresh_only':('No','No','No'),'joint_all':('No','All labelled','No')}
    with_flags=study=='CST' and all(v in flags for v in variants)
    headers=['Configuration']+(['Sequential init.','Replay','Emb. distill.'] if with_flags else [])+['Image Rank-1 (%)','mAP@5 (%)','Mean-score Rank-1 (%)']
    md=['| '+' | '.join(headers)+' |','|'+('|'.join(['---']*(len(headers)-3)+['---:']*3))+'|'];tex=[r'\begin{tabular}{l'+('ccc' if with_flags else '')+'rrr}',r'\toprule',' & '.join(h.replace('%',r'\%') for h in headers)+r' \\',r'\midrule'];paper=[]
    for r in summ:
        m=[];t=[];p=[]
        for k in METRICS:
            a=r[k+'_mean_percent'];sd=r[k+'_sd_pp'];v=f'{a:.2f}' if sd is None else f'{a:.2f} ± {sd:.2f}';lt=f'{a:.2f}' if sd is None else rf'{a:.2f} \pm {sd:.2f}';win=abs(a-best[k])<=1e-12
            p.append(v);m.append('**'+v+'**' if win else v);t.append('$'+(r'\mathbf{'+lt+'}' if win else lt)+'$')
        prefix=[r['label']]+(list(flags[r['variant']]) if with_flags else [])
        md.append('| '+' | '.join(prefix+m)+' |');tex.append(' & '.join([x.replace('_',r'\_') for x in prefix]+t)+r' \\');paper.append(dict(zip(headers,prefix+p)))
    tex.extend([r'\bottomrule',r'\end{tabular}']);writec(folder/'paper_table.csv',paper);(folder/'paper_table.md').write_text('\n'.join(md)+'\n',encoding='utf-8');(folder/'paper_table.tex').write_text('\n'.join(tex)+'\n',encoding='utf-8');print('\n'+'\n'.join(md),flush=True)
    # Exact-pair and gap summaries, equally weighted across seed/fold.
    gg=defaultdict(list)
    for r in rows:gg[r['variant'],r['source_session'],r['query_session']].append(r)
    pp=[]
    for (v,s,t),rr in sorted(gg.items()):
        z=dict(variant=v,source_session=s,query_session=t,elapsed_days=DAYS[t]-DAYS[s],horizon=SESSIONS.index(t)-SESSIONS.index(s),n_evaluations=len(rr),**mean_rows(rr));pp.append(z)
    writec(folder/'by_pair_percent.csv',pp)
    hh=defaultdict(list)
    for r in rows:hh[r['variant'],SESSIONS.index(r['query_session'])-SESSIONS.index(r['source_session'])].append(r)
    writec(folder/'by_horizon_percent.csv',[dict(variant=v,horizon=h,n_evaluations=len(rr),**mean_rows(rr)) for (v,h),rr in sorted(hh.items())])
    # Paired contrasts, seed-averaged within each fold. Nominal CI: overlapping CV training sets.
    contrasts=[];details=[];seed_deltas=[];horizon_deltas=[]
    for left,right in [('fresh_replay_distillation','fresh_replay'),('full_cst','sequential_replay'),('sequential_distillation','sequential_only'),('fresh_replay','fresh_only'),('joint_all','fresh_only'),('fresh_replay_distillation','pst_matched'),('selected_cst','pst_matched'),('fresh_replay','pst_matched'),('joint_all','pst_matched'),('fresh_only','pst_matched')]:
        if left not in variants or right not in variants:continue
        for k in METRICS:
            delta=[]
            for f in folds:
                a=next(r[k] for r in agg if r['variant']==left and r['fold']==f);b=next(r[k] for r in agg if r['variant']==right and r['fold']==f);delta.append(a-b);details.append(dict(left=left,right=right,metric=k,fold=f,delta_pp=a-b))
            contrasts.append(dict(left=left,right=right,metric=k,**ci(delta)))
            for seed in seeds:
                xs=[next(r[k] for r in ff if r['variant']==left and r['fold']==f and r['seed']==seed)-next(r[k] for r in ff if r['variant']==right and r['fold']==f and r['seed']==seed) for f in folds]
                seed_deltas.append(dict(left=left,right=right,metric=k,seed=seed,**ci(xs)))
            for h in sorted({SESSIONS.index(t)-SESSIONS.index(s) for s,t in pairs(study)}):
                xs=[]
                for f in folds:
                    a=[float(r[k]) for r in rows if r['variant']==left and int(r['fold'])==f and SESSIONS.index(r['query_session'])-SESSIONS.index(r['source_session'])==h]
                    b=[float(r[k]) for r in rows if r['variant']==right and int(r['fold'])==f and SESSIONS.index(r['query_session'])-SESSIONS.index(r['source_session'])==h]
                    xs.append(100*(st.mean(a)-st.mean(b)))
                horizon_deltas.append(dict(left=left,right=right,metric=k,horizon=h,**ci(xs)))
    writec(folder/'paired_differences_by_fold.csv',details);writec(folder/'paired_contrasts.csv',contrasts);writec(folder/'paired_contrasts_by_seed.csv',seed_deltas);writec(folder/'paired_contrasts_by_horizon.csv',horizon_deltas)
    writej(folder/'report_definition.json',dict(aggregation='equal mean of forward pairs within seed/fold; equal mean of three seeds within fold; sample SD of five fold means',ci='nominal fold-paired Student t interval after averaging seeds and pairs; training folds overlap; not an independence claim',elapsed_days=DAYS,primary_metric='image_mapr (equals mAP@5 with five gallery shots)',rank_ties='midrank; wins include ties'))
    return agg

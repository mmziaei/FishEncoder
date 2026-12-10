#!/usr/bin/env python3
"""Read-only reviewer control. Run with the final repository's Python environment.
Three existing models: dorsal-flank OBB, eye detector, and FishEncoder.
Version 5: native Study 8 CST checkpoint loader and integrated live preview.
Use --help. No detector/encoder retraining; existing results are not overwritten.
"""
from __future__ import annotations
import argparse, hashlib, importlib, json, math, os, sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

KNOWN = {'2411452','2410994','2643125','2643109','2411772'}
SESSIONS = ('S03','S04','S05','S06')
VIDEO_EXT = {'.mp4','.avi','.mov','.mkv','.mts','.m4v','.wmv','.mpg','.mpeg'}
IMAGE_EXT = {'.png','.jpg','.jpeg','.bmp','.tif','.tiff','.webp'}


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def save_json(path, obj):
    path.write_text(json.dumps(obj,indent=2,default=str,allow_nan=False),encoding='utf-8')


def new_output(path):
    path=Path(path).expanduser().resolve()
    path.mkdir(parents=True,exist_ok=False)
    return path


def videos(root):
    root=Path(root).expanduser().resolve()
    if not root.is_dir(): raise FileNotFoundError(root)
    found=sorted(p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in VIDEO_EXT)
    if not found: raise ValueError(f'No input videos in {root}')
    return [(p.relative_to(root).as_posix(),p) for p in found]


def open_video(path):
    cap=cv2.VideoCapture(str(path)); fps=cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or not np.isfinite(fps) or fps<=0:
        cap.release(); raise RuntimeError(f'Cannot decode video or invalid FPS: {path}')
    return cap,fps


def detector(a):
    from ultralytics import YOLO
    m=YOLO(str(a.obb_model))
    if m.task!='obb': raise ValueError('Expected an OBB detector checkpoint')
    if a.obb_class is not None and a.obb_class not in m.names: raise ValueError(f'OBB class {a.obb_class} not found: {m.names}')
    if a.obb_class is None and len(m.names)!=1: raise ValueError(f'Multiclass OBB detector {m.names}: specify --obb-class')
    return m


def detections(model,frame,a):
    pred=model.predict(frame,conf=a.det_conf,iou=a.det_iou,imgsz=a.imgsz,device=a.det_device,classes=None if a.obb_class is None else [a.obb_class],verbose=False)[0]
    obb=pred.obb
    if obb is None: raise RuntimeError('Model returned no OBB field')
    polys=obb.xyxyxyxy.cpu().numpy(); scores=obb.conf.cpu().numpy(); classes=obb.cls.cpu().numpy().astype(int)
    return [(p.astype(np.float32),float(c),int(k)) for p,c,k in zip(polys,scores,classes)]


def geometry(poly):
    # Use the long EDGE, not Ultralytics angle conventions or corner index.
    edges=np.roll(poly,-1,axis=0)-poly; lengths=np.linalg.norm(edges,axis=1)
    i=int(np.argmax(lengths)); w=float(lengths[i]); h=float(lengths[(i+1)%4]); c=poly.mean(axis=0)
    if min(w,h)<1: raise ValueError('Degenerate box')
    u=edges[i]/w
    if u[0]<0 or (abs(u[0])<1e-8 and u[1]<0): u=-u
    v=np.array([-u[1],u[0]],np.float32)
    return c,u,v,w,h,float(np.degrees(np.arctan2(u[1],u[0])))


def warp(frame,g):
    c,u,v,w,h,_=g
    # Rectify only the dorsal ROI. Never include the eye or head in re-ID.
    x0,x1,y0,y1=(-.5,.5,-.5,.5)
    corners=np.array([c+x0*w*u+y0*h*v,c+x1*w*u+y0*h*v,c+x1*w*u+y1*h*v,c+x0*w*u+y1*h*v],np.float32)
    W,H=max(2,round(w)),max(2,round(h))
    dst=np.array([[0,0],[W-1,0],[W-1,H-1],[0,H-1]],np.float32)
    M=cv2.getPerspectiveTransform(corners,dst)
    return cv2.warpPerspective(frame,M,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)


def inside(poly,frame):
    h,w=frame.shape[:2]
    return bool(np.all(poly[:,0]>=0) and np.all(poly[:,0]<=w-1) and np.all(poly[:,1]>=0) and np.all(poly[:,1]<=h-1))


def eye_detector(a):
    from ultralytics import YOLO
    model=YOLO(str(a.eye_model))
    if model.task not in ('detect','obb','segment'):
        raise ValueError(f'Unsupported eye model task: {model.task}')
    if a.eye_class is not None and a.eye_class not in model.names:
        raise ValueError(f'Eye class {a.eye_class} not found: {model.names}')
    if a.eye_class is None and len(model.names)!=1:
        raise ValueError(f'Multiclass eye model {model.names}: specify --eye-class')
    print(f'Eye detector classes: {model.names}',flush=True)
    return model


def detect_eyes(model,frame,a):
    pred=model.predict(frame,conf=a.eye_conf,iou=a.eye_iou,imgsz=a.eye_imgsz,
                       device=a.det_device,classes=None if a.eye_class is None else [a.eye_class],verbose=False)[0]
    if pred.obb is not None:
        obj=pred.obb; centers=obj.xywhr[:,:2].cpu().numpy(); boxes=obj.xyxy.cpu().numpy()
    elif pred.boxes is not None:
        obj=pred.boxes; boxes=obj.xyxy.cpu().numpy(); centers=(boxes[:,:2]+boxes[:,2:])/2
    else: raise RuntimeError('Eye model did not return detection boxes')
    return [dict(index=i+1,center=c.astype(np.float32),bbox=b.tolist(),confidence=float(conf),cls=int(cls))
            for i,(c,b,conf,cls) in enumerate(zip(centers,boxes,obj.conf.cpu().numpy(),obj.cls.cpu().numpy()))]


def associate_eyes(geometries,eyes,a):
    """Unique eye/ROI association in normalized local OBB coordinates.

    Long axis u points towards screen right, v towards its lower side.
    An eye can be just OUTSIDE the flank box. Accept only if both ROI and
    eye have exactly one compatible partner, regardless of confidence/re-ID.
    """
    candidates=[]; eye_usage=Counter()
    for g in geometries:
        matches=[]
        if g is not None:
            c,u,v,w,h,_=g
            for e in eyes:
                delta=e['center']-c; x=float(delta@u/w); y=float(delta@v/h)
                if a.eye_min_long<=abs(x)<=a.eye_max_long and a.eye_min_cross<=y<=a.eye_max_cross:
                    matches.append((e,x,y)); eye_usage[e['index']]+=1
        candidates.append(matches)
    results=[]
    for matches in candidates:
        if not matches: results.append(('no_eye',None,None,None,0)); continue
        if len(matches)!=1 or eye_usage[matches[0][0]['index']]!=1:
            results.append(('ambiguous_eye',None,None,None,len(matches))); continue
        e,x,y=matches[0]
        results.append(('left' if x<0 else 'right',e,x,y,1))
    return results,eye_usage


def load_native_cst(a, out):
    """Use exactly the original reviewer runner's CST constructor and native eval API.

    This is inference only: no training entry point, pretrained download, loose
    state-dict matching, or replacement model is used. Study 8 used FAST_S8=True.
    Only load trusted checkpoints produced by your own research pipeline.
    """
    import torch
    device=torch.device(a.reid_device or ('cuda:0' if torch.cuda.is_available() else 'cpu'))
    if device.type=='cuda' and device.index is None:
        device=torch.device('cuda:0')
    repo=Path(a.repo_root).expanduser().resolve()
    runner=repo/'run_reviewer_three_seeds.py'
    if not runner.is_file():
        raise FileNotFoundError(f'Native reviewer runner not found: {runner}. '
                                'Set --repo-root to the original training repository.')
    for p in (repo,repo/'src'):
        sys.path.insert(0,str(p))
    os.environ.setdefault('MPLBACKEND','Agg')
    try:
        R=importlib.import_module('run_reviewer_three_seeds')
        if Path(R.__file__).resolve()!=runner.resolve():
            raise ImportError(f'Unexpected runner location: {R.__file__}; expected {runner}')
        R.ROOT=repo
        R.OUT=out
        R.DATA_ROOT=Path(a.gallery_root).resolve()
        R.DEVICE=str(device)
        R.FAST_S8=True
        R.EVAL_WORKERS=0
        R.CACHE_EVAL_GIB=0.0
        R.init_modules()
    except ImportError as exc:
        raise ImportError(f'Cannot initialize native CST sources in {repo}: {exc}. '
                          'Restore the original reviewer source files and use the original CUDA environment; '
                          'do not create a replacement src.cst_training module.') from exc
    device=R.DEVICE_OBJ
    checkpoint=Path(a.reid_model).resolve()
    # Use the checkpoint's own architecture configuration and classifier mapping.
    try:
        ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
    except TypeError:
        ck=torch.load(checkpoint,map_location='cpu')
    if not isinstance(ck,dict):
        raise ValueError('Expected a native checkpoint dictionary')
    mapping=ck.get('train_identity_to_label')
    if not isinstance(mapping,dict) or not mapping:
        raise ValueError('Checkpoint lacks native train_identity_to_label; no guessed classifier dimensions')
    mapping={str(k):v for k,v in mapping.items()}
    if set(mapping.values())!=set(range(len(mapping))):
        raise ValueError('Checkpoint training label mapping must be contiguous')
    config=ck.get('config')
    if a.config:
        explicit=json.loads(Path(a.config).read_text())
        if not isinstance(explicit,dict):
            raise ValueError('--config must be a native JSON object')
        if isinstance(config,dict):
            # Never override the saved training configuration. JSON normalizes
            # lists/tuples, so equivalent archived values are accepted.
            for k in config.keys() & explicit.keys():
                if json.dumps(config[k],sort_keys=True,default=str)!=json.dumps(explicit[k],sort_keys=True,default=str):
                    raise ValueError(f'Config/checkpoint mismatch: {k}')
            config={**explicit,**config}
        else:
            config=explicit
    if not isinstance(config,dict):
        raise ValueError('Need exact training config JSON via --config')
    # Match the archived reconstruction rather than silently dropping keys.
    original_cfg=R.cfg_from(R.CST.Config,config)
    if original_cfg.encoder_variant!='s8_mixstyle_gem_bn':
        raise ValueError(f'Wrong encoder: {original_cfg.encoder_variant}')
    if original_cfg.emb_dim!=512 or original_cfg.img_size!=128:
        raise ValueError(f'Unexpected native dimensions: emb={original_cfg.emb_dim}, img={original_cfg.img_size}')
    if 'model' not in ck:
        raise ValueError('Native checkpoint missing model state dictionary')
    # Study 8's native loader does this same strict construction and loading.
    model=R.architecture(original_cfg.encoder_variant,len(mapping),original_cfg.emb_dim,
                         False,'CST',R.FAST_S8)
    model.load_state_dict(ck['model'],strict=True)
    model=model.to(device).eval()
    cfg=R.cfg_from(R.CST.Config,config,data_root=str(R.DATA_ROOT),
                   batch_size=a.batch_size,num_workers_eval=0)
    # Preserve the native metadata used in the audit; release the large CPU state.
    payload={k:ck.get(k) for k in ('fold','epoch','adaptation_session','train_identities',
                                 'test_identities','validation_identities','test_ids','val_ids','val_identities')
             if k in ck}
    del ck
    save_json(out/'native_checkpoint_info.json',{
        'path':str(checkpoint),'runner':str(runner),'cst_module':str(R.CST.__file__),
        'baseline_module':str(R.BASE.__file__),'fast_s8':True,'strict_state_dict':True,
        'seed':config.get('seed'),'fold':payload.get('fold'),'stage':payload.get('adaptation_session'),
        'epoch':payload.get('epoch'),'train_classes':len(mapping),'encoder':cfg.encoder_variant,
        'embedding_dim':cfg.emb_dim,'img_size':cfg.img_size,'amp':cfg.amp,
        'original_batch_size':original_cfg.batch_size,'control_batch_size':cfg.batch_size,
        'device':str(device),'checkpoint_config':config})
    print(f'[SUCCESS] Native CST checkpoint loaded: seed={config.get("seed")}, '
          f'fold={payload.get("fold")}, stage={payload.get("adaptation_session")}, '
          f'epoch={payload.get("epoch")}, device={device}',flush=True)
    return model,cfg,R.BASE,device,mapping,payload


class ReID:
    def __init__(self,a,out):
        import torch
        from torch.utils.data import DataLoader
        self.torch=torch
        self.model,self.cfg,self.b,self.device,mapping,payload=load_native_cst(a,out)
        test_ids=payload.get('test_identities',payload.get('test_ids',[])) or []
        val_ids=payload.get('val_identities',payload.get('validation_identities',payload.get('val_ids',[]))) or []
        role_rows=[{'identity':i,'role':'train' if i in mapping else 'test' if i in set(map(str,test_ids)) else 'validation' if i in set(map(str,val_ids)) else 'unknown'} for i in sorted(KNOWN)]
        pd.DataFrame(role_rows).to_csv(out/'known_id_checkpoint_roles.csv',index=False)
        save_json(out/'effective_reid_config.json',vars(self.cfg))
        records=[]; meta=[]; seen={}; all_ids=set(); root=Path(self.cfg.data_root)
        self.transform=None
        print(f"[GALLERY] Scanning {', '.join(a.gallery_sessions)}; splits: {', '.join(a.gallery_splits)}",flush=True)
        for session in a.gallery_sessions:
            for split in a.gallery_splits:
                folder=root/session/split
                if not folder.is_dir(): raise FileNotFoundError(folder)
                identities=sorted(p.name for p in folder.iterdir() if p.is_dir() and any(f.is_file() and f.suffix.lower() in IMAGE_EXT for f in p.iterdir()))
                if not identities: raise ValueError(f'Empty gallery split {folder}')
                # Native loader determines exact transform and file ordering.
                loader=self.b.make_eval_loader(self.cfg,session,split,identities,max_images_per_identity=None)
                if self.transform is None: self.transform=loader.dataset.transform
                for r in loader.dataset.records:
                    h=digest(r.path); ident=str(r.identity); all_ids.add(ident)
                    if h in seen and seen[h]!=ident: raise ValueError(f'Identical gallery bytes under different identities: {r.path}')
                    include=not a.deduplicate_gallery or h not in seen
                    meta.append(dict(session=session,split=split,identity=ident,path=r.path,sha256=h,included=include))
                    if include: records.append(r)
                    seen[h]=ident
        pd.DataFrame(meta).to_csv(out/'gallery_manifest.csv',index=False)
        if not KNOWN.issubset(all_ids): raise ValueError(f'Missing known IDs: {KNOWN-all_ids}')
        if len(all_ids)!=a.expected_ids: raise ValueError(f'Gallery has {len(all_ids)} IDs, expected {a.expected_ids}. Verify data, then set --expected-ids only if justified.')
        if len(all_ids)<2: raise ValueError('Gallery requires at least two identities')
        self.ids=sorted(all_ids); map_all={i:j for j,i in enumerate(self.ids)}
        dataset=self.b.FishDataset(records,map_all,transform=self.transform,return_metadata=True)
        loader=DataLoader(dataset,batch_size=a.batch_size,shuffle=False,num_workers=0)
        print(f"[GALLERY] Extracting native embeddings for {len(records):,} images of {len(self.ids)} identities",flush=True)
        em=self.b.collect_embeddings(self.model,loader,self.device,self.cfg)
        if em.embeddings.ndim!=2 or em.embeddings.shape[1]!=self.cfg.emb_dim or not bool(torch.isfinite(em.embeddings).all()):
            raise ValueError("Invalid native gallery embeddings")
        self.gallery=torch.nn.functional.normalize(em.embeddings.float(),dim=1).to(self.device)
        self.gallery_ids=np.array(list(map(str,em.identities))); self.gallery_paths=list(em.paths)
        self.centroids=torch.stack([self.gallery[np.flatnonzero(self.gallery_ids==i).tolist()].mean(0) for i in self.ids]); self.centroids=torch.nn.functional.normalize(self.centroids,dim=1)
        pd.DataFrame(meta).groupby(['session','split','identity']).included.agg(['size','sum']).reset_index().to_csv(out/'gallery_counts.csv',index=False)
        print(f'Gallery: {len(self.ids)} identities, {len(self.gallery_ids)} images. Checkpoint roles: {role_rows}',flush=True)
    def embed(self,crops):
        from PIL import Image
        from torch.utils.data import DataLoader
        T=self.torch
        # Feed the exact native evaluation transform and native embedding collection.
        class Queries(T.utils.data.Dataset):
            def __len__(self): return len(crops)
            def __getitem__(_,i):
                im=Image.fromarray(cv2.cvtColor(crops[i],cv2.COLOR_BGR2RGB))
                return self.transform(im),0,f'query_{i}',str(i)
        e=self.b.collect_embeddings(self.model,DataLoader(Queries(),batch_size=len(crops),num_workers=0),self.device,self.cfg)
        return T.nn.functional.normalize(e.embeddings.float(),dim=1).to(self.device)
    def single(self,e):
        scores=(e@self.gallery.T).detach().cpu().numpy(); k=int(scores.argmax()); ident=str(self.gallery_ids[k]); other=float(scores[self.gallery_ids!=ident].max())
        cs=(e@self.centroids.T).detach().cpu().numpy(); c=int(cs.argmax())
        return ident,float(scores[k]),float(scores[k]-other),self.gallery_paths[k],self.ids[c],cs
    def fuse(self,score_rows):
        s=np.mean(score_rows,axis=0); idx=int(s.argmax()); second=float(np.partition(s,-2)[-2]); return self.ids[idx],float(s[idx]),float(s[idx]-second)


def iou(p,q):
    ap=abs(cv2.contourArea(p)); aq=abs(cv2.contourArea(q)); inter,_=cv2.intersectConvexConvex(p,q)
    return float(inter/max(ap+aq-inter,1e-6))


class Tracks:
    """Conservative geometry-only one-to-one consecutive-frame matching; never uses identity."""
    def __init__(self,threshold): self.prev={}; self.next=1; self.threshold=threshold; self.buffers={}
    def update(self,polys):
        options=[[k for k,p in self.prev.items() if iou(p,q)>=self.threshold] for q in polys]
        counts=Counter(k for opt in options for k in opt); cur={}; out=[]
        for q,opt in zip(polys,options):
            if len(opt)==1 and counts[opt[0]]==1: k=opt[0]
            else: k=self.next; self.next+=1
            cur[k]=q; out.append(k)
        self.prev=cur; self.buffers={k:v for k,v in self.buffers.items() if k in cur}
        return out
    def reject(self,k): self.buffers.pop(k,None)
    def add(self,k,n,score,step,max_span):
        b=self.buffers.setdefault(k,[])
        if b and n-b[0][0]>max_span: b.clear()
        if not b or n-b[-1][0]>=step: b.append((n,score))
        if len(b)==5:
            self.buffers[k]=[]
            return b
        return None


def text_on(frame,text,x,y,color=(255,255,255),scale=.6):
    h,w=frame.shape[:2]; x=max(0,min(int(x),w-1)); y=max(15,min(int(y),h-2)); size,_=cv2.getTextSize(text,cv2.FONT_HERSHEY_SIMPLEX,scale,1)
    x=min(x,max(0,w-size[0]-4)); cv2.rectangle(frame,(x,max(0,y-size[1]-5)),(min(w-1,x+size[0]+4),min(h-1,y+4)),(20,20,20),-1)
    cv2.putText(frame,text,(x+2,y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)


def stat(values,prefix):
    s=pd.to_numeric(pd.Series(values,dtype='float64'),errors='coerce').dropna()
    return {f'{prefix}_{k}':float(v) if len(s) else None for k,v in [('min',s.min()),('max',s.max()),('mean',s.mean()),('sd',s.std(ddof=0))]}


def pct(n,d): return 100*n/d if d else None


def summarize(fr,det,fu,names,out):
    rows=[]; idrows=[]; reasons=[]
    for name in [*names,'ALL']:
        f=fr if name=='ALL' else fr[fr.video==name]; d=det if name=='ALL' else det[det.video==name]; u=fu if name=='ALL' else fu[fu.video==name]
        acc=d[d.status=='accepted']; n=len(f); nd=len(d); na=len(acc); nf=len(u); hit=int(acc.in_set.sum()); fhit=int(u.in_set.sum())
        r=dict(video=name,frames=n,frames_with_detection=int(f.has_detection.sum()),frames_without_detection=int((~f.has_detection).sum()),frames_with_left_accepted=int(f.has_left.sum()),frames_not_accepted=int((~f.has_left).sum()),frame_acceptance_pct=pct(int(f.has_left.sum()),n),detections=nd,accepted_left_rois=na,rejected_detections=nd-na,image_known_set_hits=hit,image_known_set_pct=pct(hit,na),image_out_of_set=na-hit,centroid_single_known_set_hits=int(acc.centroid_in_set.sum()),centroid_single_known_set_pct=pct(int(acc.centroid_in_set.sum()),na),fusion_groups=nf,fusion_known_set_hits=fhit,fusion_known_set_pct=pct(fhit,nf),fusion_out_of_set=nf-fhit,matched_group_single_hits=int(u.single_hits.sum()),matched_group_single_known_set_pct=pct(int(u.single_hits.sum()),5*nf),matched_group_centroid_single_hits=int(u.centroid_single_hits.sum()),matched_group_centroid_single_known_set_pct=pct(int(u.centroid_single_hits.sum()),5*nf),eye_detections=int(f.eye_detections.sum()),left_eye_associated=int((d.direction=='left').sum()),right_eye_associated=int((d.direction=='right').sum()),no_eye=int((d.direction=='no_eye').sum()),ambiguous_eye=int((d.direction=='ambiguous_eye').sum()),roi_rejection_pct=pct(nd-na,nd),frame_rejection_pct=pct(int((~f.has_left).sum()),n))
        for s,label in [(d,'all'),(acc,'accepted')]:
            for column in ('det_conf','eye_conf','roi_width','roi_height','roi_area'):
                r.update(stat(s[column],f'{label}_{column}'))
        rows.append(r)
        for i in sorted(KNOWN):
            idrows.append(dict(video=name,predicted_identity=i,image_predictions=int((acc.predicted_id==i).sum()),centroid_predictions=int((acc.centroid_id==i).sum()),fused_predictions=int((u.predicted_id==i).sum())))
        idrows.append(dict(video=name,predicted_identity='OUT_OF_SET',image_predictions=na-hit,centroid_predictions=na-int(acc.centroid_in_set.sum()),fused_predictions=nf-fhit))
        for k,v in d.status.value_counts().items(): reasons.append(dict(video=name,status=k,detections=int(v)))
    table=pd.DataFrame(rows)
    table.to_csv(out/'summary.csv',index=False)
    cols=['video','frames','frames_with_detection','frames_with_left_accepted','frame_acceptance_pct','detections','accepted_left_rois','image_known_set_hits','image_out_of_set','image_known_set_pct','centroid_single_known_set_pct','fusion_groups','fusion_known_set_hits','fusion_known_set_pct','matched_group_single_known_set_pct','matched_group_centroid_single_known_set_pct']
    table[cols].to_csv(out/'reviewer_table.csv',index=False)
    quality=[]
    for r in rows:
        for subset in ('all','accepted'):
            for variable in ('det_conf','eye_conf','roi_width','roi_height','roi_area'):
                quality.append(dict(video=r['video'],subset=subset,variable=variable,**{k:r[f'{subset}_{variable}_{k}'] for k in ('min','max','mean','sd')}))
    pd.DataFrame(quality).to_csv(out/'confidence_and_roi_summary.csv',index=False)
    pd.DataFrame(idrows).to_csv(out/'predicted_id_counts.csv',index=False)
    pd.DataFrame(reasons,columns=['video','status','detections']).to_csv(out/'rejection_reasons.csv',index=False)
    return rows[-1]


def _frame_control_live_preview(a, draw, n):
    """Display only; never change accepted frames, embeddings or output video."""
    if not a.show or n % a.show_every != 0 and n != 1:
        return
    import os
    window = 'Automatic frame control - Q or ESC hides preview'
    if not getattr(a, '_preview_open', False):
        if sys.platform.startswith('linux') and not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
            print('Live preview disabled: no graphical display. Processing continues.', flush=True)
            a.show = False
            return
        try:
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)
            a._preview_open = True
        except cv2.error as exc:
            print(f'Live preview unavailable: {exc}. Processing continues.', flush=True)
            a.show = False
            return
    try:
        h, w = draw.shape[:2]
        if w > a.show_width:
            view = cv2.resize(draw, (a.show_width, max(1, round(h*a.show_width/w))), interpolation=cv2.INTER_AREA)
        else:
            view = draw
        cv2.imshow(window, view)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), ord('Q'), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
            _frame_control_close_preview(a)
            a.show = False
            print('Live preview closed. Full evaluation continues.', flush=True)
    except cv2.error as exc:
        _frame_control_close_preview(a)
        a.show = False
        print(f'Live preview disabled: {exc}. Processing continues.', flush=True)


def _frame_control_close_preview(a):
    if getattr(a, '_preview_open', False):
        try:
            cv2.destroyWindow('Automatic frame control - Q or ESC hides preview')
            cv2.waitKey(1)
        except cv2.error:
            pass
        a._preview_open = False


def evaluate(a):
    vs=videos(a.videos); root=Path(a.output).resolve()
    if root.is_relative_to(Path(a.videos).resolve()): raise ValueError('Output must be outside input video directory')
    out=new_output(root); (out/'videos').mkdir(); (out/'audit_frames').mkdir()
    save_json(out/'run_settings.json',vars(a)); (out/'INCOMPLETE').touch()
    model=detector(a); eyes_model=eye_detector(a); reid=ReID(a,out)
    fr=[]; det=[]; fu=[]; audit=[]; eye_rows=[]; video_audit=[]; fusion_serial=0
    for vi,(name,path) in enumerate(vs):
        cap,fps=open_video(path); rf=cap.get(cv2.CAP_PROP_FRAME_COUNT); reported_frames=int(rf) if np.isfinite(rf) and rf>0 else 0; writer=None; n=0; tr=Tracks(a.track_iou); total_left=total_hits=total_fused=total_fused_hits=0; left_frames=0
        step=max(1,math.ceil(a.fusion_gap_sec*fps)); max_span=math.floor(a.fusion_max_sec*fps);
        if max_span<4*step and not a.no_fusion: raise ValueError(f'Fusion window too short at {fps} fps: increase --fusion-max-sec')
        audit_step=max(1,round(a.audit_sec*fps))
        vid_out=out/'videos'/f'{vi:03d}_{path.stem}_annotated.mp4'
        try:
            while True:
                ok,frame=cap.read()
                if not ok: break
                n+=1; draw=frame.copy(); h,w=frame.shape[:2]
                if writer is None:
                    writer=cv2.VideoWriter(str(vid_out),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
                    if not writer.isOpened(): raise IOError(f'Cannot write {vid_out}')
                preds=detections(model,frame,a); eyes=detect_eyes(eyes_model,frame,a)
                geoms=[]
                for poly,_,_ in preds:
                    try: geoms.append(geometry(poly))
                    except ValueError: geoms.append(None)
                associations,usage=associate_eyes(geoms,eyes,a)
                keys=tr.update([p[0] for p in preds]); frame_rows=[]; crops=[]; accepted=[]
                assigned={m[1]['index'] for m in associations if m[1] is not None}
                for e in eyes:
                    eye_rows.append(dict(video=name,frame=n,eye=e['index'],x=float(e['center'][0]),y=float(e['center'][1]),confidence=e['confidence'],eye_class=e['cls'],bbox=json.dumps(e['bbox']),candidate_rois=usage[e['index']],unique_association=e['index'] in assigned))
                for j,((poly,conf,cls),k,g,association) in enumerate(zip(preds,keys,geoms,associations),1):
                    r=dict(video=name,frame=n,time_sec=(n-1)/fps,detection=j,track=k,det_conf=conf,det_class=cls,roi_width=None,roi_height=None,roi_area=None,axis_deg=None,direction='',eye_conf=None,eye_index=None,eye_x=None,eye_y=None,eye_long=None,eye_cross=None,eye_candidates=0,status='',predicted_id='',similarity=None,margin=None,nearest_gallery_path='',in_set=False,centroid_id='',centroid_in_set=False,fusion_group=None,polygon=json.dumps(poly.tolist()))
                    heading,eye,ex,ey,nc=association
                    r.update(direction=heading,eye_candidates=nc)
                    if eye is not None: r.update(eye_conf=eye['confidence'],eye_index=eye['index'],eye_x=float(eye['center'][0]),eye_y=float(eye['center'][1]),eye_long=ex,eye_cross=ey)
                    if g is None: r['status']='degenerate'
                    else:
                        _,_,_,rw,rh,angle=g; r.update(roi_width=rw,roi_height=rh,roi_area=rw*rh,axis_deg=angle)
                        if not inside(poly,frame): r['status']='clipped_roi'
                        elif min(rw,rh)<a.min_side: r['status']='small_roi'
                        elif rw/rh<a.min_aspect: r['status']='low_aspect_roi'
                        elif abs(angle)>a.max_tilt: r['status']='tilted_roi'
                        elif heading!='left': r['status']='direction_'+heading
                        else:
                            r['status']='accepted'; crops.append(warp(frame,g)); accepted.append(len(frame_rows))
                    if r['status']!='accepted': tr.reject(k)
                    frame_rows.append(r)
                if crops:
                    left_frames+=1; embeddings=reid.embed(crops)
                    for index,e in zip(accepted,embeddings):
                        r=frame_rows[index]; ident,sim,margin,gpath,cid,cs=reid.single(e)
                        hit=ident in KNOWN; total_left+=1; total_hits+=int(hit)
                        r.update(predicted_id=ident,similarity=sim,margin=margin,nearest_gallery_path=gpath,in_set=hit,centroid_id=cid,centroid_in_set=cid in KNOWN)
                        if not a.no_fusion:
                            b=tr.add(r['track'],n,(cs,hit,cid in KNOWN),step,max_span)
                            if b:
                                fusion_serial+=1; fi,fs,fm=reid.fuse([v[0] for _,v in b]); fh=fi in KNOWN; total_fused+=1; total_fused_hits+=int(fh)
                                r['fusion_group']=fusion_serial; r['fused_id']=fi
                                fu.append(dict(video=name,group=fusion_serial,track=r['track'],frames=';'.join(str(t) for t,_ in b),first_frame=b[0][0],last_frame=n,predicted_id=fi,similarity=fs,margin=fm,in_set=fh,single_hits=sum(int(v[1]) for _,v in b),centroid_single_hits=sum(int(v[2]) for _,v in b)))
                for eye in eyes:
                    x1,y1,x2,y2=map(round,eye['bbox'])
                    ec=(255,255,0) if eye['index'] in assigned else (180,180,180)
                    cv2.rectangle(draw,(x1,y1),(x2,y2),ec,1,cv2.LINE_AA)
                for r,(poly,_,_) in zip(frame_rows,preds):
                    good=r['status']=='accepted'; color=(0,190,0) if good and r['in_set'] else (0,0,230) if good else (0,190,230)
                    cv2.polylines(draw,[np.rint(poly).astype(np.int32)],True,color,max(2,round(w/550)),cv2.LINE_AA)
                    x,y=poly.min(axis=0); msg=f"R1 {r['predicted_id']} | S {r['similarity']:.2f} | T{r['track']}" if good else f"{r['status']} | D {r['det_conf']:.2f}"
                    text_on(draw,msg,x,y-6,color, max(.42,min(.8,w/1800)))
                    if r['eye_x'] is not None:
                        pt=(round(r['eye_x']),round(r['eye_y'])); cv2.circle(draw,pt,max(3,round(w/400)),(255,255,0),2,cv2.LINE_AA)
                        cv2.line(draw,pt,tuple(np.rint(poly.mean(axis=0)).astype(int)),(255,255,0),1,cv2.LINE_AA)
                    if r.get('fused_id'): text_on(draw,f"F5: {r['fused_id']}",x,y+20,(0,190,0) if r['fused_id'] in KNOWN else (0,0,230))
                text_on(draw,f'Frame {n} | Left frames {left_frames} | ROIs {total_left} | In-set {total_hits}/{total_left} ({100*total_hits/max(1,total_left):.1f}%)',8,22)
                text_on(draw,f'Fused groups {total_fused} | In-set {total_fused_hits}/{total_fused} | Green=in-set, Red=out-of-set (not accuracy)',8,44)
                writer.write(draw)
                _frame_control_live_preview(a, draw, n)
                det.extend(frame_rows); fr.append(dict(video=name,frame=n,time_sec=(n-1)/fps,has_detection=bool(preds),has_left=bool(crops),detections=len(preds),eye_detections=len(eyes),accepted_left_rois=len(crops)))
                if (n-1)%audit_step==0:
                    rel=f'audit_frames/v{vi:03d}_f{n:08d}.png'
                    if not cv2.imwrite(str(out/rel),frame): raise IOError(rel)
                    audit.append(dict(video=name,frame=n,image=rel,detected_boxes=len(preds),manual_visible_left_fish='',manual_visible_right_fish='',manual_notes=''))
                if n%500==0: print(f'{name}: {n} frames, {total_left} accepted ROIs, {total_hits} in-set',flush=True)
        finally:
            cap.release()
            if writer: writer.release()
            _frame_control_close_preview(a)
        if n==0: raise RuntimeError(f'No decoded frames: {path}')
        if reported_frames>0 and n!=reported_frames: print(f'WARNING: {name}: decoded {n} of {reported_frames} container-reported frames',flush=True)
        video_audit.append(dict(video=name,decoded_frames=n,container_reported_frames=reported_frames,fps=fps,frame_count_matches=(n==reported_frames if reported_frames>0 else None),annotated_video=str(vid_out)))
        print(f'{name}: {n} frames, {left_frames} accepted frames, {total_left} ROIs, {total_fused} fusion groups',flush=True)
    dcols='video frame time_sec detection track det_conf det_class roi_width roi_height roi_area axis_deg direction eye_conf eye_index eye_x eye_y eye_long eye_cross eye_candidates status predicted_id similarity margin nearest_gallery_path in_set centroid_id centroid_in_set fusion_group fused_id polygon'.split()
    fcols='video frame time_sec has_detection has_left detections eye_detections accepted_left_rois'.split()
    ucols='video group track frames first_frame last_frame predicted_id similarity margin in_set single_hits centroid_single_hits'.split()
    fr=pd.DataFrame(fr,columns=fcols); det=pd.DataFrame(det,columns=dcols); fu=pd.DataFrame(fu,columns=ucols)
    for d,columns in [(det,['in_set','centroid_in_set']),(fu,['in_set'])]:
        for c in columns: d[c]=d[c].astype(bool)
    fr.to_csv(out/'frames.csv',index=False); det.to_csv(out/'detections.csv',index=False); fu.to_csv(out/'fusion_groups.csv',index=False)
    pd.DataFrame(audit).to_csv(out/'direction_audit_template.csv',index=False)
    pd.DataFrame(eye_rows,columns='video frame eye x y confidence eye_class bbox candidate_rois unique_association'.split()).to_csv(out/'eye_detections.csv',index=False)
    pd.DataFrame(video_audit).to_csv(out/'video_decode_audit.csv',index=False)
    summary=summarize(fr,det,fu,[v for v,_ in vs],out); save_json(out/'summary_total.json',summary)
    save_json(out/'run_provenance.json',{'videos':[{'name':v,'path':str(p),'sha256':digest(p)} for v,p in vs],'obb_sha256':digest(a.obb_model),'reid_sha256':digest(a.reid_model),'eye_sha256':digest(a.eye_model),'ultralytics':__import__('ultralytics').__version__,'opencv':cv2.__version__,'torch':reid.torch.__version__,'known_ids':sorted(KNOWN),'gallery_sessions':a.gallery_sessions,'gallery_splits':a.gallery_splits,'detector_confidence_is_not_accuracy':True})
    if any(v['frame_count_matches'] is False for v in video_audit):
        (out/'DECODE_WARNING.txt').write_text('Some decoded counts differ from container metadata. Verify source videos before reporting.\n')
    (out/'INCOMPLETE').unlink(); print(json.dumps(summary,indent=2)); print(f'Finished: {out}')


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--videos',required=True,type=Path,help='Directory, searched recursively')
    p.add_argument('--obb-model',required=True,type=Path)
    p.add_argument('--eye-model',required=True,type=Path)
    p.add_argument('--reid-model',required=True,type=Path)
    p.add_argument('--repo-root',required=True,type=Path)
    p.add_argument('--gallery-root',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path,help='New directory outside input videos')
    p.add_argument('--config',type=Path,help='Native checkpoint config JSON, only if needed')
    p.add_argument('--det-device',default='0',help='0 for GPU, cpu for CPU')
    p.add_argument('--reid-device',default=None,help='cuda:0 or cpu; default automatic')
    p.add_argument('--imgsz',type=int,default=1088)
    p.add_argument('--eye-imgsz',type=int,default=1088)
    p.add_argument('--det-conf',type=float,default=.25)
    p.add_argument('--eye-conf',type=float,default=.25)
    p.add_argument('--det-iou',type=float,default=.5)
    p.add_argument('--eye-iou',type=float,default=.5)
    p.add_argument('--eye-class',type=int,help='Required for multiclass eye detector')
    p.add_argument('--obb-class',type=int,help='Required for multiclass dorsal ROI detector')
    p.add_argument('--eye-min-long',type=float,default=.30,help='Minimum absolute axial displacement / ROI length')
    p.add_argument('--eye-max-long',type=float,default=1.10)
    p.add_argument('--eye-min-cross',type=float,default=-.60,help='Minimum transverse displacement / ROI height')
    p.add_argument('--eye-max-cross',type=float,default=1.50)
    p.add_argument('--max-tilt',type=float,default=45.)
    p.add_argument('--min-side',type=float,default=12.)
    p.add_argument('--min-aspect',type=float,default=1.15)
    p.add_argument('--gallery-sessions',nargs='+',choices=['S03','S04','S05','S06','S07'],default=list(SESSIONS),help='Enrollment sessions; defaults preserve the original frame-control protocol')
    p.add_argument('--gallery-splits',nargs='+',choices=['pool','support'],default=['pool','support'])
    p.add_argument('--expected-ids',type=int,default=311)
    p.add_argument('--deduplicate-gallery',action='store_true',help='Optional exact-byte deduplication (default all images)')
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--track-iou',type=float,default=.35)
    p.add_argument('--fusion-gap-sec',type=float,default=.25)
    p.add_argument('--fusion-max-sec',type=float,default=3.0)
    p.add_argument('--no-fusion',action='store_true')
    p.add_argument('--audit-sec',type=float,default=2.0)
    p.add_argument('--check-reid',action='store_true',help='Only validate native checkpoint loading; no video or gallery inference')
    p.add_argument('--show', action='store_true', help='Display live annotated frames; Q/ESC hides preview')
    p.add_argument('--show-every', type=int, default=1, help='Refresh preview every N processed frames; all frames are evaluated')
    p.add_argument('--show-width', type=int, default=1280, help='Maximum preview image width (pixels)')
    return p


if __name__=='__main__':
    a=parser().parse_args()
    if a.show_every < 1 or a.show_width < 1: raise ValueError('Preview options must be positive')
    for key in ('det_conf','det_iou','eye_conf','eye_iou','track_iou'):
        if not 0<getattr(a,key)<=1: raise ValueError(f'Invalid {key}')
    for key in ('audit_sec','fusion_gap_sec','fusion_max_sec','min_side','batch_size','expected_ids','imgsz','eye_imgsz'):
        if getattr(a,key)<=0: raise ValueError(f'Invalid {key}')
    if not 0<=a.max_tilt<90 or a.min_aspect<1: raise ValueError('Invalid geometry thresholds')
    if not 0<a.eye_min_long<a.eye_max_long or a.eye_min_cross>=a.eye_max_cross: raise ValueError('Invalid eye association bounds')
    if a.fusion_max_sec<4*a.fusion_gap_sec: raise ValueError('Fusion span must allow four sample intervals')
    for path in (a.obb_model,a.eye_model,a.reid_model):
        if not path.is_file(): raise FileNotFoundError(path)
    if len(set(a.gallery_sessions))!=len(a.gallery_sessions) or len(set(a.gallery_splits))!=len(a.gallery_splits):
        raise ValueError('Repeated gallery sessions/splits are not allowed')
    if a.check_reid:
        import tempfile
        with tempfile.TemporaryDirectory(prefix='frame_control_check_') as d:
            load_native_cst(a,Path(d))
        print('[PASS] Native CST model loading check. No video or gallery evaluated.',flush=True)
    else:
        evaluate(a)

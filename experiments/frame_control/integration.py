"""Read-only integration contracts for the separately supplied video control."""
from pathlib import Path
import json
from _release.common import (ROOT, ARCHIVE, need, readc, readj,
                             sha, safe_join, protected_out, verify_archive)
from _release.weights import load_index, contract

CONTROL = ROOT / 'experiments/frame_control'
GALLERY_SESSIONS = ('S03', 'S04', 'S05', 'S06')
IMAGE_EXT = {'.png','.jpg','.jpeg','.bmp','.tif','.tiff','.webp'}


def verify_control_sources():
    """Verify exact supplied source snapshots and the published integration."""
    lines=(CONTROL/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines()
    for line in lines:
        h,rel=line.split('  ',1)
        p=safe_join(ROOT,rel)
        need(p.is_file() and sha(p)==h,f'Frame control source missing or changed: {rel}')
    return len(lines)


def check_hash(path, expected=None):
    path=Path(path).expanduser().resolve()
    need(path.is_file(),f'Missing input file: {path}')
    h=sha(path)
    if expected is not None:
        need(len(expected)==64 and h==expected.lower(),f'Input SHA-256 differs: {path}')
    return h


def verify_reid(path, expected=None):
    """Match one explicit checkpoint against the frozen catalogue; never select a model."""
    path=Path(path).expanduser().resolve()
    h=check_hash(path,expected)
    index=load_index()
    # The CST entries (including replay) record their exact weight hashes.
    candidates=[r for r in index['entries'] if r['checkpoint_sha256']==h and int(r['bytes'])==path.stat().st_size]
    cst=[r for r in candidates if r['experiment']=='cst']
    if candidates:
        need(bool(cst),'Checkpoint is catalogued but not a native CST candidate. Use the actual control CST model.')
        canonical={r['model_path'] for r in cst}
        need(len(canonical)==1,'Ambiguous canonical checkpoint match')
        entry=cst[0]
        records=[r for r in index['files'] if r['path']==entry['model_path']]
        need(len(records)==1,'Missing physical checkpoint contract')
        rec=records[0]
        # Some historical markers were not included in the starter archive.
        # The catalogue has exact hashes for all 405 logical CST entries;
        # when available, additionally verify the original completion marker.
        info={'sha256':rec['sha256'],'epoch':int(rec['epoch']),
              'config_hash':rec.get('config_hash') or None}
        marker_verified=False
        if rec.get('marker_kind'):
            archived=safe_join(ARCHIVE,rec['marker_path'])
            adjacent=path.parent/Path(rec['marker_path']).name
            if archived.is_file():
                info=contract(rec,ARCHIVE,source=True); marker_verified=True
            elif adjacent.is_file():
                # Verify the original marker whether weights were collected to the
                # canonical folder or kept at their original cluster path.
                need(sha(adjacent)==rec['marker_sha256'],'Adjacent original completion marker differs')
                m=readj(adjacent); k=rec['marker_kind']
                if k=='reviewer': mh=m['checkpoint_sha256']
                elif k=='stage': mh=m['files']['best_checkpoint.pt']
                else: raise RuntimeError(f'Unexpected CST marker kind: {k}')
                need(mh==h,'Checkpoint hash differs from adjacent original marker')
                info['config_hash']=m['key']['config_hash'];marker_verified=True
        need(info['sha256']==h and info['epoch']==entry['selected_epoch'],
             'Checkpoint hash/epoch differs from frozen catalogue or marker')
        need(all((r['seed'],r['fold'],r['source_session'],r['selected_epoch'])==
                 (entry['seed'],entry['fold'],entry['source_session'],entry['selected_epoch']) for r in cst),
             'Inconsistent logical entries for checkpoint')
        return {'sha256':h,'catalogued':True,'model_path':entry['model_path'],
                'variants':sorted({r['variant'] for r in cst}),'seed':entry['seed'],'fold':entry['fold'],
                'source_session':entry['source_session'],'selected_epoch':entry['selected_epoch'],
                'config_hash':info.get('config_hash'),'original_completion_marker_verified':marker_verified}
    need(expected is not None,'Checkpoint not found in frozen CST catalogue. Supply its independently recorded --reid-sha256 if this was the actual original control model; do not choose a substitute.')
    return {'sha256':h,'catalogued':False,'note':'Explicit author-provided hash; original experiment/variant not established by the catalogue.'}


def validate_checkpoint_metadata(ck,a):
    """Check catalogue identity/epoch/config contracts before strict model loading."""
    info=a.publication_control['reid']
    need(sha(a.reid_model)==info['sha256'],'Re-ID checkpoint changed after preflight')
    if not info['catalogued']:
        return
    cfg=ck.get('config')
    need(isinstance(cfg,dict),'Catalogued checkpoint lacks its native config')
    need(int(cfg['seed'])==info['seed'] and int(ck['fold'])==info['fold'] and
         ck['adaptation_session']==info['source_session'] and int(ck['epoch'])==info['selected_epoch'],
         'Checkpoint seed/fold/session/epoch differs from frozen catalogue')
    roles=readj(ROOT/'data/identity_roles.json')[str(info['fold'])]
    for role in ('train','validation','test'):
        need(sorted(map(str,ck[role+'_identities']))==sorted(roles[role]),f'Checkpoint {role} identities differ')
    mapping={x:i for i,x in enumerate(sorted(roles['train']))}
    need(ck.get('train_identity_to_label')==mapping,'Checkpoint identity-label mapping differs')
    if info.get('config_hash'):
        # Exact native hashing convention, imported only after archive verification.
        from run_reviewer_three_seeds import objhash
        need(objhash(cfg)==info['config_hash'],'Checkpoint config hash differs')


def verify_gallery(root,splits):
    """Check ONLY the four gallery sessions used by this control; never include S07."""
    root=Path(root).expanduser().resolve()
    rows=readc(ARCHIVE/'outputs/reviewer_three_seeds_parallel/dataset_manifest.csv')
    expected={r['path']:r for r in rows if Path(r['path']).parts[0] in GALLERY_SESSIONS and Path(r['path']).parts[1] in splits}
    need(len(expected)==311*5*len(GALLERY_SESSIONS)*len(splits),'Unexpected original gallery manifest count')
    actual=set()
    roles=readj(ROOT/'data/identity_roles.json')['1']; ids=set(roles['train']+roles['validation']+roles['test'])
    for session in GALLERY_SESSIONS:
        for split in splits:
            folder=root/session/split
            need(folder.is_dir(),f'Missing gallery directory: {folder}')
            need({x.name for x in folder.iterdir() if x.is_dir()}==ids,f'Gallery identity directories differ: {folder}')
            actual.update(p.relative_to(root).as_posix() for p in folder.rglob('*') if p.is_file() and p.suffix.lower() in IMAGE_EXT)
    need(actual==set(expected),f'Gallery paths differ: {len(set(expected)-actual)} missing, {len(actual-set(expected))} extra')
    for i,(rel,row) in enumerate(expected.items(),1):
        p=safe_join(root,rel)
        need(p.stat().st_size==int(row['size']) and sha(p)==row['sha256'],f'Gallery image differs: {rel}')
        if i%5000==0: print(f'[GALLERY] {i}/{len(expected)} verified',flush=True)
    return len(expected)


def preflight(a):
    """Fail before inference or output creation; never repartition, copy or train."""
    need(a.trust_checkpoints,'Only load weights you trust; explicit --trust-checkpoints is required')
    need(Path(a.repo_root).resolve()==ARCHIVE.resolve(),'Native repository must be the preserved _research directory')
    need(len(a.gallery_splits)==len(set(a.gallery_splits)),'Duplicate gallery split requested')
    a.repo_root=ARCHIVE
    for k in ('videos','gallery_root','obb_model','eye_model','reid_model','output','config'):
        p=getattr(a,k,None)
        if p is not None:setattr(a,k,Path(p).expanduser().resolve())
    need(a.videos.is_dir(),f'Missing video directory: {a.videos}')
    need(a.gallery_root.is_dir(),f'Missing gallery directory: {a.gallery_root}')
    protected_out(a.output,extra=(ROOT/'tests',a.videos,a.gallery_root,a.obb_model,a.eye_model,a.reid_model,*([a.config] if a.config else [])))
    need(a.obb_model!=a.eye_model and a.obb_model!=a.reid_model and a.eye_model!=a.reid_model,'Expected three distinct model files')
    nsrc=verify_archive(); nctrl=verify_control_sources()
    info=verify_reid(a.reid_model,a.reid_sha256)
    obb=check_hash(a.obb_model,a.obb_sha256); eye=check_hash(a.eye_model,a.eye_sha256)
    gallery_count=verify_gallery(a.gallery_root,a.gallery_splits) if a.verify_publication_gallery else None
    a.publication_control={'scope':'separate multi-session five-known-fish control; not primary PST/CST test',
        'original_source_files_verified':nsrc,'control_source_files_verified':nctrl,
        'reid':info,'obb_sha256':obb,'eye_sha256':eye,'config_sha256':check_hash(a.config) if a.config else None,
        'gallery_manifest_files_verified':gallery_count,'gallery_sessions':list(GALLERY_SESSIONS),
        'gallery_exact_publication_manifest_verified':gallery_count is not None,
        'known_set_membership_not_exact_identity_accuracy':True}
    print(json.dumps(a.publication_control,indent=2),flush=True)
    return a.publication_control

"""Synthetic forward/gradient and optional real-checkpoint smoke test. No fitting.

Uses the original architecture factory, stride-8 accelerator, triplet loss and
Study 8 KD tensor audit. No optimizer, data loader or test-query inference.
"""
import argparse
import copy
import importlib
import json
from pathlib import Path
from .common import ROOT, ADOPTED, ENCODER, need, readj, sha, verify_sources


def run(device, checkpoint_root=None, tensor_only=False):
    import torch
    import torch.nn.functional as F
    import run_study8_cst_refinement as study
    from src.losses import prototypical_triplet_loss
    dev = torch.device(device)
    need(dev.type in ('cpu', 'cuda'), 'Choose cpu or cuda:N')
    if dev.type == 'cuda':
        need(torch.cuda.is_available(), 'CUDA not available in this Python environment')
        torch.cuda.set_device(dev)
    else:
        torch.set_num_threads(min(torch.get_num_threads(), 2))
    torch.manual_seed(42)
    if dev.type == 'cuda':
        torch.cuda.manual_seed_all(42)
    source_count = verify_sources()
    B = study.load_base(ROOT / 'run_distillation_two_studies.py')
    result = dict(status='PASS', scope='Synthetic runtime smoke; not a training or metric reproduction',
                  device=str(dev), torch=torch.__version__, cuda=torch.version.cuda,
                  original_sources_verified=source_count,
                  candidate=ADOPTED, optimizer_steps=0, real_test_queries=0)
    if dev.type == 'cuda':
        result['gpu'] = torch.cuda.get_device_name(dev)
    candidate = next(c for c in study.NEW_CANDIDATES if c['id'] == ADOPTED)
    need(candidate['scope'] == 'replay_mean' and candidate['alpha'] == .06 and candidate['hold'] == 10 and candidate['end'] == 50,
         'Unexpected adopted KD configuration')
    for e, value in [(1,.06),(10,.06),(30,.03),(50,0.),(400,0.)]:
        need(abs(study.alpha_at(candidate,e)-value) < 1e-12, f'KD schedule at epoch {e}')
    result['kd_schedule'] = 'PASS'
    result['native_kd_tensor_audit'] = study.tensor_audit(B, str(dev))
    # Exercise original triplet loss and the adopted KD together on synthetic embeddings.
    z = torch.randn(8,512,device=dev,requires_grad=True)
    t = torch.randn(8,512,device=dev,requires_grad=True)
    y = torch.arange(4,device=dev).repeat_interleave(2)
    ages = torch.tensor([0,29]*4,device=dev)
    task = prototypical_triplet_loss(z,y,margin=1.)
    kd,_ = study.refinement_loss(B,z,t,y,ages,17,candidate,'S04')
    gz,gt = torch.autograd.grad(task+kd,(z,t),allow_unused=True)
    need(torch.isfinite(gz).all().item() and gt is None, 'Invalid combined loss gradients')
    result['combined_original_losses'] = 'PASS'
    if tensor_only:
        need(checkpoint_root is None, '--tensor-only cannot load checkpoints')
        result['model_forward'] = 'NOT RUN (tensor-only)'
        result['checkpoint_load'] = 'NOT RUN'
        return result
    import run_reviewer_three_seeds as R
    import reviewer_s8
    import src.augmentations as aug
    import src.model as model_module
    # R imports the exact ablation implementation from its original src path.
    R.AB = importlib.import_module('encoder_ablation_identity_disjoint_cv_runner_allsessiontests')
    R.S8 = reviewer_s8
    need(R.AB.MixStyle is aug.MixStyle and model_module.MixStyle is aug.MixStyle, 'Unexpected MixStyle fallback')
    R.TORCH = torch
    R.DEVICE_OBJ = dev
    R.REF = readj(ROOT / 'reviewer_reference.json')
    R.ROLES, R.IDS = R.identities_from_ref()
    n = len(R.ROLES['1']['train'])
    inp = torch.randn(2,3,128,128,device=dev)
    result['model_forward'] = {}
    def embedding_check(m):
        m.eval()
        with torch.inference_mode():
            out = m(inp)
        need(tuple(out.shape) == (2,512) and torch.isfinite(out).all().item(), 'Invalid retrieval embedding')
        need(torch.allclose(out.norm(dim=1),torch.ones(2,device=dev),rtol=1e-5,atol=1e-5), 'Embedding not L2 normalized')
        return out
    for kind in ('PST','CST'):
        # pretrained=False prevents downloads; no model parameters are updated.
        original = R.architecture(ENCODER,n,512,False,kind,False).to(dev).eval()
        a = embedding_check(original)
        fast = reviewer_s8.shorten(copy.deepcopy(original)).eval()
        need(list(original.state_dict()) == list(fast.state_dict()), 'Stride-8 state keys changed')
        b = embedding_check(fast)
        delta = reviewer_s8.close(a,b,kind+'/forward')
        result['model_forward'][kind] = dict(shape=list(b.shape), max_abs_delta=delta, normalized=True)
        del a,b,fast,original
    result['checkpoint_load'] = 'NOT RUN (no --checkpoint-root provided)'
    if checkpoint_root is not None:
        archive = Path(checkpoint_root).expanduser().resolve()
        # Two predetermined seed 42/fold 1 records. No selection using test results.
        pst = Path('outputs/reviewer_three_seeds_parallel/seed_0042/pst/train_S03_val_S03') / ENCODER / 'fold_01'
        cstrel = Path('runs/seed_0042') / ADOPTED / 'fold_01/S06'
        cst = Path('outputs/study8_cst_refinement_v1') / cstrel
        pst_marker = readj(ROOT/pst/'reviewer_complete.json')
        cst_marker = readj(ROOT/cst/'stage_complete.json')
        cst_lock = readj(ROOT/'outputs/study8_cst_refinement_test_v1/selection_lock.json')
        pst_lock = readj(ROOT/'outputs/reviewer_three_seeds_parallel/selection_lock.json')
        result['checkpoint_load'] = {}
        for kind,rel,marker,h,stage in [
                ('PST',pst,pst_marker,pst_marker['checkpoint_sha256'],'S03'),
                ('CST',cst,cst_marker,cst_marker['files']['best_checkpoint.pt'],'S06')]:
            if kind=='PST':
                key=(rel.relative_to('outputs/reviewer_three_seeds_parallel')/'best_checkpoint.pt').as_posix()
                need(pst_lock['selected_artifact_hashes'][key]==h,'PST lock/marker mismatch')
            else:
                need(cst_lock['checkpoints'][cstrel.as_posix()]==h,'CST lock/marker mismatch')
            cp = archive/rel/'best_checkpoint.pt'
            need(cp.is_file() and sha(cp)==h, f'Checkpoint missing or hash differs: {cp}')
            # Trusted own archived checkpoint; verify bytes before unpickling.
            ck = torch.load(cp,map_location='cpu',weights_only=False)
            B.check_roles(ck,R,42,1,stage if kind=='CST' else None)
            need(R.objhash(ck['config'])==marker['key']['config_hash'], 'Checkpoint configuration hash differs')
            if kind=='PST':
                need(ck['config']['source_session']==stage,'Wrong PST source session')
            else:
                need(ck['config']['encoder_variant']==ENCODER,'Wrong CST encoder')
            m = R.architecture(ENCODER,n,512,False,kind,True)
            m.load_state_dict(ck['model'],strict=True)
            m = m.to(dev).eval()
            embedding_check(m)
            result['checkpoint_load'][kind] = dict(status='PASS', sha256=h, epoch=int(ck['epoch']), seed=42, fold=1, session=stage)
            del ck,m
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--checkpoint-root',type=Path,help='Original trusted project root, not its outputs folder')
    p.add_argument('--tensor-only',action='store_true')
    a=p.parse_args()
    print(json.dumps(run(a.device,a.checkpoint_root,a.tensor_only),indent=2))

if __name__=='__main__':
    main()

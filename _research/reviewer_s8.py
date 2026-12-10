"""Conservative runtime-only stride-8 acceleration and equivalence audit.
Keeps all registered backbone parameters, optimizer groups and checkpoint keys.
No tolerance for nonfinite forward results or an unmatched AMP skipped update.
"""
import copy, math, random, time, types
import numpy as np
import torch
import torch.nn.functional as F


def need(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def s8_forward(self, x):
    out = []
    for name, layer in self._modules.items():
        x = layer(x)
        if name in self.return_layers:
            need(isinstance(x, torch.Tensor), 'Unexpected feature container')
            out.append(x)
            if len(out) == 2:
                return out
    raise RuntimeError('Expected stride-4 and stride-8 outputs')


def shorten(model):
    if model.feature_level != 's8':
        return model  # orig_gap/orig_gem_bn genuinely need stride 16
    b = model.backbone
    need(type(b).__name__ == 'FeatureListNet', 'Unsupported timm feature wrapper; use FAST_S8=False')
    need(list(b.feature_info.reduction()) == [4,8,16], 'Unexpected backbone feature strides')
    target = getattr(model, 'target_index', getattr(model, 'tgt_idx', None))
    need(target == 1, 'Stride-8 target not at feature index 1')
    keys = [k for k in b._modules if k in b.return_layers]
    need(len(keys) == 3, 'Expected three original feature return layers')
    b.feature_info = b.feature_info.from_other(out_indices=(0,1))
    b.return_layers = {k:b.return_layers[k] for k in keys[:2]}
    b.forward = types.MethodType(s8_forward,b)
    need(list(b.feature_info.reduction()) == [4,8], 'Shortened feature metadata incorrect')
    return model


def rng():
    return (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore(r):
    random.setstate(r[0]); np.random.set_state(r[1]); torch.set_rng_state(r[2])
    if r[3]: torch.cuda.set_rng_state_all(r[3])


def same_rng(a,b):
    return a[0]==b[0] and a[1][0]==b[1][0] and np.array_equal(a[1][1],b[1][1]) and a[1][2:]==b[1][2:] and torch.equal(a[2],b[2]) and len(a[3])==len(b[3]) and all(torch.equal(x,y) for x,y in zip(a[3],b[3]))


def close(a,b,label,rtol=1e-4,atol=1e-6):
    need(a.shape==b.shape and a.dtype==b.dtype, label+': shape/dtype mismatch')
    need(bool(torch.isfinite(a).all()) and bool(torch.isfinite(b).all()), label+': nonfinite tensor')
    diff=float((a.detach().float()-b.detach().float()).abs().max()) if a.numel() else 0.
    need(torch.allclose(a,b,rtol=rtol,atol=atol),f'{label}: max_abs={diff:g}; equivalence NOT established')
    return diff


def compare_state(a,b,label):
    aa,bb=a.state_dict(),b.state_dict()
    need(list(aa)==list(bb),label+': state keys differ')
    return max(close(aa[k],bb[k],label+'/'+k) for k in aa)


def audit(factory, api, cfg, x, y, device, cmod=None, label=''):
    """Test real input batch, actual objectives, FP32/AMP, optimizer/RNG.
    PST: native classification/triplet auxiliary calculations retained at zero weights.
    CST: frozen/unfrozen backbone, KD on/off. Matching overflow is diagnostic only;
    a finite matching update is required. No changes to training GradScaler.
    """
    old_rng=rng(); records=[]
    try:
        api.set_seed(9042)
        orig=factory().to(device); fast=shorten(copy.deepcopy(orig))
        compare_state(orig,fast,label+'/initial')
        # Deep copies are used in original teacher distillation.
        if cmod is not None:
            teacher=copy.deepcopy(orig).eval().requires_grad_(False)
            teacher_fast=shorten(copy.deepcopy(teacher))
            copy_fast=copy.deepcopy(teacher_fast)
            need(copy_fast.backbone.forward.__self__ is copy_fast.backbone,'Deepcopy forward binding incorrect')
            del copy_fast
        for amp in dict.fromkeys((False,bool(cfg.amp and device.type=='cuda'))):
            orig.eval();fast.eval()
            with torch.inference_mode(),torch.amp.autocast(device_type=device.type,enabled=amp):
                a,b=orig.backbone(x),fast.backbone(x)
                need(len(a)==3 and len(b)==2,'Wrong feature counts')
                dif=max(close(a[i],b[i],label+'/feature') for i in (0,1))
                emb=close(orig.forward_embed_bn(x),fast.forward_embed_bn(x),label+'/embedding')
                if cmod is not None:
                    close(teacher.forward_embed_bn(x),teacher_fast.forward_embed_bn(x),label+'/teacher')
            records.append(dict(mode='eval',amp=amp,feature_max_abs=dif,embedding_max_abs=emb))
        modes=[(False,False)] if cmod is None else [(f,k) for f in (True,False) for k in (False,True)]
        for frozen,kd in modes:
            for amp in dict.fromkeys((False,bool(cfg.amp and device.type=='cuda'))):
                desc=f'{label} frozen={frozen} KD={kd} AMP={amp}'
                print('[AUDIT TRAIN]',desc,flush=True)
                scale=65536. if amp else 1.; overflows=[]
                for attempt in range(17):
                    a,b=copy.deepcopy(orig).train(),copy.deepcopy(fast).train()
                    # Original CST constructs the optimizer before backbone freezing.
                    opts=[(cmod.build_continual_optimizer(m,cfg) if cmod else api.build_optimizer(m,cfg)) for m in (a,b)]
                    epoch_index=0 if frozen or cmod is None else 3
                    for m in (a,b):
                        if cmod: m.backbone.requires_grad_(not frozen)
                        api.warmup_gem_p(m,epoch_index,warmup=50,p_min=1.,p_max=4.)
                        m.zero_grad(set_to_none=True)
                    kds=[cmod.Distiller(t,0.1) for t in (teacher,teacher_fast)] if kd else [None,None]
                    api.set_seed(731+int(frozen)+7*int(amp)); start=rng()
                    def step(m,opt,distiller):
                        with torch.amp.autocast(device_type=device.type,enabled=amp):
                            if cmod:
                                z=F.normalize(m.forward_embed_bn(x),dim=1)
                                task=api.prototypical_triplet_loss(z,y,margin=cfg.proto_tri_margin)
                                dist=distiller.loss(z,x) if distiller else z.new_zeros(())
                                loss=(cfg.proto_tri_w*task+dist)/cfg.accum_steps
                            else:
                                z,logits=m.forward_with_logits(x,y);z=F.normalize(z,dim=1)
                                task=api.prototypical_triplet_loss(z,y,margin=cfg.proto_tri_margin)
                                tr=api.soft_batch_hard_triplet_loss(z,y,tau=.5)
                                ce=F.cross_entropy(logits.float(),y,label_smoothing=cfg.label_smoothing)
                                dist=z.new_zeros(())
                                loss=(cfg.proto_tri_w*task+cfg.tri_w*tr+cfg.ce_w*ce)/cfg.accum_steps
                        for name,t in [('embedding',z),('task',task),('dist',dist),('loss',loss)]:
                            need(bool(torch.isfinite(t).all()),desc+': nonfinite '+name)
                        scaler=torch.amp.GradScaler(device=device.type,enabled=amp,init_scale=scale)
                        scaler.scale(loss).backward();scaler.unscale_(opt)
                        grads={n:None if p.grad is None else p.grad.detach().cpu().clone() for n,p in m.named_parameters()}
                        bad={n:int((~torch.isfinite(g)).sum()) for n,g in grads.items() if g is not None and not bool(torch.isfinite(g).all())}
                        need(amp or not bad,desc+': nonfinite FP32 gradients '+str(bad))
                        norm=torch.nn.utils.clip_grad_norm_(m.parameters(), min(3.,cfg.grad_clip) if cmod else cfg.grad_clip)
                        need(bool(torch.isfinite(norm)) or bool(bad),desc+': nonfinite gradient norm')
                        scaler.step(opt);scaler.update()
                        return z.detach(),loss.detach(),grads,bad,float(scaler.get_scale()),rng()
                    aa=step(a,opts[0],kds[0]);restore(start);bb=step(b,opts[1],kds[1])
                    need(same_rng(aa[5],bb[5]),desc+': skipped stage changes RNG state')
                    close(aa[0],bb[0],desc+'/emb');close(aa[1],bb[1],desc+'/loss')
                    need(aa[3]==bb[3],desc+': asymmetric AMP overflow');need(aa[4]==bb[4],desc+': different scaler transition')
                    gd=0.
                    for n,g in aa[2].items():
                        h=bb[2][n];need((g is None)==(h is None),desc+'/'+n+' gradient presence')
                        if g is None:continue
                        if n in aa[3]:
                            for mask in (torch.isnan,torch.isposinf,torch.isneginf):need(torch.equal(mask(g),mask(h)),desc+'/'+n+' nonfinite mask differs')
                            mask=torch.isfinite(g);gd=max(gd,close(g[mask],h[mask],desc+'/'+n+' finite entries'))
                        else:gd=max(gd,close(g,h,desc+'/'+n))
                    pd=compare_state(a,b,desc+'/post-step')
                    if aa[3]:
                        need(amp and aa[4]<scale and not opts[0].state and not opts[1].state,desc+': overflow did not skip both updates')
                        overflows.append(scale);scale=aa[4]
                        print('[AUDIT MATCHED OVERFLOW] retry scale',scale,flush=True)
                        need(scale>=1 and attempt<16,desc+': no finite matched update')
                        del a,b,opts,kds,aa,bb,g,h
                        continue
                    need(len(opts[0].state)>0 and len(opts[0].state)==len(opts[1].state),desc+': no matched optimizer step')
                    for sa,sb in zip(opts[0].state.values(),opts[1].state.values()):
                        need(list(sa)==list(sb),desc+': optimizer state keys')
                        for k in sa:
                            if isinstance(sa[k],torch.Tensor):close(sa[k],sb[k],desc+'/optimizer/'+k)
                            else:need(sa[k]==sb[k],desc+'/optimizer scalar')
                    records.append(dict(mode='train',frozen=frozen,distill=kd,amp=amp,gradient_max_abs=gd,post_step_max_abs=pd,finite_scale=scale,matched_overflow_scales=overflows,rng_identical=True))
                    print('[AUDIT TRAIN PASS]',desc,'grad max abs',gd,flush=True)
                    del a,b,opts,kds,aa,bb,g,h
                    break
        def bench(m):
            m.eval()
            with torch.inference_mode(),torch.amp.autocast(device_type=device.type,enabled=bool(cfg.amp and device.type=='cuda')):
                for _ in range(2):m.forward_embed_bn(x)
                if device.type=='cuda':torch.cuda.synchronize(device)
                t=time.perf_counter()
                for _ in range(5):m.forward_embed_bn(x)
                if device.type=='cuda':torch.cuda.synchronize(device)
                return (time.perf_counter()-t)/5
        old,new=bench(orig),bench(fast)
        return dict(status='PASS',label=label,checks=records,full_seconds=old,short_seconds=new,inference_speedup=old/new)
    finally:
        restore(old_rng)
        if device.type=='cuda':torch.cuda.empty_cache()

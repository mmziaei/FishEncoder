"""Optional deterministic eval-only RAM cache. Never caches augmented training images.
Replays RandomCLAHE's Python RNG calls on cache hits, so the subsequent PK sampler
and training augmentation RNG sequence is not changed merely by caching.
Only supports the exact archived deterministic four-transform eval pipeline.
"""
from collections import OrderedDict
import random


def install(apis, gib):
    import torch
    from src.augmentations import RandomCLAHE, _HAS_CV2
    from torchvision import transforms
    if gib<=0:return {'enabled':False}
    if not _HAS_CV2:raise RuntimeError('OpenCV unavailable; cannot verify original CLAHE preprocessing')
    cap=int(gib*1024**3);cache=OrderedDict();used=0;checked=set();stats={'enabled':True,'hits':0,'misses':0,'bytes':0}
    originals={}
    for api in apis:
        cls=api.FishDataset
        if cls in originals:continue
        originals[cls]=cls.__getitem__
        def item(self,index,original=originals[cls]):
            nonlocal used
            if not self.return_metadata:return original(self,index)
            tr=getattr(self.transform,'transforms',None)
            if not (tr and len(tr)==4 and isinstance(tr[0],RandomCLAHE) and isinstance(tr[1],transforms.Resize) and isinstance(tr[2],transforms.ToTensor) and isinstance(tr[3],transforms.Normalize)):
                raise RuntimeError('Unexpected evaluation transforms: disable CACHE_EVAL_GIB rather than caching them')
            c=tr[0]
            if not(c.p==1. and c.clip_min==c.clip_max and len(c.tile_grid_sizes)==1):raise RuntimeError('Evaluation CLAHE is not deterministic')
            sig=(c.p,c.clip_min,c.clip_max,c.tile_grid_sizes,repr(tr[1]),repr(tr[2]),repr(tr[3]))
            rec=self.records[index];key=(rec.path,sig);label=self.identity_to_label[rec.identity]
            def advance(r):r.random();r.choice(c.tile_grid_sizes);r.uniform(c.clip_min,c.clip_max)
            if key in cache:
                stats['hits']+=1;advance(random);cache.move_to_end(key)
                return cache[key],label,rec.path,rec.identity
            stats['misses']+=1
            before=random.getstate();expected=random.Random();expected.setstate(before);advance(expected)
            out=original(self,index)
            if random.getstate()!=expected.getstate():raise RuntimeError('Unexpected eval transform RNG consumption; disable cache')
            tensor=out[0]
            if sig not in checked:
                # Verify identical output under another Python seed and exact
                # cache-hit RNG simulation. Preserve the real training RNG state.
                after=random.getstate();torch_before=torch.get_rng_state();random.seed(61397)
                try:
                    again=original(self,index)
                    if not torch.equal(tensor,again[0]) or not torch.equal(torch_before,torch.get_rng_state()):raise RuntimeError('Eval cache equivalence failed')
                finally:
                    random.setstate(after);torch.set_rng_state(torch_before)
                checked.add(sig)
                print('[EVAL CACHE AUDIT PASS] deterministic tensor and Python RNG sequence',flush=True)
            if not isinstance(tensor,torch.Tensor) or tensor.device.type!='cpu':raise RuntimeError('Unsupported cached image tensor')
            size=tensor.numel()*tensor.element_size()
            if size<=cap:
                while cache and used+size>cap:
                    _,old=cache.popitem(last=False);used-=old.numel()*old.element_size()
                cache[key]=tensor;used+=size;stats['bytes']=used
            return out
        cls.__getitem__=item
    return stats

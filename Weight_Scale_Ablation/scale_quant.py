"""Fixed E8M0 groups of 32, 8-element subgroups, ordinary FP4 E2M1 RNE."""
from dataclasses import dataclass, asdict
import torch

FACTORS = (0.5, 1.25, 1.5, 1.75, 2.0)

@dataclass
class Stats:
    elements: int = 0
    subgroups: int = 0
    selected: int = 0
    original_sse: float = 0.0
    selected_sse: float = 0.0
    original_sae: float = 0.0
    selected_sae: float = 0.0
    def add(self, other):
        for k in asdict(self):
            setattr(self, k, getattr(self, k) + getattr(other, k))
    def report(self):
        n = max(1, self.elements)
        return {**asdict(self), 'selected_pct': 100*self.selected/max(1,self.subgroups),
                'mxfp4_mse': self.original_sse/n, 'mse': self.selected_sse/n,
                'mxfp4_mae': self.original_sae/n, 'mae': self.selected_sae/n,
                'mse_reduction_pct': 100*(1-self.selected_sse/self.original_sse) if self.original_sse else 0.0}

class ScaleQuantizer:
    def __init__(self, device):
        self.levels = torch.tensor([0,.5,1,1.5,2,3,4,6], device=device, dtype=torch.float32)
        self.bounds = torch.tensor([.25,.75,1.25,1.75,2.5,3.5,5], device=device, dtype=torch.float32)
    def rne(self, x, s):
        y = (x.abs()/s).contiguous()
        idx = torch.bucketize(y,self.bounds,right=False)
        idx += ((y==.75)|(y==1.75)|(y==3.5)).long()
        return torch.copysign(self.levels[idx]*s,x)
    @torch.no_grad()
    def rows(self, weights, factor):
        """Input [rows,K]; do not cross row boundaries. None = MXFP4."""
        if weights.ndim != 2 or not weights.numel():
            raise ValueError('Expected nonempty 2-D row matrix')
        if factor is not None and factor not in FACTORS:
            raise ValueError('Unsupported scale factor')
        x = weights.float()
        if not torch.isfinite(x).all().item():
            raise ValueError('Nonfinite source weights')
        r,k = x.shape
        pad = (-k)%32
        xp = torch.nn.functional.pad(x,(0,pad))
        mask = (torch.arange(k+pad,device=x.device)<k).expand(r,-1).reshape(-1,4,8)
        b = xp.reshape(-1,4,8)
        amax = b.abs().amax(dim=(1,2),keepdim=True)
        # floor(log2(amax/4)); frexp is exact at powers of two.
        _, e = torch.frexp(amax)
        e = (e-3).clamp(-127,127)
        s = torch.ldexp(torch.ones_like(amax),e)
        s = torch.where(amax==0,torch.ones_like(s),s)
        q0 = self.rne(b,s)
        # Store simulated weights in model dtype. Score the actual stored values.
        q0 = q0.to(weights.dtype).float()
        err0 = (q0-b).double()
        sq0 = err0.square()
        if factor is None:
            q=q0
            chosen=torch.zeros_like(mask.any(-1))
        else:
            q1=self.rne(b,s*factor).to(weights.dtype).float()
            sq1=(q1-b).double().square()
            # Strictly lower subgroup SSE; ties select metadata=0.
            chosen=(sq1.masked_fill(~mask,0).sum(-1)<sq0.masked_fill(~mask,0).sum(-1)) & mask.any(-1)
            q=torch.where(chosen.unsqueeze(-1),q1,q0)
        err=(q-b).double()
        stats=Stats(elements=r*k, subgroups=int(mask.any(-1).sum().item()),
                    selected=int(chosen.sum().item()),
                    original_sse=float(sq0.masked_fill(~mask,0).sum().item()),
                    selected_sse=float(err.square().masked_fill(~mask,0).sum().item()),
                    original_sae=float(err0.abs().masked_fill(~mask,0).sum().item()),
                    selected_sae=float(err.abs().masked_fill(~mask,0).sum().item()))
        return q.reshape(r,k+pad)[:,:k].to(weights.dtype),stats
    @torch.no_grad()
    def quantize_linear(self, model, factor, chunk_elements=262144, include_head=False):
        """In-place fake quantization of distinct nn.Linear weights, not activations."""
        total=Stats(); layers=[]; seen=set()
        heads={'lm_head','classifier','score','classification_head','head','head_dist','predictions'}
        # Avoid mutating token embeddings through tied output weights unless explicitly requested.
        embeddings={m.weight.data_ptr() for m in model.modules() if isinstance(m,torch.nn.Embedding)}
        for name,m in model.named_modules():
            if not isinstance(m,torch.nn.Linear): continue
            w=m.weight
            if not include_head and (set(name.split('.')) & heads or w.data_ptr() in embeddings): continue
            key=w.data_ptr()
            if key in seen: continue
            seen.add(key)
            st=Stats(); batch=max(1,chunk_elements//w.shape[1])
            for start in range(0,w.shape[0],batch):
                part=w[start:start+batch]
                q,stat=self.rows(part,factor)
                part.copy_(q); st.add(stat)
            total.add(st); layers.append({'layer':name,**st.report()})
        if not layers: raise RuntimeError('No eligible Linear weights')
        return total.report(),layers

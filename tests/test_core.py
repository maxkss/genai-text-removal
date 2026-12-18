import numpy as np
import pytest
import torch
from text_removal.models import UNet,PatchGAN,masked_l1,composite,adversarial
from text_removal.evaluate import metrics
from text_removal.data import prepare


def test_synthesis_and_integrity(tmp_path):
    report=prepare(tmp_path,(4,4,4))
    assert report['samples']==12 and report['backgrounds']==6


def test_known_metrics():
    t=np.zeros((32,32,3),dtype=np.float32); m=np.zeros((32,32),dtype=bool); m[8:16,8:16]=True
    p=t.copy(); p[m]=.1
    values=metrics(p,t,m)
    assert values['masked_mae']==pytest.approx(.1)
    assert values['masked_psnr']==pytest.approx(20,abs=1e-5)
    assert values['outside_max']==0


def test_model_gradients_and_compositing():
    torch.set_num_threads(2); torch.manual_seed(3)
    g=UNet(8,64); d=PatchGAN(8)
    x=torch.rand(2,4,256,256); m=torch.zeros(2,1,256,256); m[:,:,60:120,40:160]=1
    s=torch.rand(2,3,256,256); target=torch.rand_like(s)
    pred=g(x); y=composite(s,pred,m)
    assert pred.shape==target.shape
    assert torch.equal(y*(1-m),s*(1-m))
    logits=d(x,y.detach()); assert logits.shape==(2,1,30,30)
    adversarial(logits,m,False).backward()
    assert all(p.grad is None for p in g.parameters())
    d.zero_grad(set_to_none=True)
    for p in d.parameters(): p.requires_grad_(False)
    loss=masked_l1(pred,target,m)+.01*adversarial(d(x,y),m,True)
    loss.backward()
    assert all(p.grad is None for p in d.parameters())
    assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for p in g.parameters())
    with pytest.raises(ValueError): masked_l1(pred,target,m*0)


def test_refiner_starts_exactly_at_baseline_and_has_gradient():
    from text_removal.models import ResidualRefiner,boundary_gradient_loss
    torch.set_num_threads(2)
    g=ResidualRefiner(8); x=torch.rand(2,4,64,64)
    y=g(x)
    assert torch.equal(y,x[:,:3])
    m=torch.ones(2,1,64,64); t=torch.zeros_like(y)
    loss=masked_l1(y,t,m)+.1*boundary_gradient_loss(y,t,m)
    loss.backward()
    assert torch.isfinite(g.out.weight.grad).all() and g.out.weight.grad.abs().sum()>0


def test_packed_dataset_matches_png(tmp_path):
    import json
    from PIL import Image
    from text_removal.data import sha
    from text_removal.dataset import TextDataset
    prepare(tmp_path,(4,2,2))
    rows=[json.loads(x) for x in (tmp_path/'manifest.jsonl').read_text().splitlines()]
    rows=[r for r in rows if r['split']=='train']
    packed=tmp_path/'packed'; packed.mkdir()
    data=[]
    for r in rows:
        source,target=[np.array(Image.open(tmp_path/r[k])).transpose(2,0,1) for k in ['source','target']]
        mask=np.array(Image.open(tmp_path/r['mask']))[None]
        data.append(np.concatenate([source,target,mask,source]))
    np.save(packed/'train.npy',np.stack(data))
    (packed/'index.json').write_text(json.dumps({'manifest_sha256':sha(tmp_path/'manifest.jsonl'),'splits':{'train':{'ids':[r['id'] for r in rows]}}}))
    png=TextDataset(tmp_path,'train'); fast=TextDataset(tmp_path,'train',packed=True)
    for i in range(len(png)):
        for key in ['x','source','target','mask']: assert torch.equal(png[i][key],fast[i][key])

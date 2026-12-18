import json
import torch
from text_removal.data import prepare
from text_removal.train import run


def test_epoch_resume_matches_uninterrupted(tmp_path):
    torch.set_num_threads(2)
    data=tmp_path/'data'; prepare(data,(4,2,2))
    cfg=dict(data=str(data),device='cpu',seed=19,base=8,cap=64,batch=2,epochs=2,lr=.0002,
             adv_weight=.01,amp=False,train_limit=2,val_limit=2,condition='gan',resume=None,stop_after=None)
    full=tmp_path/'full'; split=tmp_path/'split'
    run(dict(cfg,out=str(full)))
    run(dict(cfg,out=str(split),stop_after=1))
    run(dict(cfg,out=str(split),resume=str(split/'last.pt')))
    a=torch.load(full/'last.pt',weights_only=False); b=torch.load(split/'last.pt',weights_only=False)
    for key in ('model','disc'):
        for name in a[key]:
            assert torch.equal(a[key][name],b[key][name]), name
    assert a['step']==b['step']==2
    assert json.loads((split/'status.json').read_text())['status']=='completed'

import torch
from metrics import measure


def test_identity():
    x=torch.tensor([1.,2.,3.])
    r=measure(x,x,0,1)
    assert r['kl']==0 and r['delta_score']==0 and r['delta_probability']==0


def test_discordance():
    r=measure(torch.tensor([0.,-3.,8.]),torch.tensor([1.,2.,0.]),0,1)
    assert r['delta_score']>0 and r['delta_probability']<0 and r['kl']>0

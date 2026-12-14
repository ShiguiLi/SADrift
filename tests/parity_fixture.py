"""Deterministic tensors for public/historical-namespace comparison."""
import torch


class Tiny(torch.nn.Module):
    patch_size=2
    def __init__(self):
        super().__init__()
        self.queries=[]
    def forward(self,x,t,y):
        self.queries.append((x.detach().clone(),t.detach().clone(),y.detach().clone()))
        c=y[:,None,None,None]/1000.
        return .17*x+.12*torch.sin(x*(1+.4*c)+.3*t[:,None,None,None])+.03*c*torch.cos(2*x)


def initial():
    return torch.linspace(-1.1,1.3,2*4*8*8).reshape(2,4,8,8),torch.tensor([11,29])


def cases():
    for nodes in (5,20):
        for use_ou,strength in ((False,.75),(True,.75),(False,0.),(True,0.)):
            yield f'{nodes}-{use_ou}-{strength}',nodes,use_ou,strength,use_ou
        yield f'{nodes}-ou-disabled',nodes,False,.75,True


"""Run reconstructed historical imports in an isolated process for bitwise parity."""
import argparse
from pathlib import Path
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference-root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    sys.path.insert(0,str(args.reference_root))
    import torch
    from sadrift.ps_registry import PS01, PS02
    from sadrift.ps_sampling import RecipeSampler, integrate
    from parity_fixture import Tiny, initial, cases
    torch.set_num_threads(1)
    output={}
    for key, nodes, use_ou, strength, recipe_ou in cases():
        model=Tiny().eval()
        z,labels=initial()
        trace=[]
        sampler=RecipeSampler(model,PS02 if recipe_ou else PS01,use_ou=use_ou,strength=strength)
        before=torch.get_rng_state().clone()
        latent,calls=integrate(sampler,z,labels,nodes,trace=trace)
        assert torch.equal(before,torch.get_rng_state())
        output[key]=dict(latent=latent,trace=trace,calls=calls,queries=model.queries)
    torch.save(output,args.output)


if __name__=='__main__': main()


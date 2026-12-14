"""Invoke an existing ADM evaluator and local ImageNet reference without downloads."""
import argparse
from pathlib import Path
import subprocess
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--samples',type=Path,required=True,help='Packed uint8 sample NPZ')
    p.add_argument('--reference',type=Path,required=True,help='ImageNet-256 reference NPZ')
    p.add_argument('--evaluator',type=Path,required=True,help='Existing guided-diffusion evaluator.py')
    p.add_argument('--graph',type=Path,required=True,help='Existing classify_image_graph_def.pb')
    p.add_argument('--python',default=sys.executable,help='Interpreter with the evaluator dependencies')
    args=p.parse_args()
    for path in (args.samples,args.reference,args.evaluator,args.graph):
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.graph.name!='classify_image_graph_def.pb':
        raise ValueError('The native evaluator expects classify_image_graph_def.pb in its working directory')
    subprocess.run([args.python,str(args.evaluator.resolve()),str(args.reference.resolve()),
                    str(args.samples.resolve())],cwd=args.graph.resolve().parent,check=True)


if __name__=='__main__': main()

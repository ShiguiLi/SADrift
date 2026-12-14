"""Single-GPU SiT-XL/2 ImageNet-256 sampling with the frozen SADrift backend."""
import argparse
import json
from pathlib import Path


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--vae', type=Path, required=True, help='Local sd-vae-ft-ema directory')
    p.add_argument('--use-ou', action='store_true', help='Enable the optional calibrated OU extension')
    p.add_argument('--nodes', type=int, choices=[5,20], default=20)
    p.add_argument('--num-samples', type=int, default=8)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--seed', type=int, default=2)
    p.add_argument('--cfg-scale', type=float, default=1.5)
    p.add_argument('--strength', type=float, default=.75)
    p.add_argument('--class-id', type=int, help='Optional fixed class; omit for ImageNet protocol')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--output', type=Path, default=Path('example_outputs/sit'))
    p.add_argument('--pack-npz', action='store_true')
    return p


def main():
    args = parser().parse_args()
    if args.num_samples < 1 or args.batch_size < 1:
        raise ValueError('Positive sample count and batch size required')
    if not args.checkpoint.is_file() or not args.vae.is_dir():
        raise FileNotFoundError('Supply existing local checkpoint and VAE paths')
    import torch
    from PIL import Image
    from diffusers.models import AutoencoderKL
    from sadrift.sit import sample
    from sadrift._sit_backend.model import SiT_models
    device = torch.device(args.device)
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable')
        torch.cuda.set_device(device)
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    # Preserve historical seed timing: seed before model and VAE construction.
    torch.manual_seed(args.seed)
    model = SiT_models['SiT-XL/2'](input_size=32, num_classes=1000, learn_sigma=True).to(device)
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    model.load_state_dict(state.get('ema', state), strict=True)
    model.eval()
    vae = AutoencoderKL.from_pretrained(str(args.vae), local_files_only=True).to(device).eval()
    vae.enable_slicing()
    args.output.mkdir(parents=True, exist_ok=False)
    images_dir = args.output/'images'
    images_dir.mkdir()
    records = []
    batches = (args.num_samples+args.batch_size-1)//args.batch_size
    for batch in range(batches):
        n = args.batch_size  # keep the full historical batch on the last draw
        z = torch.randn(n,4,32,32,device=device)
        labels = torch.randint(0,1000,(n,),device=device)
        if args.class_id is not None:
            labels.fill_(args.class_id)
        cpu_rng = torch.get_rng_state().clone()
        cuda_rng = torch.cuda.get_rng_state(device).clone() if device.type=='cuda' else None
        result = sample(model,z,labels,nodes=args.nodes,cfg_scale=args.cfg_scale,
            seed=args.seed,batch_index=batch,strength=args.strength,
            use_ou=args.use_ou)
        assert result.paired_cfg_nfe == 2*(args.nodes-1)
        assert torch.equal(cpu_rng,torch.get_rng_state())
        if cuda_rng is not None:
            assert torch.equal(cuda_rng,torch.cuda.get_rng_state(device))
        decoded = vae.decode(result.latents/.18215).sample
        images = torch.clamp(127.5*decoded+128.,0,255).permute(0,2,3,1).to('cpu',dtype=torch.uint8).numpy()
        for j, frame in enumerate(images):
            index = batch*n+j
            if index < args.num_samples:
                Image.fromarray(frame).save(images_dir/f'{index:06d}.png')
        records.append(dict(batch=batch, method=result.method, nodes=args.nodes,
            paired_cfg_nfe=result.paired_cfg_nfe, gaussian_draws=result.gaussian_draws,
            algorithm_stream_seed=result.algorithm_stream_seed,
            global_input_rng_unchanged=True, prediction_coordinate=result.prediction_coordinate,
            labels=labels.tolist(), intervals=result.intervals))
        (args.output/'diagnostics.json').write_text(json.dumps(records,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        print(f'DONE batch={batch} paired_cfg_nfe={result.paired_cfg_nfe}',flush=True)
    if args.pack_npz:
        from sadrift._sit_backend.packing import create_npz_from_sample_folder
        create_npz_from_sample_folder(images_dir,args.num_samples)
    print('Saved',args.num_samples,'images to',args.output)


if __name__=='__main__': main()


# SiT sampling and evaluation protocol

The historical 50k scores use one GPU, seed=2, random ImageNet labels, CFG=1.5,
batch=3125, SiT-XL/2 pretrained EMA weights, and the local `sd-vae-ft-ema` VAE.
Use an existing compatible runtime for historical comparisons; record PyTorch,
Diffusers, timm, device and asset identity when running a new evaluation.

## Inference environment and pretrained assets

SADrift can be installed into the environment already used to run SiT with
`python -m pip install --no-deps -e .`. The SiT model definition is bundled;
only the pretrained checkpoint and VAE need to be obtained separately. For a
fresh environment, first choose the appropriate PyTorch build from
[pytorch.org](https://pytorch.org/get-started/locally/), then install `.[sit]`.
That extra includes Diffusers, timm, NumPy, Pillow and tqdm.

Download the checkpoint using the
[official SiT instructions](https://github.com/willisma/SiT), and the complete
[SD VAE model directory](https://huggingface.co/stabilityai/sd-vae-ft-ema).
The sample commands below use relative paths under `./assets/`; the CLI also
accepts your existing asset locations.

## Image sampling

The clean public CLI uses the same numerical backend and seed timing. It seeds
before model/VAE construction, draws one full float32 `[3125,4,32,32]` noise batch
then labels per batch, and retains a full final draw before discarding excess
images. Input RNG is checked around sampling. OU stream indices use the actual
batch index. The ImageNet protocol must omit `--class-id`.

```bash
python examples/sit_imagenet256.py \
  --checkpoint ./assets/SiT-XL-2-256x256.pt --vae ./assets/sd-vae-ft-ema \
  --nodes 5 --num-samples 50000 --batch-size 3125 --seed 2 \
  --cfg-scale 1.5 --pack-npz --output ./example_outputs/sit_n05

python examples/sit_imagenet256.py \
  --checkpoint ./assets/SiT-XL-2-256x256.pt --vae ./assets/sd-vae-ft-ema \
  --nodes 20 --num-samples 50000 --batch-size 3125 --seed 2 \
  --cfg-scale 1.5 --pack-npz --output ./example_outputs/sit_n20
```

Run the OU extension in a separate new output directory with `--use-ou`.
5/20 nodes mean 4/19 intervals and 8/38 paired-CFG evaluations, respectively.
SiT evaluates both CFG branches in one combined model batch per stage. CFG
applies to the first three channels; the fourth conditional channel is retained.
The decode scale is `latent/0.18215`; pixel conversion uses the retained
`clamp(127.5*decoded+128,0,255)` then uint8 arithmetic.

Packing makes a uint8 `[50000,256,256,3]` NPZ. It can require substantial host
memory; small examples do not demonstrate batch3125 capacity. The CLI does not
automatically delete generated images or overwrite an existing output directory.

## ADM evaluation environment

The inference extras do not install TensorFlow or the ADM evaluation runtime.
Use an existing compatible ADM environment, or prepare a separate environment
with TensorFlow and the dependencies specified by the
[upstream evaluator](https://github.com/openai/guided-diffusion/tree/main/evaluations).
`examples/evaluate_sit.py` can launch that environment through its `--python`
argument while leaving the inference environment unchanged.

Evaluation uses the ADM evaluator from
[openai/guided-diffusion](https://github.com/openai/guided-diffusion), its
`VIRTUAL_imagenet256_labeled.npz` reference and `classify_image_graph_def.pb`.
Provide existing assets and an interpreter with the evaluator dependencies:

```bash
python examples/evaluate_sit.py \
  --samples ./example_outputs/sit_n20/images.npz \
  --reference ./assets/VIRTUAL_imagenet256_labeled.npz \
  --evaluator ./third_party/guided-diffusion/evaluations/evaluator.py \
  --graph ./assets/classify_image_graph_def.pb
```

Check the actual NPZ path printed by the packer. `--python` can select a separate
evaluation interpreter. The graph directory is the evaluator's working directory;
this helper downloads nothing. Compare FID, sFID, IS, Precision and Recall using
the same reference, graph and evaluator version.

Historical metrics are curated in `evaluation/sit_metrics.json`; raw archives and
private deployment paths are deliberately not part of the public repository.
No new 50k run or GPU image-quality evaluation was performed for this release.
Exact equivalence to the paper's original table execution protocol remains
unverified; these scores describe the Heun-stage extension.

## Paper Heun reference in the README

`evaluation/heun_paper_reference.json` transcribes the 5/20 Heun2 baseline rows
from Table 1: FID 14.64/2.20, respectively. These are published references, not
new baseline runs made with this release. The paper labels that column NFE;
the released sampler's `nodes` include both endpoints. The README figure retains
the reported 5/20 labels and explicitly identifies the paper source. No
same-compute percentage improvement is claimed without reconciling the
execution protocols. No 10-step result for the released SADrift sampler is
available in these records.


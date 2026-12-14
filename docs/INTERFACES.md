# SiT inference API

`sadrift.sit.sample(model,z,labels,...)` or `SADrift(...).sample(...)` invokes the
verified stage sampler. The model must be in eval mode and implement SiT's raw
four-channel velocity contract and `patch_size`. Input latents are float32/float64
`[B,4,H,W]` with long class labels `[B]` on the same device. The published scores
use the XL/2 checkpoint, 32x32 latents and 256x256 decoded images.

Use `nodes`, `cfg_scale`, `beta`, `kappa`, `strength`, `seed`, `batch_index` and
`use_ou`. Defaults are `20,1.5,.9,1,.75,2,0,False`. Input noise/label generation
belongs to the caller. `sadrift.heun_stage` exposes this same entry point and the
internal stage objects for inspection.

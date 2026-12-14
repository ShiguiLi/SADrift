# Third-party notices

The retained SiT backbone in `src/sadrift/_sit_backend/model.py` derives from
[willisma/SiT](https://github.com/willisma/SiT) and the DiT backbone. Its original
MIT notice is retained in `src/sadrift/_sit_backend/SiT_LICENSE.txt`.

The internal data-alignment modules retain their existing MIT file headers.
They are namespaced under `sadrift._sit_backend` and do not install a conflicting
top-level `difa` package.

The evaluation helper invokes an externally supplied evaluator from the
MIT-licensed [openai/guided-diffusion](https://github.com/openai/guided-diffusion).
No evaluator binary, Inception graph, dataset or model weights are bundled.
PyTorch, Diffusers, timm, Pillow and other runtime packages retain their own
licenses. Pretrained weights and VAE assets remain subject to their providers'
terms, including [sd-vae-ft-ema](https://huggingface.co/stabilityai/sd-vae-ft-ema).


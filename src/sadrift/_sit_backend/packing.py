"""Streaming PNG-to-NPZ packing from the existing SiT research pipeline."""
import os
from pathlib import Path
import zipfile

def create_npz_from_sample_folder(sample_dir, num=50_000):
    """Write arr_0 one PNG at a time instead of holding 50k images in RAM."""
    import numpy as np
    from PIL import Image

    if num <= 0:
        raise ValueError("num must be positive")
    folder = Path(sample_dir)
    target = Path(str(folder) + ".npz")
    partial = Path(str(target) + ".partial")
    shape = None
    with zipfile.ZipFile(partial, "w", compression=zipfile.ZIP_STORED,
                         allowZip64=True) as archive:
        with archive.open("arr_0.npy", "w", force_zip64=True) as stream:
            for index in range(num):
                with Image.open(folder / f"{index:06d}.png") as image:
                    frame = np.asarray(image, dtype=np.uint8)
                if shape is None:
                    shape = frame.shape
                    if len(shape) != 3 or shape[-1] != 3:
                        raise ValueError("Expected RGB PNG samples")
                    np.lib.format.write_array_header_1_0(stream, {
                        "descr": "|u1", "fortran_order": False,
                        "shape": (num, *shape),
                    })
                if frame.shape != shape:
                    raise ValueError(f"Inconsistent PNG shape at sample {index}")
                stream.write(frame.tobytes())
                if (index + 1) % 5000 == 0:
                    print(f"Building NPZ: {index + 1}/{num}", flush=True)
    os.replace(partial, target)
    print(f"Saved {target} [shape={(num, *shape)}].", flush=True)
    return str(target)


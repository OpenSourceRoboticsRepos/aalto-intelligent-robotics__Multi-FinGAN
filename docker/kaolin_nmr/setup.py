"""Build only the part of Kaolin v0.1 that Multi-FinGAN uses: the Neural Mesh Renderer.

datasets/dataset.py uses kaolin.graphics.NeuralMeshRenderer and
kaolin.graphics.nmr.util.get_points_from_angles to render the synthetic training/test
images. The full Kaolin v0.1 package (torch 1.2-1.4 era, many CUDA/Cython extensions and
pinned old dependencies) is not needed; this setup.py packages the original v0.1 sources of
those two modules plus the NMR rasterizer CUDA extension. Run it from a directory that
contains a ``kaolin/`` tree laid out by the Dockerfile (see there).
"""
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="kaolin",
    version="0.1.0+nmr",
    packages=["kaolin", "kaolin.graphics", "kaolin.graphics.nmr", "kaolin.graphics.nmr.cuda"],
    ext_modules=[
        CUDAExtension("kaolin.graphics.nmr.cuda.rasterize_cuda", [
            "kaolin/graphics/nmr/cuda/rasterize_cuda.cpp",
            "kaolin/graphics/nmr/cuda/rasterize_cuda_kernel.cu",
        ]),
    ],
    cmdclass={"build_ext": BuildExtension},
)

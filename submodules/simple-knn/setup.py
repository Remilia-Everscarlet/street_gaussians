#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os

from setuptools import setup
from torch.utils.cpp_extension import (
    BuildExtension, CppExtension, CUDAExtension, IS_HIP_EXTENSION, ROCM_HOME,
)

extension = CUDAExtension
options = {}
if IS_HIP_EXTENSION:
    # Compile the shared .cu files directly with hipcc, without in-place hipify.
    extension = CppExtension
    options = {
        "include_dirs": [os.path.join(ROCM_HOME, "include")],
        "library_dirs": [os.path.join(ROCM_HOME, "lib")],
        "libraries": ["amdhip64", "c10_hip", "torch_hip"],
    }

cxx_compiler_flags = []

if os.name == 'nt':
    cxx_compiler_flags.append("/wd4624")

setup(
    name="simple_knn",
    ext_modules=[
        extension(
            name="simple_knn._C",
            sources=["spatial.cu", "simple_knn.cu", "ext.cpp"],
            extra_compile_args={"nvcc": [], "cxx": cxx_compiler_flags},
            **options,
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)

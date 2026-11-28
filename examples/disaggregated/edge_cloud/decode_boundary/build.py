# SPDX-License-Identifier: Apache-2.0
"""Build the optional benchmark operator in the specified experiment directory."""

import os
import sys
from pathlib import Path

import torch_npu
from torch.utils.cpp_extension import load

build = Path(sys.argv[1]).resolve()
build.mkdir(parents=True, exist_ok=True)
npu = Path(torch_npu.__file__).parent
cann = Path(os.environ["ASCEND_HOME_PATH"])
source = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parents[4]
adapter = source / "csrc/aclnn_torch_adapter"
load(name="edge_cloud_norm_out", sources=[str(Path(__file__).with_name("norm_out.cpp")),
                                          str(adapter / "NPUBridge.cpp"), str(adapter / "NPUStorageImpl.cpp")],
     build_directory=str(build), is_python_module=False, verbose=True,
     extra_include_paths=[str(npu / "include"), str(source / "csrc"),
                          str(cann / "include"), str(cann / "aarch64-linux/include")],
     extra_ldflags=["-L" + str(npu / "lib"), "-ltorch_npu"], extra_cflags=["-O1", "-g0"])

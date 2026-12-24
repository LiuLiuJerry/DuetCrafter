#!/usr/bin/env bash
set -euo pipefail

project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${CONDA_PREFIX:?Activate the duetcrafter Conda environment first}"
: "${TORCH_CUDA_ARCH_LIST:?Set TORCH_CUDA_ARCH_LIST for your GPU, e.g. 8.9 or 12.0}"
command -v nvcc
command -v c++
command -v git
python -m pip install --index-url https://download.pytorch.org/whl/cu128 \
    torch==2.8.0 torchvision==0.23.0
python -m pip install -r "$project/requirements-cuda.txt"
python -m pip install \
    'https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3%2Bcu12torch2.8cxx11abiTRUE-cp311-cp311-linux_x86_64.whl'

build="$(mktemp -d)"
trap 'rm -rf -- "$build"' EXIT

install_extension() {
    local repository="$1" revision="$2" name="$3" directory="${4:-.}"
    local -a pip_options=(--no-build-isolation)
    if [[ "$directory" == o-voxel ]]; then
        # Upstream metadata points at unpinned CuMesh and FlexGEMM Git heads.
        # Their pinned builds and the other runtime dependencies are installed above.
        pip_options+=(--no-deps)
    fi
    git clone --no-checkout "$repository" "$build/$name"
    git -C "$build/$name" checkout --detach "$revision"
    git -C "$build/$name" submodule update --init --recursive
    python -m pip install "${pip_options[@]}" "$build/$name/$directory"
}

export MAX_JOBS="${MAX_JOBS:-4}"
install_extension https://github.com/ashawkey/cubvh.git 7855c000f95e43742081060d869702b2b2b33d1f cubvh
install_extension https://github.com/JeffreyXiang/CuMesh.git c4ad6125924fcedfd13f0bd61520ca2d24eb7a87 CuMesh
install_extension https://github.com/NVlabs/nvdiffrast.git 253ac4fcea7de5f396371124af597e6cc957bfae nvdiffrast
install_extension https://github.com/JeffreyXiang/FlexGEMM.git 6dd94a859c26ee8246888502eada3dd8ad85532e FlexGEMM
install_extension https://github.com/microsoft/TRELLIS.2.git 75fbf0183001ed9876c8dbb35de6b68552ee08bd texture o-voxel
python -m pip check

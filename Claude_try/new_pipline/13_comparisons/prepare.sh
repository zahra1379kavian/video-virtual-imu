#!/usr/bin/env bash
# Run via run.sh. Fetch public code, weights and regressors only. Participant data never leave the host.
set -euo pipefail
: "${gp:?}" "${VIRTUAL_IMU_STUDY_STORE:?}"
mkdir -p private
check_repo() {
    local dest="private/$1" url="$2" revision="$3"
    if [[ ! -d "$dest/.git" ]]; then
        git init -q "$dest"
        git -C "$dest" fetch -q --depth 1 "$url" "$revision"
        git -C "$dest" checkout -q --detach FETCH_HEAD
    fi
    [[ $(git -C "$dest" rev-parse HEAD) == "$revision" ]]
    git -C "$dest" diff --quiet HEAD
}
fetch_weight() {
    local target="private/$1.part"
    if [[ ! -s "$target" ]]; then
        curl --fail --show-error --location --retry 3 --output "$target.incoming" \
            "https://drive.usercontent.google.com/download?id=$1&export=download&confirm=t"
        printf '%s  %s\n' "$2" "$target.incoming" | sha256sum --check
        mv "$target.incoming" "$target"
    fi
    printf '%s  %s\n' "$2" "$target" | sha256sum --check
}
check_repo wham https://github.com/yohanshin/WHAM.git 2b54f7797391c94876848b905ed875b154c4a295
check_repo smoothnet https://github.com/cure-lab/SmoothNet.git c03e93e8a14f55b9aa087dced2751a7a5e2d50b0
fetch_weight 19qkI-a6xuwob9_RFNSPWf1yWErwVVlks 91d250d2d298b00f200aa39df36253b55ca434188c2934d8e91e5e0777fb67fd
fetch_weight 1pbmzRbWGgae6noDIyQOnohzaVnX_csUZ 533a8b6b05ba3bc3d35c1dcaec757a4164a669625116a16d30d7642f3b200c8c
fetch_weight 106MnTXFLfMlJ2W7Fvw2vAlsUuQFdUe6k 3bfe43db4ee320f277d792b2252a4f4bb10ddefd46c023ff61d3781be7f42a58
mkdir -p private/wham/dataset
tar -xzf private/1pbmzRbWGgae6noDIyQOnohzaVnX_csUZ.part -C private/wham/dataset body_models/J_regressor_{wham,h36m,feet}.npy
body="$VIRTUAL_IMU_STUDY_STORE/checkpoints/body_models/smpl"
test -r "$body/SMPL_NEUTRAL.pkl"
link=private/wham/dataset/body_models/smpl
if [[ ! -e "$link" ]]; then ln -s "$body" "$link"; fi
[[ "$(readlink -f "$link")" == "$(readlink -f "$body")" ]]
if [[ ! -d private/deps/loguru ]]; then
    "$gp" -m pip install --no-deps --target private/deps 'loguru==0.7.3' 'progress==1.6.1'
fi

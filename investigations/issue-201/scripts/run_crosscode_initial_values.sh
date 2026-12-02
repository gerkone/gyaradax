#!/usr/bin/env bash
# Run from the repository root, passing a new archive directory and an available GPU index.
set -euo pipefail
out=${1:?supply a new archive directory}
gpu=${2:?supply a GPU index}
mkdir -m 700 "$out"
out=$(realpath "$out")
mkdir "$out/validation" "$out/zonal-verified"
git archive 8232d5d125718acc780b8784ed930634504c9a03 scripts/validation | tar x -C "$out/validation"
lib="$out/validation/scripts/validation"
export PYTHONPATH="$PWD:$lib:$lib/codes"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_ENABLE_X64=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$gpu" XLA_PYTHON_CLIENT_PREALLOCATE=false
hub=/system/user/publicwork/galletti/gkcodes
export CGYRO_ENV_GPU="$hub/cgyro/env.sh" GKW_ENV="$hub/gkw/env.sh" GKW_BIN="$hub/gkw/bin/gkw.x"
export VALIDATION_MPI_FLAGS='--bind-to none --mca pml ob1 --mca btl self,vader --mca btl_vader_single_copy_mechanism none --mca mtl ^ofi'
py=/system/apps/userenv/volkmann/gyaradax_env/bin/python
r=investigations/issue-201/scripts
zonal() {
    local method=$1 case_name=$2 folder=$out
    shift 2
    if [[ $method == corrected ]]; then folder="$out/zonal-verified"; fi
    "$py" -B "$r/zonal_reference.py" "$method" "$case_name" "$folder" --gpu "$gpu" "$@"
}
for case_name in long orbit gam; do
    zonal gkw "$case_name"
    for method in corrected native cgyro; do
        zonal "$method" "$case_name"
        zonal "$method" "$case_name" --fine
    done
done
zonal gkw elongated
for method in off corrected native cgyro; do zonal "$method" elongated --fine; done
for strength in 0 1; do zonal gkw long --strength "$strength"; done
for case_name in candy-q1 candy-q1.5; do
    zonal cgyro "$case_name"
    zonal cgyro "$case_name" --fine
    for method in corrected native; do zonal "$method" "$case_name" --fine; done
done
for case_name in long orbit; do
    zonal off "$case_name" --fine
    for method in native corrected; do zonal "$method" "$case_name" --fine --nvpar 320; done
done
for method in off corrected; do zonal "$method" long --fine --ntheta 96; done
for start in 10 40 80; do zonal corrected long --fine --switch-at "$start"; done
for strength in .01 .1 .3; do zonal corrected long --fine --strength "$strength"; done
for n in 32 64; do
    for k in .5 1; do
        for method in gyaradax cgyro; do "$py" -B "$r/slab_initial_value.py" "$method" "$k" "$n" "$out" --gpu "$gpu"; done
    done
done
for m in 2 4; do
    for n in 64 128; do
        if [[ $m == 2 && $n == 128 ]]; then continue; fi
        opts=()
        if [[ $n == 128 ]]; then opts=(--fine); fi
        "$py" -B "$r/cgyro_inertial_harmonic.py" "$out" "$m" "$n" "$gpu"
        for method in apar-native apar-centered; do
            "$py" -B "$r/em_geometry_benchmark.py" inertial-harmonic "$out/em-$method-$m-$n.npz" --model "$method" --harmonic "$m" "${opts[@]}"
        done
    done
done
for method in apar-native apar-centered; do
    "$py" -B "$r/em_geometry_benchmark.py" inertial-harmonic "$out/em-$method-4-256.npz" --model "$method" --harmonic 4 --ntheta 256
done
"$py" -B "$r/crosscode_initial_value_score.py" "$out" "$out"

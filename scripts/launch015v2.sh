set -eu
test -z "$(git status --porcelain)"
C="$V/full"
mkdir "$C"
export OPENBLAS_NUM_THREADS=1
{ git rev-parse HEAD; sha256sum "$D"/{raw.manifest,b1/audit.json} "$V"/{pair-0.pt,results.json,launch.sh} "$A"/c2/[pf]*:*.json*; nvidia-smi; } > "$C/manifest"
worker(){
 gpu=$1
 shift
 for job in "$@";do
 CUDA_VISIBLE_DEVICES=$gpu $P -u scripts/full015v2.py "$C" full "$job" > "$C/$job.log" 2>&1 || echo "$job failed"
 done
}
CUDA_VISIBLE_DEVICES=0 $P -u scripts/full015v2.py "$C" smoke pascal_part:0 paco_part:0 > "$C/check0.log" 2>&1 &
first=$!
CUDA_VISIBLE_DEVICES=1 $P -u scripts/full015v2.py "$C" smoke fss:0 > "$C/check1.log" 2>&1 &
second=$!
wait "$first"
wait "$second"
worker 0 pascal_part:0 paco_part:2 &
worker 0 paco_part:0 pascal_part:2 &
worker 1 fss:0 pascal_part:1 pascal_part:3 &
worker 1 paco_part:1 paco_part:3 &
wait

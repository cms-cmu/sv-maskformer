#!/bin/bash
# Evaluates a trained SV MaskFormer run on several evaluation datasets, one at a time, inside the CVMFS image, and
# publishes one plot folder per dataset in the run's web evaluation folder. Runs on any machine with a GPU and EOS:
# an lxplus-gpu node (interactively, in tmux) or a CERN HTCondor GPU job (jobs/eval_sv_condor.sub).
#
#   bash jobs/eval_sv.sh <run_dir> <dataset_list.txt> [extra `maskformer evaluate` / Lightning arguments...]
#   bash jobs/eval_sv.sh <run_dir> <list> --plot-max-events 50 --data.num_test 50      # smoke test
#
# <run_dir>   training-run folder with config.yaml and ckpts/*.ckpt (the best checkpoint, lowest val_loss in the
#             file name, is used; --ckpt-path overrides it)
# <list>      one dataset per line: `<path> [name]`, blank lines and # comments ignored. <path> is a parquet file or
#             a directory of them (e.g. .../<dataset>/parquet/test). The name labels the output folders; without it:
#             <dataset> for .../<dataset>/parquet/test, <dataset>_<split> for .../<dataset>/parquet/{train,val},
#             the file stem for a file, the folder name otherwise. Names must be unique within the list.
#
# Outputs of each dataset <name>:
#   <run_dir>/eval/<name>/<ckpt_stem>__test_<name>.parquet       predictions (moved from ckpts/)
#   <run_dir>/eval/<name>/<ckpt_stem>__test_<name>_losses.json   mean test losses
#   <run_dir>/eval/<name>/eval.log                               output of the run
#   $WWW_ROOT/<run_name>/evaluation/<name>/                      plots, metrics.json, summary.txt
# and, over all datasets, $WWW_ROOT/<run_name>/evaluation/comparison.{txt,json} (headline metrics side by side).
# WWW_ROOT defaults to /eos/user/<initial>/$USER/www/plots/ml4reco/sv-maskformers; PLOT_ROOT overrides the whole
# evaluation folder. The web index is copied with pb_copy_index.py at the end (PB_COPY_INDEX, default the one in
# the caller's www/php-plots/bin). The `evaluation/test/` folder written by the training job is left alone unless a
# dataset is named `test`.
# A failing dataset is reported and skipped; the exit code is non-zero if any failed.
#
# GPU: flash attention needs bf16, the evaluation runs in fp32, so the encoder always uses the torch attention
# backend (same maths; --attn-type torch, a later --attn-type in the extra arguments wins).
# EOS: the Kerberos FILE: cache ($KRB5CCNAME, else $XDG_RUNTIME_DIR/krb5cc) is bound into the container; without
# it every EOS path is "Permission denied" and jsonargparse reports the config as "File does not exist". kinit first.

set -u
BASE_PATH=${BASE_PATH:-$(realpath "$(dirname "${BASH_SOURCE[0]}")/..")}
RUN_DIR=${1:?usage: bash jobs/eval_sv.sh <run_dir> <dataset_list.txt> [extra args...]}
LIST=${2:?usage: bash jobs/eval_sv.sh <run_dir> <dataset_list.txt> [extra args...]}
shift 2
EXTRA_ARGS=("$@")

APPTAINER_IMAGE=${APPTAINER_IMAGE:-/cvmfs/unpacked.cern.ch/gitlab-registry.cern.ch/cms-cmu/hgcal-ml4reco/hgcal-offline-reco:3.12-latest}
WWW_ROOT=${WWW_ROOT:-/eos/user/${USER:0:1}/$USER/www/plots/ml4reco/sv-maskformers}
PB_COPY_INDEX=${PB_COPY_INDEX:-/eos/user/${USER:0:1}/$USER/www/php-plots/bin/pb_copy_index.py}
# relative paths: the current folder, else the repo (a condor job starts in its scratch folder)
[ ! -e "$LIST" ] && [ -e "$BASE_PATH/$LIST" ] && LIST=$BASE_PATH/$LIST
[ ! -e "$RUN_DIR" ] && [ -e "$BASE_PATH/$RUN_DIR" ] && RUN_DIR=$BASE_PATH/$RUN_DIR
RUN_DIR=$(realpath "${RUN_DIR%/}")
LIST=$(realpath "$LIST")
[ -f "$LIST" ] || { echo "ERROR: dataset list $LIST not found" >&2; exit 1; }
RUN_NAME=$(basename "$RUN_DIR")
PLOT_ROOT=${PLOT_ROOT:-$WWW_ROOT/$RUN_NAME/evaluation}
cd "$BASE_PATH" || exit 1

# ---- preflight ----------------------------------------------------------------------------------------------------
nvidia-smi || { echo "ERROR: no GPU visible; run on lxplus-gpu.cern.ch or through jobs/eval_sv_condor.sub" >&2; exit 1; }
[ -f "$RUN_DIR/config.yaml" ] || { echo "ERROR: $RUN_DIR/config.yaml not found" >&2; exit 1; }
ls "$RUN_DIR"/ckpts/*.ckpt >/dev/null 2>&1 || { echo "ERROR: no checkpoints in $RUN_DIR/ckpts" >&2; exit 1; }

KRB5CC=${KRB5CCNAME:-}; KRB5CC=${KRB5CC#FILE:}
if [ -z "${KRB5CCNAME:-}" ] || [ "$KRB5CC" = "${KRB5CCNAME:-}" ]; then
  KRB5CC=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/krb5cc
fi
[ -f "$KRB5CC" ] || { echo "ERROR: Kerberos cache $KRB5CC not found; run kinit" >&2; exit 1; }
klist -s -c "FILE:$KRB5CC" || { echo "ERROR: Kerberos ticket in $KRB5CC is not valid; run kinit" >&2; exit 1; }

# dataset list -> paths and names
default_name() {
  local p=${1%/} base parent
  base=$(basename "$p"); parent=$(basename "$(dirname "$p")")
  if [ -d "$p" ] && [ "$parent" = parquet ] && [[ "$base" =~ ^(train|val|test)$ ]]; then
    local ds; ds=$(basename "$(dirname "$(dirname "$p")")")
    [ "$base" = test ] && echo "$ds" || echo "${ds}_$base"
  elif [ -d "$p" ]; then echo "$base"
  else echo "${base%.parquet}"
  fi
}
PATHS=(); NAMES=(); BAD=0
while read -r p n _; do
  [ -z "${p:-}" ] && continue
  if [ ! -e "$p" ]; then echo "ERROR: dataset not found: $p" >&2; BAD=1; continue; fi
  if [ -d "$p" ] && ! ls "$p"/*.parquet >/dev/null 2>&1; then echo "ERROR: no parquet files in $p" >&2; BAD=1; continue; fi
  n=${n:-$(default_name "$p")}
  for m in "${NAMES[@]}"; do [ "$m" = "$n" ] && { echo "ERROR: dataset name $n used twice; give one an explicit name" >&2; BAD=1; }; done
  PATHS+=("${p%/}"); NAMES+=("$n")
done < <(grep -v -E '^\s*(#|$)' "$LIST")
[ "$BAD" -eq 0 ] || exit 1
[ ${#PATHS[@]} -gt 0 ] || { echo "ERROR: no datasets in $LIST" >&2; exit 1; }

BINDINGS=(-B /cvmfs -B /tmp -B "$BASE_PATH" -B "$(dirname "$KRB5CC")")
for b in "/eos/user/${USER:0:1}/$USER" /eos/cms/store/group/phys_btag /etc/sysconfig/ngbauth-submit ${_CONDOR_SCRATCH_DIR:-} ${EXTRA_BINDS:-}; do
  [ -e "$b" ] && BINDINGS+=(-B "$b")
done
# datasets and the run folder outside the default bindings
for p in "$RUN_DIR" "${PATHS[@]}"; do
  case "$p" in /eos/user/${USER:0:1}/$USER/*|/eos/cms/store/group/phys_btag/*|"$BASE_PATH"/*|/tmp/*) ;;
    *) BINDINGS+=(-B "$(dirname "$p")") ;; esac
done
export APPTAINERENV_PYTHONPATH="$BASE_PATH/src"
export APPTAINERENV_HGCAL_REPO_ROOT="$BASE_PATH"
export APPTAINERENV_KRB5CCNAME="FILE:$KRB5CC"

echo "Code:     $BASE_PATH"
echo "Run:      $RUN_DIR"
echo "Datasets: ${#PATHS[@]} from $LIST"
for i in "${!PATHS[@]}"; do echo "  ${NAMES[$i]}  <-  ${PATHS[$i]}"; done
echo "Plots:    $PLOT_ROOT/<name>/"
echo "Image:    $APPTAINER_IMAGE"
echo "Krb5:     $KRB5CC"
echo "Extra:    ${EXTRA_ARGS[*]:-}"

if ! apptainer exec "${BINDINGS[@]}" "$APPTAINER_IMAGE" test -r "$RUN_DIR/config.yaml"; then
  echo "ERROR: $RUN_DIR/config.yaml is not readable inside the container (EOS/Kerberos binding)" >&2
  exit 1
fi

# ---- evaluation loop ----------------------------------------------------------------------------------------------
FAILED=()
for i in "${!PATHS[@]}"; do
  TEST_PATH=${PATHS[$i]}; NAME=${NAMES[$i]}
  OUT_DIR=$RUN_DIR/eval/$NAME
  PLOT_DIR=$PLOT_ROOT/$NAME
  mkdir -p "$OUT_DIR" "$PLOT_DIR"
  echo "=================================================================================="
  echo "[$NAME] $TEST_PATH -> $OUT_DIR (plots: $PLOT_DIR) $(date)"
  # --data.data_dir null: an explicit test path, never a share of a data_dir from the config
  apptainer exec --nv "${BINDINGS[@]}" --pwd "$BASE_PATH" "$APPTAINER_IMAGE" \
    python -m sv evaluate -c "$RUN_DIR/config.yaml" --root-dir "$RUN_DIR" \
      --test-path "$TEST_PATH" --test-suff "$NAME" --plot-dir "$PLOT_DIR" \
      --num-workers 0 --attn-type torch --data.data_dir null --data.split null "${EXTRA_ARGS[@]}" \
    2>&1 | tee "$OUT_DIR/eval.log"
  RC=${PIPESTATUS[0]}
  shopt -s nullglob
  for f in "$RUN_DIR"/ckpts/*__test_"$NAME".parquet "$RUN_DIR"/ckpts/*__test_"$NAME"_losses.json; do
    mv -f "$f" "$OUT_DIR/"
  done
  shopt -u nullglob
  if [ "$RC" -ne 0 ]; then
    echo "[$NAME] FAILED with exit code $RC (log: $OUT_DIR/eval.log)"
    FAILED+=("$NAME")
  elif [ -f "$PLOT_DIR/plot_chain_failures.txt" ]; then
    echo "[$NAME] done, but plot sections failed: see $PLOT_DIR/plot_chain_failures.txt"
  else
    echo "[$NAME] done -> $OUT_DIR (plots: $PLOT_DIR)"
  fi
done

# ---- comparison table and web index -------------------------------------------------------------------------------
echo "=================================================================================="
python3 "$BASE_PATH/src/sv/scripts/plot/compare_sv_evaluations.py" "$PLOT_ROOT" || echo "WARNING: comparison table failed"
if [ -f "$PB_COPY_INDEX" ]; then
  (cd "$(dirname "$PLOT_ROOT")" && python3 "$PB_COPY_INDEX" -r .) || echo "WARNING: $PB_COPY_INDEX failed; no web index"
  [ -f "$WWW_ROOT/index.php" ] || cp "$(dirname "$PLOT_ROOT")/index.php" "$WWW_ROOT/" 2>/dev/null || true
else
  echo "WARNING: $PB_COPY_INDEX not found; the plots are there without the web index"
fi

echo "=================================================================================="
echo "Evaluated $(( ${#PATHS[@]} - ${#FAILED[@]} ))/${#PATHS[@]} dataset(s); outputs in $RUN_DIR/eval/, plots in $PLOT_ROOT"
if [ ${#FAILED[@]} -gt 0 ]; then
  echo "Failed: ${FAILED[*]}"
  exit 1
fi
exit 0

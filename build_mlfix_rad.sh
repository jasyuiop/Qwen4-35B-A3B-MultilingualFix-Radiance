#!/usr/bin/env bash
# Build Qwen4-35B-A3B IQ4R-V4 + DFlash2 (.rad) with LPFchan Multilingual-Fix LoRA v3.2 merged into lm_head.
#
#   Recipe   : StillDeadcode/qwen4-35b-a3b-iqr-v4  recipes/qwen4-35b-a3b-iq4r-v4-df2.recipe  (used unchanged:
#              int8 GPTQ trunk, u4 trellis GPTQ experts, 32 BF16 outlier experts, BF16 hyper-connections,
#              BF16 PLE projections, BF16 vision, MXFP4 DFlash2 drafter)
#   Hessians : gostar77/qwen4-35b-a3b-hessians (dataset)  grams-long/  (StillDeadcode's 12.32M-token set is not public)
#   Drafter  : incoai/Qwen4-35B-A3B-DFlash2
#   LoRA     : LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA  peft/  (v3.2, r=37, alpha=37 -> strength 1.0)
#
# Run the stages in order, one at a time:
#   ./build_mlfix_rad.sh check        # tools, disk, GPU, image, rad-convert flags
#   ./build_mlfix_rad.sh download     # bf16 checkpoint (~114 GB), drafter, LoRA, recipe + checksums
#   ./build_mlfix_rad.sh verify-src   # optional: sha256 of every bf16 shard against the Hub (slow)
#   ./build_mlfix_rad.sh grams        # grams-long (~19 GB), untar per-expert grams, delete tars
#   ./build_mlfix_rad.sh stock-info   # save rad-info of the stock .rad (STOCK_RAD) so it can be deleted before convert
#   ./build_mlfix_rad.sh plan         # rad-convert --plan-only  -> logs/plan.log  (send it to Claude before convert)
#   ./build_mlfix_rad.sh convert      # the real conversion -> out/qwen4-35b-a3b-iq4r-v4-df2-mlfix-v32.rad
#   ./build_mlfix_rad.sh verify       # sha256, magic, rad-info diff against the stock container
#
# Stop the running Radiance server before `plan` and `convert` (the conversion needs the GPU).
set -euo pipefail

WORK="${WORK:-/srv/mlfix}"                        # directory on the disk with ~200 GB free
IMAGE="${IMAGE:-stilldeadcode/radiance:2.11.0}"   # >= 2.10.0 recommended (--lora fixes); any tag with rad-convert works
STOCK_RAD="${STOCK_RAD:-}"                        # optional: full path of your stock qwen4-35b-a3b-iq4r-v4-df2-1215.rad
MAX_CTX="${MAX_CTX:-1048576}"                     # same as stock; fall back to 524288 if refused
MAX_TOK="${MAX_TOK:-2048}"                        # 4096/8192 were refused at 1M ctx in a public build log
MAX_SPEC="${MAX_SPEC:-}"                          # empty = rad-convert default (the drafter's own block)
OUT_NAME="qwen4-35b-a3b-iq4r-v4-df2-mlfix-v32.rad"
FORCE="${FORCE:-0}"

LORA_SHA_MODEL="44c9f9d63173599aee0dc6cde6e71a9063450079a50f1046540afb52ec2b6ba7"
LORA_SHA_CONFIG="1cd436a4aa52163a4912aa2df58c50699f6610045667366bbed3e3f9a838a353"
RECIPE_REL="recipes/recipes/qwen4-35b-a3b-iq4r-v4-df2.recipe"   # Hub copy (reference)
STOCK_RECIPE_REL="recipes/stock-1215.recipe"                      # rules embedded in the stock -1215 .rad (preferred)

export HF_HOME="$WORK/.hf"                        # keep the Hub cache on the big disk, not on /

LOGS="$WORK/logs"
mkdir -p "$WORK" "$LOGS" "$WORK/out"

log()  { printf '\n[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }
warn() { printf 'WARN: %s\n' "$*" >&2; }
die()  { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

avail_gb() { df -BG --output=avail "$WORK" | tail -1 | tr -dc '0-9'; }

STOCK_MOUNT=()
STOCK_IN=""
if [[ -n "$STOCK_RAD" && -f "$STOCK_RAD" ]]; then
  STOCK_MOUNT=(-v "$(dirname "$STOCK_RAD"):/stock:ro")
  STOCK_IN="/stock/$(basename "$STOCK_RAD")"
fi

# Run a binary from the Radiance image with ROCm access and $WORK mounted at /work.
drun() {
  local entry="$1"; shift
  [[ "$entry" == */* ]] || entry="/opt/radiance/bin/$entry"
  local g gid extra=()
  # add the host's video/render groups by numeric GID (the image has no groups with these names)
  for g in video render; do
    gid="$(getent group "$g" | cut -d: -f3 || true)"
    [[ -n "$gid" ]] && extra+=(--group-add "$gid")
  done
  docker run --rm -i \
    --device=/dev/kfd --device=/dev/dri "${extra[@]}" \
    --security-opt seccomp=unconfined --ipc=host \
    -v "$WORK:/work" "${STOCK_MOUNT[@]}" \
    -e CALIB=/work/hess/grams-long \
    --entrypoint "$entry" "$IMAGE" "$@"
}

HELP=""
load_help() {
  [[ -n "$HELP" ]] && return 0
  HELP="$(drun rad-convert --help 2>&1 || true)"
  [[ -n "$HELP" ]] || die "could not run 'rad-convert --help' in $IMAGE"
}
has_flag() { grep -qE -- "(^|[[,[:space:]])$1([]=,[:space:]]|$)" <<<"$HELP"; }

radiance_running() {
  docker ps --format '{{.Image}} {{.Names}}' | grep -i radiance || true
}

require_stopped() {
  local r; r="$(radiance_running)"
  if [[ -n "$r" ]]; then
    printf 'Running Radiance container(s):\n%s\n' "$r" >&2
    die "stop the Radiance server first (docker compose ... stop), the conversion needs the GPU"
  fi
}

norm_rules() { grep -v '^[[:space:]]*#' "$1" | grep -v '^[[:space:]]*$' | sed 's/calib=[^[:space:]]*/calib=$CALIB/g' | tr -s ' \t' ' ' | sed 's/ $//'; }

make_stock_recipe() {
  [[ -s "$LOGS/stock.recipe" ]] || return 0
  sed 's/calib=[^[:space:]]*/calib=$CALIB/g' "$LOGS/stock.recipe" > "$WORK/$STOCK_RECIPE_REL"
  echo "stock recipe: $WORK/$STOCK_RECIPE_REL ($(norm_rules "$WORK/$STOCK_RECIPE_REL" | wc -l) rules)"
  if [[ -f "$WORK/$RECIPE_REL" ]]; then
    local d
    d="$(diff <(norm_rules "$WORK/$RECIPE_REL") <(norm_rules "$WORK/$STOCK_RECIPE_REL") || true)"
    if [[ -z "$d" ]]; then echo "stock recipe == Hub recipe (rule by rule)"; else
      echo "stock recipe differs from Hub recipe (< Hub, > stock):"; printf '%s\n' "$d" | head -40; fi
  fi
}

recipe_in_use() {
  if [[ -f "$WORK/$STOCK_RECIPE_REL" ]]; then echo "$STOCK_RECIPE_REL"; else echo "$RECIPE_REL"; fi
}

build_args() {
  local ck="$WORK/qwen4-bf16"
  [[ -f "$ck/model.safetensors.index.json" ]] || die "bf16 checkpoint missing, run: download"
  [[ -f "$ck/tokenizer-compat/tokenizer.json" ]] || die "tokenizer-compat/tokenizer.json missing"
  [[ -f "$ck/tokenizer-compat/chat_template.jinja" ]] || die "tokenizer-compat/chat_template.jinja missing"
  [[ -f "$WORK/dflash2/config.json" ]] || die "DFlash2 drafter missing, run: download"
  [[ -f "$WORK/lora/peft/adapter_model.safetensors" ]] || die "LoRA missing, run: download"
  local rec; rec="$(recipe_in_use)"
  [[ -f "$WORK/$rec" ]] || die "recipe missing, run: download"
  grep -q 'calib=\$CALIB' "$WORK/$rec" || die "recipe $rec has no calib=\$CALIB rules"
  echo "recipe: $rec"
  [[ -d "$WORK/hess/grams-long" ]] || die "grams-long missing, run: grams"

  ARGS=(/work/qwen4-bf16
        --draft-model /work/dflash2
        --lora /work/lora/peft/adapter_model.safetensors
        --tokenizer /work/qwen4-bf16/tokenizer-compat/tokenizer.json
        --chat-template /work/qwen4-bf16/tokenizer-compat/chat_template.jinja
        --recipe "/work/$rec"
        --max-ctx "$MAX_CTX" --max-tok "$MAX_TOK")
  has_flag --arch           && ARGS+=(--arch qwen4exp)
  has_flag --gpus           && ARGS+=(--gpus 0)
  has_flag --gpu-workers    && ARGS+=(--gpu-workers 1)
  has_flag --kernels        && ARGS+=(--kernels libr4d:libavx:libref)
  [[ -n "$MAX_SPEC" ]] && has_flag --max-spec && ARGS+=(--max-spec "$MAX_SPEC")
  has_flag --kv-cache-dtype && ARGS+=(--kv-cache-dtype i8)
  return 0
}

cmd_check() {
  log "tools"
  for t in docker hf jq curl sha256sum tar; do
    command -v "$t" >/dev/null || die "missing tool: $t  (hf: pipx install 'huggingface_hub[cli]')"
  done
  log "disk / memory / GPU"
  df -h "$WORK"
  local a; a="$(avail_gb)"
  echo "free: ${a} GiB  (downloads+grams need ~125 GiB; the output needs another ~41 GiB at convert time)"
  (( a >= 130 )) || warn "less than 130 GiB free: downloads will not fit"
  (( a >= 170 )) || warn "less than 170 GiB free: free ~41 GiB more (e.g. the stock .rad) before 'convert'"
  free -g
  [[ -e /dev/kfd ]] || die "/dev/kfd not found (amdgpu/ROCm kernel driver)"
  getent group render >/dev/null || warn "no 'render' group on host"
  local r; r="$(radiance_running)"; [[ -z "$r" ]] || warn "Radiance is running now; stop it before plan/convert:
$r"
  log "image $IMAGE"
  docker pull "$IMAGE"
  load_help
  local f missing=0
  for f in --lora --draft-model --recipe --tokenizer --chat-template --max-ctx --max-tok --plan-only; do
    if has_flag "$f"; then echo "ok   $f"; else echo "MISS $f"; missing=1; fi
  done
  for f in --arch --gpus --gpu-workers --kernels --max-spec --kv-cache-dtype --replace-draft; do
    if has_flag "$f"; then echo "ok   $f (optional)"; else echo "--   $f (optional, not in this build)"; fi
  done
  printf '%s\n' "$HELP" > "$LOGS/rad-convert-help.txt"
  echo "full help saved: $LOGS/rad-convert-help.txt"
  (( missing == 0 )) || die "required rad-convert flags missing in $IMAGE"
  drun rad-info --help > "$LOGS/rad-info-help.txt" 2>&1 || warn "rad-info --help failed"
  log "check OK"
}

record_rev() { # repo type
  local url="https://huggingface.co/api/${2:-models}/$1"
  printf '%s %s\n' "$1" "$(curl -fsSL "$url" | jq -r '.sha')" >> "$WORK/revisions.txt"
}

cmd_download() {
  : > "$WORK/revisions.txt"
  log "Qwen/Qwen4-35B-A3B bf16 (~114 GB)"
  hf download Qwen/Qwen4-35B-A3B --local-dir "$WORK/qwen4-bf16"
  record_rev Qwen/Qwen4-35B-A3B
  log "incoai/Qwen4-35B-A3B-DFlash2"
  hf download incoai/Qwen4-35B-A3B-DFlash2 --local-dir "$WORK/dflash2"
  record_rev incoai/Qwen4-35B-A3B-DFlash2
  log "LoRA v3.2 (peft/)"
  hf download LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA --include "peft/*" --local-dir "$WORK/lora"
  record_rev LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA
  log "StillDeadcode iq4r-v4-df2 recipe"
  hf download StillDeadcode/qwen4-35b-a3b-iqr-v4 recipes/qwen4-35b-a3b-iq4r-v4-df2.recipe --local-dir "$WORK/recipes"
  record_rev StillDeadcode/qwen4-35b-a3b-iqr-v4

  log "LoRA checksums (v3.2 values from the model card)"
  echo "$LORA_SHA_MODEL  $WORK/lora/peft/adapter_model.safetensors"  | sha256sum -c -
  echo "$LORA_SHA_CONFIG  $WORK/lora/peft/adapter_config.json"       | sha256sum -c -
  [[ "$(jq -r '.r' "$WORK/lora/peft/adapter_config.json")" == 37 ]] || die "LoRA rank is not 37"
  [[ "$(jq -r '.lora_alpha' "$WORK/lora/peft/adapter_config.json")" == 37 ]] || die "lora_alpha is not 37 (rad-convert ignores adapter_config alpha)"
  [[ "$(jq -c '.target_modules' "$WORK/lora/peft/adapter_config.json")" == '["lm_head"]' ]] || die "LoRA targets more than lm_head"

  log "recipe sanity"
  grep -q '^output.weight' "$WORK/$RECIPE_REL" || die "recipe has no output.weight rule"
  grep -q 'calib=\$CALIB'  "$WORK/$RECIPE_REL" || die "recipe has no calib=\$CALIB rules"
  sha256sum "$WORK/$RECIPE_REL" | tee "$WORK/recipe.sha256"
  make_stock_recipe

  local n; n="$(ls "$WORK"/qwen4-bf16/model-*-of-*.safetensors | wc -l)"
  echo "bf16 shards: $n (expected 33)"
  cat "$WORK/revisions.txt"
  df -h "$WORK"
  log "download OK"
}

cmd_verify_src() {
  local rev; rev="$(awk '$1=="Qwen/Qwen4-35B-A3B"{print $2}' "$WORK/revisions.txt")"
  [[ -n "$rev" ]] || die "no recorded revision, run: download"
  log "fetching LFS sha256 list for revision $rev"
  curl -fsSL "https://huggingface.co/api/models/Qwen/Qwen4-35B-A3B/tree/$rev?recursive=true" \
    | jq -r '.[] | select(.lfs != null) | "\(.lfs.oid)  \(.path)"' > "$WORK/SHA256SUMS.src"
  wc -l "$WORK/SHA256SUMS.src"
  (cd "$WORK/qwen4-bf16" && sha256sum -c "$WORK/SHA256SUMS.src")
  log "source checksums OK"
}

cmd_grams() {
  log "gostar77/qwen4-35b-a3b-hessians grams-long (~19 GB)"
  hf download gostar77/qwen4-35b-a3b-hessians --repo-type dataset --include "grams-long/*" --local-dir "$WORK/hess"
  record_rev gostar77/qwen4-35b-a3b-hessians datasets
  cd "$WORK/hess/grams-long"
  local t
  shopt -s nullglob
  for t in experts/*.tar; do
    tar -xf "$t" && rm -f "$t"          # extract flat, drop the tar right away to save space
  done
  shopt -u nullglob
  echo "trunk grams blk.0:"; ls gram.r*.blk.0.{attn_qg,attn_k,attn_v,attn_output,ssm_inz,ssm_out}.bin 2>/dev/null || true
  echo "RADGRAM2 .bin files : $(find . -maxdepth 1 -name 'gram.*.bin' | wc -l)"
  echo "per-expert down     : $(find . -maxdepth 1 -name 'gram.r*.blk.*.ffn_down_exps.*.bin' | wc -l)"
  echo "blk.40 grams        : $(find . -maxdepth 1 -name 'gram.r*.blk.40.*' | wc -l)  (0 expected)"
  du -sh "$WORK/hess/grams-long"
  df -h "$WORK"
  log "grams OK"
}

cmd_stock_info() {
  [[ -n "$STOCK_IN" ]] || die "set STOCK_RAD=/path/to/qwen4-35b-a3b-iq4r-v4-df2-1215.rad"
  log "saving rad-info of $STOCK_RAD"
  drun rad-info --meta "$STOCK_IN" > "$LOGS/stock.meta" 2>&1 || warn "rad-info --meta failed (see $LOGS/stock.meta)"
  drun rad-info "$STOCK_IN"        > "$LOGS/stock.info" 2>&1 || warn "rad-info failed (see $LOGS/stock.info)"
  drun rad-info --recipe "$STOCK_IN" > "$LOGS/stock.recipe" 2>&1 || warn "rad-info --recipe failed"
  ( cd "$(dirname "$STOCK_RAD")" && sha256sum "$(basename "$STOCK_RAD")" ) | tee "$LOGS/stock.sha256"
  wc -l "$LOGS/stock.meta" "$LOGS/stock.info"
  log "stock info saved; the stock .rad can now be deleted before convert"
}

cmd_plan() {
  require_stopped
  load_help
  build_args
  log "rad-convert --plan-only"
  printf '%q ' rad-convert "${ARGS[@]}" --plan-only -o "/work/out/$OUT_NAME" > "$LOGS/plan.cmd"; echo >> "$LOGS/plan.cmd"
  set +e
  drun rad-convert "${ARGS[@]}" --plan-only -o "/work/out/$OUT_NAME" 2>&1 | tee "$LOGS/plan.log"
  local rc=${PIPESTATUS[0]}
  set -e
  echo "rad-convert --plan-only exit code: $rc" | tee -a "$LOGS/plan.log"
  log "plan summary"
  grep -iE 'lora|merged|strength|blk\.40|mtp|dflash|draft|fallback|no.?gram|missing|refus|error|warn' "$LOGS/plan.log" | head -80 || true
  echo
  echo "Send $LOGS/plan.log (and plan.cmd) to Claude before running convert."
}

cmd_convert() {
  require_stopped
  [[ -f "$LOGS/plan.log" ]] || die "run plan first"
  if ! grep -qiE 'merged at strength 1([^.0-9]|\.0|$)' "$LOGS/plan.log" && [[ "$FORCE" != 1 ]]; then
    die "plan.log does not show 'merged at strength 1'; check the LoRA line (or rerun with FORCE=1 after review)"
  fi
  local a; a="$(avail_gb)"
  (( a >= 50 )) || die "only ${a} GB free; the output needs ~44 GB"
  load_help
  build_args
  local ts; ts="$(date +%Y%m%d-%H%M%S)"
  printf '%q ' rad-convert "${ARGS[@]}" -o "/work/out/$OUT_NAME" > "$LOGS/convert-$ts.cmd"; echo >> "$LOGS/convert-$ts.cmd"
  log "convert -> out/$OUT_NAME  (log: logs/convert-$ts.log)"
  local start=$SECONDS
  drun rad-convert "${ARGS[@]}" -o "/work/out/$OUT_NAME" 2>&1 | tee "$LOGS/convert-$ts.log"
  echo "wall time: $(( (SECONDS - start) / 60 )) min" | tee -a "$LOGS/convert-$ts.log"
  docker run --rm -v "$WORK:/work" --entrypoint chown "$IMAGE" -R "$(id -u):$(id -g)" /work/out /work/logs || true
  log "convert finished"
}

cmd_verify() {
  local f="$WORK/out/$OUT_NAME"
  [[ -s "$f" ]] || die "output missing: $f"
  log "size / magic"
  ls -l "$f"
  printf 'first bytes: '; head -c 8 "$f" | od -An -c
  log "sha256"
  (cd "$WORK/out" && sha256sum "$OUT_NAME" | tee SHA256SUMS)
  log "rad-info"
  drun rad-info --meta "/work/out/$OUT_NAME" > "$LOGS/new.meta" 2>&1 || warn "rad-info --meta failed (see $LOGS/new.meta)"
  drun rad-info "/work/out/$OUT_NAME"        > "$LOGS/new.info" 2>&1 || warn "rad-info failed (see $LOGS/new.info)"
  if [[ -n "$STOCK_IN" ]]; then
    drun rad-info --meta "$STOCK_IN" > "$LOGS/stock.meta" 2>&1 || true
    drun rad-info "$STOCK_IN"        > "$LOGS/stock.info" 2>&1 || true
  fi
  if [[ -s "$LOGS/stock.meta" && -s "$LOGS/stock.info" ]]; then
    echo "meta diff lines : $(diff "$LOGS/stock.meta" "$LOGS/new.meta" | grep -c '^[<>]' || true)"
    echo "info diff lines : $(diff "$LOGS/stock.info" "$LOGS/new.info" | grep -c '^[<>]' || true)"
    diff "$LOGS/stock.meta" "$LOGS/new.meta" > "$LOGS/meta.diff" || true
    diff "$LOGS/stock.info" "$LOGS/new.info" > "$LOGS/info.diff" || true
    ls -l "$f"
    echo "Send logs/meta.diff and logs/info.diff to Claude."
  else
    echo "No stock info: run 'stock-info' with STOCK_RAD set (before deleting the stock .rad)."
  fi
  log "verify done"
}

case "${1:-}" in
  check)      cmd_check ;;
  download)   cmd_download ;;
  verify-src) cmd_verify_src ;;
  grams)      cmd_grams ;;
  stock-info) cmd_stock_info ;;
  plan)       cmd_plan ;;
  convert)    cmd_convert ;;
  verify)     cmd_verify ;;
  *) sed -n '2,26p' "$0"; exit 1 ;;
esac

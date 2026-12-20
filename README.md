# mlfix tools

Build and test scripts for the
[Qwen4-35B-A3B IQ4R-V4 + DFlash2 + Multilingual-Fix v3.2](https://huggingface.co/jasyuiop/Qwen4-35B-A3B-Radiance-IQ4R-V4-DFlash2-MultilingualFix-v3.2)
Radiance (`.rad`) model.

The build merges LPFchan's Multilingual-Fix LoRA v3.2 into the `lm_head` of
Qwen4-35B-A3B and quantizes it with StillDeadcode's IQ4R-V4 + DFlash2 recipe,
using the public `gostar77/qwen4-35b-a3b-hessians` calibration set.

## Files

- `build_mlfix_rad.sh`: the build, in stages (see the script header)
- `tr_drift_test.py`: Turkish language-drift A/B test against an OpenAI-compatible
  server (standard library only)
- `recipe.sha256`, `revisions.txt`: recipe checksum and the upstream revisions used

## Requirements

- Linux, Docker, an AMD GPU supported by Radiance with ROCm (built on an
  RX 9070 XT, gfx1201, 16 GB; Radiance's GPU path is AMD-only)
- `hf` CLI (`pipx install 'huggingface_hub[cli]'`), `jq`, `curl`
- About 165 GiB free disk (BF16 checkpoint ~106 GiB, Hessians ~18 GiB,
  output ~41 GiB), 32 GB RAM was enough
- Image `stilldeadcode/radiance:2.11.0` (or any tag with `rad-convert --lora`
  and `--draft-model`)

## Build

```sh
export WORK="$HOME/mlfix"
./build_mlfix_rad.sh check        # tools, disk, GPU, image, rad-convert flags
./build_mlfix_rad.sh download     # BF16 checkpoint, DFlash2 drafter, LoRA, recipe
./build_mlfix_rad.sh grams        # grams-long Hessians
# optional, if you have StillDeadcode's stock -1215 container:
STOCK_RAD=/path/to/qwen4-35b-a3b-iq4r-v4-df2-1215.rad ./build_mlfix_rad.sh stock-info
./build_mlfix_rad.sh plan         # dry run; must show "1 tensor(s) merged at strength 1"
./build_mlfix_rad.sh convert      # about 2 hours on an RX 9070 XT
./build_mlfix_rad.sh verify       # sha256, magic, rad-info diff against the stock container
```

Stop any running Radiance server before `plan` and `convert`.

`stock-info` reads the recipe embedded in the stock container and the build then
uses it (with the calibration path restored to `$CALIB`). It is rule-for-rule
identical to the recipe in `StillDeadcode/qwen4-35b-a3b-iqr-v4`, which is used
when no stock container is given.

## Drift test

```sh
python3 tr_drift_test.py --base-url http://localhost:8080/v1 --api-key KEY \
  --models stock-model,mlfix-model --context long_english_text.md --runs 3
```

It feeds a long English context, asks for Turkish answers and counts CJK
characters and English function words. The English count is a rough proxy.

## Not included

Model weights, Hessians, recipes and caches are not stored here. The build
script downloads them.

## Credits

- Qwen4-35B-A3B: Alibaba Qwen team (Apache-2.0)
- Multilingual-Fix LoRA: LPFchan (Apache-2.0)
- Radiance and the IQR-V4 / DFlash2 recipes: StillDeadcode and contributors (Apache-2.0)
- DFlash2 draft model `incoai/Qwen4-35B-A3B-DFlash2`: incoai (Apache-2.0)
- Hessian dataset `gostar77/qwen4-35b-a3b-hessians`: gostar77 (Apache-2.0)

## License

Apache-2.0, see `LICENSE`.

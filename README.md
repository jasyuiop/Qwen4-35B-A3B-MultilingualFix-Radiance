# mlfix tools

Build and test scripts for the Qwen4-35B-A3B IQ4R-V4 + DFlash2 + Multilingual-Fix v3.2
Radiance (`.rad`) model.

Model: https://huggingface.co/<user>/qwen4-35b-a3b-iq4r-v4-df2-mlfix

## Files

- `build_mlfix_rad.sh`: merges the Multilingual-Fix LoRA and builds the `.rad`
  with Radiance (see the header of the script for requirements and inputs)
- `tr_drift_test.py`: Turkish language-drift test against an OpenAI-compatible
  server (`python3 tr_drift_test.py --base-url http://localhost:8080/v1 --api-key KEY ...`)
- `recipe.sha256`, `revisions.txt`: pinned recipe checksums and upstream revisions

## Not included

Model weights, Hessians, recipes and caches are not stored here. The build script
fetches or expects them as described in its header.

## Credits

- Qwen4-35B-A3B: Alibaba Qwen team (Apache-2.0)
- Multilingual-Fix LoRA: LPFchan (Apache-2.0)
- Radiance and the IQR-V4 / DFlash2 recipes: StillDeadcode and contributors (Apache-2.0)
- Hessian dataset: gostar77/qwen4-35b-a3b-hessians

## License

Apache-2.0, see `LICENSE`.

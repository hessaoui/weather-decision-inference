# weather-decision-inference

Decision-aware inference for AI weather models: spend compute (numerical precision, spatial region, ensemble
size, reuse across forecast cycles) only where a downstream decision, such as a heat-wave alert, could change,
and check that the decision stays the same. Independent research project by
[Hamza Essaoui](https://hessaoui.vercel.app/en/research); paper in preparation.

Related project: [fno-energy-bench](https://github.com/hessaoui/fno-energy-bench) (energy per useful
prediction for neural-operator inference).

## Week 1: baseline forecast, time and energy

`notebooks/01_baseline_forecast_energy.ipynb`: one 72 h FourCastNet forecast (12 steps of 6 h) from ERA5 on
2021-06-25 00 UTC. It measures time and GPU energy in FP32 and FP16 (BF16 only on hardware that supports it
natively), then runs a first heat-alert check over the Pacific Northwest. **Smoke test only. No number from
this notebook goes into the paper.**

## Run (Google Colab)
1. Upload or open the notebook in Colab and pick a GPU (T4 first; L4/A100 also work).
2. Run the cells in order. Cell 3 measures idle power before any CUDA work, so do not reorder the cells.
   If pip asks for a restart after cell 2, restart and continue from cell 3.
3. Results are written to `MyDrive/weather_decision/results/<run_id>/`: `meta.json`, `timing_energy.csv`,
   `decision.csv`, `decision_D.csv`, `summary.csv`. Set `USE_DRIVE = False` in cell 5 to keep them on the VM.
4. When it finishes, disconnect the runtime.

## Pinned stack (checked against the source on 2026-11-29)
- `earth2studio[fcn]==1.0.0`. Its xarray-first API breaks 0.x code.
- `nvidia-physicsnemo==2.3.0` (AFNO backbone, needs `torch>=2.13`).
- `nvidia-ml-py==13.615.71` (NVML energy counter).
- `EARTH2STUDIO_DISABLE_RMM=1` and `EARTH2STUDIO_ARRAY_BACKEND=numpy` are set before import. Without them,
  earth2studio 1.0.0 switches torch to the RMM allocator when it is imported.

## Model and data
| | Source | Licence |
| --- | --- | --- |
| FourCastNet v1 (AFNO, 26 ch, 0.25°) | `hf://nvidia/fourcastnet1@c67a639…` | Apache-2.0 (HF model card, "commercial/non-commercial use") |
| ERA5 initial condition | WeatherBench 2, `gs://weatherbench2/datasets/era5/1959-2023_01_10-wb13-6h-1440x721_with_derived_variables.zarr`, anonymous | ERA5: Copernicus licence, attribution required. Check the current CDS/ECMWF terms before publishing |
| earth2studio | NVIDIA, PyPI | Apache-2.0 |

Why not SFNO-73ch-small: it needs `makani`, which is not on PyPI (it is a git-only install), and the
checkpoint is on NGC. Aurora (`microsoft-aurora`) has not been checked yet.

## Not verified yet
The sandbox had no GPU, and its egress policy blocked GCS and Hugging Face. These parts are still unchecked:
the weight download, the WB2 read, whether Colab's preinstalled torch survives the install, and every
measured number. The notebook lists them in its "UNVERIFIED" markdown cells.

## Licence

Code: MIT (see `LICENSE`). Model weights and data keep their own licences (table above).

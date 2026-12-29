# BOLSTER

Code for "BOLSTER: Reading Body-Scene Penetration as Load for Human Mesh Recovery on Soft Furniture by Equilibrium-Projected Posterior Sampling".

All files sit in one folder. Run every command from inside it.

## Install

    pip install -r requirements.txt

Tested with Python 3.13 on two CPU cores. No graphics card is needed.

## Data

1. Download BedPress (CC BY 4.0) from https://doi.org/10.5281/zenodo.21714898 and extract the shards so that the folders are named `P001-M1`, `P001-M2`, ... BedPress is not included here.
2. The body model is built from the open Anny package; `python body.py` writes `cache/bodies.npz` and `cache/fullmesh.npz`.

## Reproduce

    bash run_all.sh /path/to/bedpress

| Step | Command | Output |
|---|---|---|
| Body library | `python body.py` | `cache/bodies.npz` |
| Solver check | `python contact.py` | Hertz and thin-layer comparison |
| Settled scenes | `python sim.py BED` | `cache/train.npz`, `val`, `test`, `soft`, `rigid`, `shared` |
| Training, 5 seeds | `python model.py 5` | `cache/prior*.pt`, `cache/full*.pt` |
| Experiments | `python experiments.py main ablation ood shared extra sweeps` | `results_*.npz`, `results_*.json` |
| Measured pressure | `python bedpress.py BED` | `results_bedpress.json` |
| Statistics | `python stats.py` | `stats.json` |
| Run time | `python timing.py` | `results_timing.json` |
| Figures | `python figs_schematic.py OUT; python figs_results.py OUT` | PNG files |

The result files used in the paper are included. `stats.py` and the figure scripts also read the scene files in `cache`, so run `sim.py` first.

## Files

- `body.py` 24-joint body and segment masses
- `contact.py` reference contact solver (bonded elastic layer)
- `sim.py` settling of a posed body on a support
- `equilibrium.py` load-balance operator, derivatives, projection, emulated front end
- `model.py` denoiser and training
- `methods.py` sampler, baselines, metrics
- `experiments.py`, `bedpress.py`, `stats.py`, `timing.py` experiments and statistics
- `figs_schematic.py`, `figs_results.py` figures

## Scope

The image front end is emulated by adding noise to simulated bodies. No real images are processed. Only the BedPress test uses measured data.

## Licence

MIT for the code in this folder. Anny is Apache-2.0 and BedPress is CC BY 4.0.

# supernovae-nu

Reproduction code for **Searching for High-Energy Neutrinos in Stripped-Envelope Supernova Light-Curve Space**.

The repository includes the frozen BTS optical sample, compact numerical products, population statistics, physical neutrino simulations and scripts for the paper figures. IceTracks-DR2 event and detector-response files are available from the original public release.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python reproduce.py
```

This regenerates the nine paper figures in `figures/output/` and the physical sensitivity tables in `work/physical_summary/`. No IceCube data download or SkyLLH fitting is needed. The three original population-test p-values are 0.539346, 0.852315 and 0.325767.

## Repository

- `data/` — frozen optical samples and optical benchmarks.
- `results/` — compact population-search results; `results/physical/` contains source responses, null distributions, trial statistics, source scores and simulated signal events.
- `analysis/` — population tests, score-space injections and physical-simulation summaries.
- `compute/` — detector-level likelihoods, background trials, physical response and event injections.
- `figures/` — paper figure scripts; `config/` — analysis settings and seed schedules.

## Run from public data

Create the detector-level environment and download [IceTracks-DR2](https://doi.org/10.7910/DVN/MMIIZA). Point `ICE` to the extracted folder containing `events/`, `uptime/` and `irfs/`. The BTS sample used in the paper is included in `data/`.

```bash
conda env create -f environment.yml
conda activate bts-icetracks
ICE=/path/to/dataverse_files
python compute/check_data.py "$ICE"
python compute/validate_txs.py --icetracks-dir "$ICE"
python compute/validate_joint_background.py --icetracks-dir "$ICE"
```

### Population search

```bash
python compute/generate_mc.py --icetracks-dir "$ICE" --batch 59
python compute/merge_mc.py
python analysis/population_tests.py
python analysis/injection_power.py
python analysis/compare_sensitivity.py --empirical-summary work/power/empirical_effect_size_summary.csv
```

The complete 2,000-trial calibration and 10,000-trial global source-score matrices are generated in `work/cache/`; if you already have these matrices, skip the first two commands. The compact products supplied with this repository suffice for the quick start, but are not those full matrices. Additional original robustness workers are in `compute/robustness/`. Use `python analysis/cache_diagnostics.py` for subset, ties and boundary diagnostics. The frozen compact products remain the default input to the original figure scripts; regenerated primary analysis outputs are written to `work/analysis/`.

### Physical simulations

```bash
for model in response null-pilot null observed matched population timing energy; do
    python compute/physical_injections.py --icetracks-dir "$ICE" --experiment "$model" || break
done
python analysis/physical_results.py --runs-dir work/physical \
    --cal work/cache/cal_ALL_241src_2000trials.npz \
    --global-null work/cache/global_ALL_241src_10000trials.npz
python analysis/cache_diagnostics.py
python figures/physical_energy.py
python figures/physical_appendix.py
```

For a short detector-level check before the full run, execute the loop with `--n-trials 1` appended to each command, then run `python tools/validate_detector_run.py`. Rerun the loop without that option to extend the same checkpoints.

The default runs use the publication model and seed schedule. Trial outputs are resumable and separate from the supplied caches. To change the injected spectrum, energy or arrival-time distribution:

```bash
python compute/physical_injections.py --icetracks-dir "$ICE" \
    --experiment custom --gamma 2.5 --band-gev 1000 100000 \
    --energy-erg 1e49 --lag -30 --width 5 --n-trials 10 \
    --output work/custom
```

Energy is isotropic-equivalent muon-neutrino plus antineutrino energy per source (erg); energy bounds are source-frame GeV, and times are observer-frame days. Use `--help` for other options, including catalogue and seed selection. For a changed model, use a separate `custom` run with `--energy-erg 0` and disjoint seeds to calibrate its search weights/templates. Do not reuse published p-values for a modified analysis.

The detector-level rebuild is computationally expensive. The compact reproduction has been tested without SkyLLH. The detector-level pipeline has been validated against 17 reference cases using the public IceTracks-DR2 data.

## License

Analysis software is released under the BSD 3-Clause License. External IceCube and ZTF/BTS data remain subject to their original release and citation terms.

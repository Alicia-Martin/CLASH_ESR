# ESR_weak: dark-matter halo profiles from weak lensing with Exhaustive Symbolic Regression

Code for constraining the **density profiles of dark-matter haloes directly from weak
lensing**, without assuming a functional form such as NFW.

The code builds on [Exhaustive Symbolic Regression (ESR)](https://github.com/DeaglanBartlett/ESR).
ESR enumerates every analytic expression up to a given complexity, fits each one as a
3D density profile `ρ(r)` to the measured **excess surface density** `ΔΣ(R)` of galaxy
clusters, and ranks the expressions by **minimum description length**. That ranking
trades accuracy against simplicity, so it identifies the profiles the data prefer.
The analysis compares them with NFW.

This repository extends ESR with:
- a 3D-density to ESD forward model with checks for poles and quadrature error
  (`esr/esd.py`, `analysis/esd_fixed.py`);
- weak-lensing likelihoods for the HSC and CLASH cluster samples, the CLASH one with a
  full covariance (`esr/fitting/WL_likelihood.py`, `esr/fitting/WL_likelihood_CLASH.py`);
- multi-cluster ranking that combines description lengths across clusters, plus global
  versus mixture-of-profiles assignment (`analysis/combine_DL_galaxies.py`,
  `analysis/mixture_global.py`);
- M200 posteriors and mass comparisons with NFW (`analysis/calculate_M200*.py`);
- numerical-stability and quadrature audits (`analysis/check_*.py`, `*_audit*.py`,
  `quad_verify.py`).

## Papers

- A. Martín, T. Yasin, D. J. Bartlett, H. Desmond, P. G. Ferreira,
  **Symbolically regressing dark matter halo profiles using weak lensing**,
  MNRAS (2026), [doi:10.1093/mnras/stag1394](https://doi.org/10.1093/mnras/stag1394),
  [arXiv:2601.05203](https://arxiv.org/abs/2601.05203). This is the HSC analysis.
- A. Martín, T. Yasin, D. J. Bartlett, H. Desmond, P. G. Ferreira,
  **Constraining dark matter halo profiles with symbolic regression**,
  Phil. Trans. R. Soc. A 384, 20250090 (2026),
  [doi:10.1098/rsta.2025.0090](https://doi.org/10.1098/rsta.2025.0090),
  [arXiv:2511.23073](https://arxiv.org/abs/2511.23073).
- The CLASH analysis is **in preparation**.

This version of the code contains the pipeline as developed for the CLASH analysis.
It extends the code used for the published HSC paper and is very similar to it. The
earlier state of the repository (April 2025) is kept under the git tag
[`hsc-2025-04`](https://github.com/Alicia-Martin/ESR_weak/tree/hsc-2025-04).

## Installation

```bash
git clone https://github.com/Alicia-Martin/ESR_weak.git
cd ESR_weak
pip install -e .
pip install -r requirements.txt
```

You also need an ESR **function library**: the pre-computed candidate functions at each
complexity. It's available from [Zenodo](https://doi.org/10.5281/zenodo.7339113); see
[`README_ESR.rst`](README_ESR.rst). Put it in `esr/function_library/`.

## Usage

The ESR stages run for each cluster and complexity:

```python
from esr.fitting.WL_likelihood_CLASH import WLLikelihood
import esr.fitting.test_all, esr.fitting.test_all_Fisher, esr.fitting.match

like = WLLikelihood(data_file, cov_file, run_name, fn_set="core_maths")
esr.fitting.test_all.main(comp, like)          # fit every function
esr.fitting.test_all_Fisher.main(comp, like)   # Fisher matrix + description length
esr.fitting.match.main(comp, like)             # extend to all equivalent forms
```

`esr/esr_WL.py` is an example driver, and it runs under MPI
(`mpirun -n N python esr/esr_WL.py`). Results go to `esr/fitting/output/`. Then:

- `analysis/combine_DL_galaxies.py` ranks functions across clusters;
- `analysis/combine_final_results.py` and `analysis/mixture_global.py` build the
  final tables (see `analysis/mixture_global_README.md`);
- `analysis/calculate_M200*.py` compute masses.

The scripts in `analysis/` and `notebooks/` are research scripts. Their input and output
paths are set near the top of each file and point at `data/` and `results/` folders.
Edit them to match where your data and fit outputs are.

## CLASH pipeline

The CLASH analysis runs in this order. The scripts in `scripts/clash/` run from the
repository root; the scripts in `analysis/` run from `analysis/` and write their results
to folders inside it (`results_final/`, …).

1. **ESR on each cluster** (on a computing cluster, MPI): `scripts/clash/esr_WL_CLASH.py`,
   complexities 1–10, with the data in `data/CLASH_fixed_cosmo/`. Copy the outputs
   (`output_WL_<cluster>/`) to `analysis/verify_screen_glamdring/output/`, then
   `analysis/build_original_glamdring_ranking.py` ranks all functions over the 20 clusters
   (`results_original_glamdring/`).
2. **Re-runs at N = 5000 on the sqrt(r) grid** of the top 300 functions and the standard
   profiles: `scripts/clash/run_verify_clash.py` (one job per cluster and complexity:
   `scripts/clash/submit_verify.sh`); `analysis/make_profiles_library.py` builds the
   profile library. Outputs go to `analysis/verify_glamdring/`.
3. **Local re-optimisation and checks** (`analysis/reproduce_all.sh`, zsh): multi-start
   re-optimisation (`reopt_top.py`, `overnight.py`, `deep_screen.py`, `percomp_extend.py`),
   1000-restart certification (`certify.py`, `certify_likelihood.py`), adaptive-quadrature
   checks (`quad_verify.py`, `rescore_gridart.py`, `likelihood_front.py`) and recomputed code
   lengths (`codelen_lite.py`). The quadrature steps need `quadax`.
4. **Final table**: `check_top300.py` → `rerun_nll_from_files.py` → `build_final_results.py`
   → `results_final/final_ranking_all_functions.csv`. Duplicates are functions with the same
   −log L (to 2 decimals) as a better-ranked function.
5. **Global/local parameters**: `make_combined_clash_data.py` (combined data and covariance),
   `glamdring_global_local.sh` or `submit_global_local.sh` (stages of
   `fit_mixed_params_clash.py`, bookkeeping in `gl_stages.py`), then `global_local_final.py`
   and `build_combined_global_local.py`.
6. **One universal profile vs mixtures**: `mixture_global_final.py`.
7. **Masses**: `make_mass_inputs_final.py` → `calculate_M200_best_funcs_final.py` →
   `final_mass_plot_final.py`, `mass_table_final.py`.
8. **Paper tables and figures**: `paper_rankings.py`, `pareto_plot_final.py`,
   `paper_data_figure.py`, `paper_profile_figure.py`, `paper_extra_figures.py`,
   `profile_shapes_clash_hsc.py`.
9. **Library of the best CLASH functions for HSC and SPARC**: `make_clash_best_library.py`,
   `add_rho_rs_best100.py`. `radius_scale_best100.py` also needs `check_radius_scale.py`
   from the SPARC analysis.

The fixed-grid integrator with validity checks is `esr/fitting/esd_fixed.py` (a copy of
`analysis/esd_fixed.py`); `WLLikelihood(..., integrator='sqrt', num_points=5000)` uses it.

## Data

**CLASH**: `data/CLASH_fixed_cosmo/` has the excess surface density profiles of the 20
CLASH clusters, derived from the weak-lensing measurements of
[Umetsu et al. (2014, ApJ, 795, 163)](https://arxiv.org/abs/1404.1375) for a flat ΛCDM
cosmology with Ω_m = 0.27, Ω_Λ = 0.73 and H₀ = 70 km s⁻¹ Mpc⁻¹. For each cluster,
`<cluster>_ESD.txt` has three rows (radius `R` in Mpc, `ΔΣ`, and its uncertainty),
`<cluster>_ESD.csv` has the same values as columns, and `<cluster>_cov_matrix.npy` is the
covariance matrix. `all_clash_esd.txt` and `all_clash_cov_matrix.npy` combine all clusters
(written by `analysis/make_combined_clash_data.py`). If you use these data, please cite
Umetsu et al. (2014). `analysis/cluster_names.txt` and `cluster_redshifts.txt` list the
clusters.

**HSC-XXL**: the HSC lensing data are not included; they are available on reasonable
request.

## Credits

ESR is by Deaglan J. Bartlett and Harry Desmond; please also cite
[Bartlett, Desmond & Ferreira (2023)](https://arxiv.org/abs/2211.11461) and the other ESR
papers listed in [`README_ESR.rst`](README_ESR.rst). The prior on functions uses
[katz](https://github.com/DeaglanBartlett/katz).

## Citation

Please cite the papers above. GitHub's "Cite this repository" button uses
[`CITATION.cff`](CITATION.cff).

## License

MIT. See [LICENSE](LICENSE).

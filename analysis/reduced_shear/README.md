# Reduced-shear CLASH fits

Refit, scoring and ranking of the ESR functions on the 20 CLASH clusters with the reduced shear,

    ΔΣ_model = ΔΣ / (1 − f_W Σ/Σ_cr),

instead of plain ΔΣ. Σ_cr comes from the ESD/g_t ratio of each `data/CLASH_fixed_cosmo/<cluster>_ESD.csv`; f_W is from
Umetsu et al. (2014), Table 3 (`data/CLASH_fixed_cosmo/umetsu2014_table3.csv`). Σ is integrated to 10 Mpc (`--rmax`).
Fits with f_W Σ/Σ_cr ≥ 1, negative density or a pole are rejected.

`WLLikelihood` uses the same model by default (`reduced_shear=True, sigma_r_max=10.0`). With the settings of these fits:

```python
WLLikelihood(data_file, cov_file, run_name, integrator='sqrt', num_points=5000)
```

`reduced_shear=False` gives plain ΔΣ, as in the results in `results_final/`.

## Steps

Run from `analysis/`. `LIB` is `.../function_library/core_maths`, containing `compl_<n>/`.

```bash
# 1. fast screen of one complexity (split rows over jobs with --start/--stop)
python reduced_shear/tier1.py --lib LIB --comp 9 --start 0 --stop 100 --out out/tier1/c9/0000.jsonl
# 2. best functions of the screen -> "comp idx" lines (--no-const drops densities with an additive constant)
python reduced_shear/select_band.py --screen 'out/tier1/c*/*.jsonl' --lo 0 --hi 500 --out out/band.txt
# 3. careful refit; line t of band.txt is run when SLURM_ARRAY_TASK_ID=t
python reduced_shear/tier2_dl.py --lib LIB --tasks out/band.txt --screen 'out/tier1/c{comp}/*.jsonl' --outdir out/tier2
# 4. full-Hessian code lengths of the refitted functions (also one line per array task)
python reduced_shear/det_score.py --src 'out/tier2/*.jsonl' --tasks out/band.txt --outdir out/det
# 5. drop constant densities
mkdir -p out/tier2_nc && python reduced_shear/no_const.py out/tier2_nc/t2.jsonl out/tier2
# 6. rankings: diagonal rule, then full Hessian (the main one). '-' = no label file. PREV is an earlier ranking to compare with
python reduced_shear/rank_esr.py out/tier2_nc - PREV.csv out/ranking_diag
python reduced_shear/rank_floor.py out/ranking_diag.csv out/ranking_full 25 out/det
python reduced_shear/rank_table.py out/ranking_full.csv out/clash_ranking_reduced_shear.csv
```

PREV.csv: `results_final/paper_tables/ranking_no_grid_no_nested_pow.csv` (its `rank`, `function` and `DL_final` columns are used).
Functions are matched to PREV by exact expression, so reparametrised forms get no earlier rank unless a label file (comp,idx,label with
label `prev#<rank>`) says so.
`results_final/reduced_shear/clash_ranking_reduced_shear.csv` is the ranking made this way (`DL`: full Hessian; `DL_old_rule`: diagonal rule;
`alicia_rank`, `alicia_DL`: the plain-shear ranking PREV, matched with a label file). Functions without a valid score come last, unranked.

ΔΣ is blind to a constant density, so step 5 drops functions with an additive constant, and those that tend to a non-zero constant at large r
for most parameter values, e.g. `(x + 1/x)/(a0 + a1*x)`.

Create the output folders of steps 1 and 2 first. Steps 1, 3 and 4 skip functions already in their output file.

With a characteristic density and radius, ρ(r) = ρ_s f(r/r_s), added only where f doesn't already have them:

```bash
python reduced_shear/rs_sweep.py --lib LIB --tasks tasks.txt --counter out/rs/counter --out out/rs/worker_0.jsonl
python reduced_shear/rs_left.py tasks.txt out/rs        # tasks with no result yet
python reduced_shear/rs_check.py 'out/rs/*.jsonl'       # summary and best functions
```

Any number of workers can share one `--counter` file; each needs its own `--out`.

## Code lengths

- **Diagonal rule** (`DL_ESR` in `rank_esr.py`, `DL_diag` in `rank_floor.py`): Σ_i [log 2 + max(0, ½ log S_ii/12)], the rule used for the plain-shear results.
- **Full Hessian** (`DL` in `rank_floor.py`, the ranking rule): Σ_m [log 2 + max(0, ½ log λ_m/12)], λ_m the eigenvalues of S.

S_ij = θ_i θ_j ∂²(−ln L)/∂θ_i∂θ_j. `DL_ESR021` is the determinant rule of ESR v0.2.1, which has no minimum per direction.
In `rank_esr.py`, `DL_new` is not the full Hessian: it is the diagonal rule at the fit with the lowest −ln L + code length.

## Checks

`test_det_score.py` (code-length rules on random Hessians), `test_rs_extras.py` (when ρ_s, r_s are added) and
`verify_floor.py DETDIR 'FUNCTION'` (adaptive quadrature and finite differences against recorded fits).

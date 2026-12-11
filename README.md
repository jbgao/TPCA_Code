# L1-TPCA: Robust Tensor Probabilistic PCA with Laplace Scale-Mixture Noise

Code accompanying the manuscript *Robust Tensor Probabilistic PCA with Laplace Scale-Mixture Noises* (Neurocomputing). This repository is anonymised for review.

L1-TPCA is a Tucker-structured probabilistic PCA model whose noise is an observation-wise Laplace scale mixture with a positive noise floor. It is fitted by variational EM with:

- Kronecker-structured core posteriors;
- an exact second-moment M-step;
- a numerically stable evaluation of the generalised-inverse-Gaussian scale moments, which works at the very high orders that arise for real tensors.

The exact Gaussian TPCA EM algorithm used as a baseline is included.

## Contents

| File | Purpose |
|---|---|
| `l1_tpca_numpy.py` | **Main implementation.** L1-TPCA variational EM (`L1TPCAVBEM`), exact Gaussian TPCA EM (`GaussianTPCAEM`), GIG moments by log-domain quadrature (`gig_moments`, optionally truncated at the noise floor), Kronecker second moments, data generators |
| `verify_revision.py` | Automated verification suite, see below |
| `rerun_corrected.py` | Synthetic Experiments 1–2 and the contaminated-training video experiment (with or without the noise floor) |
| `r2_minimal.py`, `r2_minimal_analyze.py` | Gaussian-noise control, long-budget Gaussian TPCA, paired comparisons, and the acceptance-test equivalence check (Table 3, Section 6.1.2, Appendix A) |
| `exp3_corrected.py` | Runtime experiment (Table 5, Figure 4) |
| `exp4r_spatial.py` | Hyperspectral experiment with spatially separated folds and training contamination (Tables 6–8, Figures 6–7) |
| `exp5d_video_followup.py` | UCSD Ped2 experiment: frame AUROC and average precision, training-set cleaning, subspace shift, local scoring (Table 9, Figure 10) |
| `r2_video_tables.py` | UCSD Ped2 tables from the results file: Table 9 and the split-level Table 10 (Appendix B) |
| `exp_elbo_traces.py` | Objective traces (Figure 11) |
| `exp_image_figures.py` | Image arrays for Figures 5, 8 and 9 (refits checked against the recorded runs) |
| `make_figures.py`, `figstyle.py` | All figures of the paper, from the results files |
| `exp1_*.py` … `exp5_*.py`, `exp_l1_tpca_common.py` | Data generation and data-loading helpers reused by the scripts above |
| `download_l1_tpca_data.py` | Downloads the public datasets |
| `l1_tpca_numpy_original.py`, `rerun_exp45.py` | Earlier implementation, kept for reference only (see the last section). Do not use them for new work |
| `requirements.txt` | Python dependencies |

## Implementation options

`L1TPCAVBEM` has two options that concern the acceptance test of Algorithm 1 (Appendix A of the paper):

- `elbo_mode="r1"` (default) evaluates the objective used for the results in the paper; `elbo_mode="exact"` uses the exact ELBO of the current variational state;
- `ridge` (default $10^{-6}$) is the ridge added to the loading normal equations; `ridge=0` removes it.

The environment variable `TPCA_L1_VARIANT=final` selects `elbo_mode="exact"` and `ridge=0` in every script. The two variants give subspace errors that agree to $5\times10^{-11}$ (Appendix A). The counters in `model.safeguard_` record the number of iterations, rejected proposals and retained states.

The noise floor follows Equation (11) of the paper; if the median in the rule is zero, the mean is used instead, and the fit stops with an error if all observations are identical.

## Setup

Python 3.10 or later:

```bash
pip install -r requirements.txt
```

Every long-running script prints a heartbeat line every 60 s. Set `TPCA_HEARTBEAT_SECS` to change the interval, or to `0` to turn it off. Run the scripts with `python -u` so that progress is shown immediately.

## Data

The datasets are public and are not included in this repository.

```bash
python download_l1_tpca_data.py --dataset indian_pines   # data/hyperspectral/Indian_pines_*.mat
python download_l1_tpca_data.py --dataset salinas        # data/hyperspectral/Salinas_*.mat
python download_l1_tpca_data.py --dataset ucsd_ped       # data/video/UCSD_Anomaly_Dataset.tar.gz (about 707 MB)
tar -xzf data/video/UCSD_Anomaly_Dataset.tar.gz -C data/video   # gives data/video/UCSD_Anomaly_Dataset.v1p2/UCSDped2
```

## Verify the implementation first

```bash
python -u verify_revision.py      # under a minute; prints PASS/FAIL per check and "ALL PASS"
```

The suite checks the following:

- **GIG moments:** agreement with 50-digit `mpmath` quadrature for tensor dimensions $p=100$, $16{,}200$ and $23{,}040$, with and without the noise floor (relative error below $10^{-8}$).
- **Kronecker computations:** the Gram matrix against $L^\top L$, and the second-moment correction against an explicit computation.
- **Gaussian TPCA:** the log-likelihood against a dense multivariate-normal evaluation, and monotonicity of the EM.
- **Reconstruction bound:** $\lVert x-\hat x\rVert\le\lVert x-\mu\rVert$ on every sample.
- **Noise floor:** every posterior weight is at most $1/\tau_0$.

## Reproducing the paper

No result files are included; the commands below create them. Each script writes JSON results under `results/<experiment>/`; once the runs are done, `python make_figures.py` writes all figures to `figures/`. The runtimes below were measured on a laptop CPU.

| Paper | Command | Runtime |
|---|---|---|
| Table 4, Figure 1 (Section 6.1.2) | `python -u rerun_corrected.py --job exp1 --tau0_kappa 1e-3 --tag _k1e-3 --outdir results/noise_floor` | ~3 min |
| Noise-floor sensitivity (Section 6.1.2) | the same with `--tau0_kappa 1e-4 --tag _k1e-4` and `--tau0_kappa 1e-2 --tag _k1e-2` | ~3 min each |
| Singularity without the noise floor (Sections 3.1, 6.1.2) | `python -u rerun_corrected.py --job exp1` (writes `results/corrected_reruns/`) | ~4 min |
| Table 3 (Section 6.1.2) and the equivalence check (Appendix A) | `python -u r2_minimal.py --noise laplace`, `python -u r2_minimal.py --noise gaussian`, then `python r2_minimal_analyze.py` | ~15 min each |
| Figures 2–3 (Section 6.1.3) | `python -u rerun_corrected.py --job exp2 --tau0_kappa 1e-3 --tag _k1e-3 --outdir results/noise_floor` | ~10 min |
| Table 5, Figure 4 (Section 6.1.4) | `python -u exp3_corrected.py` | ~2 min |
| Table 6 (single-band rows), Tables 7–8 (Section 6.2) | `python -u exp4r_spatial.py --dataset indian_pines` and `--dataset salinas` (writes `results/exp4_revised/`) | 2–4 min each |
| Table 6, Figures 6–7 (Section 6.2) | `python -u exp4r_spatial.py --dataset DS --train_contam ARM --eps 0,0.1,0.2,0.3 --outdir results/exp4_heavier --tag TAG` with DS in {`indian_pines`, `salinas`} and ARM/TAG in {`patch --train_scale 4` / `_patch_s4`, `patch --train_scale 1` / `_patch_s1`, `multiband --train_scale 8 --nbands 20` / `_multiband20`} | 2–6 min each |
| Tables 9–10, Figure 10 (Section 6.3, Appendix B) | `python -u exp5d_video_followup.py`, then `python r2_video_tables.py` | ~10 min |
| Contaminated-training video, whole-window scores | `python -u rerun_corrected.py --job exp5c --tau0_kappa 1e-3 --tag _k1e-3 --outdir results/noise_floor` | ~9 min |
| Figure 11 (Appendix A) | `python -u exp_elbo_traces.py` | ~4 min |
| Figures 5, 8, 9 (Sections 6.2–6.3) | `python -u exp_image_figures.py` (after the runs above that it checks against) | ~2 min |
| All figures | `python make_figures.py` | seconds |

All random seeds are fixed in the scripts.

## Earlier implementation (reference only)

`l1_tpca_numpy_original.py` is a frozen copy of an earlier implementation. That implementation differed from `l1_tpca_numpy.py` in four respects: the scale moments were computed from Bessel-function ratios, which overflow for tensor dimension $p\ge16{,}200$; the Kronecker Gram matrix was mode-reversed; the Gaussian TPCA baseline was not an exact EM algorithm; and large tensors used a mean-only M-step. `rerun_exp45.py --mode legacy` runs the real-data experiments with it. None of the results in the paper use these files.

## License

For review purposes only; a license will be added on publication.

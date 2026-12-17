# Transfer-function emulators compared on DES Y6 Balrog

On 1 million held-out DES Y6 Balrog injections, `narcissus.survey.transfer` gives the best-calibrated detection probability of the four codes run (expected calibration error 0.0015 against 0.020 for edelweiss, the ETH GalSBI emulator) and the smallest conditional errors on the measured quantities. It transfers 0.72 million objects per second on 16 CPU cores (24 times edelweiss) in 0.57 GB, and 31 million per second on an A100 slice. It loses on CPU training time of the detection layer (XGBoost is 5 times faster), on CPU throughput against the analytic photerr model (1.9 times faster, but it cannot model this measurement) and on memory against a lookup table (0.29 GB).

## The problem

Every code is trained on the same 4 million DES Y6 Balrog injections (about 1.8 million detected by metadetect) and evaluated on the same 1 million injections from sky regions held out of training, with the same 28 inputs: true $griz$ magnitudes, size, bulge fraction and $|e|$; $griz$ depth, seeing and sky noise, airmass and stellar density from the Y6 survey-property maps; the depth margins; and three blending features from Y6 Gold neighbours (inputs and outputs as on the [`transfer`](../../tools/transfer.md) page).
Each code predicts, per injection, a detection probability and, for detected injections, ten measured quantities: measured-minus-true asinh magnitude and flux error in $griz$, $\log_{10}(S/N - 10)$ and $\log_{10}(T/T_{\rm PSF} - 0.5)$.
CPU rows ran on 16 cores of one Narval node (AMD EPYC 7532) with thread counts matched to the allocation; the GPU row on an A100 slice (`3g.20gb`). Timings are steady state (after compilation), for transferring 1 million objects.

The codes:

- **`narcissus.survey.transfer`**: calibrated MLP detection + mixture density network, pure JAX (this package).
- **edelweiss** (ETH, `gitlab.com/cosmology-ethz/edelweiss` at `0e88749`, with pzflow 4.0.0): the GalSBI emulator, an isotonic-calibrated XGBoost classifier and a pzflow rational-quadratic-spline conditional normalising flow, quantile-scaled. The flow was trained for 30 epochs on 1 million detected objects (its training time is the binding cost).
- **photerr** 1.6.0 (Crenshaw et al. 2024; the engine of the LSST DESC RAIL `LSSTErrorModel` and `ObsCondition` degraders): analytic point-source flux errors from per-object 5σ depth, with detection as an $i$-band $S/N$ threshold tuned to the training detected fraction. It predicts magnitudes and errors only.
- **Binned lookup**: the way DES uses Balrog for SOMPZ and many analyses use completeness tables: the detected fraction in cells of true $i$ magnitude (0.2 mag), depth margin (0.5 mag) and size, with measured quantities resampled jointly from detected training injections in the same cell.

## Results

| | `narcissus` (CPU) | `narcissus` (GPU) | `narcissus`, full fit | edelweiss | photerr | binned lookup |
|---|---:|---:|---:|---:|---:|---:|
| Training sample (detection / measurement) | 4 M / 1.97 M | 4 M / 1.97 M | 20 M / 9.85 M | 4 M / 1.00 M | 4 M (one threshold) | 4 M / 1.97 M |
| Detection AUC | 0.9693 | 0.9693 | **0.9697** | 0.9671 | 0.758 | 0.935 |
| Detection Brier score | 0.0625 | 0.0625 | **0.0621** | 0.0663 | 0.242 | 0.0955 |
| Expected calibration error | 0.0015 | 0.0015 | **0.0012** | 0.0198 | 0.242 | 0.0015 |
| Mean $P_{\rm det}$ (Balrog: 0.4926) | 0.4934 | 0.4934 | 0.4935 | 0.5107 | 0.4907 | 0.4927 |
| Largest KS distance, 8 photometric outputs | 0.0051 | 0.0059 | **0.0048** | 0.0067 | 0.93 | 0.032 |
| KS distance of $\log(S/N-10)$, $\log(T/T_{\rm PSF}-0.5)$ | 0.0015, 0.0028 | 0.0015, 0.0030 | **0.0014, 0.0021** | 0.0025, 0.0072 | — | 0.0040, 0.0019 |
| RMS of the median $\Delta m_i$ in 0.5 mag bins of true $i$ (in units of its scatter) | 0.055 | 0.072 | **0.014** | 0.23 | 1.75 | 0.039 |
| Energy distance, all ten outputs (noise about $\pm 0.0003$) | 0.0008 | 0.0005 | 0.0005 | 0.0005 | — | 0.0031 |
| Objects per second, 1 M objects | 0.72 M | **30.7 M** | 0.40 M | 0.030 M | 1.37 M | 0.68 M |
| Training time (detection + measurement) | 282 + 2725 s | **17 + 65 s** | 20 + 290 s (A100) | 55 + 2033 s | 5 s | 1 s |
| Peak resident memory added by transferring 1 M objects | 0.57 GB | — | 0.71 GB | 6.3 GB (with training) | 1.8 GB | **0.29 GB** |

KS distances compare the marginal distribution of each emulated quantity with Balrog's; the median-$\Delta m_i$ row is conditional on true magnitude, which marginal tests miss.
The energy distance is a multivariate two-sample statistic on 20,000 standardised objects; two fits of the same `narcissus` model (CPU and GPU) differ by 0.0003, so it does not separate `narcissus` from edelweiss.
The full fit uses the larger mixture of the [`transfer`](../../tools/transfer.md) page (16 components, 256-wide layers), which costs throughput.

![Detection, magnitude residuals and throughput](../../figures/transfer_landscape.png)

*Left: detected fraction against true $i$ magnitude on held-out sky; edelweiss over-predicts detection at $22 < i < 24.5$ and photerr's single $S/N$ threshold cannot reproduce metadetect's $S/N$ and size cuts. Centre: median measured-minus-true $i$ magnitude against true $i$; photerr models total point-source fluxes, not metadetect's Gaussian-aperture `pgauss` fluxes, hence its 0.3–0.8 mag offset from Balrog. edelweiss drifts at the faint end. Right: objects transferred per second for 1 million objects, steady state.*

## Capability

| | `narcissus.survey.transfer` | edelweiss | photerr / RAIL | binned lookup | Balrog (pixels) |
|---|---|---|---|---|---|
| Calibrated detection probability | yes (Platt) | yes (isotonic) | step at an $S/N$ threshold | per cell | measured |
| Conditions on survey-property maps per object | yes | yes | depth only | through the cell axes | real images |
| Local blending | yes (inputs) | any inputs given (GalSBI uses per-image galaxy counts) | no | no | real images |
| Joint multi-band photometry, $S/N$, size | yes | yes | magnitudes and errors only | yes (resampled) | measured |
| Spin-2 shapes and shear response | yes | $|e|$ only | no | no | metadetect arms |
| Differentiable | yes (detection, shapes; measurements per component) | no | no | no | no |
| GPU | yes | flow only (JAX) | no | no | no |
| Serialisation | `.npz` + JSON | pickle | none needed | arrays | catalogues |
| Cost per million objects | 1.4 s (16 CPUs), 0.03 s (A100) | 33 s | 0.7 s | 1.5 s | ~670 CPU-h per 0.5 deg² tile (Anbajagane et al. 2025) |

Codes found but not run: **Gandalf** (Gebhardt et al. 2026, arXiv:2612.00497), a calibrated MLP plus 8-block MAF trained on DES Y3 Balrog without blending inputs, has no public code; **pop-cosmos** (Leistedt et al. 2026) conditions detection on depth alone; the **blending emulator** of Zhang et al. (2026, arXiv:2507.19130) emulates detection and blending response with XGBoost on SKiLLS-like simulations, not survey conditions; **Obiwan** (Kong et al. 2020) and Rubin's `source_injection` inject pixels and are what an emulator replaces, not competitors to it. No public HSC or LSST DC2 synthetic-source-injection catalogue with non-detections was found; DES Y6 Balrog is the only full-footprint public one.

## Where narcissus loses, and why

- **CPU training of the detection layer: XGBoost is 5 times faster** (55 s against 282 s for 4 million objects; the same `narcissus` fit took 198 s on another node). A boosted-tree classifier is cheaper to fit than 20,000 Adam steps of a three-layer network on CPU. Not closed, and not worth closing: on one GPU the same fit takes 17 s, the measured-quantity layer dominates either way (and `narcissus` trains it in 65 s on a GPU against edelweiss's 34 minutes on CPU), and a tree is neither differentiable nor JAX-native.
- **CPU throughput: photerr is 1.9 times faster** (1.37 against 0.72 million objects per second). An analytic error formula has nothing to evaluate but a few logarithms; it also cannot represent this pipeline (AUC 0.758, magnitude offsets of 0.3–0.8 mag because metadetect measures aperture fluxes). `apply` evaluates objects in chunks of 65,536 to bound memory, which costs about a third of the throughput of evaluating all million objects as one chunk (1.07 million per second, measured without chunking on another node); the larger, more accurate mixture runs at 0.40 million per second. On a GPU `narcissus` is 22 times faster than photerr on 16 cores.
- **Memory: a lookup table adds 0.29 GB, `narcissus` 0.57 GB** (0.71 GB for the larger mixture) to transfer a million objects, measured in a fresh process as the rise in peak resident memory, compilation included. Evaluated as one chunk of a million objects, the same call materialises the network's activations for every object at once and needs 3.4 GB (5.9 GB for the larger mixture); `chunk_size` trades memory for speed (0.48 GB at 16,384 objects per chunk, 1.9 GB at 262,144; `results/transfer_apply_memory.json`).
- **Conditional medians: the lookup beats the 4-million-object `narcissus` fit** (0.039 against 0.055 on CPU, 0.072 on GPU), because it bins in exactly the variable of this test. The full fit with the larger mixture closes it (0.014). The lookup loses everywhere else: detection (Brier 0.096 against 0.062, because three binned inputs cannot carry seeing, sky and blending) and flux errors (KS up to 0.032).

Where `narcissus` wins: calibration on unseen sky (edelweiss's isotonic calibration, fitted on the training sky, over-predicts the held-out detected fraction by 1.8 percentage points); conditional accuracy of the measured quantities (edelweiss's median $\Delta m_r$ in bins of true magnitude is off by 1.7 standard deviations RMS, `narcissus`'s by 0.06); speed (24 times edelweiss on CPU, 1,000 times on a GPU); and capability (spin-2 shapes, shear response, gradients, and a model file that is arrays plus JSON rather than pickles; edelweiss needed a manually unpacked binary `catboost` wheel to import at all on this cluster).

Reproduce: `python scripts/bench_transfer.py data`, then one job per code (`narcissus`, `narcissus --gpu`, `narcissus --full`, `edelweiss`, `photerr`, `lookup`), then `merge`; rows in `results/landscape/transfer.json`, full metrics in `results/transfer_bench_summary.json`.
Issues encountered in external catalogues and packages are recorded in [transfer-upstream.md](transfer-upstream.md).

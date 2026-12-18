# Tau-spin benchmark: raw-generator longitudinal phase 1

## Official November 30 PYTHIA8 sample

The single-sample route uses the original HepMC3 in
`/lustre/ific.uv.es/prj/gl/abehep.flc/FCC/generation/p8/20261130/hepmc/`.
Use the dated April 8 setup in [Tested reproduction](#tested-reproduction)
from a fresh shell. Run the existing focused tests there plus
`tests/test_tau_spin_raw_sparse_summary.py`. Use a private writable
directory and Matplotlib cache.

```bash
runner=scripts/analysis/benchmark_tau_spin_raw_three_mc.py
input=/lustre/ific.uv.es/prj/gl/abehep.flc/FCC/generation/p8/20261130/hepmc
python -B "$runner" sample --sample P8 --format hepmc --input "$input/out_0.hepmc" \
  --max-events 1000 --output "$spin_work/official-pilot.json"
python -B "$runner" summarize_one_sample --input "$spin_work/official-pilot.json" \
  --output-dir "$spin_work/official-pilot"
```

After the pilot census, input checksum, fit ranges and table consistency
pass, use the whole input directory with `--max-events 100000` and fresh
output paths. The optional `--label` changes the plot label. The summary
produces a JSON, six CSVs and four figures using the same definitions
and sparse-bin behavior below. The pilot is a subset of the full run.
The campaign results are under
`/lustre/ific.uv.es/prj/gl/abehep.flc/FCC/ILD20261130/analysis/tau_spin_raw_{1k,100k}/`.

The following sections document the separate historical three-generator
benchmark.

## Status and physics question

**Status: COMPLETE for the frozen phase-1 scope (`pi`, `rho`, and their
statistical combination).**

> Do historical WHIZARD+PYTHIA6, standalone PYTHIA8, and KKMCee+TAUOLA
> encode the same longitudinal tau-spin information in the final decay
> products?

The three primary physics samples are treated as black boxes. The
authoritative interface is the original raw generator record, and the common
observable is reconstructed only from daughter four-momenta. KKMC spin
metadata is used only for validation and never enters selection, binning, or
the polarization fit. The practical use of tau decay products as spin
analysers follows the same general principle documented for TAUOLA and
TauSpinner [2--4].

Results are reported in the required order: pi only, rho only, pi-versus-rho
consistency within each generator, and only then the combined pi+rho
likelihood. No tau-plus combination, `a1`, leptonic mode, additional hadronic
mode, `R_zz`, transverse correlation, detector/PFO observable, or exact SM/EW
prediction is part of this phase.

## Samples, roles, and provenance

| Role | Label | Generator chain | Authoritative raw input | Events used |
|---|---|---|---|---:|
| primary physics | KKMC | KKMCee+TAUOLA, collaborator 20261019 production | `/lustre/ific.uv.es/prj/gl/abehep.flc/FCC/KKMCee/20261019/kk_ee_Ztautau_{1,10,100-105,1000-1051}.hepmc` | 120,000 |
| primary physics | P8 | standalone PYTHIA8 20260909 | `/lustre/ific.uv.es/prj/gl/abehep.flc/FCC/samples_pythia_20260909/hepmc/out_0.hepmc` through `out_9.hepmc`, numeric order | 10,000 |
| primary physics | W | WHIZARD 3.0.3 + PYTHIA6 winter2023 | `/lustre/ific.uv.es/prj/gl/abehep.flc/FCC/generation/stdhep/winter2023/wzp6_ee_tautau_ecm91p2/events_000242385.stdhep.gz` | 100,000 |
| validation only | old KKMC | documented KKMCee 5.01 + TAUOLA | historical 2,000-event `kk_ee_Ztautau_4991.hepmc` sample | 2,000 |

The new KKMC sample was provided by the same collaborator using the same
production recipe. Its 60 HepMC3 files contain 2,000 events each, use `GEV`
and `MM`, symmetric 45.594 GeV electron/positron beams, CEEX weight columns,
and the same spin metadata interface as the old validation sample. Exact
archived generation receipts, including the executable version, seeds, and
full settings, are not present in the new directory. This provenance
limitation is recorded but does not block treating the supplied 120k set as
the primary standalone KKMC physics sample. It is not combined with the old
2k sample.

All 60 new input paths and SHA256 checksums are recorded in
`kkmc_20261019_raw_tau_spin.json`. The selected W file SHA256 is
`d2ccc18ad52d7191c2351480233299256a868413f626d0862a49e61d34afbe68`;
all P8 paths/checksums are recorded in `pythia8_raw_tau_spin.json`.

KKMC and P8 are read with `pyhepmc`; W is read with
`LCStdHepRdr`/pyLCIO. The W scope is deliberately limited to the first exactly
100,000 events in the established deterministic file/event order. The
abandoned 1M run is not a benchmark input.

## Terminal tau and canonical channels

A terminal tau is the last same-sign tau copy. Starting from the unique root
tau of a given sign, exactly one same-sign daughter copy is followed until no
such daughter exists; ambiguous copy branches are rejected. Fixed status codes
do not define the physical tau.

For tau-minus:

- `pi_nu_clean` is exactly `tau- -> pi- nu_tau` at the terminal tau;
- its direct-photon variant is classified separately and is not selected;
- `rho_nu_clean` resolves intermediate resonances to exactly
  `pi- pi0 nu_tau`;
- a stored pi0 remains a pi0 even when it has gamma-gamma daughters;
- a direct terminal-tau photon makes the rho topology radiative and excludes
  it from the clean selection.

The clean pi and rho selections are exclusive. The benchmark uses tau-minus
only. The PDG tau listing and branching-fraction review provide the external
channel context [5]; PDG branching fractions are not used as fit weights.

## Frames, production angle, and longitudinal axis

Define

\[
Q=p_{\tau^-}+p_{\tau^+}.
\]

The incoming electron and terminal tau-minus are transformed to the `Q` rest
frame, and

\[
\cos\theta_\tau=
\hat p_{e^-}^{\,Q}\cdot\hat p_{\tau^-}^{\,Q}.
\]

The longitudinal spin four-vector in that frame is

\[
s^\mu=\left(\frac{|\vec p_\tau|}{m_\tau},
\frac{E_\tau}{m_\tau}\hat p_\tau\right),
\]

and is transported consistently into the tau rest frame. Polarimeter and axis
are compared in that same frame. Synthetic boosts validated this construction.
The frozen bins are `[-1,-0.5)`, `[-0.5,0)`, `[0,0.5)`, and `[0.5,1]`.

## Polarimeters and validation history

### Pi

The daughter-only convention is

```text
tau-: h* = +n_pi
tau+: h* = -n_pi
```

The old 2k KKMC sample is retained as an independent validation sample. For
its 223 clean tau-minus pi decays, the daughter-only result and stored
`polarimetricInLabFrame`, transformed and projected on the same axis, agree at

```text
max |delta h_L|           7.45269e-5
median |delta h_L|        1.03504e-5
RMS(delta h_L)            2.13824e-5
```

This is compatible with the TAUOLA/HepMC serialization floor. The metadata is
not used in the physics fit. The TAUOLA universal-interface documentation
describes how tau production spin information and decay polarimeters are
connected [2].

### Rho

For `P = p_ch + p_0`, metric `+---`, the implemented expression is

\[
q=(p_{ch}-p_0)-P\frac{(p_{ch}-p_0)\cdot P}{P^2},
\]

\[
A=2(p_\nu\cdot q)q-q^2p_\nu,
\qquad
A_\perp=A-p_\tau\frac{p_\tau\cdot A}{m_\tau^2},
\]

\[
h^\mu=\frac{p_\tau^\mu}{m_\tau}
+s\frac{m_\tau}{p_\tau\cdot A}A_\perp^\mu,
\]

with `s=+1` for tau-minus and `s=-1` for tau-plus. The exact expression used
here was audited directly against the TAUOLA source chain

```text
DADNEW -> DPH2PI -> DAM2PI
                    -> CURR_PIPI0
                    -> CLVEC / CLAXI / CLNUT
```

and not assigned a more specific literature origin than was actually audited.
It was validated numerically in the old 2k sample against KKMC
`polarimetricInLabFrame`: 455 clean tau-minus and 451 clean tau-plus decays,
median direction differences `3.34e-5` and `3.44e-5 rad`, and maxima
`7.47e-4` and `6.14e-4 rad`. TAUOLA++ and TauSpinner provide broader context
for polarimetric-vector and decay-product spin methods [2--4].

## Common likelihood

Both channels use

\[
\log L(P_L)=\sum_i\log(1+P_Lh_{L,i}),
\qquad -1\le P_L\le1.
\]

The dependency-free bounded solver bisects the monotonic score and the profile
interval solves `-2 Delta log L = 1`. Pi and rho events enter the same
likelihood directly, without branching-ratio, generator, arbitrary, or
rho-rescaling weights. The combined result is a statistical combination of
two validated polarimeters, not a third decay mode. All quoted uncertainties
are statistical/profile uncertainties only.

## Why RAW, not REC

The REC study remains a validation result, not the authoritative generator
comparison.

- **Old KKMC 2k:** raw HepMC and `REC::MCParticles` give 223/223 clean pi
  decays, zero migrations, `max |delta cos(theta_tau)|=1.30e-14`, and
  `max |delta h_L(pi)|=3.29e-13`.
- **P8:** a common `+x` crossing-angle boost explains beams and terminal taus,
  but selected daughter momenta receive noncoherent changes; the raw/REC rho
  residual reaches `3.329e-4`.
- **W:** the same boost explains beams, while terminal tau/daughter residuals
  reach about `1.166e-3` (pi) and `1.565e-3` (rho); one rho selection migrates.
- In inspected P8 and W products, SIM and REC `MCParticles` are mutually
  identical; differences enter from generator input to SIM.

For this generator-level black-box comparison, the original raw record is the
authoritative interface. REC answers the different question of propagation
through simulation. Detailed validation evidence remains under
`artifacts/tau_spin_rec_benchmark/`.

## Channel census

Counts are for tau-minus and fractions are relative to valid tau pairs.

| Quantity | KKMC 120k | P8 10k | W 100k |
|---|---:|---:|---:|
| events processed | 120,000 | 10,000 | 100,000 |
| valid / invalid tau pairs | 120,000 / 0 | 10,000 / 0 | 100,000 / 0 |
| pi clean | 12,554 (10.462%) | 1,059 (10.59%) | 11,191 (11.191%) |
| rho clean | 29,330 (24.442%) | 2,559 (25.59%) | 24,934 (24.934%) |
| pi direct-photon variant | 800 (0.667%) | 0 | 0 |
| rho direct-photon variant | 1,298 (1.082%) | 15 (0.15%) | 0 |
| other | 76,018 (63.348%) | 6,367 (63.67%) | 63,875 (63.875%) |
| usable pi+rho | 41,884 (34.903%) | 3,618 (36.18%) | 36,125 (36.125%) |

The separate old KKMC validation sample contains 2,000 events, 223 clean pi,
455 clean rho, and 678 usable pi+rho decays. Its fitted polarization is not the
primary KKMC physics measurement.

## A. Pi-only results

| cos(theta_tau) | KKMC 120k N / MLE [68%] | P8 N / MLE [68%] | W N / MLE [68%] |
|---|---|---|---|
| `[-1,-0.5)` | 3,637 / +0.02082 [-0.00772,+0.04934] | 314 / +0.23364 [+0.13972,+0.32601] | 3,134 / -0.01972 [-0.05085,+0.01143] |
| `[-0.5,0)` | 2,617 / -0.03138 [-0.06542,+0.00269] | 219 / -0.16732 [-0.28289,-0.05000] | 2,252 / +0.01325 [-0.02327,+0.04976] |
| `[0,0.5)` | 2,528 / -0.20480 [-0.23925,-0.17015] | 221 / -0.14864 [-0.26646,-0.02935] | 2,359 / +0.05363 [+0.01804,+0.08918] |
| `[0.5,1]` | 3,772 / -0.27436 [-0.30214,-0.24640] | 305 / -0.26330 [-0.36123,-0.16341] | 3,446 / -0.04732 [-0.07708,-0.01752] |
| **inclusive** | **12,554 / -0.12232 [-0.13780,-0.10682]** | **1,059 / -0.06278 [-0.11573,-0.00967]** | **11,191 / -0.005768 [-0.022219,+0.010685]** |

The inclusive `3<h_L>` diagnostic is `-0.12073`, `-0.0618`, and `-0.005712`
for KKMC, P8, and W respectively.

Pairwise entries below are `first-minus-second (approximate z)` using the
independent-error descriptive approximation.

| bin | KKMC-P8 | KKMC-W | P8-W |
|---|---:|---:|---:|
| `[-1,-0.5)` | -0.21282 (-2.18) | +0.04053 (+0.96) | +0.25336 (+2.58) |
| `[-0.5,0)` | +0.13593 (+1.12) | -0.04464 (-0.89) | -0.18057 (-1.48) |
| `[0,0.5)` | -0.05616 (-0.45) | -0.25843 (-5.21) | -0.20228 (-1.63) |
| `[0.5,1]` | -0.01106 (-0.11) | -0.22704 (-5.57) | -0.21598 (-2.09) |
| **inclusive** | **-0.05955 (-1.08)** | **-0.11655 (-5.16)** | **-0.05701 (-1.03)** |

## B. Rho-only results

| cos(theta_tau) | KKMC 120k N / MLE [68%] | P8 N / MLE [68%] | W N / MLE [68%] |
|---|---|---|---|
| `[-1,-0.5)` | 8,721 / +0.02169 [+0.00313,+0.04025] | 770 / -0.00591 [-0.06777,+0.05598] | 7,369 / +0.02180 [+0.00166,+0.04193] |
| `[-0.5,0)` | 6,053 / -0.06991 [-0.09218,-0.04762] | 549 / -0.00175 [-0.07607,+0.07252] | 4,931 / -0.05589 [-0.08057,-0.03119] |
| `[0,0.5)` | 5,856 / -0.19608 [-0.21855,-0.17352] | 496 / -0.25509 [-0.33292,-0.17607] | 5,107 / +0.03928 [+0.01514,+0.06341] |
| `[0.5,1]` | 8,700 / -0.28576 [-0.30372,-0.26771] | 744 / -0.23326 [-0.29707,-0.16868] | 7,527 / +0.01241 [-0.00772,+0.03253] |
| **inclusive** | **29,330 / -0.13225 [-0.14232,-0.12217]** | **2,559 / -0.11589 [-0.15033,-0.08134]** | **24,934 / +0.007274 [-0.003711,+0.018259]** |

| bin | KKMC-P8 | KKMC-W | P8-W |
|---|---:|---:|---:|
| `[-1,-0.5)` | +0.02761 (+0.43) | -0.00010 (-0.00) | -0.02771 (-0.43) |
| `[-0.5,0)` | -0.06816 (-0.88) | -0.01402 (-0.42) | +0.05414 (+0.69) |
| `[0,0.5)` | +0.05901 (+0.72) | -0.23536 (-7.13) | -0.29437 (-3.59) |
| `[0.5,1]` | -0.05250 (-0.79) | -0.29817 (-11.04) | -0.24567 (-3.65) |
| **inclusive** | **-0.01636 (-0.46)** | **-0.13952 (-9.36)** | **-0.12316 (-3.40)** |

## C. Pi-versus-rho consistency within each MC

| MC | P_pi | P_rho | Delta(pi-rho) | approximate consistency |
|---|---:|---:|---:|---:|
| KKMC 120k | -0.122321 | -0.132249 | +0.009928 | +0.54 sigma |
| P8 10k | -0.062776 | -0.115887 | +0.053111 | +0.84 sigma |
| W 100k | -0.005768 | +0.007274 | -0.013042 | -0.66 sigma |

The old 2k KKMC validation sample showed a pi-rho tension
(`P_pi=-0.3609`, `P_rho=+0.0176`, about `-2.68 sigma`), but this does not
persist in the independent 120k physics sample. In the 120k sample all four
binwise discrepancies are below one sigma; the largest is `+0.95 sigma` in
`[-0.5,0)`. The old observation is retained as methodological history, not as
a current KKMC physics issue.

P8 remains internally consistent inclusively, while its first bin differs by
about `+2.14 sigma`. W is internally consistent; its largest binwise
differences are about `1.57` and `1.66 sigma`.

## D. Pi+rho combined results

| cos(theta_tau) | KKMC 120k Npi/Nrho, MLE [68%] | P8 Npi/Nrho, MLE [68%] | W Npi/Nrho, MLE [68%] |
|---|---|---|---|
| `[-1,-0.5)` | 3,637/8,721, +0.02143 [+0.00587,+0.03699] | 314/770, +0.06593 [+0.01418,+0.11756] | 3,134/7,369, +0.009557 [-0.007358,+0.026469] |
| `[-0.5,0)` | 2,617/6,053, -0.05835 [-0.07698,-0.03970] | 219/549, -0.04906 [-0.11180,+0.01378] | 2,252/4,931, -0.03417 [-0.05463,-0.01371] |
| `[0,0.5)` | 2,528/5,856, -0.19867 [-0.21751,-0.17978] | 221/496, -0.22220 [-0.28734,-0.15634] | 2,359/5,107, +0.04380 [+0.02383,+0.06377] |
| `[0.5,1]` | 3,772/8,700, -0.28239 [-0.29749,-0.26724] | 305/744, -0.24210 [-0.29569,-0.18796] | 3,446/7,527, -0.006291 [-0.022971,+0.010391] |
| **inclusive** | **12,554/29,330, -0.12929 [-0.13773,-0.12084]** | **1,059/2,559, -0.10004 [-0.12893,-0.07108]** | **11,191/24,934, +0.003253 [-0.005884,+0.012389]** |

| bin | KKMC-P8 | KKMC-W | P8-W |
|---|---:|---:|---:|
| `[-1,-0.5)` | -0.04450 (-0.82) | +0.01188 (+0.52) | +0.05637 (+1.04) |
| `[-0.5,0)` | -0.00928 (-0.14) | -0.02417 (-0.87) | -0.01489 (-0.23) |
| `[0,0.5)` | +0.02353 (+0.35) | -0.24248 (-8.83) | -0.26600 (-3.88) |
| `[0.5,1]` | -0.04029 (-0.72) | -0.27610 (-12.26) | -0.23581 (-4.18) |
| **inclusive** | **-0.02926 (-0.97)** | **-0.13255 (-10.65)** | **-0.10329 (-3.41)** |

## E. Main observations

1. The high-statistics KKMC result replaces the old low-statistics fitted
   value as the primary KKMC physics result.
2. KKMC pi and rho are now mutually consistent: their inclusive difference is
   only `0.54 sigma`.
3. KKMC and P8 are descriptively compatible inclusively in pi, rho, and their
   combination (`1.08`, `0.46`, and `0.97 sigma`).
4. W differs from both KKMC and P8, especially in the last two rho and
   combined angular bins. The approximate inclusive combined differences are
   `10.65 sigma` (KKMC-W) and `3.41 sigma` (P8-W).
5. These results describe the supplied generator records. They neither rank a
   generator as correct nor establish exact Standard Model compatibility.

## Conceptual electroweak reference

The simple Born/pure-Z conceptual reference is

\[
P_{\tau^-}(c)=-
\frac{A_\tau(1+c^2)+2A_ec}{(1+c^2)+2A_eA_\tau c},
\qquad
\langle P_L\rangle_{\rm pure\ Z}\sim-A_\tau.
\]

The PDG electroweak review defines the asymmetry parameters `A_f` and discusses
the extraction of `A_tau` and `A_e` from Z-pole tau polarization [1]. The
generated samples include ISR, gamma*/Z interference, radiative effects, and
generator-specific electroweak treatments. No exact SM curve is overlaid, and
the pure-Z expression is not used to claim an SM disagreement.

## Machine-readable outputs and plots

Generated, ignored products are under `artifacts/tau_spin_raw_three_mc/`:

```text
kkmc_20261019_raw_tau_spin.json
kkmc_raw_tau_spin.json                    # old 2k validation history
pythia8_raw_tau_spin.json
whizard_raw_tau_spin.json
tau_spin_raw_three_mc_summary.json
channel_yields.csv
pl_pi_three_mc.csv
pl_rho_three_mc.csv
pi_rho_internal_consistency.csv
pl_pi_rho_three_mc.csv
pl_inclusive_summary.csv
pl_pi_three_mc.png
pl_rho_three_mc.png
pl_pi_rho_three_mc.png
pl_inclusive_channel_summary.png
```

The JSON files are the source of truth. CSVs and plots are generated from the
same summary rather than independently transcribed. The four plots use raw
generator records, profile/statistical intervals only, and no smoothing,
fitted curve, or SM overlay.

## Maintained entry points and script roles

For a hands-on introduction using one official PYTHIA8 HepMC3 file, see
[`generator_tau.py`](../examples/student/generator_tau.py) and the
[student exercise](https://github.com/airqui/FCC-tau-workflow/blob/integration/fcc-tau-benchmark-handover/docs/STUDENT_HOWTO.md#3-tau-y-polarización-a-nivel-generador).
The example plots the polarimeter densities and fits the inclusive and
angular-bin longitudinal polarizations using the same definitions.


The maintained generator-level entry point is
`scripts/analysis/benchmark_tau_spin_raw_three_mc.py`. Its `sample` command
builds one compact raw-record result, and its `summarize` command builds the
three-generator tables and plots from the three compact JSON inputs.

The remaining scripts have narrower roles and must not be confused with the
phase-1 physics entry point:

- `benchmark_kkmc_pi_rho_longitudinal.py` and
  `validate_kkmc_rho_polarimeter.py` are validation tools for the historical
  KKMC sample and stored TAUOLA metadata;
- `benchmark_tau_spin.py` is a small generator-record diagnostic and
  validation CLI retained for methodological checks;
- `benchmark_tau_spin_rec.py`, `diagnose_tau_spin_raw_rec.py`, and
  `validate_kkmc_rec_tau_spin.py` are REC-level validation/diagnostic tools.
  They test propagation of generator observables through stored
  `MCParticles`; they are not inputs to the authoritative raw-generator
  comparison.

Generated JSON, CSV, PNG, and REC diagnostic products remain ignored under
`artifacts/`; they are reproducibility evidence, not tracked source files.

## Frozen implementation identity

| Component | SHA256 of function source |
|---|---|
| `polarimetric_pi_nu` | `9fb60e18f5200465c34ce0d1f49c34e4efd5fd7183b3865a789810f3e9ea38e9` |
| `polarimetric_rho_nu` | `dd76fee5073eb6a706bb253e85f5a18aee48b414fff14fac457aff25c358e6a9` |
| `fit_longitudinal_polarization` | `74c8bbb283508a9c6203fec55bedb628c9f16afe6fc4a44b163133e7b1ac80c7` |
| `cos_theta_tau_minus` | `ca82871502390654218174d840eb75d7e758fe5e0025064ab876fb5966d0e918` |
| `tau_minus_longitudinal_axis_in_rest` | `33782f02b0f4b1e16dc709c27b86c20fe7cd43dfabfab3f6c094839dc931bb8d` |

The orchestrator checks these hashes before reading a sample and before
building the summary.

## Tested reproduction

Use a fresh Bash shell and set `analysis` to your TausFCCee clone. A
compact-summary replay can use private local scratch. For the raw runs or
outputs you want to keep, set `STUDENT_OUTPUT_ROOT` to an authorized
writable directory with enough space, such as your allocated Lustre area.

```bash
cd "$analysis"
source /cvmfs/sw.hsf.org/key4hep/releases/2026-04-08/x86_64-almalinux9-gcc14.2.0-opt/key4hep-stack/2026-04-08-i6h4f2/setup.sh
spin_work=$(mktemp -d "${STUDENT_OUTPUT_ROOT:-${TMPDIR:-/tmp}}/tau-spin.XXXXXXXX")
mkdir "$spin_work/matplotlib"
export MPLCONFIGDIR="$spin_work/matplotlib" PYTHONDONTWRITEBYTECODE=1
```

Do not install packages. Inspect the CLI with:

```bash
python scripts/analysis/benchmark_tau_spin_raw_three_mc.py --help
python scripts/analysis/benchmark_tau_spin_raw_three_mc.py sample --help
python scripts/analysis/benchmark_tau_spin_raw_three_mc.py summarize --help
```

The established raw-sample commands are:

```bash
# KKMC physics sample: 60 files, numeric trailing-source-id order
python scripts/analysis/benchmark_tau_spin_raw_three_mc.py sample \
  --sample KKMC --format hepmc \
  --input /lustre/ific.uv.es/prj/gl/abehep.flc/FCC/KKMCee/20261019 \
  --max-events 120000 \
  --output "$spin_work/kkmc_20261019_raw_tau_spin.json"

# P8 physics sample
python scripts/analysis/benchmark_tau_spin_raw_three_mc.py sample \
  --sample P8 --format hepmc \
  --input /lustre/ific.uv.es/prj/gl/abehep.flc/FCC/samples_pythia_20260909/hepmc \
  --max-events 10000 \
  --output "$spin_work/pythia8_raw_tau_spin.json"

# W physics sample
python scripts/analysis/benchmark_tau_spin_raw_three_mc.py sample \
  --sample W --format stdhep \
  --input /lustre/ific.uv.es/prj/gl/abehep.flc/FCC/generation/stdhep/winter2023/wzp6_ee_tautau_ecm91p2 \
  --stdhep-files 1 --events-per-file 100000 --max-events 100000 \
  --output "$spin_work/whizard_raw_tau_spin.json"
```

Given the three compact JSONs, regenerate the summary, six CSVs, and four
plots. The retained shared JSONs below let you skip the raw loops. After a
raw replay, replace the `spin_json` assignment with
`spin_json="$spin_work"`. The generated JSONs live outside Git.

Small samples can leave an angular bin or an inclusive channel without a
fit. The summary records unavailable quantities as JSON `null` and blank
CSV cells. Plots omit unavailable points. A one-event pion sample can have
a fit even though its sample-spread diagnostic is unavailable.

```bash
spin_json=/lhome/ific/a/airqui/FCC/TausFCCee/artifacts/tau_spin_raw_three_mc
python scripts/analysis/benchmark_tau_spin_raw_three_mc.py summarize \
  --kkmc "$spin_json/kkmc_20261019_raw_tau_spin.json" \
  --pythia8 "$spin_json/pythia8_raw_tau_spin.json" \
  --whizard "$spin_json/whizard_raw_tau_spin.json" \
  --output-dir "$spin_work/summary"
```

If the first replay stalls at Matplotlib's font-cache message on a
headless host, restrict Fontconfig to system fonts and a writable cache
for this shell. Retry with a fresh summary output directory.

```bash
mkdir -p "$spin_work/font-cache"
cat > "$spin_work/fonts.conf" <<EOF
<?xml version="1.0"?>
<fontconfig>
  <dir>/usr/share/fonts</dir>
  <cachedir>$spin_work/font-cache</cachedir>
</fontconfig>
EOF
export FONTCONFIG_FILE="$spin_work/fonts.conf"
```

Sanity checks must confirm event-count and channel-census closure, physical
`h_L` ranges, identical frozen hashes, the expected six CSVs/four PNGs, and
agreement of CSV values with the summary JSON. Run the cheap validation with:

```bash
python -m pytest -p no:cacheprovider \
  tests/test_fcc_tau_spin.py tests/test_fcc_tau_spin_edm4hep_adapter.py \
  tests/test_fcc_tau_spin_likelihood.py tests/test_fcc_tau_spin_rho.py \
  tests/test_tau_spin_raw_rec_diagnosis.py

python -m py_compile modules/fcc_tau_spin.py \
  scripts/analysis/benchmark_tau_spin.py \
  scripts/analysis/benchmark_tau_spin_raw_three_mc.py
```

## Manual analysis discipline

For one sample: source the exact environment, identify the authoritative raw
record, select the format adapter, resolve terminal taus, classify the frozen
pi/rho channels, calculate the common frame/axis/polarimeter, fit each channel
and their concatenated likelihood, then verify census/hashes before accepting
the compact JSON.

For MC comparisons: compare pi separately, then rho, then internal pi-rho
consistency, and only then pi+rho. Never introduce generator-specific
corrections merely to improve agreement.

## Limitations and next questions

- Exact archived generation receipts are absent for the new KKMC directory.
- W is deliberately limited to 100,000 events; the abandoned 1M scope remains
  out of scope.
- There is no tau-plus combined measurement, `a1`, leptonic/additional
  hadronic mode, `R_zz`, transverse-spin study, detector/PFO spin measurement,
  or exact SM/EW reference calculation.
- The differing angular patterns, especially W versus KKMC/P8 in rho and
  combined channels, require interpretation before generator conclusions.

Adding more decay channels is not the current priority. The next physics step
is to understand the established pi, rho, and pi+rho patterns without changing
their frozen definitions.

### Future work boundary

A later phase may study the longitudinal tau-pair spin correlation `C_LL` in
the `(pi,pi)`, `(pi,rho)`, `(rho,pi)`, and `(rho,rho)` channels. That observable
is not implemented or inferred here. This phase also does not define the full
spin-correlation matrix `C_ij`; both extensions require a separate scientific
contract and validation.

## References

1. Particle Data Group, “Electroweak Model and Constraints on New Physics,”
   *Review of Particle Physics* (2024), especially the Z-pole tau-polarization
   discussion and `A_f` definition:
   <https://pdg.lbl.gov/2024/reviews/rpp2024-rev-standard-model.pdf>.
2. N. Davidson, G. Nanava, T. Przedzinski, E. Richter-Was, and Z. Was,
   “Universal Interface of TAUOLA: Technical and Physics Documentation,”
   *Comput. Phys. Commun.* **183** (2012) 821–843,
   <https://doi.org/10.1016/j.cpc.2011.12.009>,
   <https://arxiv.org/abs/1002.0543>.
3. Z. Czyczula, T. Przedzinski, and Z. Was, “TauSpinner program for studies on
   spin effect in tau production at the LHC,”
   <https://arxiv.org/abs/1201.0117>.
4. T. Przedzinski, E. Richter-Was, and Z. Was, “Documentation of TauSpinner
   algorithms,” <https://arxiv.org/abs/1802.05459>.
5. Particle Data Group, “Tau Branching Fractions” and tau listing, *Review of
   Particle Physics* (2024):
   <https://pdg.lbl.gov/2024/reviews/rpp2024-rev-tau-branching-fractions.pdf>,
   <https://pdg.lbl.gov/2024/listings/rpp2024-list-tau.pdf>.

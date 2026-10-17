# Repository guardrails

`TausFCCee` owns the maintained FCC analysis layer: G geometric association,
HitAnalysis, frozen truth/PID/tau/photon-origin definitions, G/L comparisons,
migration studies, and scientific documentation. It also retains broader
upstream/legacy tau-analysis code.

For maintained FCC work, start with `readme.md`, `docs/QUICKSTART.md`,
`docs/ANALYSIS_RECIPES.md`, `docs/SCIENTIFIC_DEFINITIONS.md`, and
`docs/TROUBLESHOOTING.md`. Later legacy sections of `readme.md` may use other
environment, path, and output conventions. Treat current code, configs, tests,
and maintained documentation as authoritative.

Preserve these boundaries:

- the 2026-09-01 scientific freeze;
- G belongs here; L_direct and L_ancestor belong to `FCC-tau-workflow` and
  must not be reimplemented here;
- cross-repository exchange is data-only, with no runtime imports or absolute
  clone dependencies;
- `(sample, source_file_id, event_in_file)` is the cross-repository event key;
- raw HitAnalysis file ordinals must be normalized through the input manifest
  before joining workflow products;
- P8C and P8O remain distinct reconstruction provenances.

Environment and dependency policy:

- maintained FCC work runs in the project-approved Key4hep/CVMFS environment;
- do not install software or Python packages automatically, including with `pip`, `python -m pip`, `conda`, `mamba`, `apt`, `yum`, `dnf`, `spack`, or into `/tmp`, `$HOME`, or the repository;
- do not download or clone external dependencies, executable code, or third-party source trees unless the project owner explicitly authorizes it for the specific task;
- before treating a dependency as missing, source the approved Key4hep environment and perform only cheap availability checks (`which`, Python import, package/version/path inspection);
- prefer software already provided by Key4hep/CVMFS or already present in the project checkout;
- if a required dependency is unavailable in the approved environment, stop and report the missing dependency and why it is needed rather than installing a workaround;
- an import failure should first trigger verification of the active Key4hep environment, not an automatic package installation.

Use the narrowest relevant validators, distinguish maintained FCC behavior
from legacy behavior, and never claim an unrun test or production step passed.
Do not commit large generated data or silently overwrite outputs.

Final pushes are manual unless the project owner explicitly authorizes one.
Avoid history rewriting and do not alter remotes without explicit approval.

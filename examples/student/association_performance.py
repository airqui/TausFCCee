"""Measure simple matching quantities in one REC file using its assignment tables."""
import argparse
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from podio.root_io import Reader

from modules.fcc_mc_comparison import kine_particle, performance_residuals
from modules.fcc_truth_definitions import selected_truth_particle
from modules.fcc_workflow_interface import read_association_table


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("rec", type=Path)
parser.add_argument("direct", type=Path)
parser.add_argument("ancestor", type=Path)
parser.add_argument("--pdg", type=int, default=22, help="absolute species PDG code")
parser.add_argument("--events", type=int, default=15)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()

direct = read_association_table(args.direct, "direct").to_pylist()
ancestor = read_association_table(args.ancestor, "ancestor").to_pylist()
if {Path(row["source_file"]).resolve() for row in direct} != {args.rec.resolve()}:
    parser.error("L_direct must refer to the supplied REC file")
if len({(row["sample"], row["source_file_id"]) for row in ancestor}) != 1:
    parser.error("Use a single-source L_ancestor table")

# A single source uses (event ordinal, PFO index) within that source.
def assignment_key(row):
    return row["source_file_id"], row["event_in_file"], row["pfo_index"]


direct_by_key = {assignment_key(row): row for row in direct}
if (len(direct_by_key) != len(direct) or len({assignment_key(row) for row in ancestor}) != len(ancestor)
        or direct_by_key.keys() != {assignment_key(row) for row in ancestor}):
    parser.error("Assignment keys must be unique and agree between tables")

by_event = defaultdict(list)
for row in ancestor:
    immediate = direct_by_key[assignment_key(row)]
    if (row["direct_mc_index"], row["direct_status"]) != (
        immediate["assigned_mc_index"], immediate["truthlink_status"]
    ):
        parser.error("L_ancestor does not agree with the supplied L_direct")
    by_event[row["event_in_file"]].append(row)

counts = Counter()
residuals = []
reader = Reader(str(args.rec))
for event_index, event in enumerate(islice(reader.get("events"), args.events)):
    truth = {p.getObjectID().index: p for p in event.get("MCParticles") if selected_truth_particle(p)}
    pfos = {p.getObjectID().index: p for p in event.get("PandoraPFOs")}
    rows = by_event.get(event_index, [])
    if {row["pfo_index"] for row in rows} != pfos.keys():
        raise ValueError(f"Assignment coverage differs from REC in event {event_index}")

    # Change the truth and PFO selections here to study another population.
    selected_truth = {i for i, p in truth.items() if abs(p.getPDG()) == args.pdg}
    selected_pfos = {i for i, p in pfos.items() if abs(p.getPDG()) == args.pdg}
    counts["truth"] += len(selected_truth)
    counts["pfo"] += len(selected_pfos)
    pfo_by_truth = defaultdict(list)
    for row in rows:
        counts[row["ancestor_status"]] += 1
        mc_index, pfo_index = row["ancestor_mc_index"], row["pfo_index"]
        if mc_index is None:
            continue
        if mc_index not in truth:
            raise ValueError(f"Invalid ancestor in event {event_index}")
        pfo_by_truth[mc_index].append(pfo_index)
        if mc_index in selected_truth and pfo_index in selected_pfos:
            counts["correct_pfo"] += 1

    for mc_index in selected_truth:
        matches = pfo_by_truth[mc_index]
        counts["matched_truth"] += bool(matches)
        if len(matches) == 1 and matches[0] in selected_pfos:
            mc, reco = kine_particle(truth[mc_index]), kine_particle(pfos[matches[0]])
            pair = {f"{side}_{key}": values[key] for side, values in (("truth", mc), ("reco", reco))
                    for key in ("p", "energy", "theta")}
            residuals.append(performance_residuals(pair)["dp_over_p"])

args.out.mkdir()
for name, numerator, denominator in (
    ("Matching efficiency", "matched_truth", "truth"), ("Type purity", "correct_pfo", "pfo"),
):
    value = f"{counts[numerator] / counts[denominator]:.3f}" if counts[denominator] else "unavailable"
    print(f"{name}: {counts[numerator]}/{counts[denominator]} ({value})")
print(f"Singleton same-type response pairs: {len(residuals)}")
print("Counts:", dict(counts))
fig, ax = plt.subplots(layout="constrained")
ax.hist(residuals, bins=30, range=(-1, 1), histtype="step")
ax.set_xlabel(r"$(p_{\mathrm{PFO}}-p_{\mathrm{MC}})/p_{\mathrm{MC}}$")
fig.savefig(args.out / "momentum_resolution.png")

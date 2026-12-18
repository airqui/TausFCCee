"""Read one EDM4hep REC file and inspect particles and persisted truth links."""
import argparse
import csv
from itertools import islice
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from podio.root_io import Reader

from modules.fcc_mc_comparison import kine_particle
from modules.fcc_truth_definitions import selected_truth_particle


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("rec", type=Path)
parser.add_argument("--events", type=int, default=15)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
args.out.mkdir()

reader = Reader(str(args.rec))
kinematics = {"MCParticles": [], "PandoraPFOs": []}
with (args.out / "links.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["event_in_file", "pfo_index", "mc_index", "raw_weight"])
    for event_index, event in enumerate(islice(reader.get("events"), args.events)):
        for name, rows in kinematics.items():
            for particle in event.get(name):
                if name == "MCParticles" and not selected_truth_particle(particle):
                    continue
                rows.append(kine_particle(particle))

        # Keep every stored candidate. The weight is the packed EDM4hep value.
        for link in event.get("RecoMCTruthLink"):
            writer.writerow([event_index, link.getFrom().getObjectID().index,
                             link.getTo().getObjectID().index, link.getWeight()])

fig, axes = plt.subplots(1, 2, layout="constrained")
for name, rows in kinematics.items():
    axes[0].hist([row["p"] for row in rows], bins=30, range=(0, 50), histtype="step", label=name)
    axes[1].hist([row["costheta"] for row in rows], bins=20, range=(-1, 1),
                 histtype="step", label=name)
axes[0].set_xlabel("p [GeV]")
axes[1].set_xlabel(r"$\cos\theta$")
for ax in axes:
    ax.legend()
fig.savefig(args.out / "rec_kinematics.png")
print(f"Results in {args.out}")

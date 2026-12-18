"""Study terminal tau kinematics and longitudinal polarization in one HepMC3 file."""
import argparse
import csv
from itertools import islice
from math import hypot
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pyhepmc

from modules.fcc_tau_spin import (
    boost_four_vector, cos_theta_tau_minus, find_beams, find_tau_pair,
    fit_longitudinal_polarization, inspect_terminal_decay,
    inspect_terminal_rho_decay, polarimetric_rho_nu, records_from_hepmc_event,
    tau_minus_longitudinal_axis_in_rest, tau_minus_pi_nu_observables,
)
from scripts.analysis.benchmark_tau_spin_raw_three_mc import BIN_EDGES, BIN_LABELS, bin_index, project_direction


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("input", type=Path)
parser.add_argument("--events", type=int, default=1000)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
args.out.mkdir()

angles, energies, transverse_momenta = [], [], []
polarimeters = {channel: [[] for _ in BIN_LABELS] for channel in ("pi", "rho")}
with pyhepmc.open(str(args.input)) as reader:
    for event in islice(reader, args.events):
        particles = records_from_hepmc_event(event)
        try:
            electron, _ = find_beams(particles)
            minus, plus = find_tau_pair(particles)
        except (IndexError, ValueError):
            continue

        tau = particles[minus.terminal_index].momentum
        antitau = particles[plus.terminal_index].momentum
        cosine = cos_theta_tau_minus(electron.momentum, tau, antitau)
        # Add acceptance cuts here, before filling the distributions.
        angles.append(cosine)
        energies.append(tau.energy)
        transverse_momenta.append(hypot(tau.px, tau.py))

        pi = inspect_terminal_decay(particles, minus)
        if pi.classification == "pi_nu_clean":
            pion = particles[pi.pion_index].momentum
            h_l = tau_minus_pi_nu_observables(electron.momentum, tau, antitau, pion).h_l
            polarimeters["pi"][bin_index(cosine)].append(h_l)
        else:
            rho = inspect_terminal_rho_decay(particles, minus)
            if rho.classification == "rho_nu_clean":
                h_lab = polarimetric_rho_nu(
                    tau, particles[rho.charged_pion_index].momentum,
                    particles[rho.neutral_pion_index].momentum,
                    particles[rho.neutrino_index].momentum, 15,
                )
                h_rest = boost_four_vector(h_lab, tau, to_rest=True)
                axis = tau_minus_longitudinal_axis_in_rest(tau, antitau)
                polarimeters["rho"][bin_index(cosine)].append(project_direction(h_rest, axis))

# Fit each angular bin and then the inclusive list with the same likelihood.
with (args.out / "fits.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["channel", "cos_theta_bin", "events", "P_L", "interval_low", "interval_high"])
    for channel, bins in polarimeters.items():
        inclusive = [h for values in bins for h in values]
        for label, values in zip((*BIN_LABELS, "inclusive"), (*bins, inclusive), strict=True):
            fit = fit_longitudinal_polarization(values) if values else None
            result = (fit.p_hat, fit.interval_low, fit.interval_high) if fit else ("", "", "")
            writer.writerow([channel, label, len(values), *result])

fig, axes = plt.subplots(2, 2, layout="constrained")
axes[0, 0].hist(angles, bins=BIN_EDGES, histtype="step")
axes[0, 0].set_xlabel(r"$\cos\theta_\tau$")
axes[0, 1].hist(energies, bins=30, histtype="step")
axes[0, 1].set_xlabel(r"$E_{\tau^-}$ [GeV]")
axes[1, 0].hist(transverse_momenta, bins=30, histtype="step")
axes[1, 0].set_xlabel(r"$p_{T,\tau^-}$ [GeV]")
for channel, bins in polarimeters.items():
    axes[1, 1].hist([h for values in bins for h in values], bins=20,
                    range=(-1, 1), histtype="step", label=channel)
axes[1, 1].set_xlabel(r"$h_L$")
axes[1, 1].legend()
fig.savefig(args.out / "generator_tau.png")

# One panel per angular interval, with the same h_L bins for both channels.
fig, axes = plt.subplots(2, 2, sharex=True, layout="constrained")
for index, (axis, label) in enumerate(zip(axes.flat, BIN_LABELS, strict=True)):
    for channel, bins in polarimeters.items():
        values = bins[index]
        axis.hist(values, bins=20, range=(-1, 1), histtype="step",
                  label=f"{channel} (N={len(values)})")
    axis.set(title=rf"$\cos\theta_\tau$ en {label}", xlabel=r"$h_L$", ylabel="Eventos")
    axis.legend()
fig.savefig(args.out / "h_l_por_intervalo.png")
print(f"{len(angles)} valid tau pairs. Results in {args.out}")

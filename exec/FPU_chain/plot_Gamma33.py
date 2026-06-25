#!/usr/bin/env python3

import argparse

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Plot Gamma_33 total current correlation.")
    parser.add_argument("input", nargs="?", default="Gamma33")
    parser.add_argument("-o", "--output", default="Gamma33.png")
    parser.add_argument("--raw", action="store_true", help="Plot Gamma33 instead of Gamma33 - P^2/beta.")
    parser.add_argument("--tmin", type=float, default=None)
    parser.add_argument("--tmax", type=float, default=None)
    args = parser.parse_args()

    data = np.loadtxt(args.input, comments="#")
    if data.ndim == 1:
        data = data.reshape(1, -1)

    if args.tmin is not None:
        data = data[data[:, 0] >= args.tmin]
    if args.tmax is not None:
        data = data[data[:, 0] <= args.tmax]
    if data.size == 0:
        raise RuntimeError("No Gamma33 data points remain after applying the time window.")

    time = data[:, 0]
    gamma = data[:, 1] if args.raw else data[:, 2]
    ylabel = r"$\Gamma_{33}(t)$" if args.raw else r"$\Gamma_{33}(t)-P^2/\beta$"

    fig, ax = plt.subplots()
    ax.plot(time, gamma, marker="o", linewidth=1.5, markersize=3)
    ax.set_xlabel("time")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.output, dpi=200)


if __name__ == "__main__":
    main()

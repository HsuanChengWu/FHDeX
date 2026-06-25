#!/usr/bin/env python3

import argparse
import math
import re
import struct
from pathlib import Path


def read_inputs(path):
    values = {}
    for line in Path(path).read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if not line or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip()
    return values


def get_float(values, key, default):
    return float(values.get(key, default))


def read_plot_time(plot_dir):
    lines = (plot_dir / "Header").read_text().splitlines()
    ncomp = int(lines[1])
    return float(lines[2 + ncomp + 1])


def read_fab_offsets(cell_h_path):
    text = cell_h_path.read_text(errors="replace")
    return [(name, int(offset)) for name, offset in re.findall(r"FabOnDisk:\s+(\S+)\s+(\d+)", text)]


def parse_fab_box(fab_header):
    boxes = re.findall(
        r"\(\(([-\d]+),([-\d]+)\) \(([-\d]+),([-\d]+)\) \(([-\d]+),([-\d]+)\)\)\s+(\d+)",
        fab_header,
    )
    if not boxes:
        raise RuntimeError(f"Could not parse FAB header: {fab_header!r}")

    xlo, ylo, xhi, yhi, _zlo, _zhi, ncomp = boxes[-1]
    return int(xlo), int(ylo), int(xhi), int(yhi), int(ncomp)


def read_total_energy_current(plot_dir, a_coef, b_coef, c_coef):
    level_dir = plot_dir / "Level_0"
    offsets = read_fab_offsets(level_dir / "Cell_H")

    totals_by_ensemble = {}
    n_particles = None

    for data_name, offset in offsets:
        data_path = level_dir / data_name
        data = data_path.read_bytes()
        header_end = data.index(b"\n", offset) + 1
        fab_header = data[offset:header_end].decode("ascii")

        xlo, ylo, xhi, yhi, ncomp = parse_fab_box(fab_header)
        nx = xhi - xlo + 1
        ny = yhi - ylo + 1
        if n_particles is None:
            n_particles = nx
        elif n_particles != nx:
            raise RuntimeError("Expected every FAB to span the same x range.")

        ncells = nx * ny
        nvals = ncells * ncomp
        raw = data[header_end:header_end + 8 * nvals]
        values = struct.unpack(f"<{nvals}d", raw)

        r_offset = 0 * ncells
        p_offset = 1 * ncells

        for local_y in range(ny):
            current_sum = 0.0
            row = local_y * nx
            for i in range(nx):
                p_j = values[p_offset + row + i]
                r_jm1 = values[r_offset + row + ((i - 1) % nx)]
                v_prime = a_coef * r_jm1 + b_coef * r_jm1 * r_jm1 + c_coef * r_jm1 * r_jm1 * r_jm1
                current_sum += -p_j * v_prime
            totals_by_ensemble[ylo + local_y] = current_sum / math.sqrt(n_particles)

    return [totals_by_ensemble[i] for i in sorted(totals_by_ensemble)]


def covariance(values, reference):
    if len(values) != len(reference):
        raise RuntimeError("Current vectors have different ensemble counts.")

    n = len(values)
    mean_values = sum(values) / n
    mean_reference = sum(reference) / n
    mean_product = sum(a * b for a, b in zip(values, reference)) / n
    return mean_product - mean_values * mean_reference


def write_svg(path, rows, use_raw):
    if not rows:
        return

    width, height = 800, 480
    left, right, top, bottom = 72, 24, 24, 56
    xs = [row[0] for row in rows]
    ys = [row[1] if use_raw else row[2] for row in rows]

    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    if xmin == xmax:
        xmin -= 1.0
        xmax += 1.0
    if ymin == ymax:
        ymin -= 1.0
        ymax += 1.0

    def sx(x):
        return left + (x - xmin) / (xmax - xmin) * (width - left - right)

    def sy(y):
        return height - bottom - (y - ymin) / (ymax - ymin) * (height - top - bottom)

    points = " ".join(f"{sx(x):.3f},{sy(y):.3f}" for x, y in zip(xs, ys))
    ylabel = "Gamma33" if use_raw else "Gamma33 - P^2/beta"

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
<rect width="100%" height="100%" fill="white"/>
<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="black"/>
<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="black"/>
<polyline fill="none" stroke="#1f77b4" stroke-width="2" points="{points}"/>
<text x="{width/2}" y="{height-16}" text-anchor="middle" font-family="sans-serif" font-size="15">time lag</text>
<text x="18" y="{height/2}" text-anchor="middle" font-family="sans-serif" font-size="15" transform="rotate(-90 18 {height/2})">{ylabel}</text>
<text x="{left}" y="{height-bottom+22}" text-anchor="middle" font-family="sans-serif" font-size="12">{xmin:.4g}</text>
<text x="{width-right}" y="{height-bottom+22}" text-anchor="middle" font-family="sans-serif" font-size="12">{xmax:.4g}</text>
<text x="{left-8}" y="{sy(ymin)+4}" text-anchor="end" font-family="sans-serif" font-size="12">{ymin:.4g}</text>
<text x="{left-8}" y="{sy(ymax)+4}" text-anchor="end" font-family="sans-serif" font-size="12">{ymax:.4g}</text>
</svg>
"""
    Path(path).write_text(svg)


def main():
    parser = argparse.ArgumentParser(description="Compute Gamma_33 from FPU_chain AMReX plotfiles.")
    parser.add_argument("--inputs", default="inputs")
    parser.add_argument("--pattern", default="plt*")
    parser.add_argument("--reference-index", type=int, default=0)
    parser.add_argument("--output", default="Gamma33")
    parser.add_argument("--svg", default="Gamma33.svg")
    parser.add_argument("--raw-plot", action="store_true")
    args = parser.parse_args()

    inputs = read_inputs(args.inputs)
    a_coef = get_float(inputs, "a_coef", 1.0)
    b_coef = get_float(inputs, "b_coef", 2.0)
    c_coef = get_float(inputs, "c_coef", 1.0)
    pressure = get_float(inputs, "pressure", 1.0)
    beta = get_float(inputs, "beta", 1.0)

    plot_dirs = sorted(path for path in Path(".").glob(args.pattern) if path.is_dir())
    if not plot_dirs:
        raise RuntimeError(f"No plot directories matched {args.pattern!r}.")
    if not 0 <= args.reference_index < len(plot_dirs):
        raise RuntimeError(f"reference-index must be between 0 and {len(plot_dirs)-1}.")

    reference_dir = plot_dirs[args.reference_index]
    reference_time = read_plot_time(reference_dir)
    reference_current = read_total_energy_current(reference_dir, a_coef, b_coef, c_coef)

    rows = []
    for plot_dir in plot_dirs:
        time = read_plot_time(plot_dir)
        current = read_total_energy_current(plot_dir, a_coef, b_coef, c_coef)
        gamma33 = covariance(current, reference_current)
        rows.append((time - reference_time, gamma33, gamma33 - pressure * pressure / beta))

    with open(args.output, "w") as out:
        out.write("# time_lag Gamma33 Gamma33_minus_P2_over_beta\n")
        for row in rows:
            out.write(f"{row[0]:.17g} {row[1]:.17g} {row[2]:.17g}\n")

    write_svg(args.svg, rows, args.raw_plot)
    print(f"Wrote {args.output}")
    print(f"Wrote {args.svg}")


if __name__ == "__main__":
    main()

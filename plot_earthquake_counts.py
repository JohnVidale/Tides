from __future__ import annotations

import argparse
import math
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import ephem
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import f as f_dist


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot earthquake counts from a whitespace-delimited catalog.",
    )
    parser.add_argument("catalog", type=Path, help="Path to the earthquake catalog text file.")
    parser.add_argument(
        "--plot-type",
        choices=("time-series", "weekday-hour", "weekday-hour-line", "time-of-day", "lunar-phase", "m2-phase"),
        default="time-series",
        help="Plot style to generate. Default: time-series",
    )
    parser.add_argument(
        "--bin-hours",
        type=float,
        default=1.0,
        help="Width of each time bin in hours for the time-series plot. Default: 1",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional output image path. If omitted, the plot is shown interactively.",
    )
    parser.add_argument(
        "--observer-lat",
        type=float,
        default=28.8,
        help="Observer latitude in decimal degrees for M2 phase calculation. Default: 28.8",
    )
    parser.add_argument(
        "--observer-lon",
        type=float,
        default=87.5,
        help="Observer longitude in decimal degrees for M2 phase calculation. Default: 87.5",
    )
    parser.add_argument(
        "--shallow-half",
        action="store_true",
        help="Use only the shallower half of events (depth <= median depth).",
    )
    return parser.parse_args()


def read_event_times(catalog_path: Path) -> list[tuple[datetime, float]]:
    """Return sorted list of (event_time, depth_km) tuples."""
    events: list[tuple[datetime, float]] = []

    with catalog_path.open("r", encoding="utf-8") as catalog_file:
        next(catalog_file, None)

        for line_number, line in enumerate(catalog_file, start=2):
            stripped = line.strip()
            if not stripped:
                continue

            fields = stripped.split()
            if len(fields) < 11:
                raise ValueError(f"Line {line_number} has too few columns: {stripped}")

            year = int(fields[2])
            month = int(fields[3])
            day = int(fields[4])
            hour = int(fields[5])
            minute = int(fields[6])
            second = float(fields[7])
            depth = float(fields[10])

            event_time = datetime(year, month, day, hour, minute) + timedelta(seconds=second)
            events.append((event_time, depth))

    if not events:
        raise ValueError(f"No events found in {catalog_path}")

    return sorted(events)


def floor_to_bin(timestamp: datetime, bin_width: timedelta, origin: datetime) -> datetime:
    elapsed_seconds = (timestamp - origin).total_seconds()
    bin_seconds = bin_width.total_seconds()
    bin_index = int(elapsed_seconds // bin_seconds)
    return origin + timedelta(seconds=bin_index * bin_seconds)


def build_histogram(event_times: list[datetime], bin_width: timedelta) -> tuple[list[datetime], list[int]]:
    origin = event_times[0]
    last_event = event_times[-1]
    counts = Counter(floor_to_bin(timestamp, bin_width, origin) for timestamp in event_times)

    bin_starts: list[datetime] = []
    bin_counts: list[int] = []
    current = origin

    while current <= last_event:
        bin_starts.append(current)
        bin_counts.append(counts.get(current, 0))
        current += bin_width

    return bin_starts, bin_counts


def plot_counts(bin_starts: list[datetime], bin_counts: list[int], bin_width: timedelta, output: Path | None) -> None:
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(bin_starts, bin_counts, width=bin_width / timedelta(days=1), align="edge", edgecolor="black")
    ax.set_title("Earthquake Counts vs Time")
    ax.set_xlabel("Time")
    ax.set_ylabel("Number of earthquakes")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d\n%H:%M"))
    fig.autofmt_xdate()
    fig.tight_layout()

    if output is not None:
        fig.savefig(output, dpi=200)
        print(f"Saved plot to {output}")
        return

    plt.show()


def build_weekday_hour_grid(event_times: list[datetime]) -> np.ndarray:
    grid = np.zeros((7, 24), dtype=int)
    for event_time in event_times:
        grid[event_time.weekday(), event_time.hour] += 1
    return grid


def plot_weekday_hour_counts(event_times: list[datetime], output: Path | None) -> None:
    weekday_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    grid = build_weekday_hour_grid(event_times)

    fig, ax = plt.subplots(figsize=(14, 5.5))
    image = ax.imshow(grid, aspect="auto", cmap="viridis", origin="upper")
    ax.set_title("Earthquake Counts by Weekday and Hour")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Day of week")
    ax.set_xticks(range(24))
    ax.set_yticks(range(7), labels=weekday_labels)
    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label("Number of earthquakes")
    fig.tight_layout()

    if output is not None:
        fig.savefig(output, dpi=200)
        print(f"Saved plot to {output}")
        return

    plt.show()


def sinusoid(x_deg: np.ndarray, amplitude: float, phase_deg: float, offset: float) -> np.ndarray:
    return amplitude * np.sin(np.radians(x_deg) + np.radians(phase_deg)) + offset


def fit_sinusoid(bin_centers: np.ndarray, rates: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Fit A*sin(x + φ) + C to rates. Returns (x_smooth, y_fit, popt, p_value) or None on failure."""
    try:
        p0 = [(rates.max() - rates.min()) / 2, 0.0, rates.mean()]
        popt, _ = curve_fit(sinusoid, bin_centers, rates, p0=p0, maxfev=10000)
        x_smooth = np.linspace(0, 360, 720)
        y_fit = sinusoid(x_smooth, *popt)
        # F-test: sine model (3 params) vs null (mean only, 1 param)
        n = len(rates)
        rss_null = np.sum((rates - rates.mean()) ** 2)
        rss_fit = np.sum((rates - sinusoid(bin_centers, *popt)) ** 2)
        f_stat = ((rss_null - rss_fit) / 2) / (rss_fit / (n - 3))
        p_value = float(f_dist.sf(f_stat, 2, n - 3))
        return x_smooth, y_fit, popt, p_value
    except RuntimeError:
        return None


def compute_m2_phase(event_time: datetime, lat_deg: float, lon_deg: float) -> float:
    """Return M2 tidal phase in degrees [0, 360) = 2 * lunar hour angle at the observer."""
    observer = ephem.Observer()
    observer.lat = str(lat_deg)
    observer.lon = str(lon_deg)
    observer.elevation = 0
    observer.date = event_time.strftime("%Y/%m/%d %H:%M:%S")
    moon = ephem.Moon(observer)
    moon.compute(observer)
    hour_angle_rad = float(observer.sidereal_time()) - float(moon.ra)
    m2_deg = math.degrees(2.0 * hour_angle_rad) % 360.0
    return m2_deg


def m2_time_in_bins(start: datetime, end: datetime, lat_deg: float, lon_deg: float,
                    sample_minutes: int = 10) -> list[float]:
    """Return total days spent in each DEG_PER_BIN M2-phase bin over [start, end]."""
    num_bins = 360 // DEG_PER_BIN
    time_in_bin = [0.0] * num_bins
    step = timedelta(minutes=sample_minutes)
    sample_days = sample_minutes / (24 * 60)
    current = start
    while current < end:
        phase = compute_m2_phase(current, lat_deg, lon_deg)
        bin_index = min(int(phase // DEG_PER_BIN), num_bins - 1)
        time_in_bin[bin_index] += sample_days
        current += step
    return time_in_bin


def plot_m2_phase(event_times: list[datetime], lat_deg: float, lon_deg: float,
                 output: Path | None, depth_label: str = "") -> None:
    num_bins = 360 // DEG_PER_BIN
    counts = [0] * num_bins
    for event_time in event_times:
        phase = compute_m2_phase(event_time, lat_deg, lon_deg)
        bin_index = min(int(phase // DEG_PER_BIN), num_bins - 1)
        counts[bin_index] += 1

    print("Computing time spent in each M2 phase bin (this may take a minute)...")
    time_in_bin = m2_time_in_bins(event_times[0], event_times[-1], lat_deg, lon_deg)
    rates = [c / t if t > 0 else 0.0 for c, t in zip(counts, time_in_bin)]

    bin_edges = [index * DEG_PER_BIN for index in range(num_bins)]
    tick_positions = [0, 90, 180, 270]
    tick_labels = ["0°\n(high tide)", "90°", "180°\n(low tide)", "270°"]

    rates_arr = np.array(rates)
    bin_centers = np.array(bin_edges) + DEG_PER_BIN / 2
    fit = fit_sinusoid(bin_centers, rates_arr)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(bin_edges, rates, width=DEG_PER_BIN * 0.9, align="edge", color="#1a7abf", edgecolor="none", label="Data")
    if fit is not None:
        x_smooth, y_fit, popt, p_value = fit
        p_str = f"{p_value:.2e}" if p_value >= 1e-4 else f"{p_value:.2e}"
        ax.plot(x_smooth, y_fit, color="crimson", linewidth=2,
                label=f"Sine fit  A={popt[0]:.2f}, φ={popt[1]:.1f}°, C={popt[2]:.2f}  (p={p_str})")
        ax.legend(fontsize=9)
    ax.set_title(f"Earthquake Rate by M2 Tidal Phase (10° bins, observer {lat_deg:.2f}°N {lon_deg:.2f}°E)"
                 + (f"\n{depth_label}" if depth_label else ""))
    ax.set_xlabel("M2 phase angle (0° = lunar overhead / high tide, 180° = low tide)")
    ax.set_ylabel("Earthquakes per day")
    ax.set_xlim(0, 360)
    ax.set_xticks(tick_positions, labels=tick_labels)
    for pos in tick_positions:
        ax.axvline(pos, color="grey", linewidth=0.8, linestyle="--", alpha=0.6)
    fig.tight_layout()

    if output is not None:
        fig.savefig(output, dpi=200)
        print(f"Saved plot to {output}")
        return

    plt.show()


def lunar_phase_fraction(event_time: datetime) -> float:
    moon = ephem.Moon()
    moon.compute(event_time.strftime("%Y/%m/%d %H:%M:%S"))
    return float(moon.phase) / 100.0


DEG_PER_BIN = 10
PHASE_LABELS = {
    0: "New",
    90: "1st Qtr",
    180: "Full",
    270: "3rd Qtr",
    360: "New",
}


def lunar_time_in_bins(start: datetime, end: datetime, sample_minutes: int = 10) -> list[float]:
    """Return total days spent in each DEG_PER_BIN lunar-phase bin over [start, end]."""
    num_bins = 360 // DEG_PER_BIN
    time_in_bin = [0.0] * num_bins
    step = timedelta(minutes=sample_minutes)
    current = start
    sample_days = sample_minutes / (24 * 60)
    while current < end:
        phase = lunar_phase_fraction(current) * 360
        bin_index = min(int(phase // DEG_PER_BIN), num_bins - 1)
        time_in_bin[bin_index] += sample_days
        current += step
    return time_in_bin


def plot_lunar_phase(event_times: list[datetime], output: Path | None, depth_label: str = "") -> None:
    num_bins = 360 // DEG_PER_BIN  # 36 bins
    counts = [0] * num_bins
    for event_time in event_times:
        phase = lunar_phase_fraction(event_time) * 360
        bin_index = min(int(phase // DEG_PER_BIN), num_bins - 1)
        counts[bin_index] += 1

    print("Computing time spent in each lunar phase bin (this may take a minute)...")
    time_in_bin = lunar_time_in_bins(event_times[0], event_times[-1])
    rates = [c / t if t > 0 else 0.0 for c, t in zip(counts, time_in_bin)]

    bin_edges = [index * DEG_PER_BIN for index in range(num_bins)]
    tick_positions = [0, 90, 180, 270]
    tick_labels = [PHASE_LABELS[p] for p in tick_positions]

    rates_arr = np.array(rates)
    bin_centers = np.array(bin_edges) + DEG_PER_BIN / 2
    fit = fit_sinusoid(bin_centers, rates_arr)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(bin_edges, rates, width=DEG_PER_BIN * 0.9, align="edge", color="#7b2d8b", edgecolor="none", label="Data")
    if fit is not None:
        x_smooth, y_fit, popt, p_value = fit
        p_str = f"{p_value:.2e}" if p_value >= 1e-4 else f"{p_value:.2e}"
        ax.plot(x_smooth, y_fit, color="crimson", linewidth=2,
                label=f"Sine fit  A={popt[0]:.2f}, φ={popt[1]:.1f}°, C={popt[2]:.2f}  (p={p_str})")
        ax.legend(fontsize=9)
    ax.set_title("Earthquake Rate by Lunar Phase (10° bins, normalized by time in phase)"
                 + (f"\n{depth_label}" if depth_label else ""))
    ax.set_xlabel("Lunar phase (0° = new moon, 180° = full moon)")
    ax.set_ylabel("Earthquakes per day")
    ax.set_xlim(0, 360)
    ax.set_xticks(tick_positions, labels=tick_labels)
    for pos in tick_positions:
        ax.axvline(pos, color="grey", linewidth=0.8, linestyle="--", alpha=0.6)
    fig.tight_layout()

    if output is not None:
        fig.savefig(output, dpi=200)
        print(f"Saved plot to {output}")
        return

    plt.show()


def plot_time_of_day(event_times: list[datetime], output: Path | None) -> None:
    bin_minutes = 10
    num_bins = 24 * 60 // bin_minutes  # 144
    counts = [0] * num_bins
    for event_time in event_times:
        minutes_since_midnight = event_time.hour * 60 + event_time.minute
        counts[minutes_since_midnight // bin_minutes] += 1

    bin_starts_min = [index * bin_minutes for index in range(num_bins)]
    tick_positions = list(range(0, num_bins, 6))  # every hour
    tick_labels = [f"{index * bin_minutes // 60:02d}:00" for index in tick_positions]

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.bar(bin_starts_min, counts, width=bin_minutes * 0.9, align="edge", color="#2c7fb8", edgecolor="none")
    ax.set_title("Earthquake Counts by Time of Day (10-minute bins, all days summed)")
    ax.set_xlabel("Time of day")
    ax.set_ylabel("Number of earthquakes")
    ax.set_xlim(0, 24 * 60)
    ax.set_xticks([p * bin_minutes for p in tick_positions], labels=tick_labels)
    fig.tight_layout()

    if output is not None:
        fig.savefig(output, dpi=200)
        print(f"Saved plot to {output}")
        return

    plt.show()


def build_weekly_hour_counts(event_times: list[datetime]) -> list[int]:
    counts = [0] * (7 * 24)
    for event_time in event_times:
        hour_index = event_time.weekday() * 24 + event_time.hour
        counts[hour_index] += 1
    return counts


def plot_weekly_hour_line(event_times: list[datetime], output: Path | None) -> None:
    counts = build_weekly_hour_counts(event_times)
    hours = list(range(len(counts)))
    day_boundaries = [index * 24 for index in range(8)]
    day_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    day_centers = [boundary + 11.5 for boundary in day_boundaries[:-1]]

    fig, ax = plt.subplots(figsize=(14, 5.5))
    ax.bar(hours, counts, width=0.9, color="#2c7fb8", edgecolor="black", linewidth=0.2)
    ax.set_title("Earthquake Counts by Hour from Monday through Sunday")
    ax.set_xlabel("Hour of week")
    ax.set_ylabel("Number of earthquakes")
    ax.set_xlim(-0.5, len(counts) - 0.5)
    ax.set_xticks(day_centers, labels=day_labels)

    for boundary in day_boundaries[1:-1]:
        ax.axvline(boundary - 0.5, color="white", linewidth=1.2, alpha=0.9)

    fig.tight_layout()

    if output is not None:
        fig.savefig(output, dpi=200)
        print(f"Saved plot to {output}")
        return

    plt.show()


def main() -> None:
    args = parse_args()
    events = read_event_times(args.catalog)

    if args.shallow_half:
        depths = sorted(depth for _, depth in events)
        median_depth = depths[len(depths) // 2]
        events = [(t, d) for t, d in events if d <= median_depth]
        depth_label = f"depth ≤ {median_depth:.1f} km (shallower half, n={len(events)})"
        print(f"Filtering to shallower half: {depth_label}")
    else:
        depth_label = f"all depths (n={len(events)})"

    event_times = [t for t, _ in events]

    if args.plot_type == "weekday-hour":
        plot_weekday_hour_counts(event_times, args.output)
        return

    if args.plot_type == "weekday-hour-line":
        plot_weekly_hour_line(event_times, args.output)
        return

    if args.plot_type == "time-of-day":
        plot_time_of_day(event_times, args.output)
        return

    if args.plot_type == "lunar-phase":
        plot_lunar_phase(event_times, args.output, depth_label)
        return

    if args.plot_type == "m2-phase":
        plot_m2_phase(event_times, args.observer_lat, args.observer_lon, args.output, depth_label)
        return

    if args.bin_hours <= 0:
        raise ValueError("--bin-hours must be positive")

    bin_width = timedelta(hours=args.bin_hours)
    bin_starts, bin_counts = build_histogram(event_times, bin_width)
    plot_counts(bin_starts, bin_counts, bin_width, args.output)


if __name__ == "__main__":
    main()
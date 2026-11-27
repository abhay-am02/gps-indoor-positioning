"""
Command-Line Interface (CLI) for GPS & Indoor Position Estimator
----------------------------------------------------------------
Enables running positioning simulations and tests directly from the terminal.
Usage:
    python run_cli.py --k 5 --noise 0.8
    python run_cli.py --interactive
"""

import argparse
import sys
import os

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.simulator import PositioningSimulator, DEFAULT_BEACONS
from src.database import get_recent_estimates


def print_banner():
    print("""
===================================================================
     GPS AND INDOOR POSITION ESTIMATOR (LINEAR ALGEBRA PROJECT)
===================================================================
    """)


def run_single_simulation(k: int, noise: float, true_x: float, true_y: float):
    print_banner()
    print(f"Target Configuration:")
    print(f"  True Position:     ({true_x:.2f}, {true_y:.2f}) m")
    print(f"  Beacons to Select: {k}")
    print(f"  Noise std (sigma): {noise:.2f} m\n")

    sim = PositioningSimulator(true_position=(true_x, true_y))
    res = sim.run_estimation(k=k, noise_std=noise, save_to_db=True)

    est_x, est_y = res["estimated_position"]
    print("-" * 65)
    print("SIMULATION RESULTS:")
    print("-" * 65)
    print(f"  Estimated Position: ({est_x:.4f}, {est_y:.4f}) m")
    print(f"  Position Error:     {res['error_distance']:.4f} meters")
    print(f"  Residual Norm ||r||:{res['residual_norm']:.4f}")
    print(f"  Orthogonality ||A^T r||: {res['norm_AT_r']:.2e}")
    print(f"  Is Residual Orthogonal:  {res['is_orthogonal']}")
    print("-" * 65)

    print("\nDSA Max-Heap Selected Beacons (by Signal Strength):")
    for b in res["selected_beacons"]:
        print(f"  * {b['beacon_name']:<10} Coords: ({b['coords'][0]:>4.1f}, {b['coords'][1]:>4.1f}) | Measured Dist: {b['measured_distance']:>5.2f}m | RSSI: {b['signal_strength_rssi']:>6.1f} dBm")

    print("\n[✓] Results recorded in SQLite database (positioning.db).")


def main():
    parser = argparse.ArgumentParser(description="GPS and Indoor Position Estimator CLI")
    parser.add_argument("--k", type=int, default=5, help="Number of beacons to select (3 to 10)")
    parser.add_argument("--noise", type=float, default=0.5, help="Noise standard deviation in meters")
    parser.add_argument("--x", type=float, default=10.0, help="True X position in meters")
    parser.add_argument("--y", type=float, default=10.0, help="True Y position in meters")
    parser.add_argument("--history", action="store_true", help="View recent runs from database")

    args = parser.parse_args()

    if args.history:
        print_banner()
        runs = get_recent_estimates(limit=10)
        print(f"{'ID':<4} | {'True Pos':<12} | {'Est Pos':<14} | {'Error (m)':<10} | {'k':<3} | {'Noise':<6} | {'Created At'}")
        print("-" * 75)
        for r in runs:
            t_str = f"({r['true_x']:.1f}, {r['true_y']:.1f})"
            e_str = f"({r['estimated_x']:.2f}, {r['estimated_y']:.2f})"
            print(f"{r['id']:<4} | {t_str:<12} | {e_str:<14} | {r['error_distance']:<10.3f} | {r['num_beacons_used']:<3} | {r['noise_level']:<6.1f} | {r['created_at']}")
        return

    run_single_simulation(k=args.k, noise=args.noise, true_x=args.x, true_y=args.y)


if __name__ == "__main__":
    main()

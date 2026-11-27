"""
Experiments Module for GPS and Indoor Position Estimator
--------------------------------------------------------
Executes all required project deliverables:
1. Position estimation for 3, 4, and 8 beacons across various noise levels.
2. Monte Carlo simulation: Error vs. Beacon count curves.
3. Rigorous mathematical proof demonstrating residual orthogonality: A^T * r approx 0.
4. Generates visual plots saved to the 'outputs/' directory.
"""

import os
import sys
import math
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Any

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.simulator import PositioningSimulator, DEFAULT_BEACONS
from src.linear_algebra import dot_product, mat_vec_mul


OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
os.makedirs(OUTPUTS_DIR, exist_ok=True)


def run_experiment_1_table(sim: PositioningSimulator) -> List[Dict[str, Any]]:
    """
    Experiment 1:
    Estimates positions with 3, 4, and 8 beacons at different noise levels (0.0, 0.2, 0.5, 1.0, 2.0).
    Prints a formatted evaluation table.
    """
    print("\n" + "=" * 90)
    print("EXPERIMENT 1: Position Estimation with 3, 4, and 8 Beacons at Different Noise Levels")
    print("=" * 90)
    print(f"{'Beacons (k)':<12} | {'Noise (m)':<10} | {'True Pos':<14} | {'Est Pos':<18} | {'Error (m)':<10} | {'Residual ||r||':<14} | {'||A^T r|| (Orthogonality)':<22}")
    print("-" * 90)

    results = []
    beacon_counts = [3, 4, 8]
    noise_levels = [0.0, 0.2, 0.5, 1.0, 2.0]

    for k in beacon_counts:
        for noise in noise_levels:
            res = sim.run_estimation(k=k, noise_std=noise, random_seed=42, save_to_db=True)
            true_str = f"({res['true_position'][0]:.1f}, {res['true_position'][1]:.1f})"
            est_str = f"({res['estimated_position'][0]:.2f}, {res['estimated_position'][1]:.2f})"
            ortho_str = f"{res['norm_AT_r']:.2e}"

            print(f"{k:<12} | {noise:<10.1f} | {true_str:<14} | {est_str:<18} | {res['error_distance']:<10.4f} | {res['residual_norm']:<14.4f} | {ortho_str:<22}")
            results.append(res)

    print("=" * 90 + "\n")
    return results


def run_experiment_2_error_vs_beacons(
    sim: PositioningSimulator, 
    trials: int = 60
) -> None:
    """
    Experiment 2:
    Simulates positioning error as a function of beacon count (k = 3 to 10)
    across multiple noise levels using Monte Carlo trials.
    Generates and saves 'outputs/error_vs_beacon_count.png'.
    """
    print("=" * 90)
    print(f"EXPERIMENT 2: Monte Carlo Analysis of Error vs. Beacon Count ({trials} trials per point)")
    print("=" * 90)

    k_values = list(range(3, len(sim.beacons) + 1))
    noise_levels = [0.2, 0.5, 1.0, 1.5, 2.0]
    
    plt.figure(figsize=(10, 6))

    for noise in noise_levels:
        mean_errors = []
        std_errors = []

        for k in k_values:
            errors_for_k = []
            for trial in range(trials):
                # Using deterministic seed per trial for reproducibility
                seed = trial * 100 + k
                res = sim.run_estimation(k=k, noise_std=noise, random_seed=seed, save_to_db=False)
                errors_for_k.append(res["error_distance"])

            mean_errors.append(np.mean(errors_for_k))
            std_errors.append(np.std(errors_for_k))

        plt.plot(
            k_values, mean_errors, 
            marker='o', linewidth=2, 
            label=f'Noise $\\sigma = {noise}$ m'
        )
        print(f"Noise {noise:>3.1f}m -> Errors: " + ", ".join([f"k={k}: {e:.3f}m" for k, e in zip(k_values, mean_errors)]))

    plt.title("Positioning Error vs. Number of Beacons ($k$)\nDemonstrating Least Squares Error Reduction", fontsize=14, fontweight='bold')
    plt.xlabel("Number of Selected Beacons ($k$)", fontsize=12)
    plt.ylabel("Mean Positioning Error (meters)", fontsize=12)
    plt.xticks(k_values)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(title="Measurement Noise", fontsize=10)
    
    plot_path = os.path.join(OUTPUTS_DIR, "error_vs_beacon_count.png")
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\n[+] Saved Experiment 2 plot to: {plot_path}\n")


def run_experiment_3_residual_orthogonality(sim: PositioningSimulator) -> None:
    """
    Experiment 3:
    Provides rigorous algebraic proof that the least squares residual vector r = b - A x_hat
    is strictly orthogonal to the column space of A, Col(A).
    """
    print("=" * 90)
    print("EXPERIMENT 3: Rigorous Mathematical Proof of Residual Orthogonality")
    print("=" * 90)

    k = 5
    noise = 0.8
    res = sim.run_estimation(k=k, noise_std=noise, random_seed=123, save_to_db=True)

    A = res["A"]
    b = res["b"]
    residual = res["residual"]
    est_pos = res["estimated_position"]
    AT_r = res["AT_r"]

    print(f"System Configuration: {k} beacons (overdetermined system with {k-1} linear equations)")
    print(f"Noise standard deviation: {noise} m\n")

    print("1. Matrix A ((k-1) x 2):")
    for idx, row in enumerate(A):
        print(f"   Row {idx+1}: [ {row[0]:>8.3f}, {row[1]:>8.3f} ]")

    print("\n2. Vector b ((k-1) x 1):")
    for idx, val in enumerate(b):
        print(f"   b[{idx+1}]: {val:>10.3f}")

    print(f"\n3. Least Squares Estimate x_hat = (A^T A)^(-1) A^T b:")
    print(f"   x_hat = [{est_pos[0]:.4f}, {est_pos[1]:.4f}]^T")
    print(f"   True position: [{res['true_position'][0]:.4f}, {res['true_position'][1]:.4f}]^T")
    print(f"   Euclidean error: {res['error_distance']:.4f} meters")

    print("\n4. Residual Vector r = b - A * x_hat:")
    for idx, r_i in enumerate(residual):
        print(f"   r[{idx+1}]: {r_i:>10.4f}")
    print(f"   Total residual Euclidean norm ||r|| = {res['residual_norm']:.4f}")

    print("\n5. Orthogonality Verification A^T * r:")
    print(f"   Inner product with Column 1 of A: <a_1, r> = {AT_r[0]:.2e}")
    print(f"   Inner product with Column 2 of A: <a_2, r> = {AT_r[1]:.2e}")
    print(f"   Norm of A^T * r: ||A^T r|| = {res['norm_AT_r']:.2e}")

    if res["is_orthogonal"]:
        print("\n   [RESULT: PROVEN] ||A^T * r|| < 1e-7.")
        print("   The residual vector is perpendicular to every column of A.")
        print("   Therefore, A * x_hat is the exact orthogonal projection of b onto Col(A)!")
    else:
        print("\n   [WARNING] Orthogonality condition check failed.")

    print("=" * 90 + "\n")


def run_experiment_4_map_visualization(sim: PositioningSimulator) -> None:
    """
    Experiment 4:
    Generates a 2D positioning map comparing estimates with 3, 4, and 8 beacons
    under identical noise (sigma = 0.8m).
    Saves figure to 'outputs/positioning_map_comparison.png'.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    beacon_cases = [3, 4, 8]
    noise = 0.8
    true_x, true_y = sim.true_position

    for idx, k in enumerate(beacon_cases):
        ax = axes[idx]
        res = sim.run_estimation(k=k, noise_std=noise, random_seed=777, save_to_db=False)
        est_x, est_y = res["estimated_position"]

        # Plot all beacons
        all_bx = [b[1] for b in sim.beacons]
        all_by = [b[2] for b in sim.beacons]
        ax.scatter(all_bx, all_by, c='lightgray', s=80, marker='^', label='Unused Beacons' if idx == 0 else "")

        # Plot selected beacons and their noisy distance circles
        selected = res["selected_beacons"]
        for s_idx, b in enumerate(selected):
            bx, by = b["coords"]
            r_meas = b["measured_distance"]
            ax.scatter(bx, by, c='blue', s=120, marker='^', zorder=4, label='Selected Beacons' if s_idx == 0 else "")
            ax.text(bx + 0.3, by + 0.3, b["beacon_name"], fontsize=9, color='darkblue', fontweight='bold')
            circle = plt.Circle((bx, by), r_meas, color='cyan', fill=False, linestyle='--', alpha=0.35)
            ax.add_patch(circle)

        # Plot true position
        ax.scatter(true_x, true_y, c='green', s=160, marker='*', zorder=5, label='True Position')
        
        # Plot estimated position
        ax.scatter(est_x, est_y, c='red', s=120, marker='X', zorder=5, label='LS Estimate')

        # Draw error line
        ax.plot([true_x, est_x], [true_y, est_y], c='red', linestyle=':', linewidth=2, label='Position Error')

        ax.set_title(f"k = {k} Beacons (Noise $\\sigma={noise}$m)\nError: {res['error_distance']:.2f}m", fontsize=12, fontweight='bold')
        ax.set_xlabel("X coordinate (m)")
        ax.set_ylabel("Y coordinate (m)")
        ax.set_xlim(-1, 21)
        ax.set_ylim(-1, 21)
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.legend(loc='upper right', fontsize=8)

    plt.suptitle("2D Positioning Comparison: Noise-Resilience via Overdetermined Least Squares", fontsize=15, fontweight='bold')
    plt.tight_layout()
    map_path = os.path.join(OUTPUTS_DIR, "positioning_map_comparison.png")
    plt.savefig(map_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[+] Saved 2D map comparison to: {map_path}\n")


def main():
    print("Initializing Positioning Simulator for Experiments...")
    sim = PositioningSimulator(true_position=(10.0, 10.0))
    
    # 1. Output table with 3, 4, 8 beacons at various noise levels
    run_experiment_1_table(sim)

    # 2. Mathematical proof of residual orthogonality
    run_experiment_3_residual_orthogonality(sim)

    # 3. Error vs beacon count curve (Monte Carlo)
    run_experiment_2_error_vs_beacons(sim, trials=50)

    # 4. 2D Map comparison plot
    run_experiment_4_map_visualization(sim)

    print("All experiments completed successfully!")


if __name__ == "__main__":
    main()

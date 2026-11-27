"""
Linear Algebra Module (Implemented from scratch)
------------------------------------------------
Provides:
1. Circle equation linearization by subtracting a reference beacon.
2. Construction of system Ax = b.
3. Transpose, matrix multiplication, and analytical 2x2 matrix inversion.
4. Solving Normal Equations: A^T A x_hat = A^T b.
5. Residual vector computation: r = b - A x_hat.
6. Orthogonality verification: A^T r approx 0.
"""

import math
from typing import List, Tuple, Dict, Any


def euclidean_distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """Calculates Euclidean distance between two 2D points."""
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def transpose_matrix(A: List[List[float]]) -> List[List[float]]:
    """
    Computes transpose of an m x n matrix from scratch.
    Result has dimension n x m.
    """
    rows = len(A)
    cols = len(A[0])
    return [[A[r][c] for r in range(rows)] for c in range(cols)]


def matmul(A: List[List[float]], B: List[List[float]]) -> List[List[float]]:
    """
    Multiplies matrix A (m x p) and matrix B (p x n) from scratch.
    Returns matrix of shape (m x n).
    """
    m = len(A)
    p = len(A[0])
    p2 = len(B)
    if p != p2:
        raise ValueError(f"Matrix dimensions incompatible for multiplication: ({m}x{p}) and ({p2}x{len(B[0])})")
    n = len(B[0])

    C = [[0.0 for _ in range(n)] for _ in range(m)]
    for i in range(m):
        for j in range(n):
            total = 0.0
            for k in range(p):
                total += A[i][k] * B[k][j]
            C[i][j] = total
    return C


def mat_vec_mul(A: List[List[float]], v: List[float]) -> List[float]:
    """Multiplies matrix A (m x n) with vector v (length n)."""
    m = len(A)
    n = len(A[0])
    if len(v) != n:
        raise ValueError(f"Matrix cols {n} != vector length {len(v)}")
    result = [0.0] * m
    for i in range(m):
        result[i] = sum(A[i][j] * v[j] for j in range(n))
    return result


def dot_product(u: List[float], v: List[float]) -> float:
    """Computes inner product <u, v> of two equal-length vectors."""
    if len(u) != len(v):
        raise ValueError("Vectors must have equal length for dot product.")
    return sum(a * b for a, b in zip(u, v))


def invert_2x2(M: List[List[float]], lambda_reg: float = 1e-7) -> List[List[float]]:
    """
    Computes analytical inverse of a 2x2 matrix from scratch:
    M = [[a, b],
         [c, d]]
    det = ad - bc
    If det is near zero (e.g. collinear beacons / GDOP singularity), 
    applies slight Tikhonov regularization (M + lambda * I).
    """
    if len(M) != 2 or len(M[0]) != 2 or len(M[1]) != 2:
        raise ValueError("Matrix must be 2x2 for invert_2x2.")
    
    a, b = M[0][0], M[0][1]
    c, d = M[1][0], M[1][1]
    det = a * d - b * c

    if abs(det) < 1e-7:
        # Collinear beacon configuration (GDOP singularity)
        # Apply ridge regularization: (A^T A + lambda * I)
        a += lambda_reg
        d += lambda_reg
        det = a * d - b * c

    inv_det = 1.0 / det
    return [
        [d * inv_det, -b * inv_det],
        [-c * inv_det, a * inv_det]
    ]


def linearize_beacon_equations(
    beacons: List[Tuple[float, float]], 
    measured_distances: List[float],
    ref_idx: int = -1
) -> Tuple[List[List[float]], List[float], Tuple[float, float], float]:
    """
    Linearizes circular distance equations by subtracting the reference beacon's equation:
    
    For beacon i: (x - x_i)^2 + (y - y_i)^2 = r_i^2
      => x^2 + y^2 - 2*x_i*x - 2*y_i*y + (x_i^2 + y_i^2) = r_i^2
      
    For reference beacon k:
      => x^2 + y^2 - 2*x_k*x - 2*y_k*y + (x_k^2 + y_k^2) = r_k^2
      
    Subtracting k from i cancels x^2 + y^2:
      2*(x_i - x_k)*x + 2*(y_i - y_k)*y = (r_k^2 - r_i^2) + (x_i^2 - x_k^2) + (y_i^2 - y_k^2)
      
    Returns:
      A: (m-1) x 2 matrix
      b: (m-1) vector
      ref_beacon: (x_k, y_k)
      ref_distance: r_k
    """
    m = len(beacons)
    if m < 3:
        raise ValueError(f"At least 3 beacons are required for 2D positioning. Provided: {m}")
    if len(measured_distances) != m:
        raise ValueError("Number of beacons and measured distances must match.")

    # Handle negative index (e.g. -1 for last beacon)
    if ref_idx < 0:
        ref_idx = m + ref_idx
    
    xk, yk = beacons[ref_idx]
    rk = measured_distances[ref_idx]

    A = []
    b = []

    for i in range(m):
        if i == ref_idx:
            continue
        xi, yi = beacons[i]
        ri = measured_distances[i]

        # Row in A: [2*(xi - xk), 2*(yi - yk)]
        row_A = [2.0 * (xi - xk), 2.0 * (yi - yk)]
        
        # Element in b: (rk^2 - ri^2) + (xi^2 - xk^2) + (yi^2 - yk^2)
        val_b = (rk ** 2 - ri ** 2) + (xi ** 2 - xk ** 2) + (yi ** 2 - yk ** 2)

        A.append(row_A)
        b.append(val_b)

    return A, b, (xk, yk), rk


def solve_least_squares_normal_equations(
    A: List[List[float]], 
    b: List[float]
) -> Dict[str, Any]:
    """
    Solves overdetermined linear system Ax = b using Normal Equations from scratch:
    A^T A x_hat = A^T b
    x_hat = (A^T A)^(-1) A^T b
    
    Also computes the residual vector r = b - A x_hat and verifies:
    A^T r approx [0, 0]^T (Orthogonal Projection theorem).
    """
    m_minus_1 = len(A)
    # A^T has dimension 2 x (m-1)
    AT = transpose_matrix(A)
    
    # Normal matrix: M = A^T A (2 x 2)
    ATA = matmul(AT, A)
    
    # Right-hand side vector: v = A^T b (length 2)
    # Vector b converted to column matrix for multiplication or mat_vec_mul
    ATb = mat_vec_mul(AT, b)
    
    # Invert 2x2 ATA analytically
    ATA_inv = invert_2x2(ATA)
    
    # Compute least squares estimate: x_hat = ATA_inv * ATb
    x_hat = mat_vec_mul(ATA_inv, ATb)
    
    # Compute projection of b onto Col(A): b_hat = A * x_hat
    b_hat = mat_vec_mul(A, x_hat)
    
    # Compute residual vector: r = b - b_hat = b - A * x_hat
    residual = [b[i] - b_hat[i] for i in range(m_minus_1)]
    
    # Orthogonality verification: A^T * r
    # Col 1 of A: [A[i][0] for i in range(m_minus_1)]
    # Col 2 of A: [A[i][1] for i in range(m_minus_1)]
    col1 = [A[i][0] for i in range(m_minus_1)]
    col2 = [A[i][1] for i in range(m_minus_1)]
    
    dot1 = dot_product(col1, residual)
    dot2 = dot_product(col2, residual)
    AT_r = [dot1, dot2]
    
    norm_AT_r = math.sqrt(dot1 ** 2 + dot2 ** 2)
    residual_norm = math.sqrt(sum(ri ** 2 for ri in residual))
    
    return {
        "estimated_position": (x_hat[0], x_hat[1]),
        "A": A,
        "b": b,
        "ATA": ATA,
        "ATA_inv": ATA_inv,
        "ATb": ATb,
        "b_hat": b_hat,
        "residual": residual,
        "residual_norm": residual_norm,
        "AT_r": AT_r,
        "norm_AT_r": norm_AT_r,
        "is_orthogonal": norm_AT_r < 1e-7
    }

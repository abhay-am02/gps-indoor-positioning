# Project 21: GPS and Indoor Position Estimator
### Linear Algebra & Data Structures Final Project

An interactive positioning simulator that uses **overdetermined linear systems**, **orthogonal projection**, and **least squares** to estimate 2D coordinates from noisy beacon distance measurements (e.g., GPS satellites or indoor Wi-Fi/BLE anchors).

---

## 📌 Project Overview & Key Objectives

1. **Circle Equation Linearization**: Subtracting a reference beacon equation from others cancels non-linear quadratic terms $(x^2 + y^2)$, creating a linear system $A\mathbf{x} = \mathbf{b}$.
2. **Inconsistent Systems & Overdetermination**: Measurement noise means $\mathbf{b} \notin \text{Col}(A)$. We seek the best approximate solution $\hat{\mathbf{x}}$ minimizing $\|A\mathbf{x} - \mathbf{b}\|_2$.
3. **Orthogonal Projection & Normal Equations**: The least squares estimate is solved directly via $A^T A \hat{\mathbf{x}} = A^T \mathbf{b} \implies \hat{\mathbf{x}} = (A^T A)^{-1} A^T \mathbf{b}$.
4. **Orthogonality of Residual**: We prove and demonstrate numerically that the residual vector $\mathbf{r} = \mathbf{b} - A\hat{\mathbf{x}}$ is orthogonal to $\text{Col}(A)$, i.e., $A^T \mathbf{r} \approx \mathbf{0}$.
5. **DSA Component**: An indoor radio signal attenuation model calculates Received Signal Strength (RSSI in dBm). A **Max-Heap** data structure selects the top-$k$ beacons with the strongest signals in $O(N + k \log N)$ time.
6. **Relational Database**: All beacons, distance readings, noise values, and estimated positions are stored in an SQLite database (`positioning.db`).
7. **Interactive Web App & Visualizations**: A Streamlit dashboard and Matplotlib scripts allow real-time tuning of noise and beacon counts.

---

## 📁 Repository Structure

```text
gps_indoor_positioning/
├── app.py                      # Interactive Streamlit Web Simulator
├── run_cli.py                  # Command-Line Interface for quick terminal tests
├── experiments.py              # Script running all required project experiments & plots
├── positioning.db              # SQLite Database storing beacons, measurements, runs
├── requirements.txt            # Python dependencies
├── README.md                   # Complete documentation
├── outputs/                    # Generated experimental plots and figures
│   ├── error_vs_beacon_count.png
│   └── positioning_map_comparison.png
└── src/
    ├── __init__.py
    ├── linear_algebra.py       # Linearization, matrix ops, 2x2 inverse, Normal equations (From Scratch)
    ├── dsa_heap.py             # MaxHeap, RSSI path-loss model, top-k selection (From Scratch)
    ├── database.py             # SQLite schema, tables, and CRUD operations
    └── simulator.py            # Simulation engine coordinating math, DSA, and database
```

---

## 🧮 Mathematical Derivations

### 1. Circle Equations
For $m$ beacons at $(x_i, y_i)$ with measured distances $r_i$:
$$(x - x_i)^2 + (y - y_i)^2 = r_i^2$$
$$(x^2 + y^2) - 2x_i x - 2y_i y + (x_i^2 + y_i^2) = r_i^2$$

### 2. Linearization by Subtraction
Selecting beacon $k$ as reference:
$$(x^2 + y^2) - 2x_k x - 2y_k y + (x_k^2 + y_k^2) = r_k^2$$
Subtracting beacon $k$ from each beacon $i \neq k$:
$$2(x_i - x_k)x + 2(y_i - y_k)y = (r_k^2 - r_i^2) + (x_i^2 - x_k^2) + (y_i^2 - y_k^2)$$

This yields the $(m-1) \times 2$ linear system:
$$A \mathbf{x} = \mathbf{b}$$
Where:
$$A = \begin{bmatrix} 2(x_1 - x_k) & 2(y_1 - y_k) \\ \vdots & \vdots \\ 2(x_{m-1} - x_k) & 2(y_{m-1} - y_k) \end{bmatrix}, \quad \mathbf{b} = \begin{bmatrix} (r_k^2 - r_1^2) + (x_1^2 - x_k^2) + (y_1^2 - y_k^2) \\ \vdots \\ (r_k^2 - r_{m-1}^2) + (x_{m-1}^2 - x_k^2) + (y_{m-1}^2 - y_k^2) \end{bmatrix}$$

### 3. Normal Equations & Orthogonal Projection
Because measurements have noise, $\mathbf{b} \notin \text{Col}(A)$. The closest vector in $\text{Col}(A)$ is the orthogonal projection $\hat{\mathbf{b}} = A\hat{\mathbf{x}}$.

The residual vector $\mathbf{r} = \mathbf{b} - A\hat{\mathbf{x}}$ is orthogonal to $\text{Col}(A)$:
$$A^T (\mathbf{b} - A\hat{\mathbf{x}}) = \mathbf{0} \implies A^T A \hat{\mathbf{x}} = A^T \mathbf{b}$$
$$\hat{\mathbf{x}} = (A^T A)^{-1} A^T \mathbf{b}$$

### 4. Residual Orthogonality Verification
$$\mathbf{r} = \mathbf{b} - A \hat{\mathbf{x}}$$
$$A^T \mathbf{r} = \begin{bmatrix} \langle \mathbf{a}_1, \mathbf{r} \rangle \\ \langle \mathbf{a}_2, \mathbf{r} \rangle \end{bmatrix} \approx \begin{bmatrix} 0 \\ 0 \end{bmatrix}$$

---

## ⚡ Data Structures & Algorithms (DSA)

* **Signal Strength Model (Log-Distance Path Loss)**:
  $$\text{RSSI}(d) = P_0 - 10 \cdot n \cdot \log_{10}(d) + \text{noise}$$
  Closer beacons transmit stronger signals (higher RSSI dBm).
* **Max-Heap Algorithm**:
  A binary max-heap is implemented from scratch with `push`, `pop`, and `sift_down`.
  Instead of sorting all $N$ beacons in $O(N \log N)$ time, the heap extracts the top-$k$ strongest beacons in $O(N + k \log N)$ time.

---

## 🚀 How to Run the Project

### 1. Run Interactive Web Dashboard (Streamlit)
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser to:
- Adjust beacons ($k=3 \dots 10$) and noise ($\sigma = 0 \dots 3\text{m}$) via sliders.
- Drag or set the true target location.
- Inspect the 2D map with real-time distance circles and error vectors.
- View step-by-step matrix decompositions and residual orthogonality proofs.
- Browse the SQLite database.

### 2. Run Experiments & Generate Figures
```bash
python experiments.py
```
This executes:
- Position estimation table for 3, 4, and 8 beacons across 5 noise levels.
- Mathematical proof printing $A^T \mathbf{r} \approx \mathbf{0}$.
- Monte Carlo Error vs. Beacon Count simulation, saving `outputs/error_vs_beacon_count.png`.
- 2D Map comparison plot, saving `outputs/positioning_map_comparison.png`.

### 3. Run Command-Line Simulation (CLI)
```bash
# Run single simulation with 5 beacons and 0.5m noise
python run_cli.py --k 5 --noise 0.5 --x 10.0 --y 10.0

# View history from SQLite database
python run_cli.py --history
```

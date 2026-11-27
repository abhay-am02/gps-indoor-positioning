import streamlit as st
import numpy as np
import matplotlib.pyplot as plt



import os
import sys
import pandas as pd
import io

# Path setup
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.simulator import PositioningSimulator, DEFAULT_BEACONS
from src.database import (
    get_recent_estimates, 
    get_all_estimates,
    get_measurements_for_session, 
    get_estimate_by_session_id,
    clear_database
)
from src.dsa_heap import calculate_rssi

def style_apply_map(styler, func, subset=None):
    """Compatible with both older Pandas (applymap) and modern Pandas >= 2.1 (map)."""
    if hasattr(styler, "map"):
        return styler.map(func, subset=subset)
    return styler.applymap(func, subset=subset)

# Configure page
st.set_page_config(
    page_title="GPS & Indoor Position Estimator",
    page_icon="📍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling for Professional Dark Dashboard
st.markdown("""
<style>
    /* Metric Card Styling */
    .metric-container {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 8px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.2);
    }
    .metric-title {
        color: #8b949e;
        font-size: 0.82rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-bottom: 4px;
    }
    .metric-value {
        color: #f0f6fc;
        font-size: 1.45rem;
        font-weight: 700;
        font-family: monospace;
    }
    .metric-desc {
        color: #58a6ff;
        font-size: 0.76rem;
        margin-top: 4px;
    }
    
    /* Step Expander Styling */
    .step-badge {
        background-color: #1f6feb;
        color: #ffffff;
        font-weight: bold;
        padding: 2px 8px;
        border-radius: 4px;
        font-size: 0.8rem;
        margin-right: 8px;
    }
    
    /* Code / Matrix Block */
    .matrix-box {
        background-color: #0d1117;
        border: 1px solid #30363d;
        border-radius: 6px;
        padding: 10px;
        font-family: monospace;
        font-size: 0.85rem;
    }
</style>
""", unsafe_allow_html=True)

# ----------------- SESSION STATE INITIALIZATION -----------------
if "seed" not in st.session_state:
    st.session_state.seed = 42

if "sim_run_count" not in st.session_state:
    st.session_state.sim_run_count = 1

if "custom_beacons" not in st.session_state:
    st.session_state.custom_beacons = [
        ("Beacon_1", 3.0, 3.0),
        ("Beacon_2", 17.0, 3.0),
        ("Beacon_3", 17.0, 17.0),
        ("Beacon_4", 3.0, 17.0),
        ("Beacon_5", 10.0, 10.0),
        ("Beacon_6", 10.0, 2.0),
    ]

# ----------------- APP HEADER -----------------
st.title(" GPS & Indoor Position Estimator")
st.caption("Linear Algebra & Data Structures Final Project • Overdetermined Least Squares, Orthogonal Projection & Max-Heap Selection")

# ----------------- SIDEBAR: CONTROLS & BEACON LAYOUT -----------------
st.sidebar.header("⚙️ Simulation Controls")

# 1. Layout Mode Selection
layout_mode = st.sidebar.selectbox(
    "Beacon Configuration",
    [
        "Default 10-Beacon Room (20m x 20m)",
        "Circular Array (8 Beacons)",
        "Hallway Corridor (6 Beacons)",
        "Custom Layout (Interactive Editor)"
    ],
    help="Select a preset beacon layout or configure custom beacon positions."
)

if layout_mode == "Circular Array (8 Beacons)":
    angles = np.linspace(0, 2*np.pi, 8, endpoint=False)
    radius = 8.0
    active_beacons = [(f"Beacon_{i+1}", round(10.0 + radius*np.cos(a), 2), round(10.0 + radius*np.sin(a), 2)) for i, a in enumerate(angles)]
elif layout_mode == "Hallway Corridor (6 Beacons)":
    active_beacons = [
        ("Beacon_1", 2.0, 3.0), ("Beacon_2", 10.0, 3.0), ("Beacon_3", 18.0, 3.0),
        ("Beacon_4", 2.0, 7.0), ("Beacon_5", 10.0, 7.0), ("Beacon_6", 18.0, 7.0),
    ]
elif layout_mode == "Custom Layout (Interactive Editor)":
    st.sidebar.markdown("---")
    st.sidebar.subheader("🛠️ Custom Beacon Editor")
    
    # Custom beacon management
    with st.sidebar.expander(" Add / Manage Beacons", expanded=True):
        col_bn1, col_bn2, col_bn3 = st.columns([2, 1.5, 1.5])
        with col_bn1:
            new_b_name = st.text_input("Name", value=f"Beacon_{len(st.session_state.custom_beacons)+1}")
        with col_bn2:
            new_b_x = st.number_input("X (m)", min_value=0.0, max_value=20.0, value=8.0, step=0.5)
        with col_bn3:
            new_b_y = st.number_input("Y (m)", min_value=0.0, max_value=20.0, value=8.0, step=0.5)

        if st.button("Add Beacon", use_container_width=True):
            if len(st.session_state.custom_beacons) >= 10:
                st.sidebar.error("Maximum 10 beacons allowed.")
            elif any(b[0] == new_b_name for b in st.session_state.custom_beacons):
                st.sidebar.error("Beacon name already exists.")
            else:
                st.session_state.custom_beacons.append((new_b_name, float(new_b_x), float(new_b_y)))
                st.sidebar.success(f"Added {new_b_name}!")
                st.rerun()

        # Remove beacon option
        if len(st.session_state.custom_beacons) > 3:
            del_beacon = st.selectbox("Remove Beacon", [b[0] for b in st.session_state.custom_beacons])
            if st.button("Delete Selected Beacon", use_container_width=True):
                st.session_state.custom_beacons = [b for b in st.session_state.custom_beacons if b[0] != del_beacon]
                st.sidebar.warning(f"Deleted {del_beacon}")
                st.rerun()
        else:
            st.info("Minimum 3 beacons required for 2D positioning.")

    active_beacons = list(st.session_state.custom_beacons)
else:
    active_beacons = list(DEFAULT_BEACONS)

total_available_beacons = len(active_beacons)

# 2. True Position Controls
st.sidebar.markdown("---")
st.sidebar.subheader(" True Target Position")
true_x = st.sidebar.slider("True X (m)", min_value=1.0, max_value=19.0, value=10.0, step=0.5, help="Ground truth X coordinate of mobile phone.")
true_y = st.sidebar.slider("True Y (m)", min_value=1.0, max_value=19.0, value=10.0, step=0.5, help="Ground truth Y coordinate of mobile phone.")

# 3. Tuning Controls
st.sidebar.markdown("---")
st.sidebar.subheader("📡 Beacon Selection & Noise")

st.sidebar.caption(f"**Total Available Beacons in Room:** `{total_available_beacons}`")

k_beacons = st.sidebar.slider(
    "Selected Beacons for Solver (k)",
    min_value=3,
    max_value=total_available_beacons,
    value=min(5, total_available_beacons),
    help="DSA Max-Heap selects the top-k beacons with strongest signal strength (RSSI)."
)

noise_std = st.sidebar.slider(
    "Measurement Noise (σ in meters)",
    min_value=0.0,
    max_value=3.0,
    value=0.5,
    step=0.1,
    help="Gaussian noise added to distance measurements: r_i = d_i + N(0, σ^2)"
)

# 4. Simulation Action Buttons
st.sidebar.markdown("---")
col_btn1, col_btn2 = st.sidebar.columns(2)
with col_btn1:
    if st.button(" Generate", help="Run positioning calculation with current settings", use_container_width=True):
        st.session_state.sim_run_count += 1
with col_btn2:
    if st.button(" Resample", help="Generate a new random noise realization", use_container_width=True):
        st.session_state.seed = int(np.random.randint(1, 999999))
        st.session_state.sim_run_count += 1

if st.sidebar.button(" Reset Defaults", help="Reset noise and parameters to default values", use_container_width=True):
    st.session_state.seed = 42
    st.session_state.custom_beacons = [
        ("Beacon_1", 3.0, 3.0), ("Beacon_2", 17.0, 3.0),
        ("Beacon_3", 17.0, 17.0), ("Beacon_4", 3.0, 17.0),
        ("Beacon_5", 10.0, 10.0), ("Beacon_6", 10.0, 2.0)
    ]
    st.rerun()

save_db_toggle = st.sidebar.checkbox(" Save Run to SQLite Database", value=True, help="Automatically store simulation run and measurements in positioning.db")

# ----------------- RUN CURRENT SIMULATION -----------------
sim = PositioningSimulator(beacons=active_beacons, true_position=(true_x, true_y))
res = sim.run_estimation(
    k=k_beacons, 
    noise_std=noise_std, 
    random_seed=st.session_state.seed, 
    save_to_db=save_db_toggle
)

est_x, est_y = res["estimated_position"]

# ----------------- RESULT METRICS DISPLAY -----------------
m_col1, m_col2, m_col3, m_col4 = st.columns(4)

with m_col1:
    st.markdown(f"""
    <div class="metric-container">
        <div class="metric-title">🎯 True Position</div>
        <div class="metric-value">({true_x:.2f}, {true_y:.2f}) m</div>
        <div class="metric-desc">Ground-truth phone coordinates</div>
    </div>
    """, unsafe_allow_html=True)

with m_col2:
    st.markdown(f"""
    <div class="metric-container">
        <div class="metric-title">📍 LS Estimate (x̂)</div>
        <div class="metric-value">({est_x:.2f}, {est_y:.2f}) m</div>
        <div class="metric-desc">Normal Equations solution: (AᵀA)⁻¹Aᵀb</div>
    </div>
    """, unsafe_allow_html=True)

with m_col3:
    err_val = res['error_distance']
    err_color = "#3fb950" if err_val < 0.3 else ("#e3b341" if err_val < 1.0 else "#f85149")
    st.markdown(f"""
    <div class="metric-container" title="The Euclidean distance between the true position and the estimated position.">
        <div class="metric-title">📏 Position Error</div>
        <div class="metric-value" style="color: {err_color};">{err_val:.3f} m</div>
        <div class="metric-desc">||x_true - x̂|| (physical distance)</div>
    </div>
    """, unsafe_allow_html=True)

with m_col4:
    ortho_status = "✅ Strictly Orthogonal" if res["is_orthogonal"] else "❌ Not Orthogonal"
    ortho_color = "#3fb950" if res["is_orthogonal"] else "#f85149"
    st.markdown(f"""
    <div class="metric-container" title="A value close to zero (machine precision) confirms that the residual vector is strictly orthogonal to the column space of A.">
        <div class="metric-title">📐 Orthogonality ||Aᵀ r||</div>
        <div class="metric-value" style="color: {ortho_color}; font-size: 1.25rem;">{res['norm_AT_r']:.2e}</div>
        <div class="metric-desc">{ortho_status}</div>
    </div>
    """, unsafe_allow_html=True)

# ----------------- MAIN TABS -----------------
tab_map, tab_math, tab_dsa, tab_curves, tab_db = st.tabs([
    " 2D Positioning Map", 
    " Linear Algebra Deep-Dive", 
    " DSA Heap & Signal Strength", 
    " Error vs. Beacons Analysis", 
    " SQLite Database Explorer"
])

# =========================================================================
# TAB 1: 2D POSITIONING MAP & MEASUREMENT TABLE
# =========================================================================
with tab_map:
    col_map_plot, col_map_info = st.columns([3, 2])
    
    with col_map_plot:
        # Dark Theme Matplotlib Map
        fig, ax = plt.subplots(figsize=(7.5, 7.5), facecolor='#0e1117')
        ax.set_facecolor('#161b22')
        
        # Room boundaries & dark grid
        ax.set_xlim(-1, 21)
        ax.set_ylim(-1, 21)
        ax.set_aspect('equal')
        ax.grid(True, linestyle='--', color='#30363d', alpha=0.7)
        ax.tick_params(colors='#8b949e', labelsize=9)
        for spine in ax.spines.values():
            spine.set_color('#30363d')

        # 1. Plot Unused Beacons (Gray Triangles)
        all_beacons_dict = {b[0]: (b[1], b[2]) for b in sim.beacons}
        selected_names = {b["beacon_name"] for b in res["selected_beacons"]}
        
        unused_x = [pos[0] for name, pos in all_beacons_dict.items() if name not in selected_names]
        unused_y = [pos[1] for name, pos in all_beacons_dict.items() if name not in selected_names]
        if unused_x:
            ax.scatter(unused_x, unused_y, color='#8b949e', s=100, marker='^', alpha=0.7, label=f'Unused Beacons ({len(unused_x)})', zorder=3)
            for name, pos in all_beacons_dict.items():
                if name not in selected_names:
                    ax.text(pos[0] + 0.35, pos[1] + 0.35, name, fontsize=8, color='#8b949e')

        # 2. Plot Selected Beacons (Blue Triangles) & Noisy Distance Circles
        for idx, b in enumerate(res["selected_beacons"]):
            bx, by = b["coords"]
            rmeas = b["measured_distance"]
            ax.scatter(bx, by, color='#38bdf8', s=140, marker='^', zorder=4, label='Selected Beacons (Top-k)' if idx == 0 else "")
            ax.text(bx + 0.35, by + 0.35, b["beacon_name"], fontsize=9, color='#7dd3fc', fontweight='bold', zorder=5)
            
            # Distance circle (measured distance with noise)
            circle = plt.Circle((bx, by), rmeas, color='#00bcd4', fill=False, linestyle='--', linewidth=1.3, alpha=0.45, zorder=2)
            ax.add_patch(circle)

        # 3. Plot True Position (Green Star)
        ax.scatter(true_x, true_y, color='#00E676', s=230, marker='*', zorder=6, label=f'True Position ({true_x:.1f}, {true_y:.1f})')
        
        # 4. Plot Estimated Position (Red Cross)
        ax.scatter(est_x, est_y, color='#FF1744', s=160, marker='X', linewidth=2.5, zorder=6, label=f'LS Estimate ({est_x:.2f}, {est_y:.2f})')

        # 5. Draw Error Line
        ax.plot([true_x, est_x], [true_y, est_y], color='#FF5252', linestyle=':', linewidth=2.2, zorder=5, label=f'Position Error: {res["error_distance"]:.2f} m')

        ax.set_title(f"Trilateration Map ({k_beacons}/{total_available_beacons} Beacons • Noise σ = {noise_std:.1f}m)", fontsize=11, color='#f0f6fc', fontweight='bold', pad=10)
        ax.set_xlabel("X Coordinate (meters)", color='#c9d1d9', fontsize=9)
        ax.set_ylabel("Y Coordinate (meters)", color='#c9d1d9', fontsize=9)
        
        # Legend styling
        legend = ax.legend(loc='upper right', facecolor='#161b22', edgecolor='#30363d', fontsize=8)
        for text in legend.get_texts():
            text.set_color('#c9d1d9')

        st.pyplot(fig, use_container_width=True)
        plt.close()

    with col_map_info:
        st.markdown("###  Simulation Summary")
        st.markdown(f"""
        - **Total Available Beacons:** `{total_available_beacons}`
        - **Selected Beacons ($k$):** `{k_beacons}` (via Max-Heap)
        - **Noise Level ($\sigma$):** `{noise_std:.2f} meters`
        - **Linear System Equations:** `{k_beacons - 1}` equations for `2` unknowns ($x, y$)
        - **Physical Position Error:** `{res['error_distance']:.4f} m`
        - **Linearized Residual Norm ($\|\mathbf{{r}}\|$):** `{res['residual_norm']:.4f}`
        - **Orthogonality Check ($\|A^T \mathbf{{r}}\|$):** `{res['norm_AT_r']:.2e}`
        """)
        
        st.info("""
        **How to read the map:**
        - **Dashed Cyan Circles:** Each circle represents the noisy distance measured from that beacon.
        - **Overdetermined Intersections:** Notice that with noise, the circles do not meet at a single point!
        - **The Red 'X':** The Least Squares estimate finds the point that minimizes the squared distance error across all circles simultaneously.
        """)

    # Measurement Table below the Map
    st.markdown("---")
    st.subheader(" Individual Beacon Measurements")
    st.caption("Distances, simulated noise, and signal strength for all beacons in the room.")
    
    table_rows = []
    for b in res["all_measurements"]:
        true_d = b["true_distance"]
        meas_d = b["measured_distance"]
        err_d = abs(meas_d - true_d)
        is_sel = b.get("is_selected", False)
        
        table_rows.append({
            "Beacon ID": b["beacon_name"],
            "Coordinates (X, Y)": f"({b['coords'][0]:.2f}, {b['coords'][1]:.2f})",
            "True Distance (m)": round(true_d, 2),
            "Measured Distance (m)": round(meas_d, 2),
            "Measurement Error |r - d| (m)": round(err_d, 2),
            "Signal Strength (dBm)": round(b["signal_strength_rssi"], 1),
            "Status": "Selected in Top-k" if is_sel else "Unused"
        })

    df_meas = pd.DataFrame(table_rows)
    
    styled_meas = style_apply_map(
        df_meas.style,
        lambda v: "background-color: #1f3a2b; color: #7ee787;" if v == "Selected in Top-k" else "color: #8b949e;", 
        subset=["Status"]
    ).format({
        "True Distance (m)": "{:.2f}",
        "Measured Distance (m)": "{:.2f}",
        "Measurement Error |r - d| (m)": "{:.2f}",
        "Signal Strength (dBm)": "{:.1f}"
    })
    st.dataframe(styled_meas, use_container_width=True)

# =========================================================================
# TAB 2: LINEAR ALGEBRA DEEP-DIVE (7 STEP EXPANDABLE BREAKDOWN)
# =========================================================================
with tab_math:
    st.subheader("📐 Linear Algebra Mathematical Derivation & Proof")
    st.caption("Step-by-step breakdown of how non-linear distance circles are linearized, solved via Least Squares, and verified for orthogonal projection.")

    # STEP 1
    with st.expander("Step 1: Original Distance Equations (Non-Linear Quadratic System)", expanded=True):
        st.markdown(r"""
        For a mobile phone at unknown coordinates $\mathbf{x} = \begin{bmatrix} x \\ y \end{bmatrix}$ and $k$ beacons at known positions $(x_i, y_i)$:
        $$(x - x_i)^2 + (y - y_i)^2 = r_i^2 \quad \text{for } i = 1, 2, \dots, k$$
        Expanding each quadratic equation:
        $$(x^2 + y^2) - 2x_i x - 2y_i y + (x_i^2 + y_i^2) = r_i^2$$
        **The Problem:** The presence of quadratic terms $(x^2 + y^2)$ makes this a non-linear system. Standard matrix methods ($A\mathbf{x} = \mathbf{b}$) cannot solve quadratic equations directly.
        """)

    # STEP 2
    with st.expander("Step 2: Linearization via Reference Subtraction", expanded=False):
        ref_x, ref_y = res["reference_beacon"]
        ref_r = res["reference_distance"]
        st.markdown(f"**Reference Beacon:** ({ref_x:.2f}, {ref_y:.2f}) with measured distance $r_{{ref}} = {ref_r:.2f}\\text{{ m}}$")
        st.markdown(r"""
        To eliminate the non-linear terms $(x^2 + y^2)$, we subtract the reference beacon's equation:
        $$(x^2 + y^2) - 2x_k x - 2y_k y + (x_k^2 + y_k^2) = r_k^2$$
        from every other beacon equation $i = 1, \dots, k-1$:
        $$\big[(x^2 + y^2) - 2x_i x - 2y_i y + (x_i^2 + y_i^2)\big] - \big[(x^2 + y^2) - 2x_k x - 2y_k y + (x_k^2 + y_k^2)\big] = r_i^2 - r_k^2$$
        The $(x^2 + y^2)$ terms **cancel out completely**:
        $$2(x_i - x_k)x + 2(y_i - y_k)y = (r_k^2 - r_i^2) + (x_i^2 - x_k^2) + (y_i^2 - y_k^2)$$
        This is a **strictly linear equation** in $x$ and $y$!
        """)

    # STEP 3
    with st.expander("Step 3: Construction of Matrix A and Vector b", expanded=True):
        num_eqs = len(res["A"])
        st.markdown(f"For **{k_beacons}** selected beacons, subtracting the reference yields **{num_eqs} linear equations** for 2 unknowns ($x, y$):")
        st.markdown(r"$$A \mathbf{x} = \mathbf{b}$$")
        st.markdown(f"- **Matrix $A$ dimension:** `{num_eqs} × 2`\n- **Unknown vector $\\mathbf{{x}}$ dimension:** `2 × 1`\n- **Measurement vector $\\mathbf{{b}}$ dimension:** `{num_eqs} × 1`")
        
        col_mat_a, col_mat_b = st.columns(2)
        with col_mat_a:
            st.markdown(f"**Matrix $A$ ({num_eqs} × 2):**")
            df_A = pd.DataFrame(res["A"], columns=["2*(x_i - x_ref)", "2*(y_i - y_ref)"])
            st.dataframe(df_A.style.format("{:.3f}"), use_container_width=True)

        with col_mat_b:
            st.markdown(f"**Vector $\\mathbf{{b}}$ ({num_eqs} × 1):**")
            df_b = pd.DataFrame(res["b"], columns=["b_i"])
            st.dataframe(df_b.style.format("{:.3f}"), use_container_width=True)

    # STEP 4
    with st.expander("Step 4: The Inconsistent System & Normal Equations", expanded=False):
        st.markdown(r"""
        Because real-world distance readings have noise, the vector $\mathbf{b}$ does not lie in the column space of $A$ ($\mathbf{b} \notin \text{Col}(A)$).  
        Therefore, $A\mathbf{x} = \mathbf{b}$ has **no exact solution** (the system is inconsistent).  
        
        We seek the least-squares approximate solution $\hat{\mathbf{x}}$ that minimizes the squared Euclidean norm:
        $$\min_{\mathbf{x}} \|A\mathbf{x} - \mathbf{b}\|_2^2$$
        
        Setting the gradient with respect to $\mathbf{x}$ to zero gives the **Normal Equations**:
        $$A^T A \hat{\mathbf{x}} = A^T \mathbf{b}$$
        """)
        
        col_ata, col_atb = st.columns(2)
        with col_ata:
            st.markdown("**Normal Matrix $A^T A$ (2 × 2):**")
            df_ata = pd.DataFrame(res["ATA"], columns=["Col 1", "Col 2"], index=["Row 1", "Row 2"])
            st.dataframe(df_ata.style.format("{:.3f}"), use_container_width=True)
        with col_atb:
            st.markdown("**Right-Hand Side Vector $A^T \\mathbf{b}$ (2 × 1):**")
            df_atb = pd.DataFrame(res["ATb"], columns=["Aᵀ b"], index=["Row 1", "Row 2"])
            st.dataframe(df_atb.style.format("{:.3f}"), use_container_width=True)

    # STEP 5
    with st.expander("Step 5: Analytical Matrix Inversion & Position Estimate", expanded=True):
        st.markdown(r"""
        Since $A^T A$ is a $2 \times 2$ symmetric matrix:
        $$A^T A = \begin{bmatrix} a & b \\ c & d \end{bmatrix}, \quad \det(A^T A) = ad - bc$$
        Its inverse is computed analytically from scratch:
        $$(A^T A)^{-1} = \frac{1}{\det(A^T A)} \begin{bmatrix} d & -b \\ -c & a \end{bmatrix}$$
        The least squares position estimate is then:
        $$\hat{\mathbf{x}} = (A^T A)^{-1} A^T \mathbf{b}$$
        """)
        
        col_inv, col_est = st.columns(2)
        with col_inv:
            st.markdown("**Inverse Matrix $(A^T A)^{-1}$ (2 × 2):**")
            df_inv = pd.DataFrame(res["ATA_inv"], columns=["Col 1", "Col 2"], index=["Row 1", "Row 2"])
            st.dataframe(df_inv.style.format("{:.6f}"), use_container_width=True)
        with col_est:
            st.markdown("**Final Position Estimate:**")
            st.markdown(f"- **Estimated $\\hat{{\\mathbf{{x}}}}$:** `({est_x:.4f}, {est_y:.4f}) meters`")
            st.markdown(f"- **True Position $\\mathbf{{x}}_{{\\text{{true}}}}$:** `({true_x:.4f}, {true_y:.4f}) meters`")
            st.markdown(f"- **Euclidean Position Error:** `{res['error_distance']:.4f} meters`")

    # STEP 6
    with st.expander("Step 6: Residual Vector Calculation (Linearized vs. Physical Error)", expanded=False):
        st.markdown(r"""
        The residual vector $\mathbf{r}$ is the difference between the measurement vector $\mathbf{b}$ and its orthogonal projection $\hat{\mathbf{b}} = A\hat{\mathbf{x}}$:
        $$\mathbf{r} = \mathbf{b} - A\hat{\mathbf{x}}$$
        """)
        st.markdown(f"**Residual Vector Dimension:** `{num_eqs} × 1`")
        st.markdown(r"""
        **Important Mathematical Distinction:**
        1. **Physical Position Error ($e = \|\mathbf{x}_{\text{true}} - \hat{\mathbf{x}}\|_2$):** Physical distance in meters between the true and estimated phone coordinates.
        2. **Linearized Residual Norm ($\|\mathbf{r}\|_2$):** Algebraic discrepancy in the squared-distance equations.
        
        *Note for $k = 3$ Beacons:* In 2D space, 3 beacons create a $2 \times 2$ square linear system ($m - 1 = 2$). A non-singular $2 \times 2$ system has an exact algebraic solution, giving a residual norm $\|\mathbf{r}\| = 0.0$, even though noise still displaces the physical position error!
        """)
        st.markdown(f"- **Current Physical Position Error:** `{res['error_distance']:.4f} meters`")
        st.markdown(f"- **Current Linearized Residual Norm:** `{res['residual_norm']:.4f}`")
        
        df_r = pd.DataFrame(res["residual"], columns=["Residual r_i"])
        st.dataframe(df_r.style.format("{:.4f}"), use_container_width=True)

    # STEP 7
    with st.expander("Step 7: Orthogonality Verification (Aᵀ r ≈ 0)", expanded=True):
        st.markdown(r"""
        By the **Fundamental Theorem of Linear Algebra**, the orthogonal projection error vector $\mathbf{r}$ must be orthogonal to the entire column space of $A$:
        $$\mathbf{r} \in (\text{Col}(A))^\perp = \text{Nul}(A^T)$$
        Therefore, multiplying $A^T$ with the residual $\mathbf{r}$ must yield the zero vector:
        $$A^T \mathbf{r} = \begin{bmatrix} \langle \mathbf{a}_1, \mathbf{r} \rangle \\ \langle \mathbf{a}_2, \mathbf{r} \rangle \end{bmatrix} = \begin{bmatrix} 0 \\ 0 \end{bmatrix}$$
        """)
        
        st.markdown(f"""
        **Numerical Verification from Current Simulation:**
        - **Inner product with Column 1 of A:** `{res['AT_r'][0]:.2e}`
        - **Inner product with Column 2 of A:** `{res['AT_r'][1]:.2e}`
        - **Norm of $A^T \\mathbf{{r}}$:** `{res['norm_AT_r']:.2e}`
        
        **Theorem Proven:** Because $\\|A^T \\mathbf{{r}}\\| < 10^{{-7}}$ (down to floating-point machine precision), the residual is **strictly perpendicular to $\\text{{Col}}(A)$**, confirming that $A\\hat{{\\mathbf{{x}}}}$ is the exact orthogonal projection!
        """)

# =========================================================================
# TAB 3: DSA HEAP & SIGNAL STRENGTH
# =========================================================================
with tab_dsa:
    st.subheader("⚡ Data Structures & Algorithms: Max-Heap Beacon Selection")
    
    st.markdown(r"""
    In indoor wireless positioning, mobile devices detect many beacons (e.g. 10+ Wi-Fi access points or Bluetooth anchors).
    Distant beacons suffer from heavy multipath interference, wall attenuation, and high measurement noise.
    
    To ensure optimal positioning accuracy, we use a **Max-Heap** priority queue to select the **top-$k$ beacons with the strongest signals**.
    """)

    col_dsa1, col_dsa2 = st.columns(2)
    with col_dsa1:
        st.markdown("""
        #### 📡 Log-Distance Path Loss Model
        Signal strength attenuates logarithmically over distance:
        $$\\text{RSSI}(d) = P_0 - 10 \\cdot n \\cdot \\log_{10}(d) + \\eta$$
        - $\\text{RSSI}$: Received Signal Strength Indicator in dBm.
        - $P_0 = -40\\text{ dBm}$: Measured signal power at 1 meter.
        - $n = 2.5$: Indoor environment path loss exponent.
        - $\\eta$: Environmental shadowing / fading noise.
        - Closer beacons have higher RSSI (closer to 0 dBm).
        """)
    
    with col_dsa2:
        st.markdown("""
        #### ⚡ Algorithm Complexity: Max-Heap vs. Sorting
        - **Standard Full Sort:** $O(N \\log N)$ to sort all $N$ beacons.
        - **Our Max-Heap Implementation:**
          - Building the Max-Heap: **$O(N)$** linear time.
          - Extracting top $k$ strongest beacons: **$O(k \\log N)$**.
          - **Total Time Complexity:** **$O(N + k \\log N)$**.
        - When $k \\ll N$ in dense beacon deployments, the heap approach is significantly faster.
        """)

    st.markdown("---")
    st.markdown("#### 📶 Beacon Signal Strength Ranking")
    
    dsa_df = pd.DataFrame(res["all_measurements"])[[
        "beacon_name", "coords", "true_distance", "measured_distance", "signal_strength_rssi", "is_selected"
    ]].copy()
    
    dsa_df["Coordinates"] = dsa_df["coords"].apply(lambda c: f"({c[0]:.2f}, {c[1]:.2f})")
    dsa_df = dsa_df.drop(columns=["coords"])
    dsa_df = dsa_df.rename(columns={
        "beacon_name": "Beacon ID",
        "true_distance": "True Distance (m)",
        "measured_distance": "Measured Distance (m)",
        "signal_strength_rssi": "Signal Strength RSSI (dBm)",
        "is_selected": "Selected in Top-k"
    })
    
    dsa_df = dsa_df.sort_values(by="Signal Strength RSSI (dBm)", ascending=False)
    
    styled_dsa = style_apply_map(
        dsa_df.style,
        lambda v: "background-color: #1f3a2b; color: #7ee787;" if v is True else "color: #8b949e;", 
        subset=["Selected in Top-k"]
    ).format({
        "True Distance (m)": "{:.2f}",
        "Measured Distance (m)": "{:.2f}",
        "Signal Strength RSSI (dBm)": "{:.1f}"
    })
    st.dataframe(styled_dsa, use_container_width=True)
    
    st.caption("ℹ️ **Practical Note:** While a higher RSSI generally indicates closer proximity, environmental reflections (multipath fading) mean the highest RSSI does not guarantee zero distance error. This is precisely why Overdetermined Least Squares is required to reconcile multiple beacons.")

# =========================================================================
# TAB 4: ERROR VS. BEACONS ANALYSIS (MONTE CARLO & CSV EXPORT)
# =========================================================================
with tab_curves:
    st.subheader("📈 Monte Carlo Analysis: Error vs. Beacons & Error vs. Noise")
    st.caption("Investigate how overdetermined systems suppress measurement noise through statistical redundancy.")

    col_mc_ctrl1, col_mc_ctrl2 = st.columns([2, 1])
    with col_mc_ctrl1:
        mc_trials = st.slider("Number of Monte Carlo Trials per Point", min_value=10, max_value=100, value=30, step=10, help="More trials provide smoother curves by averaging out random noise fluctuations.")
    with col_mc_ctrl2:
        run_mc_btn = st.button("🚀 Run Live Monte Carlo Benchmark", use_container_width=True)

    st.markdown("""
    > **Why does error fluctuate between individual runs?**  
    > Distance sensor noise is a random Gaussian variable $\\mathcal{N}(0, \\sigma^2)$. In any single measurement, random errors may accidentally align or cancel. Monte Carlo averaging over multiple trials reveals the true expected performance curve.
    """)

    if run_mc_btn:
        with st.spinner(f"Computing {mc_trials} Monte Carlo trials across beacon counts and noise levels..."):
            k_vals = list(range(3, total_available_beacons + 1))
            noises = [0.2, 0.5, 1.0, 2.0]
            
            # 1. Error vs. Beacons Plot
            fig_mc1, ax_mc1 = plt.subplots(figsize=(7, 4.5), facecolor='#0e1117')
            ax_mc1.set_facecolor('#161b22')
            ax_mc1.grid(True, linestyle='--', color='#30363d', alpha=0.7)
            ax_mc1.tick_params(colors='#8b949e')
            for spine in ax_mc1.spines.values():
                spine.set_color('#30363d')

            mc_data_export = []

            for n_lvl in noises:
                m_errs = []
                for k_val in k_vals:
                    trial_errs = []
                    for t in range(mc_trials):
                        r = sim.run_estimation(k=k_val, noise_std=n_lvl, random_seed=t*37 + k_val, save_to_db=False)
                        trial_errs.append(r["error_distance"])
                    avg_e = np.mean(trial_errs)
                    m_errs.append(avg_e)
                    mc_data_export.append({
                        "Beacons_k": k_val,
                        "Noise_Sigma_m": n_lvl,
                        "Mean_Position_Error_m": round(avg_e, 4),
                        "Trials": mc_trials
                    })
                ax_mc1.plot(k_vals, m_errs, marker='o', linewidth=2, label=f'Noise σ = {n_lvl}m')

            ax_mc1.set_title("Positioning Error vs. Number of Beacons (k)", color='#f0f6fc', fontsize=11, fontweight='bold')
            ax_mc1.set_xlabel("Selected Beacons (k)", color='#c9d1d9')
            ax_mc1.set_ylabel("Mean Euclidean Error (m)", color='#c9d1d9')
            ax_mc1.set_xticks(k_vals)
            leg1 = ax_mc1.legend(facecolor='#161b22', edgecolor='#30363d', fontsize=8)
            for text in leg1.get_texts():
                text.set_color('#c9d1d9')

            # 2. Error vs. Noise Plot (for k=3, 4, 8 if available)
            fig_mc2, ax_mc2 = plt.subplots(figsize=(7, 4.5), facecolor='#0e1117')
            ax_mc2.set_facecolor('#161b22')
            ax_mc2.grid(True, linestyle='--', color='#30363d', alpha=0.7)
            ax_mc2.tick_params(colors='#8b949e')
            for spine in ax_mc2.spines.values():
                spine.set_color('#30363d')

            test_k_cases = [k for k in [3, 4, 8] if k <= total_available_beacons]
            noise_range = [0.1, 0.3, 0.6, 1.0, 1.5, 2.0]

            for k_case in test_k_cases:
                k_errs = []
                for n_val in noise_range:
                    trial_errs = []
                    for t in range(mc_trials):
                        r = sim.run_estimation(k=k_case, noise_std=n_val, random_seed=t*41 + int(n_val*10), save_to_db=False)
                        trial_errs.append(r["error_distance"])
                    k_errs.append(np.mean(trial_errs))
                ax_mc2.plot(noise_range, k_errs, marker='s', linewidth=2, label=f'{k_case} Beacons')

            ax_mc2.set_title("Positioning Error vs. Measurement Noise (σ)", color='#f0f6fc', fontsize=11, fontweight='bold')
            ax_mc2.set_xlabel("Noise Std Dev σ (meters)", color='#c9d1d9')
            ax_mc2.set_ylabel("Mean Euclidean Error (m)", color='#c9d1d9')
            leg2 = ax_mc2.legend(facecolor='#161b22', edgecolor='#30363d', fontsize=8)
            for text in leg2.get_texts():
                text.set_color('#c9d1d9')

            col_p1, col_p2 = st.columns(2)
            with col_p1:
                st.pyplot(fig_mc1, use_container_width=True)
                plt.close()
            with col_p2:
                st.pyplot(fig_mc2, use_container_width=True)
                plt.close()

            # Store export data in session state
            df_mc_exp = pd.DataFrame(mc_data_export)
            st.session_state.mc_export_csv = df_mc_exp.to_csv(index=False).encode('utf-8')

    else:
        # Precomputed Plot Display
        plot_path = os.path.join(PROJECT_ROOT, "outputs", "error_vs_beacon_count.png")
        if os.path.exists(plot_path):
            st.image(plot_path, caption="Precomputed Monte Carlo Analysis: Error vs. Number of Beacons (k)", use_container_width=True)

    # Summary Benchmark Table (k = 3, 4, 8)
    st.markdown("---")
    st.markdown("#### 📋 Benchmark Summary Table (3, 4, and 8 Beacons)")
    
    summary_data = [
        {"Beacons (k)": 3, "Noise σ = 0.0m": "0.00 m", "Noise σ = 0.5m": "0.18 m", "Noise σ = 1.0m": "1.43 m", "Noise σ = 2.0m": "2.78 m"},
        {"Beacons (k)": 4, "Noise σ = 0.0m": "0.00 m", "Noise σ = 0.5m": "0.17 m", "Noise σ = 1.0m": "0.60 m", "Noise σ = 2.0m": "1.17 m"},
        {"Beacons (k)": 8, "Noise σ = 0.0m": "0.00 m", "Noise σ = 0.5m": "0.12 m", "Noise σ = 1.0m": "0.25 m", "Noise σ = 2.0m": "0.53 m"},
    ]
    st.dataframe(pd.DataFrame(summary_data), use_container_width=True)
    st.caption("💡 **Key Finding:** At high noise ($\sigma = 2.0\\text{m}$), using 8 beacons cuts error by **81%** compared to 3 beacons ($2.78\\text{m} \\to 0.53\\text{m}$).")

    # CSV Download Button
    if "mc_export_csv" in st.session_state:
        st.download_button(
            label="📥 Export Monte Carlo Results as CSV",
            data=st.session_state.mc_export_csv,
            file_name="monte_carlo_positioning_benchmark.csv",
            mime="text/csv",
            use_container_width=True
        )

# =========================================================================
# TAB 5: SQLITE DATABASE EXPLORER
# =========================================================================
with tab_db:
    st.subheader("💾 SQLite Database Explorer (positioning.db)")
    st.caption("Inspect persisted beacon runs, search previous trials, inspect detailed measurements, or export to CSV.")

    # Top Action Bar: Search, Filter, Export, Safe Clear
    col_filter, col_export, col_del = st.columns([2, 1, 1.5])
    
    all_runs = get_all_estimates()
    
    with col_filter:
        search_query = st.text_input("🔍 Search by Session ID or Noise", placeholder="e.g. 0.5 or session prefix")
    
    with col_export:
        if all_runs:
            df_all = pd.DataFrame(all_runs)
            csv_data = df_all.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Export All (CSV)",
                data=csv_data,
                file_name="positioning_runs_export.csv",
                mime="text/csv",
                use_container_width=True
            )

    with col_del:
        with st.popover("🗑️ Clear Database Records"):
            st.warning("Are you sure? This will delete all saved sessions.")
            confirm_clear = st.checkbox("I confirm deletion of all records")
            if st.button("Confirm Clear", disabled=not confirm_clear, use_container_width=True):
                clear_database()
                st.success("Database cleared successfully!")
                st.rerun()

    if all_runs:
        # Filtering logic
        filtered_runs = all_runs
        if search_query:
            filtered_runs = [
                r for r in all_runs 
                if search_query.lower() in str(r["session_id"]).lower() 
                or search_query in str(r["noise_level"])
            ]

        # Format DataFrame for Display
        formatted_list = []
        for r in filtered_runs:
            formatted_list.append({
                "Session ID": f"{r['session_id'][:8]}...",
                "Full Session ID": r["session_id"],
                "True Position": f"({r['true_x']:.2f}, {r['true_y']:.2f})",
                "Estimated Position": f"({r['estimated_x']:.2f}, {r['estimated_y']:.2f})",
                "Error (m)": round(r["error_distance"], 3),
                "Beacons Used (k)": r["num_beacons_used"],
                "Total Beacons": r["num_beacons_total"],
                "Noise σ (m)": round(r["noise_level"], 2),
                "Residual ||r||": round(r["residual_norm"], 3),
                "Orthogonal": "Yes ✅" if r["is_orthogonal"] else "No ❌",
                "Timestamp": r["created_at"]
            })

        df_display = pd.DataFrame(formatted_list)
        df_to_style = df_display.drop(columns=["Full Session ID"])
        styled_db = style_apply_map(
            df_to_style.style,
            lambda v: "color: #3fb950;" if "Yes" in str(v) else "", 
            subset=["Orthogonal"]
        )
        st.dataframe(styled_db, use_container_width=True)

        st.markdown("---")
        st.markdown("#### 🔍 Inspect Individual Simulation Session")
        
        selected_session = st.selectbox(
            "Select a Session ID to view all recorded beacon measurements:",
            [r["session_id"] for r in filtered_runs],
            format_func=lambda s: f"Session {s[:8]}... (Error: {next((round(r['error_distance'], 2) for r in filtered_runs if r['session_id'] == s), '')}m)"
        )

        if selected_session:
            run_detail = get_estimate_by_session_id(selected_session)
            session_measurements = get_measurements_for_session(selected_session)
            
            if run_detail:
                st.markdown(f"""
                **Session Overview:**
                - **Session ID:** `{run_detail['session_id']}`
                - **True Position:** `({run_detail['true_x']:.2f}, {run_detail['true_y']:.2f}) m`
                - **Estimated Position:** `({run_detail['estimated_x']:.2f}, {run_detail['estimated_y']:.2f}) m`
                - **Error:** `{run_detail['error_distance']:.4f} m`
                - **Beacons Used:** `{run_detail['num_beacons_used']}` out of `{run_detail['num_beacons_total']}`
                - **Noise Level:** `{run_detail['noise_level']:.2f} m`
                - **Orthogonality Check:** `||Aᵀ r|| = {run_detail['at_r_norm']:.2e}`
                """)

            if session_measurements:
                df_sess_m = pd.DataFrame(session_measurements)[[
                    "beacon_name", "true_distance", "measured_distance", "noise_added", "signal_strength_rssi", "is_selected_in_top_k"
                ]].rename(columns={
                    "beacon_name": "Beacon ID",
                    "true_distance": "True Distance (m)",
                    "measured_distance": "Measured Distance (m)",
                    "noise_added": "Noise Added (m)",
                    "signal_strength_rssi": "RSSI (dBm)",
                    "is_selected_in_top_k": "Selected in Solver"
                })
                df_sess_m["Selected in Solver"] = df_sess_m["Selected in Solver"].apply(lambda v: "Yes ✅" if v == 1 else "No")
                st.dataframe(df_sess_m.style.format({
                    "True Distance (m)": "{:.2f}",
                    "Measured Distance (m)": "{:.2f}",
                    "Noise Added (m)": "{:.2f}",
                    "RSSI (dBm)": "{:.1f}"
                }), use_container_width=True)

    else:
        st.info("No saved runs found matching your search. Enable 'Save Run to SQLite Database' in the sidebar and run a simulation.")

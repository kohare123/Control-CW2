import numpy as np
import matplotlib.pyplot as plt
import time

# ============================================================
# ELE8101 Coursework - Constrained EKF for Vehicle Estimation
# Stadium-track geometry + beacon ranges + one biased sensor
# Includes:
#   - runtime measurement
#   - summary metrics
#   - higher-noise stress test
#   - two-beacon stress test
# ============================================================

np.random.seed(7)

# ------------------------------------------------------------
# 1) Assignment / track parameters
# ------------------------------------------------------------
R = 50.0
r = 46.0
rho = 20.0          # included from brief, not explicitly used in this simplified model
d = 100.0
lane_width = R - r  # = 4 m
half_lane = lane_width / 2.0

Rc = 0.5 * (R + r)  # centreline radius = 48 m
track_length = 2.0 * d + 2.0 * np.pi * Rc

Ts = 0.01           # 100 Hz
T_total = 60.0
N = int(T_total / Ts)

sigma_range = 1.5   # range measurement std dev (m)

# Motion constraints from spec
v_long_nominal = 10.0
v_long_max = 25.0
v_long_min = 0.0
v_lat_max = 0.55

# ------------------------------------------------------------
# 2) Beacon placement
#    Placed outside the lane region
# ------------------------------------------------------------
beacons = np.array([
    [-25.0,  72.0],   # Beacon 1: upper-left
    [125.0,  72.0],   # Beacon 2: upper-right
    [ 50.0, -72.0],   # Beacon 3: below track
])

# ------------------------------------------------------------
# 3) Utilities
# ------------------------------------------------------------
def wrap_s(s):
    return s % track_length

def clip_state(x):
    """
    State x = [s, n, vs, vn, b1]
    s  : longitudinal position along track centreline
    n  : lateral offset from centreline
    vs : longitudinal speed
    vn : lateral speed
    b1 : bias on beacon 1
    """
    x = x.copy()
    x[0] = wrap_s(x[0])
    x[1] = np.clip(x[1], -half_lane, half_lane)
    x[2] = np.clip(x[2], v_long_min, v_long_max)
    x[3] = np.clip(x[3], -v_lat_max, v_lat_max)
    return x

def rmse(zero_ref, err):
    return np.sqrt(np.mean((zero_ref - err) ** 2))

def wrapped_s_error(s_true, s_est):
    e = s_est - s_true
    e = (e + 0.5 * track_length) % track_length - 0.5 * track_length
    return e

# ------------------------------------------------------------
# 4) Track geometry (stadium track)
#    Segments:
#      1) top straight
#      2) right semicircle (clockwise)
#      3) bottom straight
#      4) left semicircle (clockwise)
# ------------------------------------------------------------
def centerline_pose_and_curvature(s):
    """
    Returns:
        p_c   : centreline Cartesian point [x, y]
        t_hat : unit tangent vector
        n_hat : unit left normal vector
        kappa : signed curvature
    """
    s = wrap_s(s)

    L1 = d
    L2 = np.pi * Rc
    L3 = d

    # Segment 1: top straight, moving east
    if s < L1:
        x = s
        y = Rc
        t_hat = np.array([1.0, 0.0])
        n_hat = np.array([0.0, 1.0])
        kappa = 0.0
        return np.array([x, y]), t_hat, n_hat, kappa

    # Segment 2: right arc, clockwise from top to bottom around B=(d,0)
    s2 = s - L1
    if s2 < L2:
        u = s2 / Rc
        phi = np.pi / 2.0 - u
        center = np.array([d, 0.0])

        p_c = center + Rc * np.array([np.cos(phi), np.sin(phi)])
        t_hat = np.array([np.sin(phi), -np.cos(phi)])
        n_hat = np.array([np.cos(phi),  np.sin(phi)])
        kappa = -1.0 / Rc
        return p_c, t_hat, n_hat, kappa

    # Segment 3: bottom straight, moving west
    s3 = s2 - L2
    if s3 < L3:
        x = d - s3
        y = -Rc
        t_hat = np.array([-1.0, 0.0])
        n_hat = np.array([0.0, -1.0])
        kappa = 0.0
        return np.array([x, y]), t_hat, n_hat, kappa

    # Segment 4: left arc, clockwise from bottom to top around A=(0,0)
    s4 = s3 - L3
    u = s4 / Rc
    phi = -np.pi / 2.0 - u
    center = np.array([0.0, 0.0])

    p_c = center + Rc * np.array([np.cos(phi), np.sin(phi)])
    t_hat = np.array([np.sin(phi), -np.cos(phi)])
    n_hat = np.array([np.cos(phi),  np.sin(phi)])
    kappa = -1.0 / Rc
    return p_c, t_hat, n_hat, kappa

def frenet_to_cartesian(s, n):
    p_c, t_hat, n_hat, kappa = centerline_pose_and_curvature(s)
    p = p_c + n * n_hat
    return p, p_c, t_hat, n_hat, kappa

# ------------------------------------------------------------
# 5) Process model
# ------------------------------------------------------------
def process_model(x):
    """
    Discrete-time process model for EKF.
    State x = [s, n, vs, vn, b1]
    """
    s, n, vs, vn, b1 = x

    _, _, _, kappa = centerline_pose_and_curvature(s)
    denom = max(1e-3, 1.0 - kappa * n)

    s_next = s + Ts * vs / denom
    n_next = n + Ts * vn

    # approximately constant longitudinal speed
    vs_next = vs

    # mild decay in lateral speed
    vn_next = 0.98 * vn

    # slowly varying bias
    b1_next = b1

    x_next = np.array([s_next, n_next, vs_next, vn_next, b1_next])
    return clip_state(x_next)

def numerical_jacobian_f(f, x, eps=1e-5):
    nx = len(x)
    F = np.zeros((nx, nx))
    fx = f(x)

    for i in range(nx):
        x1 = x.copy()
        x1[i] += eps
        fi = f(x1)

        df = fi - fx

        # handle wrapped longitudinal state
        if df[0] > 0.5 * track_length:
            df[0] -= track_length
        elif df[0] < -0.5 * track_length:
            df[0] += track_length

        F[:, i] = df / eps

    return F

def numerical_jacobian_h(h, x, eps=1e-5):
    nz = len(h(x))
    nx = len(x)
    H = np.zeros((nz, nx))
    hx = h(x)

    for i in range(nx):
        x1 = x.copy()
        x1[i] += eps
        hi = h(x1)
        H[:, i] = (hi - hx) / eps

    return H

# ------------------------------------------------------------
# 6) Local measurement model builder
# ------------------------------------------------------------
def build_measurement_model(beacons_used):
    """
    Returns a measurement function h(x) for the given beacon set.
    Measurement is range to each beacon, with bias added to beacon 1.
    """
    n_beacons_used = beacons_used.shape[0]

    def h_local(x):
        s, n, vs, vn, b1 = x
        p, _, _, _, _ = frenet_to_cartesian(s, n)

        z = np.zeros(n_beacons_used)
        for i, b in enumerate(beacons_used):
            z[i] = np.linalg.norm(p - b)

        # model bias only on the first beacon
        z[0] += b1
        return z

    return h_local

# ------------------------------------------------------------
# 7) Truth simulation
# ------------------------------------------------------------
def simulate_truth(sigma_override=None, beacons_override=None):
    """
    Generate a bounded trajectory on the stadium track and noisy range measurements.
    """
    sigma_used = sigma_range if sigma_override is None else sigma_override
    beacons_used = beacons if beacons_override is None else beacons_override
    n_beacons_used = beacons_used.shape[0]

    x_true = np.zeros((N, 5))
    z_meas = np.zeros((N, n_beacons_used))
    p_true = np.zeros((N, 2))

    # true state initial condition
    x = np.array([
        5.0,     # s
        0.2,     # n
        10.0,    # vs
        0.0,     # vn
        1.2      # true bias on beacon 1 (m)
    ])

    # lateral dynamics parameters
    n_ref = 0.0
    k_n = 0.8
    c_n = 1.1

    for k in range(N):
        s, n, vs, vn, b1 = x

        # process disturbances for truth model
        w_vs = 0.03 * np.random.randn()
        w_vn = 0.03 * np.random.randn()
        w_b  = 0.001 * np.random.randn()

        # small slowly varying preferred lateral offset
        n_ref = 0.7 * np.sin(2.0 * np.pi * k / 2000.0)

        # longitudinal speed stays around 10 m/s
        vs = vs + w_vs
        vs = np.clip(vs, 8.5, 11.5)

        # bounded lateral motion
        vn = vn + Ts * (-k_n * (n - n_ref) - c_n * vn) + w_vn
        vn = np.clip(vn, -v_lat_max, v_lat_max)

        _, _, _, kappa = centerline_pose_and_curvature(s)
        denom = max(1e-3, 1.0 - kappa * n)

        s = s + Ts * vs / denom
        n = n + Ts * vn
        n = np.clip(n, -half_lane, half_lane)

        b1 = b1 + w_b

        x = np.array([wrap_s(s), n, vs, vn, b1])
        x_true[k] = x

        p, _, _, _, _ = frenet_to_cartesian(x[0], x[1])
        p_true[k] = p

        z = np.zeros(n_beacons_used)
        for i, b in enumerate(beacons_used):
            z[i] = np.linalg.norm(p - b) + sigma_used * np.random.randn()

        # biased first beacon
        z[0] += b1
        z_meas[k] = z

    return x_true, p_true, z_meas

# ------------------------------------------------------------
# 8) Run EKF
# ------------------------------------------------------------
def run_ekf(z_meas, beacons_used=None, sigma_used=None):
    """
    EKF for state x = [s, n, vs, vn, b1]
    """
    if beacons_used is None:
        beacons_used = beacons
    if sigma_used is None:
        sigma_used = sigma_range

    h_local = build_measurement_model(beacons_used)

    nz = beacons_used.shape[0]
    nx = 5

    x_hat = np.array([
        2.0,   # s
        0.0,   # n
        9.5,   # vs
        0.0,   # vn
        0.0    # initial bias estimate
    ], dtype=float)

    P = np.diag([
        10.0**2,   # s uncertainty
        1.0**2,    # n uncertainty
        1.5**2,    # vs uncertainty
        0.4**2,    # vn uncertainty
        2.0**2     # bias uncertainty
    ])

    Q = np.diag([
        0.08**2,   # s
        0.03**2,   # n
        0.08**2,   # vs
        0.04**2,   # vn
        0.003**2   # bias
    ])

    Rm = (sigma_used ** 2) * np.eye(nz)

    x_est_hist = np.zeros((N, nx))
    p_est_hist = np.zeros((N, 2))

    for k in range(N):
        # prediction
        F = numerical_jacobian_f(process_model, x_hat)
        x_pred = process_model(x_hat)
        P_pred = F @ P @ F.T + Q

        # update
        H = numerical_jacobian_h(h_local, x_pred)
        z_pred = h_local(x_pred)
        innovation = z_meas[k] - z_pred

        S = H @ P_pred @ H.T + Rm
        K = P_pred @ H.T @ np.linalg.inv(S)

        x_hat = x_pred + K @ innovation
        x_hat = clip_state(x_hat)

        I = np.eye(nx)
        # Joseph form for numerical stability
        P = (I - K @ H) @ P_pred @ (I - K @ H).T + K @ Rm @ K.T

        x_est_hist[k] = x_hat
        p_est_hist[k], _, _, _, _ = frenet_to_cartesian(x_hat[0], x_hat[1])

    return x_est_hist, p_est_hist

# ------------------------------------------------------------
# 9) Plot nominal results
# ------------------------------------------------------------
def plot_nominal_results(x_true, p_true, z_meas, x_est, p_est):
    t = np.arange(N) * Ts

    s_err = wrapped_s_error(x_true[:, 0], x_est[:, 0])
    n_err = x_est[:, 1] - x_true[:, 1]
    vs_err = x_est[:, 2] - x_true[:, 2]
    vn_err = x_est[:, 3] - x_true[:, 3]
    b1_err = x_est[:, 4] - x_true[:, 4]
    pos_err = np.linalg.norm(p_est - p_true, axis=1)

    # Plot 1: Track and trajectory
    plt.figure(figsize=(10, 8))

    s_samples = np.linspace(0, track_length, 1500)
    outer = []
    inner = []
    center = []
    for s in s_samples:
        p_c, _, n_hat, _ = centerline_pose_and_curvature(s)
        center.append(p_c)
        outer.append(p_c + half_lane * n_hat)
        inner.append(p_c - half_lane * n_hat)

    center = np.array(center)
    outer = np.array(outer)
    inner = np.array(inner)

    plt.plot(outer[:, 0], outer[:, 1], 'k--', linewidth=1.0, label='Lane boundary')
    plt.plot(inner[:, 0], inner[:, 1], 'k--', linewidth=1.0)
    plt.plot(center[:, 0], center[:, 1], color='gray', linewidth=1.0, label='Track centreline')

    plt.plot(p_true[:, 0], p_true[:, 1], linewidth=2.0, label='True trajectory')
    plt.plot(p_est[:, 0], p_est[:, 1], linewidth=1.5, label='EKF estimate')

    plt.scatter(beacons[:, 0], beacons[:, 1], marker='x', s=120, linewidths=2, label='Beacons')

    for i, b in enumerate(beacons):
        plt.text(b[0] + 1.5, b[1] + 1.5, f"b{i+1}", fontsize=10)

    plt.axis('equal')
    plt.grid(True)
    plt.xlabel("x (m)")
    plt.ylabel("y (m)")
    plt.title("Track geometry, beacons, and EKF trajectory estimate")
    plt.legend()
    plt.tight_layout()

    # Plot 2: Lateral motion
    plt.figure(figsize=(10, 5))
    plt.plot(t, x_true[:, 1], label='True lateral offset n')
    plt.plot(t, x_est[:, 1], label='Estimated lateral offset n')
    plt.axhline(+half_lane, linestyle='--', label='Upper lane bound')
    plt.axhline(-half_lane, linestyle='--', label='Lower lane bound')
    plt.grid(True)
    plt.xlabel("Time (s)")
    plt.ylabel("Lateral offset from centreline (m)")
    plt.title("Lateral motion stays within lane bounds")
    plt.legend()
    plt.tight_layout()

    # Plot 3: Longitudinal speed
    plt.figure(figsize=(10, 5))
    plt.plot(t, x_true[:, 2], label='True longitudinal speed')
    plt.plot(t, x_est[:, 2], label='Estimated longitudinal speed')
    plt.axhline(v_long_max, linestyle='--', label='Speed upper bound')
    plt.grid(True)
    plt.xlabel("Time (s)")
    plt.ylabel("Speed (m/s)")
    plt.title("Longitudinal speed estimation")
    plt.legend()
    plt.tight_layout()

    # Plot 4: Bias estimate
    plt.figure(figsize=(10, 5))
    plt.plot(t, x_true[:, 4], label='True beacon 1 bias')
    plt.plot(t, x_est[:, 4], label='Estimated beacon 1 bias')
    plt.grid(True)
    plt.xlabel("Time (s)")
    plt.ylabel("Bias (m)")
    plt.title("Augmented-state estimation of sensor bias")
    plt.legend()
    plt.tight_layout()

    # Plot 5: Position error
    plt.figure(figsize=(10, 5))
    plt.plot(t, pos_err, label='Position error norm')
    plt.grid(True)
    plt.xlabel("Time (s)")
    plt.ylabel("Position error (m)")
    plt.title("Cartesian position estimation error")
    plt.legend()
    plt.tight_layout()

    plt.show()

# ------------------------------------------------------------
# 10) Main
# ------------------------------------------------------------
def main():
    # ---------------- Nominal case ----------------
    x_true, p_true, z_meas = simulate_truth()

    start_time = time.perf_counter()
    x_est, p_est = run_ekf(z_meas)
    elapsed = time.perf_counter() - start_time
    avg_step_time = elapsed / N

    s_err = wrapped_s_error(x_true[:, 0], x_est[:, 0])
    n_err = x_est[:, 1] - x_true[:, 1]
    vs_err = x_est[:, 2] - x_true[:, 2]
    vn_err = x_est[:, 3] - x_true[:, 3]
    b1_err = x_est[:, 4] - x_true[:, 4]
    pos_err = np.linalg.norm(p_est - p_true, axis=1)

    mean_pos_err = np.mean(pos_err)
    max_pos_err = np.max(pos_err)
    std_pos_err = np.std(pos_err)

    print("=" * 72)
    print("NOMINAL EKF RESULTS")
    print("=" * 72)
    print(f"Total EKF runtime                 : {elapsed:.6f} s")
    print(f"Average EKF step time             : {avg_step_time * 1000:.6f} ms")
    print(f"Sampling interval                 : {Ts * 1000:.3f} ms")
    print(f"Real-time feasible?               : {'YES' if avg_step_time < Ts else 'NO'}")
    print("=" * 72)

    results = {
        "RMSE s (m)": rmse(np.zeros_like(s_err), s_err),
        "RMSE n (m)": rmse(np.zeros_like(n_err), n_err),
        "RMSE vs (m/s)": rmse(np.zeros_like(vs_err), vs_err),
        "RMSE vn (m/s)": rmse(np.zeros_like(vn_err), vn_err),
        "RMSE bias b1 (m)": rmse(np.zeros_like(b1_err), b1_err),
        "RMSE Cartesian position (m)": rmse(np.zeros_like(pos_err), pos_err),
        "Mean Cartesian position error (m)": mean_pos_err,
        "Max Cartesian position error (m)": max_pos_err,
        "Std Cartesian position error (m)": std_pos_err,
    }

    print("SUMMARY METRICS")
    print("=" * 72)
    for key, value in results.items():
        print(f"{key:<38}: {value:.4f}")
    print("=" * 72)

    # ---------------- Stress test 1: higher noise ----------------
    print("\nRunning higher-noise stress test...")
    sigma_high = 3.0

    x_true_high, p_true_high, z_meas_high = simulate_truth(sigma_override=sigma_high)
    x_est_high, p_est_high = run_ekf(z_meas_high, sigma_used=sigma_high)

    pos_err_high = np.linalg.norm(p_est_high - p_true_high, axis=1)

    print(f"High-noise RMSE position (sigma={sigma_high} m): {rmse(np.zeros_like(pos_err_high), pos_err_high):.4f} m")
    print(f"High-noise mean position error               : {np.mean(pos_err_high):.4f} m")
    print(f"High-noise max position error                : {np.max(pos_err_high):.4f} m")

    # ---------------- Stress test 2: two beacons ----------------
    print("\nRunning two-beacon stress test...")
    beacons_two = np.array([
        [-25.0, 72.0],
        [125.0, 72.0],
    ])

    x_true_two, p_true_two, z_meas_two = simulate_truth(beacons_override=beacons_two)
    x_est_two, p_est_two = run_ekf(z_meas_two, beacons_used=beacons_two)

    pos_err_two = np.linalg.norm(p_est_two - p_true_two, axis=1)

    print(f"Two-beacon RMSE position           : {rmse(np.zeros_like(pos_err_two), pos_err_two):.4f} m")
    print(f"Two-beacon mean position error     : {np.mean(pos_err_two):.4f} m")
    print(f"Two-beacon max position error      : {np.max(pos_err_two):.4f} m")

    # ---------------- Scenario comparison ----------------
    print("\n" + "=" * 72)
    print("SCENARIO COMPARISON")
    print("=" * 72)
    print(f"{'Scenario':<25}{'RMSE Pos (m)':<15}{'Mean Pos (m)':<15}{'Max Pos (m)':<15}")
    print("-" * 72)
    print(f"{'Nominal (3 beacons)':<25}{rmse(np.zeros_like(pos_err), pos_err):<15.4f}{np.mean(pos_err):<15.4f}{np.max(pos_err):<15.4f}")
    print(f"{'High noise (3 beacons)':<25}{rmse(np.zeros_like(pos_err_high), pos_err_high):<15.4f}{np.mean(pos_err_high):<15.4f}{np.max(pos_err_high):<15.4f}")
    print(f"{'Two beacons':<25}{rmse(np.zeros_like(pos_err_two), pos_err_two):<15.4f}{np.mean(pos_err_two):<15.4f}{np.max(pos_err_two):<15.4f}")
    print("=" * 72)

    # ---------------- Plots for nominal case ----------------
    plot_nominal_results(x_true, p_true, z_meas, x_est, p_est)

if __name__ == "__main__":
    main()
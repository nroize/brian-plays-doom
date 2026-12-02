"""Phase 0 Automated Numerical Parity Verification against reference Python Nengo.

Compares Rust `doom_spaun_rs` directly against `nengo` on:
  1. `nengo.LIF` sub-timestep spike interpolation (voltage, refractory_time, spike counts)
  2. `nengo.Lowpass` ZOH synapse discretization
  3. `nengo.networks.circularconvolution.circconv` (binding & unbinding)
  4. `nengo.solvers.LstsqL2` + `Cholesky` decoder solves
  5. `nengo.PES` + `nengo.Voja` online plasticity rules
"""

from __future__ import annotations

import argparse
import sys
import numpy as np


def run_parity_suite() -> bool:
    import nengo
    from nengo.networks.circularconvolution import circconv as nengo_circconv
    from nengo.solvers import LstsqL2
    from doom_spaun import doom_spaun_rs as rs

    rng = np.random.default_rng(2026)
    all_ok = True

    print("=== Phase 0: Rust `doom_spaun_rs` vs Reference Python `nengo` Parity ===")

    # ------------------------------------------------------------------
    # 1. LIF sub-timestep spike interpolation parity
    # ------------------------------------------------------------------
    dt = 0.001
    tau_rc = 0.02
    tau_ref = 0.002
    n = 128
    j_in = rng.uniform(-0.5, 6.0, size=n).astype(np.float32)
    v0 = rng.uniform(0.0, 1.0, size=n).astype(np.float32)
    steps = 200

    lif = nengo.LIF(tau_rc=tau_rc, tau_ref=tau_ref, min_voltage=0.0, amplitude=1.0)
    nv = v0.astype(np.float64).copy()
    nr = np.zeros(n, dtype=np.float64)
    nout = np.zeros(n, dtype=np.float64)
    n_counts = np.zeros(n, dtype=np.float64)
    j64 = j_in.astype(np.float64)
    for _ in range(steps):
        lif.step(dt, j64, nout, nv, nr)
        n_counts += (nout > 0).astype(np.float64)

    rv, rr, r_counts = rs.parity_lif_step(
        j_in.tolist(), v0.tolist(), steps, dt, tau_rc, tau_ref
    )
    rv = np.asarray(rv, dtype=np.float64)
    rr = np.asarray(rr, dtype=np.float64)
    r_counts = np.asarray(r_counts, dtype=np.float64)

    spike_diff = np.max(np.abs(n_counts - r_counts))
    v_diff = np.max(np.abs(nv - rv))
    r_diff = np.max(np.abs(np.maximum(nr, 0.0) - np.maximum(rr, 0.0)))
    ok1 = spike_diff <= 1.0 and v_diff < 5e-3  # f32 vs f64 over 200 steps
    # Also test single-step exact precision (< 1e-5)
    nv1 = v0.astype(np.float64).copy()
    nr1 = np.zeros(n, dtype=np.float64)
    nout1 = np.zeros(n, dtype=np.float64)
    lif.step(dt, j64, nout1, nv1, nr1)
    rv1, rr1, rc1 = rs.parity_lif_step(j_in.tolist(), v0.tolist(), 1, dt, tau_rc, tau_ref)
    v1_err = float(np.max(np.abs(nv1 - np.asarray(rv1))))
    r1_err = float(np.max(np.abs(np.maximum(nr1, 0.0) - np.maximum(np.asarray(rr1), 0.0))))
    ok1 = ok1 and v1_err < 1e-5 and r1_err < 1e-5
    all_ok &= ok1
    print(
        f"  [1] LIF (1-step v_err={v1_err:.2e}, r_err={r1_err:.2e} | "
        f"200-step max spike diff={spike_diff:.0f}) -> {'PASS' if ok1 else 'FAIL'}"
    )

    # ------------------------------------------------------------------
    # 2. Lowpass ZOH synapse parity
    # ------------------------------------------------------------------
    tau = 0.015
    sig = rng.standard_normal(300).astype(np.float32)
    lp = nengo.Lowpass(tau)
    n_lp = lp.filt(sig.astype(np.float64).reshape(-1, 1), dt=dt, y0=0.0).ravel()
    r_lp = np.asarray(rs.parity_lowpass(sig.tolist(), tau, dt), dtype=np.float64)
    lp_err = float(np.max(np.abs(n_lp - r_lp)))
    ok2 = lp_err < 1e-5
    all_ok &= ok2
    print(f"  [2] Lowpass(tau={tau}) max abs diff = {lp_err:.2e} -> {'PASS' if ok2 else 'FAIL'}")

    # ------------------------------------------------------------------
    # 3. Circular Convolution parity (bind & unbind)
    # ------------------------------------------------------------------
    dim = 1024
    a = rng.standard_normal(dim).astype(np.float32) / np.sqrt(dim)
    b = rng.standard_normal(dim).astype(np.float32) / np.sqrt(dim)
    cc_errs = []
    for ia, ib in [(False, False), (False, True), (True, False)]:
        n_cc = nengo_circconv(a.astype(np.float64), b.astype(np.float64), invert_a=ia, invert_b=ib)
        r_cc = np.asarray(rs.parity_circconv(a.tolist(), b.tolist(), ia, ib), dtype=np.float64)
        cc_errs.append(float(np.max(np.abs(n_cc - r_cc))))
    cc_err = max(cc_errs)
    ok3 = cc_err < 1e-5
    all_ok &= ok3
    print(f"  [3] CircularConvolution (D={dim}) max diff = {cc_err:.2e} -> {'PASS' if ok3 else 'FAIL'}")

    # ------------------------------------------------------------------
    # 4. LstsqL2 + Cholesky decoder solver parity
    # ------------------------------------------------------------------
    m, n_neur = 128, 64
    xs = np.linspace(-1.0, 1.0, m).reshape(-1, 1)
    max_rates = rng.uniform(200.0, 400.0, size=n_neur)
    intercepts = rng.uniform(-0.9, 0.9, size=n_neur)
    gain, bias = lif.gain_bias(max_rates, intercepts)
    enc = rng.choice([-1.0, 1.0], size=(n_neur, 1))
    A = lif.rates(xs @ enc.T, gain, bias).astype(np.float32)
    Y = (xs**2).astype(np.float32)

    n_dec, _ = LstsqL2(reg=0.1)(A.astype(np.float64), Y.astype(np.float64))
    r_dec = np.asarray(
        rs.parity_cholesky_solve(A.ravel().tolist(), Y.ravel().tolist(), m, n_neur, 1, 0.1),
        dtype=np.float64,
    ).reshape(n_neur, 1)
    sol_err = float(np.max(np.abs(n_dec - r_dec)))
    ok4 = sol_err < 1e-4
    all_ok &= ok4
    print(f"  [4] LstsqL2 Cholesky solver max diff = {sol_err:.2e} -> {'PASS' if ok4 else 'FAIL'}")

    # ------------------------------------------------------------------
    # 5. PES + Voja online learning parity against direct Nengo equations
    # ------------------------------------------------------------------
    n_p = 40
    max_rates_p = rng.uniform(200.0, 350.0, size=n_p)
    intercepts_p = rng.uniform(-0.5, 0.5, size=n_p)
    gain_p, bias_p = lif.gain_bias(max_rates_p, intercepts_p)
    angles = rng.uniform(0.0, 2.0 * np.pi, size=n_p)
    enc_unit = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    scaled_enc_p = (enc_unit * gain_p[:, None]).astype(np.float32)
    dec_p = np.zeros((n_p, 2), dtype=np.float32)
    v0_p = rng.uniform(0.0, 1.0, size=n_p).astype(np.float32)
    x_in_p = np.array([0.6, -0.5], dtype=np.float32)
    err_p = np.array([0.3, -0.4], dtype=np.float32)
    pes_lr = 5e-4
    voja_lr = 3e-3
    pre_tau = 0.005
    n_steps = 50

    # Reference Nengo step-by-step execution
    ref_v = v0_p.astype(np.float64).copy()
    ref_r = np.zeros(n_p, dtype=np.float64)
    ref_out = np.zeros(n_p, dtype=np.float64)
    ref_pf = np.zeros(n_p, dtype=np.float64)
    ref_enc = scaled_enc_p.astype(np.float64).copy()
    ref_dec = dec_p.astype(np.float64).copy()
    a_lp = np.exp(-dt / pre_tau)
    b_lp = 1.0 - a_lp
    alpha_pes = -pes_lr * dt / n_p
    alpha_voja = voja_lr * dt

    for _ in range(n_steps):
        J = bias_p + ref_enc @ x_in_p.astype(np.float64)
        lif.step(dt, J, ref_out, ref_v, ref_r)
        ref_pf = a_lp * ref_pf + b_lp * ref_out
        ref_dec += alpha_pes * np.outer(ref_pf, err_p.astype(np.float64))
        ref_enc += alpha_voja * (
            gain_p[:, None] * np.outer(ref_pf, x_in_p.astype(np.float64))
            - ref_pf[:, None] * ref_enc
        )

    r_dec_out, r_enc_out, _ = rs.parity_pes_and_voja(
        bias_p.astype(np.float32).tolist(),
        scaled_enc_p.ravel().tolist(),
        dec_p.ravel().tolist(),
        gain_p.astype(np.float32).tolist(),
        v0_p.tolist(),
        x_in_p.tolist(),
        err_p.tolist(),
        pes_lr,
        voja_lr,
        pre_tau,
        n_steps,
        dt,
    )
    r_dec_arr = np.asarray(r_dec_out, dtype=np.float64).reshape(n_p, 2)
    r_enc_arr = np.asarray(r_enc_out, dtype=np.float64).reshape(n_p, 2)
    pes_err = float(np.max(np.abs(ref_dec - r_dec_arr)))
    voja_err = float(np.max(np.abs(ref_enc - r_enc_arr)))
    ok5 = pes_err < 1e-4 and voja_err < 1e-3
    all_ok &= ok5
    print(
        f"  [5] In-place PES & Voja (50 steps: pes_err={pes_err:.2e}, voja_err={voja_err:.2e}) "
        f"-> {'PASS' if ok5 else 'FAIL'}"
    )

    print(f"\nOVERALL NENGO PARITY: {'PASS' if all_ok else 'FAIL'}")
    return all_ok


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify numerical parity against Python Nengo")
    parser.parse_args()
    ok = run_parity_suite()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

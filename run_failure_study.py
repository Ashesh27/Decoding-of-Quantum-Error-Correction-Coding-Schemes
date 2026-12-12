"""Cached paired-seed experimental runner for the DC 3.3 failure-taxonomy study."""

from __future__ import annotations

import csv
import os
import time
import numpy as np
import torch

import qec_diagnostics as qd

KIT_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(KIT_DIR, "cache_failure_study")
os.makedirs(CACHE_DIR, exist_ok=True)

SCHEMA_VERSION = "dc33_v2"
TEST_SEED = 2026
TRAIN_SEED = 101
JITTER_SEED = 777


def xz_to_pauli(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Convert binary (x, z) arrays to Pauli labels (0:I, 1:X, 2:Y, 3:Z)."""
    xu = (np.asarray(x, dtype=np.uint8) & 1)
    zu = (np.asarray(z, dtype=np.uint8) & 1)
    return np.where((xu == 1) & (zu == 1), np.uint8(2), (xu + 3 * zu).astype(np.uint8))


def make_jit8_log_mu(log_base: np.ndarray, n: int, seed: int = JITTER_SEED) -> tuple[np.ndarray, np.ndarray]:
    """Build 8-lane LLR jitter ensemble (lane 0 exact nominal + 7 pre-seeded Gaussian jitter lanes)."""
    sigmas = [0.0, 0.15, 0.15, 0.15, 0.25, 0.25, 0.25, 0.25]
    rng = np.random.default_rng(int(seed))
    out = np.empty((8, n, 4), dtype=np.float64)
    for m, sig in enumerate(sigmas):
        lm = np.broadcast_to(log_base, (n, 4)).copy()
        if sig > 0.0:
            lm[:, 1:] += rng.normal(0.0, sig, size=(n, 3))
        out[m] = lm
    return np.zeros(8, dtype=np.float64), out


def make_jit8_llr_bin(p_z: float, n: int, seed: int = JITTER_SEED) -> np.ndarray:
    """Build 8-lane binary LLR jitter ensemble matched in sigma scale."""
    llr0 = float(np.log((1.0 - p_z) / p_z))
    sigmas = [0.0, 0.15, 0.15, 0.15, 0.25, 0.25, 0.25, 0.25]
    rng = np.random.default_rng(int(seed))
    out = np.empty((8, n), dtype=np.float64)
    for m, sig in enumerate(sigmas):
        vec = np.full(n, llr0, dtype=np.float64)
        if sig > 0.0:
            vec += rng.normal(0.0, sig * np.sqrt(2.0), size=n)
        out[m] = vec
    return out


TAX_KEYS = (
    "S_exact",
    "S_degen",
    "NC_osc",
    "NC_drift",
    "NC_untraced",
    "WC1_search",
    "WC2_wall",
)


def _summarize_shot_outcomes(
    tax: dict[str, np.ndarray], rounds: np.ndarray, div_rate: float | None = None
) -> tuple[dict, np.ndarray]:
    n_shots = len(rounds)
    counts = {k: int(tax[k].sum()) for k in TAX_KEYS}
    ler_mask = ~(tax["S_exact"] | tax["S_degen"])
    n_fail = int(ler_mask.sum())
    lo, hi = qd.clopper_pearson_ci(n_fail, n_shots)
    tax_code = np.zeros(n_shots, dtype=np.uint8)
    for idx, k in enumerate(TAX_KEYS):
        tax_code[tax[k]] = idx
    summary = {
        "n_shots": n_shots,
        "n_fail": n_fail,
        "ler": n_fail / n_shots,
        "ci_lo": lo,
        "ci_hi": hi,
        "med_rounds": float(np.median(rounds)),
        "p95_rounds": float(np.percentile(rounds, 95)),
        "max_rounds": int(rounds.max()),
        "div_rate": np.nan if div_rate is None else float(div_rate),
        **{f"cnt_{k}": counts[k] for k in TAX_KEYS},
        **{f"frac_{k}": counts[k] / n_shots for k in TAX_KEYS},
    }
    return summary, tax_code


def _cached_npz_path(tag: str, cfg: dict) -> str:
    h = qd.cache_key_hash({"schema": SCHEMA_VERSION, **cfg})
    return os.path.join(CACHE_DIR, f"{tag}_{h}.npz")


def _pairwise_holm_rows(
    exp_label: str, code_name: str, noise_val: float, pairs_spec: list[tuple[str, str]], fail_map: dict[str, np.ndarray]
) -> list[dict]:
    """Compute exact two-sided McNemar + Holm adjusted p-values for explicit decoder comparisons."""
    disc = []
    for dec_a, dec_b in pairs_spec:
        fa, fb = fail_map[dec_a], fail_map[dec_b]
        # n01 = A fails & B passes (favoring B); n10 = A passes & B fails
        disc.append((int((fa & (~fb)).sum()), int(((~fa) & fb).sum())))
    p_raw, p_holm = qd.paired_mcnemar_holm(disc)
    out = []
    for (dec_a, dec_b), (n01, n10), pr_v, ph_v in zip(pairs_spec, disc, p_raw, p_holm):
        out.append({
            "exp": exp_label,
            "code": code_name,
            "noise": noise_val,
            "dec_a": dec_a,
            "dec_b": dec_b,
            "fail_a": int(fail_map[dec_a].sum()),
            "fail_b": int(fail_map[dec_b].sum()),
            "b_rescued_a": n01,
            "b_regressed_vs_a": n10,
            "p_raw": float(pr_v),
            "p_holm": float(ph_v),
        })
    return out


def run_exp_a_and_b_depolarizing() -> list[dict]:
    """Run paired Exp A (Failure Taxonomy) and Exp B (AutDEC Equivariance) on C_Gross and C_QD4."""
    codes = qd.build_benchmark_codes()
    configs = [
        ("C_Gross", 0.04, 10000),
        ("C_Gross", 0.06, 10000),
        ("C_QD4", 0.03, 4000),
        ("C_QD4", 0.05, 4000),
    ]
    rows_a: list[dict] = []
    rows_b: list[dict] = []
    pairwise_rows: list[dict] = []

    for code_name, eps, n_shots in configs:
        hx, hz = codes[code_name]
        rs_x, rs_z = qd.RowSpace(hx), qd.RowSpace(hz)
        eng = qd.BP4Engine(hx, hz)
        n = hx.shape[1]
        c_hash = qd.matrix_hash(hx, hz)
        pr = qd.make_pauli_prior(eps, bias_eta=0.5)
        log_mu = np.log(pr)
        neg_log_pr = -log_mu
        p_marg = 2.0 * eps / 3.0

        rng = np.random.default_rng(TEST_SEED)
        q_true = qd.sample_pauli_batch(rng, n_shots, n, eps, bias_eta=0.5)
        sx, sz = eng.syndromes_batch(q_true)

        if code_name == "C_Gross":
            auts_nat = qd.build_bb_automorphisms(12, 6, hx, hz)[:8]
        else:
            auts_nat = qd.build_qd_automorphisms(4, 16, 6, 6, hx, hz)[:8]

        def eval_cached(exp_name: str, dec_name: str, dec_params: dict, fn):
            cfg = dict(exp=exp_name, code=code_name, c_hash=c_hash, eps=eps,
                       n_shots=n_shots, seed=TEST_SEED, dec=dec_name, params=dec_params)
            fpath = _cached_npz_path(f"{exp_name}_{code_name}_{dec_name}", cfg)
            if os.path.exists(fpath):
                z = np.load(fpath)
                return z["tax_code"], z["rounds"], z["ler_fail"], float(z["div_rate"])
            t0 = time.perf_counter()
            qh, conv, rnds, osc, div_r = fn()
            tax = qd.classify_shots(q_true, qh, conv, osc, rs_x, rs_z, neg_log_pr)
            summ, tax_code = _summarize_shot_outcomes(tax, rnds, div_rate=div_r)
            ler_fail = ~(tax["S_exact"] | tax["S_degen"])
            np.savez_compressed(
                fpath,
                tax_code=tax_code,
                rounds=rnds.astype(np.int32),
                ler_fail=ler_fail,
                div_rate=np.float64(np.nan if div_r is None else div_r),
            )
            nc_tot = summ["cnt_NC_osc"] + summ["cnt_NC_drift"] + summ["cnt_NC_untraced"]
            print(f"[{exp_name}] {code_name} eps={eps:.3f} {dec_name:<26s}: "
                  f"LER={summ['ler']:.4e} (fail={summ['n_fail']}/{n_shots}, "
                  f"NC={nc_tot}[osc={summ['cnt_NC_osc']},dr={summ['cnt_NC_drift']},un={summ['cnt_NC_untraced']}], "
                  f"WC1={summ['cnt_WC1_search']}, WC2={summ['cnt_WC2_wall']}) in {time.perf_counter()-t0:.1f}s")
            return tax_code, rnds, ler_fail, (np.nan if div_r is None else float(div_r))

        lm1 = np.broadcast_to(log_mu, (1, n, 4)).copy()
        damps8, lm8 = make_jit8_log_mu(log_mu, n, JITTER_SEED)

        exp_a_specs = [
            ("FloodBP4_T50", {"M": 1, "T": 50, "sched": "flood"},
             lambda: (*eng.decode_batch(sx, sz, lm1, 0.0, 50, "flooding", log_mu)[:4], None)),
            ("LayeredBP4_T50", {"M": 1, "T": 50, "sched": "layered"},
             lambda: (*eng.decode_batch(sx, sz, lm1, 0.0, 50, "layered", log_mu)[:4], None)),
            ("FloodBP4_T400", {"M": 1, "T": 400, "sched": "flood"},
             lambda: (*eng.decode_batch(sx, sz, lm1, 0.0, 400, "flooding", log_mu)[:4], None)),
            ("Jit8_Flood_T50", {"M": 8, "T": 50, "jit_seed": JITTER_SEED, "sched": "flood"},
             lambda: (*eng.decode_batch(sx, sz, lm8, damps8, 50, "flooding", log_mu)[:4], None)),
            ("IndepBin_Relay_M8", {"M": 8, "pre": 50, "sets": 8, "it": 35, "gamma0": 0.1, "p_marg": p_marg, "z_seed": 42, "x_seed": 43},
             lambda: _run_indep_bin_relay(hx, hz, sx, sz, p_marg)),
            ("IndepBin_BPOSD_CS7", {"T": 50, "bp": "product_sum", "sched": "parallel", "osd": "OSD_CS", "order": 7, "p_marg": p_marg},
             lambda: _run_indep_bin_bposd(hx, hz, sx, sz, p_marg)),
        ]
        for d_name, d_pars, fn in exp_a_specs:
            tc, rnds, lf, _ = eval_cached("ExpA", d_name, d_pars, fn)
            tax_rec = {k: (tc == i) for i, k in enumerate(TAX_KEYS)}
            summ, _ = _summarize_shot_outcomes(tax_rec, rnds, None)
            rows_a.append({"code": code_name, "eps": eps, "decoder": d_name, **summ})

        exp_b_specs = [
            ("FloodBP4_T50", {"M": 1, "T": 50},
             lambda: (*eng.decode_batch(sx, sz, lm1, 0.0, 50, "flooding", log_mu)[:4], 0.0)),
            ("AutDEC_Flood_M8", {"M": 8, "T": 50, "auts": "nat8"},
             lambda: _strip_nll_aut(qd.run_autdec_bp4(eng, sx, sz, auts_nat, log_mu, log_mu, 50, "flooding", 0.0))),
            ("LayeredBP4_T50", {"M": 1, "T": 50},
             lambda: (*eng.decode_batch(sx, sz, lm1, 0.0, 50, "layered", log_mu)[:4], 0.0)),
            ("AutDEC_Layered_Nat_M8", {"M": 8, "T": 50, "auts": "nat8"},
             lambda: _strip_nll_aut(qd.run_autdec_bp4(eng, sx, sz, auts_nat, log_mu, log_mu, 50, "layered", 0.0))),
            ("Jit8_Layered_M8", {"M": 8, "T": 50, "jit_seed": JITTER_SEED},
             lambda: _run_jit8_with_div(eng, sx, sz, lm8, damps8, 50, "layered", log_mu)),
        ]
        if code_name == "C_QD4":
            c_stride = np.array([(37 * k) % 96 for k in range(96)], dtype=np.int32)
            hx_s, hz_s, auts_s = qd.apply_check_schedule(hx, hz, auts_nat, c_stride, c_stride)
            eng_s = qd.BP4Engine(hx_s, hz_s)
            exp_b_specs.append((
                "AutDEC_Layered_Strided_M8", {"M": 8, "T": 50, "stride": 37},
                lambda eng_s=eng_s, c_s=c_stride, auts_s=auts_s: _strip_nll_aut(
                    qd.run_autdec_bp4(eng_s, sx[:, c_s], sz[:, c_s], auts_s, log_mu, log_mu, 50, "layered", 0.0)
                ),
            ))

        b_res = {}
        for d_name, d_pars, fn in exp_b_specs:
            tc, rnds, lf, div_r = eval_cached("ExpB", d_name, d_pars, fn)
            b_res[d_name] = (tc, rnds, lf, div_r)
            if d_name == "AutDEC_Flood_M8":
                assert div_r <= 1e-3, f"Flooding automorphism exceeded IEEE float64 ULP floor: {div_r}"

        b_fails = {k: v[2] for k, v in b_res.items()}
        # Family 1 inside ExpB table: M=8 layered vs M=1 LayeredBP4_T50
        comp_names = [n_c for n_c in ("AutDEC_Layered_Nat_M8", "AutDEC_Layered_Strided_M8", "Jit8_Layered_M8") if n_c in b_res]
        disc_pairs = [
            (int((b_fails["LayeredBP4_T50"] & (~b_fails[c])).sum()), int(((~b_fails["LayeredBP4_T50"]) & b_fails[c]).sum()))
            for c in comp_names
        ]
        p_raw, p_holm = qd.paired_mcnemar_holm(disc_pairs)
        p_map = {c: (float(pr_i), float(ph_i), disc_pairs[idx]) for idx, (c, pr_i, ph_i) in enumerate(zip(comp_names, p_raw, p_holm))}

        for d_name, (tc, rnds, lf, div_r) in b_res.items():
            tax_rec = {k: (tc == i) for i, k in enumerate(TAX_KEYS)}
            summ, _ = _summarize_shot_outcomes(tax_rec, rnds, div_r)
            pr_val, ph_val, disc = p_map.get(d_name, (np.nan, np.nan, (0, 0)))
            rows_b.append({
                "code": code_name, "eps": eps, "decoder": d_name,
                "mcnemar_rescued": disc[0], "mcnemar_regressed": disc[1],
                "p_raw_vs_layered1": pr_val, "p_holm_vs_layered1": ph_val,
                **summ,
            })

        # Explicit cross-ensemble Holm family including AutDEC vs Jit8 directly
        b_cross_specs = [("LayeredBP4_T50", c) for c in comp_names]
        if code_name == "C_QD4":
            b_cross_specs.append(("Jit8_Layered_M8", "AutDEC_Layered_Strided_M8"))
        else:
            b_cross_specs.append(("Jit8_Layered_M8", "AutDEC_Layered_Nat_M8"))
        pairwise_rows.extend(_pairwise_holm_rows("ExpB", code_name, eps, b_cross_specs, b_fails))

    _write_csv(os.path.join(CACHE_DIR, "expA_taxonomy.csv"), rows_a)
    _write_csv(os.path.join(CACHE_DIR, "expB_autdec.csv"), rows_b)
    return pairwise_rows


def _strip_nll_aut(tup):
    q_best, conv, rounds, osc, _, div_rate, _ = tup
    return q_best, conv, rounds, osc, div_rate


def _run_jit8_with_div(eng, sx, sz, lm8, damps8, T, sched, log_mu):
    q_b, conv, rnds, osc, _, _, all_q = eng.decode_batch(sx, sz, lm8, damps8, T, sched, log_mu)
    div_r = float(np.any(all_q != all_q[:, 0:1, :], axis=(1, 2)).mean())
    return q_b, conv, rnds, osc, div_r


def _run_indep_bin_relay(hx, hz, sx, sz, p_marg):
    zr, cz, rz = qd.decode_pure_z_relay_batch(hx, sx, p_marg, pre_iter=50, num_sets=8, set_max_iter=35, gamma0=0.1, seed=42)
    xr, cx, rx = qd.decode_pure_z_relay_batch(hz, sz, p_marg, pre_iter=50, num_sets=8, set_max_iter=35, gamma0=0.1, seed=43)
    return xz_to_pauli(xr, zr), (cx & cz), np.maximum(rx, rz), None, None


def _run_indep_bin_bposd(hx, hz, sx, sz, p_marg):
    zb, cz, rz = qd.decode_pure_z_bposd_batch(hx, sx, p_marg, max_iter=50, osd_method="OSD_CS", osd_order=7)
    xb, cx, rx = qd.decode_pure_z_bposd_batch(hz, sz, p_marg, max_iter=50, osd_method="OSD_CS", osd_order=7)
    return xz_to_pauli(xb, zb), (cx & cz), np.maximum(rx, rz), None, None


def run_exp_c_pure_z_asced() -> list[dict]:
    """Run paired Exp C (pure-Z affine-subcode branching Delta=3 + Rescue Matrix + Relay/BP-OSD)."""
    codes = qd.build_benchmark_codes()
    configs = [
        ("C_Gross", 0.03, 12000),
        ("C_Gross", 0.04, 12000),
        ("C_Gross", 0.05, 12000),
        ("C_QD4", 0.015, 4000),
        ("C_QD4", 0.025, 4000),
        ("C_QD4", 0.035, 4000),
    ]
    rows_c: list[dict] = []
    rows_rescue: list[dict] = []
    pairwise_rows: list[dict] = []

    for code_name, p_z, n_shots in configs:
        hx, hz = codes[code_name]
        rs_x, rs_z = qd.RowSpace(hx), qd.RowSpace(hz)
        c_hash = qd.matrix_hash(hx, hz)
        n = hx.shape[1]

        rng = np.random.default_rng(TEST_SEED)
        z_true = qd.sample_pure_z_batch(rng, n_shots, n, p_z)
        sx = ((z_true.astype(np.int32) @ hx.T.astype(np.int32)) & 1).astype(np.uint8)
        q_true = (3 * z_true).astype(np.uint8)
        neg_log_bin = np.array([-np.log(1.0 - p_z), 1e9, 1e9, -np.log(p_z)], dtype=np.float64)

        bp2 = qd.BinaryBPEngine(hx)
        llr0 = np.full((1, n), np.log((1.0 - p_z) / p_z), dtype=np.float64)
        llr_jit8 = make_jit8_llr_bin(p_z, n, JITTER_SEED)
        A_rand = qd.build_asced_rows(hx, delta=3, mode="random_sparse", seed=7, H_stab=hz)
        A_cyc = qd.build_asced_rows(hx, delta=3, mode="cycle_targeted", seed=7, H_stab=hz)
        c4_rand = qd.count_4cycles_bin(np.vstack([hx, A_rand]))
        c4_cyc = qd.count_4cycles_bin(np.vstack([hx, A_cyc]))

        def eval_z(dec_name: str, dec_params: dict, fn):
            cfg = dict(exp="ExpC", code=code_name, c_hash=c_hash, p_z=p_z,
                       n_shots=n_shots, seed=TEST_SEED, dec=dec_name, params=dec_params)
            fpath = _cached_npz_path(f"ExpC_{code_name}_{dec_name}", cfg)
            if os.path.exists(fpath):
                z = np.load(fpath)
                return z["tax_code"], z["rounds"], z["ler_fail"]
            t0 = time.perf_counter()
            zh, conv, rnds, osc = fn()
            qh = (3 * zh).astype(np.uint8)
            tax = qd.classify_shots(q_true, qh, conv, osc, rs_x, rs_z, neg_log_bin)
            summ, tax_code = _summarize_shot_outcomes(tax, rnds)
            ler_fail = ~(tax["S_exact"] | tax["S_degen"])
            np.savez_compressed(fpath, tax_code=tax_code, rounds=rnds.astype(np.int32), ler_fail=ler_fail)
            nc_tot = summ["cnt_NC_osc"] + summ["cnt_NC_drift"] + summ["cnt_NC_untraced"]
            print(f"[ExpC] {code_name} pZ={p_z:.3f} {dec_name:<24s}: LER={summ['ler']:.4e} "
                  f"(fail={summ['n_fail']}/{n_shots}, NC={nc_tot}, WC1={summ['cnt_WC1_search']}, "
                  f"WC2={summ['cnt_WC2_wall']}) in {time.perf_counter()-t0:.1f}s")
            return tax_code, rnds, ler_fail

        specs = [
            ("BP2_Flood_T50", {"T": 50, "sched": "flood", "damp": 0.0},
             lambda: bp2.decode_batch(sx, llr0, 0.0, 50, "flooding")),
            ("BP2_Flood_T400", {"T": 400, "sched": "flood", "damp": 0.0},
             lambda: bp2.decode_batch(sx, llr0, 0.0, 400, "flooding")),
            ("BP2_Jit8_T50", {"M": 8, "T": 50, "jit": JITTER_SEED, "sched": "flood", "damp": 0.0},
             lambda: bp2.decode_batch(sx, llr_jit8, 0.0, 50, "flooding")),
            ("aSCED_Random_M8_T50", {"delta": 3, "mode": "random_sparse", "c4": c4_rand, "T": 50, "sched": "flood", "damp": 0.0, "seed": 7},
             lambda: qd.decode_pure_z_asced(hx, sx, p_z, A_rand, 50, "flooding", 0.0, return_osc=True)),
            ("aSCED_Cycle_M8_T50", {"delta": 3, "mode": "cycle_avoiding_greedy", "c4": c4_cyc, "T": 50, "sched": "flood", "damp": 0.0, "seed": 7},
             lambda: qd.decode_pure_z_asced(hx, sx, p_z, A_cyc, 50, "flooding", 0.0, return_osc=True)),
            ("Relay_M8_Pre50", {"pre": 50, "sets": 8, "it": 35, "gamma0": 0.1, "seed": 42},
             lambda: (*qd.decode_pure_z_relay_batch(hx, sx, p_z, pre_iter=50, num_sets=8, set_max_iter=35, gamma0=0.1, seed=42), None)),
            ("Relay_Default", {"pre": 80, "sets": 300, "it": 60, "gamma0": 0.1, "seed": 42},
             lambda: (*qd.decode_pure_z_relay_batch(hx, sx, p_z, pre_iter=80, num_sets=300, set_max_iter=60, gamma0=0.1, seed=42), None)),
            ("BPOSD_CS7_T50", {"T": 50, "bp": "product_sum", "sched": "parallel", "osd": "OSD_CS", "order": 7},
             lambda: (*qd.decode_pure_z_bposd_batch(hx, sx, p_z, max_iter=50, osd_method="OSD_CS", osd_order=7), None)),
        ]

        res = {d_name: eval_z(d_name, d_pars, fn) for d_name, d_pars, fn in specs}
        base_tc, _, base_lf = res["BP2_Flood_T50"]
        comp_names = [n_c for n_c, _, _ in specs if n_c != "BP2_Flood_T50"]
        disc = [(int((base_lf & (~res[c][2])).sum()), int(((~base_lf) & res[c][2]).sum())) for c in comp_names]
        p_raw, p_holm = qd.paired_mcnemar_holm(disc)
        p_map = {c: (float(pr_i), float(ph_i), disc[i]) for i, (c, pr_i, ph_i) in enumerate(zip(comp_names, p_raw, p_holm))}

        for d_name, (tc, rnds, lf) in res.items():
            tax_rec = {k: (tc == i) for i, k in enumerate(TAX_KEYS)}
            summ, _ = _summarize_shot_outcomes(tax_rec, rnds)
            pr_val, ph_val, d_pair = p_map.get(d_name, (np.nan, np.nan, (0, 0)))
            rows_c.append({
                "code": code_name, "p_z": p_z, "decoder": d_name,
                "bin4cyc_aug": c4_cyc if "Cycle" in d_name else (c4_rand if "Random" in d_name else 0),
                "mcnemar_rescued": d_pair[0], "mcnemar_regressed": d_pair[1],
                "p_raw_vs_bp2_50": pr_val, "p_holm_vs_bp2_50": ph_val,
                **summ,
            })

        c_fails = {k: v[2] for k, v in res.items()}
        c_cross_specs = [
            ("aSCED_Random_M8_T50", "aSCED_Cycle_M8_T50"),
            ("BP2_Jit8_T50", "aSCED_Cycle_M8_T50"),
            ("BP2_Jit8_T50", "Relay_Default"),
            ("BPOSD_CS7_T50", "Relay_Default"),
        ]
        pairwise_rows.extend(_pairwise_holm_rows("ExpC", code_name, p_z, c_cross_specs, c_fails))

        for target_dec in ("BP2_Flood_T400", "BP2_Jit8_T50", "aSCED_Cycle_M8_T50", "Relay_M8_Pre50", "BPOSD_CS7_T50"):
            tgt_lf = res[target_dec][2]
            for b_idx, b_name in enumerate(TAX_KEYS):
                if b_name in ("S_exact", "S_degen"):
                    continue
                mask = (base_tc == b_idx)
                cnt = int(mask.sum())
                rescued = int((mask & (~tgt_lf)).sum())
                rows_rescue.append({
                    "code": code_name, "p_z": p_z, "decoder": target_dec,
                    "bp2_failure_class": b_name, "base_count": cnt,
                    "rescued_count": rescued,
                    "rescue_rate": (rescued / cnt) if cnt > 0 else np.nan,
                    "regressions_from_base_pass": int(((~base_lf) & tgt_lf).sum()),
                })

    _write_csv(os.path.join(CACHE_DIR, "expC_asced_purez.csv"), rows_c)
    _write_csv(os.path.join(CACHE_DIR, "expC_rescue_matrix.csv"), rows_rescue)
    return pairwise_rows


def run_exp_d_neural_bp() -> list[dict]:
    """Train compact NeuralBPEnsemble on train_seed=101 and evaluate paired on test_seed=2026."""
    assert TRAIN_SEED != TEST_SEED
    codes = qd.build_benchmark_codes()
    hx, hz = codes["C_Gross"]
    lx, _ = qd.build_css_logicals(hx, hz)
    rs_x, rs_z = qd.RowSpace(hx), qd.RowSpace(hz)
    c_hash = qd.matrix_hash(hx, hz)
    n = hx.shape[1]

    ckpt_cfg = dict(
        schema=SCHEMA_VERSION, c_hash=c_hash, p_z_train=0.045, heads=8, iters=25, gamma_dim=24,
        train_seed=TRAIN_SEED, steps=100, batch_size=64, lr=0.035, lam_synd=1.0, tau=0.05,
    )
    ckpt_hash = qd.cache_key_hash(ckpt_cfg)
    ckpt_path = os.path.join(CACHE_DIR, f"expD_neural_ckpt_{ckpt_hash}.pt")
    params_path = os.path.join(CACHE_DIR, f"expD_learned_params_{ckpt_hash}.npz")

    mdl_init = qd.NeuralBPEnsemble(hx, num_heads=8, num_iters=25, seed=TRAIN_SEED)
    if os.path.exists(ckpt_path) and os.path.exists(params_path):
        mdl_trained = qd.NeuralBPEnsemble(hx, num_heads=8, num_iters=25, seed=TRAIN_SEED)
        mdl_trained.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    else:
        t0 = time.perf_counter()
        mdl_trained, losses = qd.train_neural_bp_ensemble(
            hx, lx, p_z_train=0.045, num_heads=8, num_iters=25,
            train_seed=TRAIN_SEED, steps=100, batch_size=64, lr=0.035, lam_synd=1.0, tau=0.05,
        )
        print(f"[ExpD] Trained NeuralBPEnsemble (M=8, T=25, 392 active params, 100 steps) in "
              f"{time.perf_counter()-t0:.1f}s (loss {losses[0]:.4f} -> {losses[-1]:.4f})")
        torch.save(mdl_trained.state_dict(), ckpt_path)
        a_init, g_init = mdl_init.alphas_gammas()
        a_trn, g_trn = mdl_trained.alphas_gammas()
        np.savez_compressed(
            params_path,
            alpha_init=a_init.detach().numpy(), gamma_init=g_init.detach().numpy(),
            alpha_trained=a_trn.detach().numpy(), gamma_trained=g_trn.detach().numpy(),
            losses=np.array(losses, dtype=np.float64),
        )

    rows_d: list[dict] = []
    pairwise_rows: list[dict] = []
    bp2 = qd.BinaryBPEngine(hx)
    A_cyc = qd.build_asced_rows(hx, delta=3, mode="cycle_targeted", seed=7, H_stab=hz)
    n_shots = 12000

    for p_z in (0.03, 0.04, 0.05):
        rng = np.random.default_rng(TEST_SEED)
        z_true = qd.sample_pure_z_batch(rng, n_shots, n, p_z)
        sx = ((z_true.astype(np.int32) @ hx.T.astype(np.int32)) & 1).astype(np.uint8)
        q_true = (3 * z_true).astype(np.uint8)
        neg_log_bin = np.array([-np.log(1.0 - p_z), 1e9, 1e9, -np.log(p_z)], dtype=np.float64)
        llr0 = np.full((1, n), np.log((1.0 - p_z) / p_z), dtype=np.float64)
        llr_jit8 = make_jit8_llr_bin(p_z, n, JITTER_SEED)

        def eval_d(dec_name: str, dec_params: dict, fn):
            cfg = dict(exp="ExpD", c_hash=c_hash, p_z=p_z, n_shots=n_shots,
                       test_seed=TEST_SEED, dec=dec_name, params=dec_params)
            fpath = _cached_npz_path(f"ExpD_Gross_{dec_name}", cfg)
            if os.path.exists(fpath):
                z = np.load(fpath)
                return z["tax_code"], z["rounds"], z["ler_fail"]
            t0 = time.perf_counter()
            zh, conv, rnds, osc = fn()
            qh = (3 * zh).astype(np.uint8)
            tax = qd.classify_shots(q_true, qh, conv, osc, rs_x, rs_z, neg_log_bin)
            summ, tax_code = _summarize_shot_outcomes(tax, rnds)
            ler_fail = ~(tax["S_exact"] | tax["S_degen"])
            np.savez_compressed(fpath, tax_code=tax_code, rounds=rnds.astype(np.int32), ler_fail=ler_fail)
            print(f"[ExpD] C_Gross pZ={p_z:.3f} {dec_name:<26s}: LER={summ['ler']:.4e} "
                  f"(fail={summ['n_fail']}/{n_shots}, medR={summ['med_rounds']:.1f}, p95R={summ['p95_rounds']:.1f}) in {time.perf_counter()-t0:.1f}s")
            return tax_code, rnds, ler_fail

        specs = [
            ("BP2_Flood_T25", {"T": 25}, lambda: bp2.decode_batch(sx, llr0, 0.0, 25, "flooding")),
            ("BP2_Flood_T200", {"T": 200}, lambda: bp2.decode_batch(sx, llr0, 0.0, 200, "flooding")),
            ("BP2_Jit8_T25", {"M": 8, "T": 25, "jit": JITTER_SEED}, lambda: bp2.decode_batch(sx, llr_jit8, 0.0, 25, "flooding")),
            ("aSCED_Cycle_M8_T25", {"delta": 3, "T": 25, "mode": "cycle_avoiding_greedy"},
             lambda: qd.decode_pure_z_asced(hx, sx, p_z, A_cyc, 25, "flooding", 0.0, return_osc=True)),
            ("NeuralBP_Init_M8_T25", {"ckpt": ckpt_hash, "init_only": True},
             lambda: qd.decode_neural_bp_ensemble_batch(mdl_init, sx, p_z, batch_chunk=2048, return_osc=True)),
            ("NeuralBP_Trained_M8_T25", {"ckpt": ckpt_hash, "train_seed": TRAIN_SEED},
             lambda: qd.decode_neural_bp_ensemble_batch(mdl_trained, sx, p_z, batch_chunk=2048, return_osc=True)),
        ]
        res = {d_name: eval_d(d_name, d_pars, fn) for d_name, d_pars, fn in specs}

        trn_lf = res["NeuralBP_Trained_M8_T25"][2]
        refs = ["BP2_Flood_T25", "BP2_Flood_T200", "BP2_Jit8_T25", "aSCED_Cycle_M8_T25", "NeuralBP_Init_M8_T25"]
        disc = [(int((res[r][2] & (~trn_lf)).sum()), int(((~res[r][2]) & trn_lf).sum())) for r in refs]
        p_raw, p_holm = qd.paired_mcnemar_holm(disc)
        p_map = {r: (float(pr_i), float(ph_i), disc[i]) for i, (r, pr_i, ph_i) in enumerate(zip(refs, p_raw, p_holm))}

        for d_name, (tc, rnds, lf) in res.items():
            tax_rec = {k: (tc == i) for i, k in enumerate(TAX_KEYS)}
            summ, _ = _summarize_shot_outcomes(tax_rec, rnds)
            pr_val, ph_val, d_pair = p_map.get(d_name, (np.nan, np.nan, (0, 0)))
            rows_d.append({
                "code": "C_Gross", "p_z": p_z, "decoder": d_name,
                "mcnemar_trn_rescued_ref": d_pair[0], "mcnemar_trn_regressed_vs_ref": d_pair[1],
                "p_raw_trn_vs_decoder": pr_val, "p_holm_trn_vs_decoder": ph_val,
                "ckpt_hash": ckpt_hash, **summ,
            })

        d_fails = {k: v[2] for k, v in res.items()}
        pairwise_rows.extend(_pairwise_holm_rows("ExpD", "C_Gross", p_z, [(r, "NeuralBP_Trained_M8_T25") for r in refs], d_fails))

    _write_csv(os.path.join(CACHE_DIR, "expD_neural_bp.csv"), rows_d)
    return pairwise_rows


def _write_csv(path: str, rows: list[dict]) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    t_all = time.perf_counter()
    pw_all: list[dict] = []
    print("=== Running Exp A & Exp B (Depolarizing Failure Taxonomy & AutDEC) ===")
    pw_all.extend(run_exp_a_and_b_depolarizing())
    print("=== Running Exp C (Pure-Z aSCED Delta=3 & Rescue Matrix) ===")
    pw_all.extend(run_exp_c_pure_z_asced())
    print("=== Running Exp D (Trained Degeneracy Neural-BP Ensemble) ===")
    pw_all.extend(run_exp_d_neural_bp())
    _write_csv(os.path.join(CACHE_DIR, "exp_pairwise_holm.csv"), pw_all)
    print(f"=== All v2 experiments completed in {time.perf_counter()-t_all:.1f}s ===")

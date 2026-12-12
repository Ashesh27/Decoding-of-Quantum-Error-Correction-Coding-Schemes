"""Mechanistic QEC diagnostics, ensemble decoders, and statistical helpers."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Iterable

import ldpc
from numba import njit, prange
import numpy as np
import relay_bp
import scipy.sparse as sp
from scipy.stats import beta, binomtest
import torch
import torch.nn as nn
import torch.nn.functional as F


class GF2Ext:
    """Finite field GF(2^l) arithmetic using primitive polynomial arithmetic."""

    PRIM_POLYS = {3: 0b1011, 4: 0b10011}

    def __init__(self, l: int):
        self.l = int(l)
        if self.l not in self.PRIM_POLYS:
            raise ValueError(f"Unsupported extension degree l={self.l}; expected one of {tuple(self.PRIM_POLYS)}")
        self.q = 1 << self.l
        self.poly = self.PRIM_POLYS[self.l]
        self.mul_tbl = np.zeros((self.q, self.q), dtype=np.int32)
        for a in range(self.q):
            for b in range(self.q):
                self.mul_tbl[a, b] = self._mul_raw(a, b)
        self.alpha_pows = [1]
        for _ in range(1, self.q - 1):
            self.alpha_pows.append(int(self.mul_tbl[self.alpha_pows[-1], 2]))

    def _mul_raw(self, a: int, b: int) -> int:
        res, mask, low = 0, self.q - 1, self.poly ^ self.q
        for _ in range(self.l):
            if b & 1:
                res ^= a
            b >>= 1
            carry = a & (self.q >> 1)
            a = (a << 1) & mask
            if carry:
                a ^= low
        return res

    def mul(self, a: int, b: int) -> int:
        return int(self.mul_tbl[a, b])

    def frobenius(self, a: int) -> int:
        return int(self.mul_tbl[a, a])


def dpm(l: int, shift: int) -> np.ndarray:
    """Dyadic permutation matrix D^(shift): row r has 1 at column (r XOR shift)."""
    q = 1 << int(l)
    D = np.zeros((q, q), dtype=np.uint8)
    r = np.arange(q, dtype=np.int32)
    D[r, r ^ int(shift)] = 1
    return D


def build_affine_frobenius_qd(l: int, w_x: int, w_z: int) -> tuple[np.ndarray, np.ndarray]:
    """Construct CSS matrices HX, HZ from affine-Frobenius exponents over GF(2^l)."""
    gf = GF2Ext(l)
    q = gf.q
    if not (1 <= w_x <= q - 1 and 1 <= w_z <= q - 1):
        raise ValueError(f"Invalid weights w_x={w_x}, w_z={w_z} for q={q}")
    a_list, c_list = gf.alpha_pows[:w_x], gf.alpha_pows[:w_z]
    px = np.zeros((w_x, q), dtype=np.int32)
    pz = np.zeros((w_z, q), dtype=np.int32)
    for j in range(q):
        j2 = gf.frobenius(j)
        for u in range(w_x):
            px[u, j] = gf.mul(a_list[u], j)
        for v in range(w_z):
            pz[v, j] = gf.mul(c_list[v], j2)

    dpms = [dpm(l, s) for s in range(q)]

    def lift(P: np.ndarray) -> np.ndarray:
        w, n_blk = P.shape
        H = np.zeros((w * q, n_blk * q), dtype=np.uint8)
        for i in range(w):
            for j in range(n_blk):
                H[i * q:(i + 1) * q, j * q:(j + 1) * q] = dpms[int(P[i, j])]
        return H

    return lift(px), lift(pz)


def _cyclic_shift(size: int, exp: int) -> np.ndarray:
    M = np.zeros((size, size), dtype=np.uint8)
    for i in range(size):
        M[i, (i + exp) % size] = 1
    return M


def build_bb_code(
    l: int,
    m: int,
    a_terms: Iterable[tuple[str, int]],
    b_terms: Iterable[tuple[str, int]],
) -> tuple[np.ndarray, np.ndarray]:
    """Construct Bivariate Bicycle CSS matrices HX=[A|B], HZ=[B^T|A^T]."""
    x = np.kron(_cyclic_shift(l, 1), np.eye(m, dtype=np.uint8))
    y = np.kron(np.eye(l, dtype=np.uint8), _cyclic_shift(m, 1))

    def poly(terms: Iterable[tuple[str, int]]) -> np.ndarray:
        M = np.zeros((l * m, l * m), dtype=np.uint8)
        for kind, p in terms:
            base = x if kind == "x" else y
            M = (M + np.linalg.matrix_power(base, p)) & 1
        return M.astype(np.uint8)

    A, B = poly(a_terms), poly(b_terms)
    return np.hstack([A, B]).astype(np.uint8), np.hstack([B.T, A.T]).astype(np.uint8)


def build_benchmark_codes() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return C_Gross [[144,12,12]] and C_QD4 [[256,130,8]]."""
    return {
        "C_Gross": build_bb_code(12, 6, [("x", 3), ("y", 1), ("y", 2)], [("y", 3), ("x", 1), ("x", 2)]),
        "C_QD4": build_affine_frobenius_qd(4, 6, 6),
    }


def gf2_rref(M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Row-reduced echelon form over GF(2), returning (basis_rows, pivot_cols)."""
    M = (np.asarray(M, dtype=np.uint8) & 1).copy()
    rows, cols = M.shape
    pivots, r = [], 0
    for c in range(cols):
        if r >= rows:
            break
        nz = np.nonzero(M[r:, c])[0]
        if nz.size == 0:
            continue
        p = int(nz[0]) + r
        if p != r:
            M[[r, p]] = M[[p, r]]
        others = np.nonzero(M[:, c])[0]
        others = others[others != r]
        M[others] ^= M[r]
        pivots.append(c)
        r += 1
    return M[:r], np.array(pivots, dtype=np.int32)


def gf2_rank(M: np.ndarray) -> int:
    """Compute exact GF(2) rank of binary matrix M."""
    return int(len(gf2_rref(M)[1]))


def gf2_nullspace(M: np.ndarray) -> np.ndarray:
    """Compute exact basis of ker(M) over GF(2) with shape (n - rank(M), n)."""
    basis, pivots = gf2_rref(M)
    n = M.shape[1]
    piv_set = set(int(p) for p in pivots)
    free_cols = [c for c in range(n) if c not in piv_set]
    null_vecs = np.zeros((len(free_cols), n), dtype=np.uint8)
    for idx, f in enumerate(free_cols):
        null_vecs[idx, f] = 1
        for r_idx, p in enumerate(pivots):
            null_vecs[idx, p] = basis[r_idx, f]
    return null_vecs


def _gf2_inv(P: np.ndarray) -> np.ndarray:
    """Invert an invertible k x k binary matrix over GF(2)."""
    k = P.shape[0]
    aug = np.hstack([(np.asarray(P, dtype=np.uint8) & 1), np.eye(k, dtype=np.uint8)])
    rref, piv = gf2_rref(aug)
    if len(piv) != k or int(piv[-1]) >= k:
        raise ValueError("Matrix is singular over GF(2)")
    return rref[:, k:].astype(np.uint8)


class RowSpace:
    """O(rank) batch membership check inside rowspace(M) over GF(2)."""

    def __init__(self, M: np.ndarray):
        self.B, self.piv = gf2_rref(M)

    def reduce_batch(self, V: np.ndarray) -> np.ndarray:
        """Reduce vectors V modulo rowspace(M) so pivot coordinates vanish."""
        V = (np.asarray(V, dtype=np.uint8) & 1).copy()
        if self.B.shape[0] == 0:
            return V
        sel = V[:, self.piv].astype(np.int32)
        return (V ^ ((sel @ self.B.astype(np.int32)) & 1)).astype(np.uint8)

    def contains_batch(self, V: np.ndarray) -> np.ndarray:
        """Return boolean mask checking membership of rows of V in rowspace(M)."""
        V = (np.asarray(V, dtype=np.uint8) & 1)
        if V.ndim == 1:
            V = V[None, :]
        if self.B.shape[0] == 0:
            return ~V.any(axis=1)
        sel = V[:, self.piv].astype(np.int32)
        return np.all(((sel @ self.B.astype(np.int32)) & 1) == V, axis=1)


def _greedy_reduce_weights_mod_checks(L: np.ndarray, checks: np.ndarray) -> np.ndarray:
    """Reduce Hamming weights of logical operators without altering stabilizer cosets."""
    out = L.copy()
    chk_u8 = (np.asarray(checks, dtype=np.uint8) & 1)
    for idx in range(out.shape[0]):
        v = out[idx]
        cur_w = int(v.sum())
        improved = True
        while improved:
            improved = False
            for row in chk_u8:
                cand = v ^ row
                w_cand = int(cand.sum())
                if w_cand < cur_w:
                    v = cand
                    cur_w = w_cand
                    improved = True
        out[idx] = v
    return out


def build_css_logicals(hx: np.ndarray, hz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Construct symplectically conjugate binary logical bases (LX, LZ) with LX @ LZ.T = I_k mod 2."""
    if ((hx.astype(np.int32) @ hz.T.astype(np.int32)) & 1).any():
        raise ValueError("HX and HZ violate CSS orthogonality HX @ HZ.T != 0 mod 2")
    rs_x = RowSpace(hx)
    rs_z = RowSpace(hz)

    z_null = gf2_nullspace(hx)
    z_quot, _ = gf2_rref(rs_z.reduce_batch(z_null))
    x_null = gf2_nullspace(hz)
    x_quot, _ = gf2_rref(rs_x.reduce_batch(x_null))

    k = hx.shape[1] - gf2_rank(hx) - gf2_rank(hz)
    if z_quot.shape[0] != k or x_quot.shape[0] != k:
        raise ValueError(f"Logical dimension mismatch: k={k}, got ({x_quot.shape[0]}, {z_quot.shape[0]})")

    pair_mat = (x_quot.astype(np.int32) @ z_quot.T.astype(np.int32)) & 1
    p_inv = _gf2_inv(pair_mat)
    lx = ((p_inv.astype(np.int32) @ x_quot.astype(np.int32)) & 1).astype(np.uint8)
    lz = z_quot.astype(np.uint8)

    # Greedily lower row weights modulo stabilizers (leaves symplectic pairings untouched)
    lx = _greedy_reduce_weights_mod_checks(lx, hx)
    lz = _greedy_reduce_weights_mod_checks(lz, hz)
    return lx, lz


def count_4cycles_bin(H: np.ndarray) -> int:
    G = H.astype(np.int32) @ H.T.astype(np.int32)
    U = np.triu(G, 1)
    return int((U * (U - 1) // 2).sum())


def count_4cycles_quat(hx: np.ndarray, hz: np.ndarray) -> int:
    G = hx.astype(np.int32) @ hz.T.astype(np.int32)
    return count_4cycles_bin(hx) + count_4cycles_bin(hz) + int((G * (G - 1) // 2).sum())


def matrix_hash(hx: np.ndarray, hz: np.ndarray) -> str:
    h = hashlib.sha256()
    for arr in (hx, hz):
        a = np.ascontiguousarray(arr, dtype=np.uint8)
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()[:12]


def cache_key_hash(payload: dict) -> str:
    """Return deterministic SHA-256 prefix over sorted canonical JSON parameters."""
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def _validate_prob(p: float, name: str = "eps") -> float:
    val = float(p)
    if not math.isfinite(val) or val <= 0.0 or val >= 1.0:
        raise ValueError(f"{name} must lie strictly inside (0, 1); got {p!r}")
    return val


def make_pauli_prior(eps: float, bias_eta: float = 0.5) -> np.ndarray:
    """Return 4-ary channel prior (p_I, p_X, p_Y, p_Z) raising ValueError on invalid inputs."""
    e = _validate_prob(eps, "eps")
    eta = float(bias_eta)
    if not math.isfinite(eta) or eta <= 0.0:
        raise ValueError(f"bias_eta must be positive and finite; got {bias_eta!r}")
    pz = e * (eta / (1.0 + eta))
    px = py = 0.5 * e * (1.0 / (1.0 + eta))
    return np.array([1.0 - e, px, py, pz], dtype=np.float64)


def sample_pauli_batch(
    rng: np.random.Generator, B: int, n: int, eps: float, bias_eta: float = 0.5
) -> np.ndarray:
    """Sample i.i.d. quaternary Pauli errors (0:I, 1:X, 2:Y, 3:Z)."""
    pr = make_pauli_prior(eps, bias_eta)
    c1 = pr[0]
    c2 = c1 + pr[1]
    c3 = c2 + pr[2]
    u = rng.random((int(B), int(n)))
    q = np.zeros((int(B), int(n)), dtype=np.uint8)
    q[u >= c1] = 1
    q[u >= c2] = 2
    q[u >= c3] = 3
    return q


def sample_pure_z_batch(rng: np.random.Generator, B: int, n: int, p_z: float) -> np.ndarray:
    """Sample i.i.d. binary Z-flip errors (0 or 1) validating 0 < p_z < 1."""
    pz = _validate_prob(p_z, "p_z")
    return (rng.random((int(B), int(n))) < pz).astype(np.uint8)


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided Clopper-Pearson binomial confidence interval using scipy.stats.beta."""
    k_i, n_i = int(k), int(n)
    if n_i <= 0 or k_i < 0 or k_i > n_i:
        raise ValueError(f"Invalid binomial counts k={k}, n={n}")
    lo = 0.0 if k_i == 0 else float(beta.ppf(alpha / 2.0, k_i, n_i - k_i + 1))
    hi = 1.0 if k_i == n_i else float(beta.ppf(1.0 - alpha / 2.0, k_i + 1, n_i - k_i))
    return lo, hi


def paired_mcnemar_holm(
    discordant_pairs: Iterable[tuple[int, int]],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact two-sided McNemar p-values and step-down Holm-Bonferroni adjusted p-values."""
    pairs = list(discordant_pairs)
    m = len(pairs)
    if m == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    raw = np.empty(m, dtype=np.float64)
    for idx, (n01, n10) in enumerate(pairs):
        a, b = int(n01), int(n10)
        if a < 0 or b < 0:
            raise ValueError(f"Discordant counts must be non-negative; got {(a, b)}")
        tot = a + b
        raw[idx] = 1.0 if tot == 0 else float(binomtest(a, tot, 0.5, alternative="two-sided").pvalue)

    order = np.argsort(raw, kind="mergesort")
    adj_sorted = np.empty(m, dtype=np.float64)
    for r, orig_idx in enumerate(order):
        val = min(1.0, (m - r) * raw[orig_idx])
        adj_sorted[r] = val if r == 0 else max(adj_sorted[r - 1], val)

    holm = np.empty(m, dtype=np.float64)
    holm[order] = adj_sorted
    return raw, holm


# =====================================================================
# Task 2: Quaternary BP4 Engines (Flooding + Layered), Wrappers & Taxonomy
# =====================================================================

def _csr_edges(H: np.ndarray) -> tuple[int, int, np.ndarray, np.ndarray]:
    H_u8 = np.asarray(H, dtype=np.uint8)
    m, n = H_u8.shape
    chk, var = np.nonzero(H_u8)
    return int(m), int(n), chk.astype(np.int32), var.astype(np.int32)


def _csr_adj(node_of_edge: np.ndarray, num_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(node_of_edge, kind="stable").astype(np.int32)
    counts = np.bincount(node_of_edge, minlength=num_nodes).astype(np.int32)
    ptr = np.concatenate([np.zeros(1, dtype=np.int32), np.cumsum(counts, dtype=np.int32)])
    return ptr, order


@njit(cache=True)
def _numba_chk_one(
    c: int,
    v2c: np.ndarray,
    is_z: bool,
    sc: float,
    cptr: np.ndarray,
    cedges: np.ndarray,
    out_lc: np.ndarray,
    la_buf: np.ndarray,
    ng_buf: np.ndarray,
    z_buf: np.ndarray,
) -> None:
    """Leave-one-out quaternary check update for a single parity check c."""
    start = cptr[c]
    end = cptr[c + 1]
    deg = end - start
    if deg == 0:
        return
    sum_la = 0.0
    sum_ng = 0
    sum_z = 0
    for k in range(deg):
        e = cedges[start + k]
        if is_z:
            d = (v2c[e, 0] + v2c[e, 3]) - (v2c[e, 1] + v2c[e, 2])
        else:
            d = (v2c[e, 0] + v2c[e, 1]) - (v2c[e, 2] + v2c[e, 3])
        if d == 0.0:
            sum_z += 1
            z_buf[k] = 1
            la_k = math.log(1e-15)
            ng_k = 0
        else:
            z_buf[k] = 0
            ds = d if abs(d) >= 1e-15 else (-1e-15 if d < 0.0 else 1e-15)
            la_k = math.log(abs(ds))
            ng_k = 1 if ds < 0.0 else 0
        la_buf[k] = la_k
        ng_buf[k] = ng_k
        sum_la += la_k
        sum_ng ^= ng_k

    for k in range(deg):
        e = cedges[start + k]
        if (sum_z - z_buf[k]) > 0:
            D = 0.0
        else:
            D = math.exp(sum_la - la_buf[k]) * (1.0 - 2.0 * (sum_ng ^ ng_buf[k])) * sc
        if D > 1.0 - 1e-15:
            D = 1.0 - 1e-15
        elif D < -1.0 + 1e-15:
            D = -1.0 + 1e-15
        lp_same = math.log(0.5 * (1.0 + D))
        lp_diff = math.log(0.5 * (1.0 - D))
        if is_z:
            out_lc[e, 0] = lp_same
            out_lc[e, 1] = lp_diff
            out_lc[e, 2] = lp_diff
            out_lc[e, 3] = lp_same
        else:
            out_lc[e, 0] = lp_same
            out_lc[e, 1] = lp_same
            out_lc[e, 2] = lp_diff
            out_lc[e, 3] = lp_diff


@njit(cache=True)
def _numba_check_syndrome_ok(
    q_hat: np.ndarray,
    sx: np.ndarray,
    sz: np.ndarray,
    xv: np.ndarray,
    zv: np.ndarray,
    x_cptr: np.ndarray,
    x_cedges: np.ndarray,
    z_cptr: np.ndarray,
    z_cedges: np.ndarray,
) -> bool:
    mx = len(sx)
    mz = len(sz)
    for c in range(mx):
        par = 0
        for idx in range(x_cptr[c], x_cptr[c + 1]):
            qv = q_hat[xv[x_cedges[idx]]]
            if qv == 2 or qv == 3:
                par ^= 1
        if par != sx[c]:
            return False
    for c in range(mz):
        par = 0
        for idx in range(z_cptr[c], z_cptr[c + 1]):
            qv = q_hat[zv[z_cedges[idx]]]
            if qv == 1 or qv == 2:
                par ^= 1
        if par != sz[c]:
            return False
    return True


@njit(cache=True)
def _numba_damped_v2c_edge(
    e: int,
    lp_v0: float,
    lp_v1: float,
    lp_v2: float,
    lp_v3: float,
    lc0: float,
    lc1: float,
    lc2: float,
    lc3: float,
    damp: float,
    log_v2c: np.ndarray,
    v2c: np.ndarray,
) -> None:
    t0 = lp_v0 - lc0
    t1 = lp_v1 - lc1
    t2 = lp_v2 - lc2
    t3 = lp_v3 - lc3
    mx_v = t0
    if t1 > mx_v:
        mx_v = t1
    if t2 > mx_v:
        mx_v = t2
    if t3 > mx_v:
        mx_v = t3
    r0 = max(t0 - mx_v, -60.0)
    r1 = max(t1 - mx_v, -60.0)
    r2 = max(t2 - mx_v, -60.0)
    r3 = max(t3 - mx_v, -60.0)
    if damp > 0.0:
        one_m = 1.0 - damp
        r0 = one_m * r0 + damp * log_v2c[e, 0]
        r1 = one_m * r1 + damp * log_v2c[e, 1]
        r2 = one_m * r2 + damp * log_v2c[e, 2]
        r3 = one_m * r3 + damp * log_v2c[e, 3]
        mx_d = r0
        if r1 > mx_d:
            mx_d = r1
        if r2 > mx_d:
            mx_d = r2
        if r3 > mx_d:
            mx_d = r3
        r0 = max(r0 - mx_d, -60.0)
        r1 = max(r1 - mx_d, -60.0)
        r2 = max(r2 - mx_d, -60.0)
        r3 = max(r3 - mx_d, -60.0)
    log_v2c[e, 0] = r0
    log_v2c[e, 1] = r1
    log_v2c[e, 2] = r2
    log_v2c[e, 3] = r3
    e0 = math.exp(r0)
    e1 = math.exp(r1)
    e2 = math.exp(r2)
    e3 = math.exp(r3)
    inv_s = 1.0 / (e0 + e1 + e2 + e3)
    v2c[e, 0] = e0 * inv_s
    v2c[e, 1] = e1 * inv_s
    v2c[e, 2] = e2 * inv_s
    v2c[e, 3] = e3 * inv_s


@njit(cache=True)
def _numba_init_edges(
    var_idx: np.ndarray, log_mu_2d: np.ndarray, log_v2c: np.ndarray, v2c: np.ndarray
) -> None:
    for e in range(len(var_idx)):
        v = var_idx[e]
        m0 = log_mu_2d[v, 0]
        if log_mu_2d[v, 1] > m0:
            m0 = log_mu_2d[v, 1]
        if log_mu_2d[v, 2] > m0:
            m0 = log_mu_2d[v, 2]
        if log_mu_2d[v, 3] > m0:
            m0 = log_mu_2d[v, 3]
        r0 = max(log_mu_2d[v, 0] - m0, -60.0)
        r1 = max(log_mu_2d[v, 1] - m0, -60.0)
        r2 = max(log_mu_2d[v, 2] - m0, -60.0)
        r3 = max(log_mu_2d[v, 3] - m0, -60.0)
        log_v2c[e, 0] = r0
        log_v2c[e, 1] = r1
        log_v2c[e, 2] = r2
        log_v2c[e, 3] = r3
        e0 = math.exp(r0)
        e1 = math.exp(r1)
        e2 = math.exp(r2)
        e3 = math.exp(r3)
        inv_s = 1.0 / (e0 + e1 + e2 + e3)
        v2c[e, 0] = e0 * inv_s
        v2c[e, 1] = e1 * inv_s
        v2c[e, 2] = e2 * inv_s
        v2c[e, 3] = e3 * inv_s


@njit(cache=True)
def _numba_detect_oscillation(q_hat: np.ndarray, q_hist: np.ndarray, it: int) -> bool:
    """Return True if hard decision matches any of the previous <= 4 steps."""
    n = len(q_hat)
    lookback = min(4, it)
    for back in range(1, lookback + 1):
        slot = (it - back) & 3
        same = True
        for v in range(n):
            if q_hat[v] != q_hist[slot, v]:
                same = False
                break
        if same:
            return True
    return False


@njit(cache=True)
def _numba_bp4_single(
    sx: np.ndarray,
    sz: np.ndarray,
    n: int,
    xv: np.ndarray,
    zv: np.ndarray,
    x_cptr: np.ndarray,
    x_cedges: np.ndarray,
    z_cptr: np.ndarray,
    z_cedges: np.ndarray,
    x_vptr: np.ndarray,
    x_vedges: np.ndarray,
    z_vptr: np.ndarray,
    z_vedges: np.ndarray,
    log_mu_2d: np.ndarray,
    damp: float,
    max_iter: int,
    is_layered: bool,
    max_deg: int,
    early_stop: bool = True,
) -> tuple[np.ndarray, bool, int, bool, np.ndarray]:
    """Decode one shot using Flooding (is_layered=False) or Check-Layered (is_layered=True) BP4."""
    mx = len(sx)
    mz = len(sz)
    Ex = len(xv)
    Ez = len(zv)
    q_hat = np.zeros(n, dtype=np.uint8)
    lp = np.empty((n, 4), dtype=np.float64)
    for v in range(n):
        lp[v, 0] = log_mu_2d[v, 0]
        lp[v, 1] = log_mu_2d[v, 1]
        lp[v, 2] = log_mu_2d[v, 2]
        lp[v, 3] = log_mu_2d[v, 3]

    if early_stop:
        any_s = False
        for c in range(mx):
            if sx[c] != 0:
                any_s = True
                break
        if not any_s:
            for c in range(mz):
                if sz[c] != 0:
                    any_s = True
                    break
        if not any_s:
            for v in range(n):
                bs = 0
                bv = log_mu_2d[v, 0]
                for s in range(1, 4):
                    if log_mu_2d[v, s] > bv:
                        bv = log_mu_2d[v, s]
                        bs = s
                q_hat[v] = bs
            return q_hat, True, 0, False, lp

    sx_s = np.empty(mx, dtype=np.float64)
    sz_s = np.empty(mz, dtype=np.float64)
    for c in range(mx):
        sx_s[c] = 1.0 - 2.0 * sx[c]
    for c in range(mz):
        sz_s[c] = 1.0 - 2.0 * sz[c]

    la_buf = np.empty(max_deg, dtype=np.float64)
    ng_buf = np.empty(max_deg, dtype=np.int8)
    z_buf = np.empty(max_deg, dtype=np.int8)

    log_v2cx = np.zeros((Ex, 4), dtype=np.float64)
    log_v2cz = np.zeros((Ez, 4), dtype=np.float64)
    v2c_x = np.zeros((Ex, 4), dtype=np.float64)
    v2c_z = np.zeros((Ez, 4), dtype=np.float64)
    lcx = np.zeros((Ex, 4), dtype=np.float64)
    lcz = np.zeros((Ez, 4), dtype=np.float64)
    new_lc = np.zeros((max(Ex, Ez), 4), dtype=np.float64)
    q_hist = np.zeros((4, n), dtype=np.uint8)

    _numba_init_edges(xv, log_mu_2d, log_v2cx, v2c_x)
    _numba_init_edges(zv, log_mu_2d, log_v2cz, v2c_z)

    for it in range(max_iter):
        if not is_layered:
            for c in range(mx):
                _numba_chk_one(c, v2c_x, False, sx_s[c], x_cptr, x_cedges, lcx, la_buf, ng_buf, z_buf)
            for c in range(mz):
                _numba_chk_one(c, v2c_z, True, sz_s[c], z_cptr, z_cedges, lcz, la_buf, ng_buf, z_buf)

            for v in range(n):
                for s in range(4):
                    acc = log_mu_2d[v, s]
                    for idx in range(x_vptr[v], x_vptr[v + 1]):
                        acc += lcx[x_vedges[idx], s]
                    for idx in range(z_vptr[v], z_vptr[v + 1]):
                        acc += lcz[z_vedges[idx], s]
                    lp[v, s] = acc
        else:
            # Sequential check-by-check sweep with inline variable posterior updates
            for c in range(mx):
                start = x_cptr[c]
                end = x_cptr[c + 1]
                for idx in range(start, end):
                    e = x_cedges[idx]
                    v = xv[e]
                    _numba_damped_v2c_edge(
                        e,
                        lp[v, 0], lp[v, 1], lp[v, 2], lp[v, 3],
                        lcx[e, 0], lcx[e, 1], lcx[e, 2], lcx[e, 3],
                        damp, log_v2cx, v2c_x,
                    )
                _numba_chk_one(c, v2c_x, False, sx_s[c], x_cptr, x_cedges, new_lc, la_buf, ng_buf, z_buf)
                for idx in range(start, end):
                    e = x_cedges[idx]
                    v = xv[e]
                    for s in range(4):
                        nv = new_lc[e, s]
                        lp[v, s] += nv - lcx[e, s]
                        lcx[e, s] = nv

            for c in range(mz):
                start = z_cptr[c]
                end = z_cptr[c + 1]
                for idx in range(start, end):
                    e = z_cedges[idx]
                    v = zv[e]
                    _numba_damped_v2c_edge(
                        e,
                        lp[v, 0], lp[v, 1], lp[v, 2], lp[v, 3],
                        lcz[e, 0], lcz[e, 1], lcz[e, 2], lcz[e, 3],
                        damp, log_v2cz, v2c_z,
                    )
                _numba_chk_one(c, v2c_z, True, sz_s[c], z_cptr, z_cedges, new_lc, la_buf, ng_buf, z_buf)
                for idx in range(start, end):
                    e = z_cedges[idx]
                    v = zv[e]
                    for s in range(4):
                        nv = new_lc[e, s]
                        lp[v, s] += nv - lcz[e, s]
                        lcz[e, s] = nv

        for v in range(n):
            bs = 0
            bv = lp[v, 0]
            for s in range(1, 4):
                if lp[v, s] > bv:
                    bv = lp[v, s]
                    bs = s
            q_hat[v] = bs

        if early_stop and _numba_check_syndrome_ok(q_hat, sx, sz, xv, zv, x_cptr, x_cedges, z_cptr, z_cedges):
            return q_hat, True, it + 1, False, lp

        if it == max_iter - 1:
            if not early_stop:
                conv_final = _numba_check_syndrome_ok(
                    q_hat, sx, sz, xv, zv, x_cptr, x_cedges, z_cptr, z_cedges
                )
                if conv_final:
                    return q_hat, True, max_iter, False, lp
            osc = _numba_detect_oscillation(q_hat, q_hist, it)
            return q_hat, False, max_iter, osc, lp

        slot = it & 3
        for v in range(n):
            q_hist[slot, v] = q_hat[v]

        if not is_layered:
            for e in range(Ex):
                v = xv[e]
                _numba_damped_v2c_edge(
                    e,
                    lp[v, 0], lp[v, 1], lp[v, 2], lp[v, 3],
                    lcx[e, 0], lcx[e, 1], lcx[e, 2], lcx[e, 3],
                    damp, log_v2cx, v2c_x,
                )
            for e in range(Ez):
                v = zv[e]
                _numba_damped_v2c_edge(
                    e,
                    lp[v, 0], lp[v, 1], lp[v, 2], lp[v, 3],
                    lcz[e, 0], lcz[e, 1], lcz[e, 2], lcz[e, 3],
                    damp, log_v2cz, v2c_z,
                )

    return q_hat, False, max_iter, False, lp


@njit(cache=True, parallel=True)
def _numba_bp4_ensemble_batch(
    sx_batch: np.ndarray,
    sz_batch: np.ndarray,
    n: int,
    xv: np.ndarray,
    zv: np.ndarray,
    x_cptr: np.ndarray,
    x_cedges: np.ndarray,
    z_cptr: np.ndarray,
    z_cedges: np.ndarray,
    x_vptr: np.ndarray,
    x_vedges: np.ndarray,
    z_vptr: np.ndarray,
    z_vedges: np.ndarray,
    log_mu_ens: np.ndarray,
    damps: np.ndarray,
    max_iter: int,
    is_layered: bool,
    max_deg: int,
    true_neg_log: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    B = sx_batch.shape[0]
    M = log_mu_ens.shape[0]
    q_best = np.zeros((B, n), dtype=np.uint8)
    conv_best = np.zeros(B, dtype=np.bool_)
    rounds_best = np.zeros(B, dtype=np.int32)
    osc_best = np.zeros(B, dtype=np.bool_)
    nll_best = np.zeros(B, dtype=np.float64)
    lane_conv = np.zeros((B, M), dtype=np.bool_)
    all_q = np.zeros((B, M, n), dtype=np.uint8)

    for b in prange(B):
        best_nll = 1e300
        best_m = 0
        any_conv = False
        max_rounds_b = 0
        osc_votes = 0
        unconv_cnt = 0
        for m in range(M):
            qm, cm, rm, om, _ = _numba_bp4_single(
                sx_batch[b], sz_batch[b], n,
                xv, zv, x_cptr, x_cedges, z_cptr, z_cedges,
                x_vptr, x_vedges, z_vptr, z_vedges,
                log_mu_ens[m], damps[m], max_iter, is_layered, max_deg,
            )
            all_q[b, m, :] = qm
            lane_conv[b, m] = cm
            if rm > max_rounds_b:
                max_rounds_b = rm
            if cm:
                nll_m = 0.0
                for v in range(n):
                    nll_m += true_neg_log[qm[v]]
                if not any_conv or nll_m < best_nll - 1e-12:
                    any_conv = True
                    best_nll = nll_m
                    best_m = m
            else:
                unconv_cnt += 1
                if om:
                    osc_votes += 1

        if not any_conv:
            # Keep lane-0 output as deterministic fallback when no lane converges
            best_m = 0
            best_nll = 0.0
            for v in range(n):
                best_nll += true_neg_log[all_q[b, 0, v]]
            osc_best[b] = (2 * osc_votes >= unconv_cnt) if unconv_cnt > 0 else False
        else:
            osc_best[b] = False

        for v in range(n):
            q_best[b, v] = all_q[b, best_m, v]
        conv_best[b] = any_conv
        rounds_best[b] = max_rounds_b
        nll_best[b] = best_nll

    return q_best, conv_best, rounds_best, osc_best, nll_best, lane_conv, all_q


class BP4Engine:
    """Fast Numba Flooding and Check-Layered quaternary BP4 ensemble decoder."""

    def __init__(self, hx: np.ndarray, hz: np.ndarray):
        self.HX = (np.asarray(hx, dtype=np.uint8) & 1)
        self.HZ = (np.asarray(hz, dtype=np.uint8) & 1)
        self.mx, self.n, self.xc, self.xv = _csr_edges(self.HX)
        self.mz, n2, self.zc, self.zv = _csr_edges(self.HZ)
        if self.n != n2:
            raise ValueError(f"Column count mismatch HX={self.n} vs HZ={n2}")
        self._x_cptr, self._x_cedges = _csr_adj(self.xc, self.mx)
        self._z_cptr, self._z_cedges = _csr_adj(self.zc, self.mz)
        self._x_vptr, self._x_vedges = _csr_adj(self.xv, self.n)
        self._z_vptr, self._z_vedges = _csr_adj(self.zv, self.n)
        x_dmax = int(self.HX.sum(axis=1).max()) if self.mx > 0 else 0
        z_dmax = int(self.HZ.sum(axis=1).max()) if self.mz > 0 else 0
        self._max_deg = max(1, x_dmax, z_dmax)

    def syndromes_batch(self, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Q = np.asarray(Q, dtype=np.uint8)
        xe = ((Q == 1) | (Q == 2)).astype(np.int32)
        ze = ((Q == 2) | (Q == 3)).astype(np.int32)
        sx = ((ze @ self.HX.T.astype(np.int32)) & 1).astype(np.uint8)
        sz = ((xe @ self.HZ.T.astype(np.int32)) & 1).astype(np.uint8)
        return sx, sz

    def decode_batch(
        self,
        sx: np.ndarray,
        sz: np.ndarray,
        log_mu_ens: np.ndarray,
        damps: np.ndarray | float,
        max_iter: int = 50,
        schedule: str = "flooding",
        true_log_mu: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if schedule not in ("flooding", "layered"):
            raise ValueError(f"schedule must be 'flooding' or 'layered'; got {schedule!r}")
        lm = np.asarray(log_mu_ens, dtype=np.float64)
        if lm.ndim == 2:
            lm = lm[None, :, :]
        if lm.ndim != 3 or lm.shape[1:] != (self.n, 4):
            raise ValueError(f"Expected log_mu_ens shape (M, {self.n}, 4); got {lm.shape}")
        M = lm.shape[0]
        damp_arr = np.broadcast_to(np.asarray(damps, dtype=np.float64), (M,)).copy()
        if np.any((damp_arr < 0.0) | (damp_arr >= 1.0)):
            raise ValueError(f"damps must lie in [0, 1); got {damp_arr}")

        if true_log_mu is None:
            if M > 1:
                raise ValueError("true_log_mu must be provided when M > 1 for unbiased candidate selection")
            # Derive reference NLL weights from uniform lane-0 prior if omitted for M==1
            ref = lm[0].mean(axis=0)
            ref = ref - np.max(ref)
            probs = np.exp(ref)
            probs = probs / probs.sum()
            true_neg_log = -np.log(np.maximum(probs, 1e-300))
        else:
            tlm = np.asarray(true_log_mu, dtype=np.float64).reshape(4)
            tlm = tlm - np.max(tlm)
            probs = np.exp(tlm)
            probs = probs / probs.sum()
            true_neg_log = -np.log(np.maximum(probs, 1e-300))

        sx_u8 = np.ascontiguousarray(sx, dtype=np.uint8)
        sz_u8 = np.ascontiguousarray(sz, dtype=np.uint8)
        if sx_u8.shape[1] != self.mx or sz_u8.shape[1] != self.mz or sx_u8.shape[0] != sz_u8.shape[0]:
            raise ValueError("Syndrome batch shapes do not match code check counts or batch size")

        return _numba_bp4_ensemble_batch(
            sx_u8, sz_u8, self.n,
            self.xv, self.zv,
            self._x_cptr, self._x_cedges,
            self._z_cptr, self._z_cedges,
            self._x_vptr, self._x_vedges,
            self._z_vptr, self._z_vedges,
            np.ascontiguousarray(lm, dtype=np.float64),
            damp_arr,
            int(max_iter),
            schedule == "layered",
            self._max_deg,
            np.ascontiguousarray(true_neg_log, dtype=np.float64),
        )

    def decode_single_with_lp(
        self,
        sx_vec: np.ndarray,
        sz_vec: np.ndarray,
        log_mu_2d: np.ndarray,
        damp: float = 0.0,
        max_iter: int = 50,
        schedule: str = "flooding",
        early_stop: bool = True,
    ) -> tuple[np.ndarray, bool, int, bool, np.ndarray]:
        """Decode one shot and return hard output plus final (n, 4) log-posteriors."""
        if schedule not in ("flooding", "layered"):
            raise ValueError(f"Unsupported schedule {schedule!r}")
        return _numba_bp4_single(
            np.ascontiguousarray(sx_vec, dtype=np.uint8),
            np.ascontiguousarray(sz_vec, dtype=np.uint8),
            self.n,
            self.xv, self.zv,
            self._x_cptr, self._x_cedges,
            self._z_cptr, self._z_cedges,
            self._x_vptr, self._x_vedges,
            self._z_vptr, self._z_vedges,
            np.ascontiguousarray(log_mu_2d, dtype=np.float64),
            float(damp),
            int(max_iter),
            schedule == "layered",
            self._max_deg,
            bool(early_stop),
        )


def decode_pure_z_relay_batch(
    H: np.ndarray,
    s_batch: np.ndarray,
    p_z: float,
    pre_iter: int = 50,
    num_sets: int = 8,
    set_max_iter: int = 35,
    gamma0: float = 0.1,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode pure-Z binary syndromes using IBM relay_bp.RelayDecoderF64."""
    pz = _validate_prob(p_z, "p_z")
    H_u8 = (np.asarray(H, dtype=np.uint8) & 1)
    m, n = H_u8.shape
    sb = np.ascontiguousarray(s_batch, dtype=np.uint8)
    if sb.shape[1] != m:
        raise ValueError(f"Syndrome width {sb.shape[1]} != parity checks {m}")

    H_sp = sp.csr_matrix(H_u8, dtype=np.uint8)
    priors = np.full(n, pz, dtype=np.float64)
    dec = relay_bp.RelayDecoderF64(
        H_sp,
        priors,
        pre_iter=int(pre_iter),
        num_sets=int(num_sets),
        set_max_iter=int(set_max_iter),
        gamma0=float(gamma0),
        seed=int(seed),
    )
    results = dec.decode_detailed_batch(sb)
    B = sb.shape[0]
    z_out = np.zeros((B, n), dtype=np.uint8)
    conv = np.zeros(B, dtype=bool)
    rounds = np.zeros(B, dtype=np.int32)
    for b, res in enumerate(results):
        z_out[b] = np.asarray(res.decoding, dtype=np.uint8) & 1
        rounds[b] = int(res.iterations)
    conv = np.all(((z_out.astype(np.int32) @ H_u8.T.astype(np.int32)) & 1) == sb, axis=1)
    return z_out, conv, rounds


def decode_pure_z_bposd_batch(
    H: np.ndarray,
    s_batch: np.ndarray,
    p_z: float,
    max_iter: int = 50,
    osd_method: str = "OSD_CS",
    osd_order: int = 7,
    bp_method: str = "product_sum",
    schedule: str = "parallel",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode pure-Z binary syndromes using ldpc.BpOsdDecoder."""
    pz = _validate_prob(p_z, "p_z")
    H_u8 = (np.asarray(H, dtype=np.uint8) & 1)
    m, n = H_u8.shape
    sb = np.ascontiguousarray(s_batch, dtype=np.uint8)
    if sb.shape[1] != m:
        raise ValueError(f"Syndrome width {sb.shape[1]} != parity checks {m}")

    bpo = ldpc.BpOsdDecoder(
        H_u8,
        error_rate=pz,
        max_iter=int(max_iter),
        bp_method=bp_method,
        schedule=schedule,
        osd_method=osd_method,
        osd_order=int(osd_order),
    )
    B = sb.shape[0]
    z_out = np.zeros((B, n), dtype=np.uint8)
    rounds = np.zeros(B, dtype=np.int32)
    for b in range(B):
        if not sb[b].any():
            continue
        z_out[b] = np.asarray(bpo.decode(sb[b]), dtype=np.uint8) & 1
        rounds[b] = int(getattr(bpo, "iter", max_iter))
    conv = np.all(((z_out.astype(np.int32) @ H_u8.T.astype(np.int32)) & 1) == sb, axis=1)
    return z_out, conv, rounds


def classify_shots(
    q_true: np.ndarray,
    q_hat: np.ndarray,
    conv: np.ndarray,
    is_osc: np.ndarray | None,
    rs_x: RowSpace,
    rs_z: RowSpace,
    neg_log_pr: np.ndarray,
    tol: float = 1e-9,
) -> dict[str, np.ndarray]:
    """Partition paired decoder shots into disjoint outcome classes (supporting untraced external solvers)."""
    qt = np.asarray(q_true, dtype=np.uint8)
    qh = np.asarray(q_hat, dtype=np.uint8)
    cv = np.asarray(conv, dtype=bool)
    nlp = np.asarray(neg_log_pr, dtype=np.float64).reshape(4)
    if qt.shape != qh.shape or qt.shape[0] != len(cv):
        raise ValueError("Shape mismatch in classify_shots inputs")
    if is_osc is not None:
        osc = np.asarray(is_osc, dtype=bool)
        if osc.ndim != 1 or qt.shape[0] != len(osc):
            raise ValueError("is_osc must be None or 1D boolean array matching batch size")
        nc_osc = (~cv) & osc
        nc_drift = (~cv) & (~osc)
        nc_untraced = np.zeros(qt.shape[0], dtype=bool)
    else:
        nc_osc = np.zeros(qt.shape[0], dtype=bool)
        nc_drift = np.zeros(qt.shape[0], dtype=bool)
        nc_untraced = ~cv

    exact_eq = np.all(qt == qh, axis=1)
    rx = ((qt == 1) | (qt == 2)).astype(np.uint8) ^ ((qh == 1) | (qh == 2)).astype(np.uint8)
    rz = ((qt == 2) | (qt == 3)).astype(np.uint8) ^ ((qh == 2) | (qh == 3)).astype(np.uint8)
    stab_eq = rs_x.contains_batch(rx) & rs_z.contains_batch(rz)

    nll_true = nlp[qt].sum(axis=1)
    nll_hat = nlp[qh].sum(axis=1)

    s_exact = cv & exact_eq
    s_degen = cv & (~exact_eq) & stab_eq
    wc_any = cv & (~stab_eq)
    wc1_search = wc_any & (nll_hat > nll_true + tol)
    wc2_wall = wc_any & (~wc1_search)

    out = {
        "S_exact": s_exact,
        "S_degen": s_degen,
        "NC_osc": nc_osc,
        "NC_drift": nc_drift,
        "NC_untraced": nc_untraced,
        "WC1_search": wc1_search,
        "WC2_wall": wc2_wall,
    }
    total = np.zeros(qt.shape[0], dtype=np.int32)
    for mask in out.values():
        total += mask.astype(np.int32)
    if not np.all(total == 1):
        raise RuntimeError("Failure taxonomy masks failed disjoint partition invariant")
    return out


# =====================================================================
# Task 3: AutDEC Symmetry Breaking, BinaryBP2 Engine & Pure-Z Affine-Subcode Branching
# =====================================================================

def _invert_perm(p: np.ndarray) -> np.ndarray:
    inv = np.empty_like(p)
    inv[p] = np.arange(len(p), dtype=p.dtype)
    return inv


def apply_check_schedule(
    hx: np.ndarray,
    hz: np.ndarray,
    auts: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    cx: np.ndarray,
    cz: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Reorder checks via (cx, cz) for fixed layered scheduling and conjugate automorphisms."""
    cx_a = np.asarray(cx, dtype=np.int32)
    cz_a = np.asarray(cz, dtype=np.int32)
    if not np.array_equal(np.sort(cx_a), np.arange(hx.shape[0], dtype=np.int32)):
        raise ValueError("cx must be a valid permutation of HX check indices")
    if not np.array_equal(np.sort(cz_a), np.arange(hz.shape[0], dtype=np.int32)):
        raise ValueError("cz must be a valid permutation of HZ check indices")
    hx_s = hx[cx_a]
    hz_s = hz[cz_a]
    inv_cx = _invert_perm(cx_a)
    inv_cz = _invert_perm(cz_a)
    auts_s: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for pv, pcx, pcz in auts:
        pcx_s = inv_cx[pcx[cx_a]]
        pcz_s = inv_cz[pcz[cz_a]]
        if not (np.array_equal(hx_s[pcx_s][:, pv], hx_s) and np.array_equal(hz_s[pcz_s][:, pv], hz_s)):
            raise RuntimeError("Check schedule conjugation broke automorphism invariance")
        auts_s.append((pv, pcx_s, pcz_s))
    return hx_s, hz_s, auts_s


def build_bb_automorphisms(
    l: int, m: int, hx: np.ndarray, hz: np.ndarray
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Return all l*m joint CSS torus-shift automorphisms (pv, pcx, pcz) for a BB code."""
    lm = int(l) * int(m)
    if hx.shape != (lm, 2 * lm) or hz.shape != (lm, 2 * lm):
        raise ValueError(f"Expected BB shapes ({lm}, {2 * lm}), got HX={hx.shape}, HZ={hz.shape}")
    auts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    idx = np.arange(lm, dtype=np.int32)
    il = idx // m
    im = idx % m
    for a in range(l):
        for b in range(m):
            p_blk = ((il + a) % l) * m + ((im + b) % m)
            pv = np.concatenate([p_blk, lm + p_blk]).astype(np.int32)
            pcx = p_blk.astype(np.int32)
            pcz = p_blk.astype(np.int32)
            if not (np.array_equal(hx[pcx][:, pv], hx) and np.array_equal(hz[pcz][:, pv], hz)):
                raise RuntimeError(f"BB torus shift ({a}, {b}) failed check invariance")
            auts.append((pv, pcx, pcz))
    return auts


def build_qd_automorphisms(
    l: int, n_blk: int, w_x: int, w_z: int, hx: np.ndarray, hz: np.ndarray
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Return exact 2^l joint dyadic translation automorphisms (pv, pcx, pcz) for QD codes."""
    q = 1 << int(l)
    if hx.shape != (w_x * q, n_blk * q) or hz.shape != (w_z * q, n_blk * q):
        raise ValueError("Matrix shape does not match QD block parameters")
    base = np.arange(q, dtype=np.int32)
    auts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for t in range(q):
        blk_t = base ^ t
        pv = np.concatenate([j * q + blk_t for j in range(n_blk)]).astype(np.int32)
        pcx = np.concatenate([i * q + blk_t for i in range(w_x)]).astype(np.int32)
        pcz = np.concatenate([i * q + blk_t for i in range(w_z)]).astype(np.int32)
        if not (np.array_equal(hx[pcx][:, pv], hx) and np.array_equal(hz[pcz][:, pv], hz)):
            raise RuntimeError(f"QD dyadic translation t={t} failed check invariance")
        auts.append((pv, pcx, pcz))
    return auts


def run_autdec_bp4(
    engine: BP4Engine,
    sx: np.ndarray,
    sz: np.ndarray,
    auts: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    log_mu: np.ndarray,
    true_log_mu: np.ndarray,
    max_iter: int = 50,
    schedule: str = "layered",
    damp: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
    """Run an M-lane automorphism ensemble via permutation -> BP4 -> inverse permutation."""
    M = len(auts)
    if M == 0:
        raise ValueError("auts must contain at least one automorphism")
    sx_u8 = np.asarray(sx, dtype=np.uint8)
    sz_u8 = np.asarray(sz, dtype=np.uint8)
    B = sx_u8.shape[0]
    n = engine.n

    lm_in = np.asarray(log_mu, dtype=np.float64)
    if lm_in.shape == (4,):
        lm_base = np.broadcast_to(lm_in, (n, 4)).copy()
    elif lm_in.shape == (n, 4):
        lm_base = lm_in.copy()
    else:
        raise ValueError(f"Expected log_mu shape (4,) or ({n}, 4), got {lm_in.shape}")

    tlm = np.asarray(true_log_mu, dtype=np.float64).reshape(4)
    tlm = tlm - np.max(tlm)
    probs = np.exp(tlm)
    probs = probs / probs.sum()
    true_neg_log = -np.log(np.maximum(probs, 1e-300))

    all_q = np.zeros((B, M, n), dtype=np.uint8)
    lane_conv = np.zeros((B, M), dtype=bool)
    lane_rounds = np.zeros((B, M), dtype=np.int32)
    lane_osc = np.zeros((B, M), dtype=bool)

    for m_idx, (pv, pcx, pcz) in enumerate(auts):
        sx_perm = np.ascontiguousarray(sx_u8[:, pcx], dtype=np.uint8)
        sz_perm = np.ascontiguousarray(sz_u8[:, pcz], dtype=np.uint8)
        lm_perm = np.ascontiguousarray(lm_base[pv], dtype=np.float64)[None, :, :]
        qm, cm, rm, om, _, _, _ = engine.decode_batch(
            sx_perm, sz_perm, lm_perm, damps=float(damp), max_iter=int(max_iter),
            schedule=schedule, true_log_mu=true_log_mu,
        )
        # Map e_tilde[v] = e[pv[v]] back to original qubit order via e_hat[:, pv] = qm
        inv_pv = _invert_perm(pv)
        all_q[:, m_idx, :] = qm[:, inv_pv]
        lane_conv[:, m_idx] = cm
        lane_rounds[:, m_idx] = rm
        lane_osc[:, m_idx] = om

    div_rate = float(np.any(all_q != all_q[:, 0:1, :], axis=(1, 2)).mean()) if B > 0 else 0.0

    # Min true-NLL candidate selection among converged lanes
    q_best = all_q[:, 0, :].copy()
    conv_best = np.any(lane_conv, axis=1)
    rounds_best = lane_rounds.max(axis=1)
    nll_best = np.empty(B, dtype=np.float64)
    osc_best = np.zeros(B, dtype=bool)
    nll_all = true_neg_log[all_q].sum(axis=2)  # shape (B, M)

    for b in range(B):
        if conv_best[b]:
            valid_idx = np.nonzero(lane_conv[b])[0]
            best_m = int(valid_idx[int(np.argmin(nll_all[b, valid_idx]))])
            q_best[b] = all_q[b, best_m]
            nll_best[b] = float(nll_all[b, best_m])
            osc_best[b] = False
        else:
            nll_best[b] = float(nll_all[b, 0])
            osc_best[b] = bool(2 * int(lane_osc[b].sum()) >= M)

    return q_best, conv_best, rounds_best, osc_best, nll_best, div_rate, all_q


@njit(cache=True)
def _numba_bp2_single(
    s: np.ndarray,
    n: int,
    var_idx: np.ndarray,
    cptr: np.ndarray,
    cedges: np.ndarray,
    vptr: np.ndarray,
    vedges: np.ndarray,
    llr_ch: np.ndarray,
    damp: float,
    max_iter: int,
    is_layered: bool,
    max_deg: int,
) -> tuple[np.ndarray, bool, int, bool]:
    """Decode one binary syndrome using exact sum-product LLR BP2 (Flooding or Layered)."""
    m = len(s)
    E = len(var_idx)
    z_hat = np.zeros(n, dtype=np.uint8)
    for v in range(n):
        if llr_ch[v] < 0.0:
            z_hat[v] = 1

    any_s = False
    for c in range(m):
        par = 0
        for idx in range(cptr[c], cptr[c + 1]):
            par ^= z_hat[var_idx[cedges[idx]]]
        if par != s[c]:
            any_s = True
            break
    if not any_s:
        return z_hat, True, 0, False

    s_sign = np.empty(m, dtype=np.float64)
    for c in range(m):
        s_sign[c] = 1.0 - 2.0 * s[c]

    v2c = np.zeros(E, dtype=np.float64)
    c2v = np.zeros(E, dtype=np.float64)
    for e in range(E):
        lv = llr_ch[var_idx[e]]
        if lv > 30.0:
            lv = 30.0
        elif lv < -30.0:
            lv = -30.0
        v2c[e] = lv

    lp = llr_ch.copy()
    la_buf = np.empty(max_deg, dtype=np.float64)
    ng_buf = np.empty(max_deg, dtype=np.int8)
    z_buf = np.empty(max_deg, dtype=np.int8)
    z_hist = np.zeros((4, n), dtype=np.uint8)
    one_m = 1.0 - damp

    for it in range(max_iter):
        if not is_layered:
            for c in range(m):
                start = cptr[c]
                end = cptr[c + 1]
                deg = end - start
                if deg == 0:
                    continue
                sum_la = 0.0
                sum_ng = 0
                sum_z = 0
                for k in range(deg):
                    e = cedges[start + k]
                    t = math.tanh(0.5 * v2c[e])
                    if t == 0.0:
                        sum_z += 1
                        z_buf[k] = 1
                        la_k = math.log(1e-15)
                        ng_k = 0
                    else:
                        z_buf[k] = 0
                        at = abs(t)
                        if at < 1e-15:
                            at = 1e-15
                        la_k = math.log(at)
                        ng_k = 1 if t < 0.0 else 0
                    la_buf[k] = la_k
                    ng_buf[k] = ng_k
                    sum_la += la_k
                    sum_ng ^= ng_k
                sc = s_sign[c]
                for k in range(deg):
                    e = cedges[start + k]
                    if (sum_z - z_buf[k]) > 0:
                        c2v[e] = 0.0
                    else:
                        prod = math.exp(sum_la - la_buf[k]) * (1.0 - 2.0 * (sum_ng ^ ng_buf[k])) * sc
                        if prod > 1.0 - 1e-12:
                            prod = 1.0 - 1e-12
                        elif prod < -1.0 + 1e-12:
                            prod = -1.0 + 1e-12
                        c2v[e] = 2.0 * math.atanh(prod)

            for v in range(n):
                acc = llr_ch[v]
                for idx in range(vptr[v], vptr[v + 1]):
                    acc += c2v[vedges[idx]]
                lp[v] = acc
                z_hat[v] = 1 if acc < 0.0 else 0
        else:
            for c in range(m):
                start = cptr[c]
                end = cptr[c + 1]
                deg = end - start
                if deg == 0:
                    continue
                for idx in range(start, end):
                    e = cedges[idx]
                    v = var_idx[e]
                    raw = lp[v] - c2v[e]
                    nv = one_m * raw + damp * v2c[e] if damp > 0.0 else raw
                    if nv > 30.0:
                        nv = 30.0
                    elif nv < -30.0:
                        nv = -30.0
                    v2c[e] = nv

                sum_la = 0.0
                sum_ng = 0
                sum_z = 0
                for k in range(deg):
                    e = cedges[start + k]
                    t = math.tanh(0.5 * v2c[e])
                    if t == 0.0:
                        sum_z += 1
                        z_buf[k] = 1
                        la_k = math.log(1e-15)
                        ng_k = 0
                    else:
                        z_buf[k] = 0
                        at = abs(t)
                        if at < 1e-15:
                            at = 1e-15
                        la_k = math.log(at)
                        ng_k = 1 if t < 0.0 else 0
                    la_buf[k] = la_k
                    ng_buf[k] = ng_k
                    sum_la += la_k
                    sum_ng ^= ng_k
                sc = s_sign[c]
                for k in range(deg):
                    e = cedges[start + k]
                    v = var_idx[e]
                    if (sum_z - z_buf[k]) > 0:
                        nc = 0.0
                    else:
                        prod = math.exp(sum_la - la_buf[k]) * (1.0 - 2.0 * (sum_ng ^ ng_buf[k])) * sc
                        if prod > 1.0 - 1e-12:
                            prod = 1.0 - 1e-12
                        elif prod < -1.0 + 1e-12:
                            prod = -1.0 + 1e-12
                        nc = 2.0 * math.atanh(prod)
                    lp[v] += nc - c2v[e]
                    c2v[e] = nc

            for v in range(n):
                z_hat[v] = 1 if lp[v] < 0.0 else 0

        ok = True
        for c in range(m):
            par = 0
            for idx in range(cptr[c], cptr[c + 1]):
                par ^= z_hat[var_idx[cedges[idx]]]
            if par != s[c]:
                ok = False
                break
        if ok:
            return z_hat, True, it + 1, False

        if it == max_iter - 1:
            osc = _numba_detect_oscillation(z_hat, z_hist, it)
            return z_hat, False, max_iter, osc

        slot = it & 3
        for v in range(n):
            z_hist[slot, v] = z_hat[v]

        if not is_layered:
            for e in range(E):
                v = var_idx[e]
                raw = lp[v] - c2v[e]
                nv = one_m * raw + damp * v2c[e] if damp > 0.0 else raw
                if nv > 30.0:
                    nv = 30.0
                elif nv < -30.0:
                    nv = -30.0
                v2c[e] = nv

    return z_hat, False, max_iter, False


@njit(cache=True, parallel=True)
def _numba_bp2_ensemble_batch(
    s_batch: np.ndarray,
    n: int,
    var_idx: np.ndarray,
    cptr: np.ndarray,
    cedges: np.ndarray,
    vptr: np.ndarray,
    vedges: np.ndarray,
    llr_ch_ens: np.ndarray,
    damps: np.ndarray,
    max_iter: int,
    is_layered: bool,
    max_deg: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    B = s_batch.shape[0]
    M = llr_ch_ens.shape[0]
    z_out = np.zeros((B, n), dtype=np.uint8)
    conv_out = np.zeros(B, dtype=np.bool_)
    rounds_out = np.zeros(B, dtype=np.int32)
    osc_out = np.zeros(B, dtype=np.bool_)

    for b in prange(B):
        best_wt = n + 1
        any_conv = False
        max_r = 0
        osc_votes = 0
        unconv_cnt = 0
        best_z = np.zeros(n, dtype=np.uint8)
        for m in range(M):
            zm, cm, rm, om = _numba_bp2_single(
                s_batch[b], n, var_idx, cptr, cedges, vptr, vedges,
                llr_ch_ens[m], damps[m], max_iter, is_layered, max_deg,
            )
            if rm > max_r:
                max_r = rm
            if cm:
                wt = 0
                for v in range(n):
                    wt += zm[v]
                if not any_conv or wt < best_wt:
                    any_conv = True
                    best_wt = wt
                    for v in range(n):
                        best_z[v] = zm[v]
            else:
                if m == 0 and not any_conv:
                    for v in range(n):
                        best_z[v] = zm[v]
                unconv_cnt += 1
                if om:
                    osc_votes += 1

        for v in range(n):
            z_out[b, v] = best_z[v]
        conv_out[b] = any_conv
        rounds_out[b] = max_r
        osc_out[b] = False if any_conv else (2 * osc_votes >= unconv_cnt if unconv_cnt > 0 else False)

    return z_out, conv_out, rounds_out, osc_out


class BinaryBPEngine:
    """Fast Numba binary sum-product BP2 decoder (Flooding or Layered)."""

    def __init__(self, H: np.ndarray):
        self.H = (np.asarray(H, dtype=np.uint8) & 1)
        self.m, self.n, self.chk, self.var = _csr_edges(self.H)
        self._cptr, self._cedges = _csr_adj(self.chk, self.m)
        self._vptr, self._vedges = _csr_adj(self.var, self.n)
        self._max_deg = max(1, int(self.H.sum(axis=1).max()) if self.m > 0 else 0)

    def decode_batch(
        self,
        s_batch: np.ndarray,
        llr_ch_ens: np.ndarray,
        damps: np.ndarray | float = 0.0,
        max_iter: int = 50,
        schedule: str = "flooding",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if schedule not in ("flooding", "layered"):
            raise ValueError(f"Unsupported schedule {schedule!r}")
        sb = np.ascontiguousarray(s_batch, dtype=np.uint8)
        if sb.shape[1] != self.m:
            raise ValueError(f"Syndrome width {sb.shape[1]} != parity checks {self.m}")
        ll = np.asarray(llr_ch_ens, dtype=np.float64)
        if ll.ndim == 1:
            ll = ll[None, :]
        if ll.ndim != 2 or ll.shape[1] != self.n:
            raise ValueError(f"Expected llr_ch_ens shape (M, {self.n}); got {ll.shape}")
        M = ll.shape[0]
        damp_arr = np.broadcast_to(np.asarray(damps, dtype=np.float64), (M,)).copy()
        if np.any((damp_arr < 0.0) | (damp_arr >= 1.0)):
            raise ValueError(f"damps must lie in [0, 1); got {damp_arr}")
        return _numba_bp2_ensemble_batch(
            sb, self.n, self.var, self._cptr, self._cedges, self._vptr, self._vedges,
            np.ascontiguousarray(ll, dtype=np.float64), damp_arr,
            int(max_iter), schedule == "layered", self._max_deg,
        )


def build_asced_rows(
    H: np.ndarray,
    delta: int = 3,
    mode: str = "cycle_targeted",
    seed: int = 0,
    H_stab: np.ndarray | None = None,
) -> np.ndarray:
    """Construct delta independent virtual rows outside rowspace(H); cycle_targeted minimizes induced 4-cycles."""
    if mode not in ("random_sparse", "cycle_targeted"):
        raise ValueError(f"mode must be 'random_sparse' or 'cycle_targeted'; got {mode!r}")
    delta_i = int(delta)
    if delta_i < 1:
        raise ValueError(f"delta must be >= 1; got {delta}")

    H_u8 = (np.asarray(H, dtype=np.uint8) & 1)
    n = H_u8.shape[1]
    rng = np.random.default_rng(seed)

    cur_mat = H_u8.copy()
    cur_rk = gf2_rank(cur_mat)
    stab_u8 = (np.asarray(H_stab, dtype=np.uint8) & 1) if H_stab is not None else None
    stab_imgs = np.zeros((0, stab_u8.shape[0]), dtype=np.uint8) if stab_u8 is not None else None
    cur_stab_rk = 0

    rows: list[np.ndarray] = []
    for trial in range(5000):
        if len(rows) == delta_i:
            break
        cand = np.zeros(n, dtype=np.uint8)
        w_cand = 5 if n >= 5 else max(2, n // 2)
        if mode == "cycle_targeted" and trial < 2500:
            # Greedily select qubits having zero common checks in cur_mat -> 0 new binary 4-cycles
            co_nbrs = np.zeros(n, dtype=bool)
            chosen: list[int] = []
            for _ in range(w_cand):
                elig = np.nonzero(~co_nbrs)[0]
                if len(elig) == 0:
                    break
                v = int(rng.choice(elig))
                chosen.append(v)
                co_nbrs[v] = True
                shared_chk = cur_mat[:, v] == 1
                if shared_chk.any():
                    co_nbrs |= cur_mat[shared_chk].any(axis=0)
            if len(chosen) < (4 if n >= 5 else w_cand) and trial < 1800:
                continue
            if not chosen:
                continue
            cand[chosen] = 1
        elif trial < 3200:
            cand[rng.choice(n, size=w_cand, replace=False)] = 1
        else:
            cand = rng.integers(0, 2, size=n, dtype=np.uint8)
            if not cand.any():
                continue

        test_mat = np.vstack([cur_mat, cand[None, :]])
        new_rk = gf2_rank(test_mat)
        if new_rk != cur_rk + 1:
            continue

        if stab_u8 is not None:
            img = ((stab_u8.astype(np.int32) @ cand.astype(np.int32)) & 1).astype(np.uint8)
            test_stab = img[None, :] if stab_imgs.shape[0] == 0 else np.vstack([stab_imgs, img[None, :]])
            new_stab_rk = gf2_rank(test_stab)
            if new_stab_rk != cur_stab_rk + 1:
                continue
            stab_imgs = test_stab
            cur_stab_rk = new_stab_rk

        rows.append(cand)
        cur_mat = test_mat
        cur_rk = new_rk

    if len(rows) != delta_i:
        raise RuntimeError(f"Could only construct {len(rows)}/{delta_i} independent aSCED rows")
    return np.vstack(rows).astype(np.uint8)


def decode_pure_z_asced(
    H: np.ndarray,
    s_batch: np.ndarray,
    p_z: float,
    A: np.ndarray,
    max_iter: int = 50,
    schedule: str = "flooding",
    damp: float = 0.0,
    return_osc: bool = False,
):
    """Decode pure-Z syndromes via true 2^delta affine-subcode branching on H_aug=[H; A]."""
    pz = _validate_prob(p_z, "p_z")
    H_u8 = (np.asarray(H, dtype=np.uint8) & 1)
    A_u8 = (np.asarray(A, dtype=np.uint8) & 1)
    m, n = H_u8.shape
    delta = A_u8.shape[0]
    if A_u8.shape[1] != n:
        raise ValueError(f"A width {A_u8.shape[1]} != H width {n}")
    sb = np.ascontiguousarray(s_batch, dtype=np.uint8)
    if sb.ndim != 2 or sb.shape[1] != m:
        raise ValueError(f"Expected s_batch shape (B, {m}); got {sb.shape}")

    H_aug = np.vstack([H_u8, A_u8]).astype(np.uint8)
    eng = BinaryBPEngine(H_aug)
    M = 1 << delta
    llr_ch = np.full((1, n), math.log((1.0 - pz) / pz), dtype=np.float64)

    B = sb.shape[0]
    z_out = np.zeros((B, n), dtype=np.uint8)
    conv_out = np.zeros(B, dtype=bool)
    rounds_out = np.zeros(B, dtype=np.int32)
    osc_out = np.zeros(B, dtype=bool)

    nz_idx = np.nonzero(np.any(sb != 0, axis=1))[0]
    z_mask = ~np.any(sb != 0, axis=1)
    conv_out[z_mask] = True
    if len(nz_idx) == 0:
        return (z_out, conv_out, rounds_out, osc_out) if return_osc else (z_out, conv_out, rounds_out)

    sb_nz = sb[nz_idx]
    Bn = len(nz_idx)
    branch_bits = np.array(
        [[(b_idx >> i) & 1 for i in range(delta)] for b_idx in range(M)],
        dtype=np.uint8,
    )
    s_rep = np.repeat(sb_nz[:, None, :], M, axis=1)
    b_rep = np.broadcast_to(branch_bits[None, :, :], (Bn, M, delta))
    s_aug = np.concatenate([s_rep, b_rep], axis=2).reshape(Bn * M, m + delta)

    z_flat, _, r_flat, osc_flat = eng.decode_batch(
        s_aug, llr_ch, damps=float(damp), max_iter=int(max_iter), schedule=schedule
    )
    z_all = z_flat.reshape(Bn, M, n)
    r_all = r_flat.reshape(Bn, M)
    osc_all = osc_flat.reshape(Bn, M)

    # Strictly enforce satisfaction of ORIGINAL parity checks H @ z_hat == s_orig
    orig_syn = (z_all.reshape(Bn * M, n).astype(np.int32) @ H_u8.T.astype(np.int32)) & 1
    valid_orig = np.all(orig_syn.reshape(Bn, M, m) == sb_nz[:, None, :], axis=2)
    weights = z_all.sum(axis=2)

    for li, b in enumerate(nz_idx):
        if np.any(valid_orig[li]):
            valid_idx = np.nonzero(valid_orig[li])[0]
            best_m = int(valid_idx[int(np.argmin(weights[li, valid_idx]))])
            z_out[b] = z_all[li, best_m]
            conv_out[b] = True
            rounds_out[b] = int(r_all[li].max())
            osc_out[b] = False
        else:
            z_out[b] = z_all[li, int(np.argmin(weights[li]))]
            conv_out[b] = False
            rounds_out[b] = int(r_all[li].max())
            osc_out[b] = bool(2 * int(osc_all[li].sum()) >= M)

    return (z_out, conv_out, rounds_out, osc_out) if return_osc else (z_out, conv_out, rounds_out)


# =====================================================================
# Task 4: Differentiable Degeneracy-Aware PyTorch Neural-BP Ensemble
# =====================================================================

def _support_index_table(mat: np.ndarray) -> torch.Tensor:
    """Return padded (rows, max_weight) tensor pointing to column index n for padding."""
    M_u8 = (np.asarray(mat, dtype=np.uint8) & 1)
    rows, cols = M_u8.shape
    if rows == 0:
        return torch.zeros((0, 1), dtype=torch.long)
    max_w = max(1, int(M_u8.sum(axis=1).max()))
    tbl = np.full((rows, max_w), cols, dtype=np.int64)
    for r in range(rows):
        idx = np.nonzero(M_u8[r])[0]
        tbl[r, :len(idx)] = idx
    return torch.tensor(tbl, dtype=torch.long)


def logical_coset_loss(
    p_err: torch.Tensor,
    e_true: torch.Tensor,
    H: np.ndarray,
    L_opp: np.ndarray,
    lam_synd: float = 1.0,
    reduce_mean: bool = True,
    h_idx: torch.Tensor | None = None,
    l_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    """Stabilizer-invariant soft parity loss combining check syndromes and conjugate logical parities."""
    if p_err.shape != e_true.shape:
        raise ValueError(f"p_err shape {p_err.shape} != e_true shape {e_true.shape}")
    device = p_err.device
    ones = torch.ones((*p_err.shape[:-1], 1), dtype=p_err.dtype, device=device)
    m_pred = torch.cat([1.0 - 2.0 * p_err, ones], dim=-1)
    m_true = torch.cat([1.0 - 2.0 * e_true, ones], dim=-1)

    h_tbl = h_idx if h_idx is not None else _support_index_table(H).to(device)
    l_tbl = l_idx if l_idx is not None else _support_index_table(L_opp).to(device)

    if h_tbl.shape[0] > 0:
        s_pred = m_pred[..., h_tbl].prod(dim=-1)
        s_true = m_true[..., h_tbl].prod(dim=-1)
        synd_loss = 0.5 * (1.0 - s_true * s_pred).mean(dim=-1)
    else:
        synd_loss = torch.zeros(p_err.shape[:-1], dtype=p_err.dtype, device=device)

    if l_tbl.shape[0] > 0:
        l_pred = m_pred[..., l_tbl].prod(dim=-1)
        l_true = m_true[..., l_tbl].prod(dim=-1)
        coset_loss = 0.5 * (1.0 - l_true * l_pred).mean(dim=-1)
    else:
        coset_loss = torch.zeros(p_err.shape[:-1], dtype=p_err.dtype, device=device)

    total = coset_loss + float(lam_synd) * synd_loss
    return total.mean() if reduce_mean else total


class NeuralBPEnsemble(nn.Module):
    """Vectorized M-head unrolled Normalized Min-Sum BP with learnable Relay-style memory."""

    def __init__(
        self,
        H: np.ndarray,
        num_heads: int = 8,
        num_iters: int = 20,
        init_alpha: float | None = None,
        init_gamma: float | None = None,
        seed: int = 0,
    ):
        super().__init__()
        H_u8 = (np.asarray(H, dtype=np.uint8) & 1)
        m, n, chk, var = _csr_edges(H_u8)
        E = len(var)
        self.H_u8 = H_u8
        self.m = m
        self.n = n
        self.E = E
        self.num_heads = int(num_heads)
        self.num_iters = int(num_iters)

        max_dc = max(1, int(H_u8.sum(axis=1).max()) if m > 0 else 0)
        max_dv = max(1, int(H_u8.sum(axis=0).max()) if n > 0 else 0)
        chk_edge_tbl = np.full((m, max_dc), E, dtype=np.int64)
        chk_pos = np.zeros(m, dtype=np.int64)
        chk_flat_of_edge = np.zeros(E, dtype=np.int64)
        for e in range(E):
            c = int(chk[e])
            p = int(chk_pos[c])
            chk_edge_tbl[c, p] = e
            chk_flat_of_edge[e] = c * max_dc + p
            chk_pos[c] += 1

        var_edge_tbl = np.full((n, max_dv), E, dtype=np.int64)
        var_pos = np.zeros(n, dtype=np.int64)
        for e in range(E):
            v = int(var[e])
            var_edge_tbl[v, var_pos[v]] = e
            var_pos[v] += 1

        self.register_buffer("H_t", torch.tensor(H_u8, dtype=torch.float32))
        self.register_buffer("var_of_edge", torch.tensor(var, dtype=torch.long))
        self.register_buffer("chk_edge_tbl", torch.tensor(chk_edge_tbl, dtype=torch.long))
        self.register_buffer("chk_pad_mask", torch.tensor(chk_edge_tbl == E, dtype=torch.bool))
        self.register_buffer("chk_flat_of_edge", torch.tensor(chk_flat_of_edge, dtype=torch.long))
        self.register_buffer("var_edge_tbl", torch.tensor(var_edge_tbl, dtype=torch.long))
        self.register_buffer("arange_dc", torch.arange(max_dc, dtype=torch.long).view(1, 1, 1, max_dc))

        rng = np.random.default_rng(seed)
        if init_alpha is not None:
            a_arr = np.full((self.num_heads, self.num_iters), float(init_alpha), dtype=np.float64)
        else:
            a_arr = np.clip(0.85 + rng.normal(0.0, 0.08, size=(self.num_heads, self.num_iters)), 0.4, 1.3)
            a_arr[0, :] = 0.85

        gamma_steps = max(0, self.num_iters - 1)
        if init_gamma is not None:
            g_arr = np.full((self.num_heads, gamma_steps), float(init_gamma), dtype=np.float64)
        else:
            # Diverse heterogeneous memory initialization covering negative and positive regimes (T-1 transitions)
            g_bases = np.linspace(-0.20, 0.35, self.num_heads)
            g_bases[0] = 0.0
            g_arr = np.broadcast_to(g_bases[:, None], (self.num_heads, gamma_steps)).copy()

        raw_a = np.log(np.expm1(np.maximum(a_arr, 1e-4)))
        raw_g = np.arctanh(np.clip(g_arr / 0.85, -0.99, 0.99))
        self.raw_alpha = nn.Parameter(torch.tensor(raw_a, dtype=torch.float32))
        self.raw_gamma = nn.Parameter(torch.tensor(raw_g, dtype=torch.float32))
        self._max_dc = max_dc

    def alphas_gammas(self) -> tuple[torch.Tensor, torch.Tensor]:
        alphas = F.softplus(self.raw_alpha)
        gammas = 0.85 * torch.tanh(self.raw_gamma)
        return alphas, gammas

    def forward_trajectory_lps(
        self, s_batch: np.ndarray | torch.Tensor, l_ch: np.ndarray | torch.Tensor
    ) -> torch.Tensor:
        """Return posterior LLR trajectory shape (B, M, T, n)."""
        s_t = torch.as_tensor(s_batch, dtype=torch.float32, device=self.raw_alpha.device)
        l_t = torch.as_tensor(l_ch, dtype=torch.float32, device=self.raw_alpha.device)
        B = s_t.shape[0]
        M = self.num_heads
        if l_t.ndim == 1:
            l_bm = l_t.view(1, 1, self.n).expand(B, M, self.n)
        elif l_t.ndim == 2:
            l_bm = l_t.unsqueeze(1).expand(B, M, self.n)
        else:
            l_bm = l_t

        synd_sign = (1.0 - 2.0 * s_t).view(B, 1, self.m, 1)  # +1 for even, -1 for odd
        alphas, gammas = self.alphas_gammas()

        v2c = l_bm[:, :, self.var_of_edge]
        dummy_inf = torch.full((B, M, 1), 1e6, dtype=torch.float32, device=s_t.device)
        dummy_zero = torch.zeros((B, M, 1), dtype=torch.float32, device=s_t.device)

        lp_steps: list[torch.Tensor] = []
        for t in range(self.num_iters):
            v2c_pad = torch.cat([v2c, dummy_inf], dim=-1)
            vals = v2c_pad[:, :, self.chk_edge_tbl]  # (B, M, m, max_dc)
            mags = vals.abs()
            # Neutral sign +1 on padded positions
            sgns = torch.where(
                self.chk_pad_mask.view(1, 1, self.m, -1) | (vals >= 0.0),
                1.0,
                -1.0,
            )
            tot_sgn = sgns.prod(dim=-1, keepdim=True) * synd_sign
            ex_sgn = tot_sgn * sgns

            if self._max_dc >= 2:
                vals_top2, idx_top2 = torch.topk(mags, k=2, dim=-1, largest=False)
                min1 = vals_top2[..., 0:1]
                min2 = vals_top2[..., 1:2]
                arg1 = idx_top2[..., 0:1]
                ex_min = torch.where(self.arange_dc == arg1, min2, min1).clamp(max=30.0)
            else:
                # Degree-1 check nodes receive full certainty from check parity target
                ex_min = torch.full_like(vals, 30.0)

            ex_msg = alphas[:, t].view(1, M, 1, 1) * ex_sgn * ex_min
            c2v = ex_msg.reshape(B, M, -1)[:, :, self.chk_flat_of_edge]

            c2v_pad = torch.cat([c2v, dummy_zero], dim=-1)
            var_sum = c2v_pad[:, :, self.var_edge_tbl].sum(dim=-1)
            lp = l_bm + var_sum
            lp_steps.append(lp)

            if t < self.num_iters - 1:
                raw_v2c = lp[:, :, self.var_of_edge] - c2v
                g_t = gammas[:, t].view(1, M, 1)
                v2c = ((1.0 - g_t) * raw_v2c + g_t * v2c).clamp(-30.0, 30.0)

        return torch.stack(lp_steps, dim=2)  # (B, M, T, n)

    def forward_probs(
        self, s_batch: np.ndarray | torch.Tensor, l_ch: np.ndarray | torch.Tensor
    ) -> torch.Tensor:
        """Return final-iteration error probabilities sigma(-lp) with shape (B, M, n)."""
        lp_traj = self.forward_trajectory_lps(s_batch, l_ch)
        return torch.sigmoid(-lp_traj[:, :, -1, :])


def train_neural_bp_ensemble(
    H: np.ndarray,
    L_opp: np.ndarray,
    p_z_train: float,
    num_heads: int = 8,
    num_iters: int = 25,
    train_seed: int = 101,
    steps: int = 90,
    batch_size: int = 64,
    lr: float = 0.04,
    lam_synd: float = 1.0,
    tau: float = 0.05,
) -> tuple[NeuralBPEnsemble, list[float]]:
    """Train NeuralBPEnsemble on hard-mined train_seed shots with degeneracy-invariant coset loss."""
    pz = _validate_prob(p_z_train, "p_z_train")
    torch.manual_seed(int(train_seed))
    rng = np.random.default_rng(int(train_seed))
    model = NeuralBPEnsemble(H, num_heads=num_heads, num_iters=num_iters, seed=train_seed)
    opt = torch.optim.Adam(model.parameters(), lr=float(lr))
    H_u8 = (np.asarray(H, dtype=np.uint8) & 1)
    m, n = H_u8.shape
    l_ch_val = math.log((1.0 - pz) / pz)
    l_ch = np.full(n, l_ch_val, dtype=np.float32)

    # Pre-mine non-trivial shots from a separate training error stream (zero test leakage)
    pool_n = 4000
    z_pool = sample_pure_z_batch(rng, pool_n, n, min(0.25, max(pz, 0.055)))
    s_pool = ((z_pool.astype(np.int32) @ H_u8.T.astype(np.int32)) & 1).astype(np.uint8)
    eng_mine = BinaryBPEngine(H_u8)
    _, cv_pool, *_ = eng_mine.decode_batch(
        s_pool, np.full((1, n), l_ch_val), damps=0.0, max_iter=int(num_iters), schedule="flooding"
    )
    nz_mask = np.any(s_pool != 0, axis=1)
    hard_idx = np.nonzero(~cv_pool & nz_mask)[0]
    easy_idx = np.nonzero(cv_pool & nz_mask)[0]
    if len(hard_idx) >= 32:
        keep_easy = easy_idx[: min(len(easy_idx), max(len(hard_idx), 256))]
        sel_idx = np.concatenate([hard_idx, keep_easy])
        z_train_pool = z_pool[sel_idx]
        s_train_pool = s_pool[sel_idx]
    else:
        z_train_pool = z_pool[nz_mask] if nz_mask.any() else z_pool
        s_train_pool = s_pool[nz_mask] if nz_mask.any() else s_pool

    h_idx_t = _support_index_table(H_u8)
    l_idx_t = _support_index_table(L_opp)
    log_m = math.log(max(1, model.num_heads))
    losses: list[float] = []
    N_pool = len(z_train_pool)

    for _ in range(int(steps)):
        mb = rng.choice(N_pool, size=min(int(batch_size), N_pool), replace=(N_pool < batch_size))
        zb = z_train_pool[mb]
        sb = s_train_pool[mb]
        opt.zero_grad()
        lp_traj = model.forward_trajectory_lps(sb, l_ch)
        # Supervise last 3 iterations jointly to break cyclic oscillations smoothly
        p_late = torch.sigmoid(-lp_traj[:, :, -3:, :])  # (B, M, 3, n)
        z_rep = torch.tensor(zb[:, None, None, :], dtype=torch.float32).expand_as(p_late)
        l_coset_late = logical_coset_loss(
            p_late, z_rep, H_u8, L_opp, lam_synd=lam_synd, reduce_mean=False, h_idx=h_idx_t, l_idx=l_idx_t
        ).mean(dim=2)  # (B, M)

        # Smooth sin^2 check loss supplies non-vanishing gradients when >=2 bits sit at p=0.5
        p_pad = torch.cat([p_late[:, :, -1, :], torch.zeros((len(mb), model.num_heads, 1))], dim=-1)
        soft_wt = p_pad[:, :, h_idx_t].sum(dim=-1)  # (B, M, m)
        sb_t = torch.tensor(sb[:, None, :], dtype=torch.float32)
        sin2_loss = (torch.sin(0.5 * math.pi * (sb_t - soft_wt)) ** 2).mean(dim=-1)

        loss_heads = l_coset_late + 0.5 * sin2_loss
        soft_min = -float(tau) * (torch.logsumexp(-loss_heads / float(tau), dim=1) - log_m)
        loss = (0.3 * loss_heads.mean(dim=1) + 0.7 * soft_min).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        losses.append(float(loss.item()))
    return model, losses


@torch.no_grad()
def decode_neural_bp_ensemble_batch(
    model: NeuralBPEnsemble, s_batch: np.ndarray, p_z: float, batch_chunk: int = 512, return_osc: bool = False
):
    """Decode pure-Z syndromes using anytime min-weight valid selection across Neural-BP heads."""
    pz = _validate_prob(p_z, "p_z")
    H_u8 = model.H_u8
    m, n = H_u8.shape
    sb = np.ascontiguousarray(s_batch, dtype=np.uint8)
    if sb.ndim != 2 or sb.shape[1] != m:
        raise ValueError(f"Expected s_batch shape (B, {m}); got {sb.shape}")
    B = sb.shape[0]
    M = model.num_heads
    T = model.num_iters
    l_ch = np.full(n, math.log((1.0 - pz) / pz), dtype=np.float32)

    z_out = np.zeros((B, n), dtype=np.uint8)
    conv_out = np.zeros(B, dtype=bool)
    rounds_out = np.zeros(B, dtype=np.int32)
    osc_out = np.zeros(B, dtype=bool)

    for s0 in range(0, B, int(batch_chunk)):
        s1 = min(B, s0 + int(batch_chunk))
        sub = sb[s0:s1]
        nz_idx = np.nonzero(np.any(sub != 0, axis=1))[0]
        if len(nz_idx) == 0:
            conv_out[s0:s1] = True
            rounds_out[s0:s1] = 0
            continue

        conv_out[s0:s1] = True
        rounds_out[s0:s1] = 0
        sub_nz = sub[nz_idx]
        lp_traj = model.forward_trajectory_lps(sub_nz, l_ch).cpu().numpy()  # (Bn, M, T, n)
        z_hard = (lp_traj < 0.0).astype(np.uint8)
        Bn = len(nz_idx)
        syn_all = ((z_hard.reshape(-1, n).astype(np.int32) @ H_u8.T.astype(np.int32)) & 1).reshape(Bn, M, T, m)
        ok_all = np.all(syn_all == sub_nz[:, None, None, :], axis=3)

        for local_i, b_sub in enumerate(nz_idx):
            b = s0 + int(b_sub)
            best_wt = n + 1
            found = False
            max_r = 0
            osc_votes = 0
            for h_idx in range(M):
                conv_steps = np.nonzero(ok_all[local_i, h_idx])[0]
                if conv_steps.size > 0:
                    t_hit = int(conv_steps[0])
                    r_hit = t_hit + 1
                    if r_hit > max_r:
                        max_r = r_hit
                    cand = z_hard[local_i, h_idx, t_hit]
                    wt = int(cand.sum())
                    if not found or wt < best_wt:
                        found = True
                        best_wt = wt
                        z_out[b] = cand
                else:
                    max_r = T
                    final_step = z_hard[local_i, h_idx, T - 1]
                    for back in range(1, min(5, T)):
                        if np.array_equal(final_step, z_hard[local_i, h_idx, T - 1 - back]):
                            osc_votes += 1
                            break
            if not found:
                z_out[b] = z_hard[local_i, 0, T - 1]
                conv_out[b] = False
                rounds_out[b] = T
                osc_out[b] = (2 * osc_votes >= M)
            else:
                conv_out[b] = True
                rounds_out[b] = max_r
                osc_out[b] = False
    return (z_out, conv_out, rounds_out, osc_out) if return_osc else (z_out, conv_out, rounds_out)




"""
Physical model of a bird (or dinosaur) call:
  self-oscillating vibrating flap (Titze-style one-mass + mucosal delay)
  -> lossy digital-waveguide airway (source end, open far end)
  -> radiation from the opening.
Source and tube are coupled through the pressure reflected back to the source.
"""
import numpy as np
from numba import njit
from scipy.signal import lfilter

RHO = 1.14
C = 350.0


def loop_filter_coeffs(L, a, fs, loss_mult=1.0, band=(100.0, 1000.0)):
    """One-pole lowpass g*(1-b)/(1-b z^-1) fitted to round-trip viscothermal
    wall loss exp(-2*L*alpha(f)), alpha = 2.97e-5*sqrt(f)/a (Np/m)."""
    def H(f):
        return np.exp(-2 * L * loss_mult * 2.97e-5 * np.sqrt(f) / a)
    f1, f2 = band
    h1, h2 = H(f1), H(f2)

    def mag(b, f):
        w = 2 * np.pi * f / fs
        return (1 - b) / np.sqrt(1 - 2 * b * np.cos(w) + b * b)
    lo, hi = 0.0, 0.99999
    for _ in range(200):
        b = 0.5 * (lo + hi)
        if mag(b, f2) / mag(b, f1) > h2 / h1:
            lo = b
        else:
            hi = b
    g = h1 / mag(b, f1)
    return g, b


@njit(cache=True)
def simulate(fs, n, Ps_env, flab_env, L, a, tube_on, Pn,
             Q=4.0, w_lab=8e-3, d_lab=2e-3, t_lab=1.5e-3, x0=0.05e-3,
             tau=0.12e-3, gl=0.95, bl=0.5, xnl=0.3e-3):
    rho, c = 1.14, 350.0
    A = np.pi * a * a
    Z0 = rho * c / A
    D = int(round(L / c * fs))
    fwd = np.zeros(D + 2)
    bwd = np.zeros(D + 2)
    ip = 0
    lp_state = 0.0
    m = 1050.0 * w_lab * d_lab * t_lab
    Aeff = w_lab * d_lab
    x = 0.0
    v = 0.0
    dt = 1.0 / fs
    out = np.zeros(n)
    pin = np.zeros(n)
    Ug = np.zeros(n)
    xs = np.zeros(n)
    prev_Uend = 0.0
    for i in range(n):
        Ps = Ps_env[i]
        wn = 2 * np.pi * flab_env[i]
        k = m * wn * wn
        r = m * wn / Q
        p_minus = bwd[ip] if tube_on else 0.0
        a1 = 2 * w_lab * max(x0 + x + tau * v, 0.0)
        a2 = 2 * w_lab * max(x0 + x - tau * v, 0.0)
        amin = min(a1, a2)
        if amin > 0.0:
            aa = rho / (2 * amin * amin)
            bb = Z0
            cc = -(Ps - 2 * p_minus)
            disc = bb * bb - 4 * aa * cc
            if disc > 0 and cc < 0:
                U = (-bb + np.sqrt(disc)) / (2 * aa)
            else:
                U = 0.0
        else:
            U = 0.0
        p0 = 2 * p_minus + Z0 * U
        if a1 > 1e-12:
            ratio = min(max(1.0 - a2 / a1, -1.0), 1.0)
            Pg = p0 + (Ps - p0) * ratio
        else:
            Pg = p0
        F = (Pg + Pn[i]) * Aeff
        acc = (F - k * x * (1.0 + (x / xnl) ** 2) - r * v) / m
        if x0 + x < 0.0:
            acc -= 3.0 * k * (x0 + x) / m
        v += acc * dt
        x += v * dt
        p_plus = p_minus + Z0 * U
        j = (ip + D) % (D + 2)
        arr_beak = fwd[ip]
        fwd[j] = p_plus
        lp_state = bl * lp_state + (1 - bl) * arr_beak
        refl = -gl * lp_state
        bwd[j] = refl
        Uend = (arr_beak - refl) / Z0 if tube_on else U
        out[i] = (Uend - prev_Uend) * fs
        prev_Uend = Uend
        pin[i] = p0
        Ug[i] = U
        xs[i] = x
        ip = (ip + 1) % (D + 2)
    return out, pin, Ug, xs


def run(fs, Ps_env, flab_env, L=1.5, a=6e-3, tube_on=True, loss_mult=1.0,
        turb=0.0, seed=0, a_loss=None, band=(100.0, 1000.0), **kw):
    g, b = loop_filter_coeffs(L, a if a_loss is None else a_loss, fs, loss_mult, band)
    rng = np.random.default_rng(seed)
    nz = lfilter([0.07], [1, -0.93], rng.standard_normal(len(Ps_env)))
    nz = nz / (np.std(nz) + 1e-12)
    Pn = turb * Ps_env * nz
    return simulate(fs, len(Ps_env), Ps_env, flab_env, L, a, tube_on, Pn,
                    gl=g, bl=b, **kw)


def f0_track(sig, fs, win=0.04, hop=0.005, fmin=200, fmax=2000):
    N = int(win * fs)
    H = int(hop * fs)
    t, f = [], []
    for s in range(0, len(sig) - N, H):
        seg = sig[s:s + N] * np.hanning(N)
        if np.sqrt(np.mean(seg ** 2)) < 1e-6 * np.max(np.abs(sig) + 1e-12):
            t.append((s + N / 2) / fs); f.append(np.nan); continue
        ac = np.correlate(seg, seg, 'full')[N - 1:]
        lo, hi = int(fs / fmax), int(fs / fmin)
        k = lo + np.argmax(ac[lo:hi])
        if ac[k] < 0.3 * ac[0] or k <= lo or k >= hi - 1:
            t.append((s + N / 2) / fs); f.append(np.nan); continue
        y0, y1, y2 = ac[k - 1], ac[k], ac[k + 1]
        dk = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
        t.append((s + N / 2) / fs); f.append(fs / (k + dk))
    return np.array(t), np.array(f)

"""Regenerate every sound and figure used on the explainer page."""
import os, sys, numpy as np, crane_model as cm, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.signal import decimate, spectrogram, welch
from scipy.io import wavfile
import warnings; warnings.filterwarnings('ignore')

OUT = sys.argv[1]
AUD = os.path.join(OUT, 'audio'); FIG = os.path.join(OUT, 'fig')
os.makedirs(AUD, exist_ok=True); os.makedirs(FIG, exist_ok=True)
RED, GREY, BLUE, OCH = '#d62839', '#8a8f96', '#2b5d8a', '#c98a1b'
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#444', 'axes.titlesize': 10, 'axes.titleweight': 'bold'})


def wav(name, y, fs=44100):
    y = y / np.max(np.abs(y)) * 0.8
    wavfile.write(os.path.join(AUD, name + '.wav'), fs, (y * 32767).astype(np.int16))
    return y


def spec(ax, y, fs, ylim, title, nper=2048, nov=1984, rng=60):
    f, t, S = spectrogram(y, fs, nperseg=nper, noverlap=nov)
    ax.pcolormesh(t, f, 10 * np.log10(S + 1e-16), vmin=10 * np.log10(S.max()) - rng, shading='auto', cmap='magma')
    ax.set_ylim(*ylim); ax.set_ylabel('Hz'); ax.set_title(title, loc='left')

fs = 176400
REC = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'recording')

# ---------- 1. sandhill rattle, before/after recalibration ----------
rng = np.random.default_rng(3)
def knob_map(mm):
    n = int(1.5 * fs); fl = np.linspace(200, 900, n); Ps = np.full(n, 3000.); Ps[:3000] = np.linspace(0, 3000, 3000)
    out, *_ = cm.run(fs, Ps, fl, tube_on=False, t_lab=1.5e-3 * mm); t, f = cm.f0_track(out, fs)
    k = np.interp(t, np.arange(n) / fs, fl); ok = np.isfinite(f)
    return np.maximum.accumulate(f[ok]), k[ok]
pulse, gap = 0.042, 0.020
pattern = [(500, 545)] * 3 + [(760, 810), (800, 840), (780, 820), (760, 800)] + [(520, 560)] * 2 + [(820, 860), (800, 840), (760, 790), (720, 760)]
Ps = [np.zeros(int(0.15 * fs))]; F = [np.full(int(0.15 * fs), 600.)]
for (a, b) in pattern * 2:
    m_ = int(pulse * fs); u = np.linspace(0, 1, m_)
    Ps.append((3600 if a < 650 else 4800) * np.sin(np.pi * u) ** 0.6); F.append(a + (b - a) * u)
    g = int(gap * fs); Ps.append(np.zeros(g)); F.append(np.full(g, b))
Ps.append(np.zeros(int(0.3 * fs))); F.append(np.full(int(0.3 * fs), 600.))
Ps = np.concatenate(Ps); Ftarget = np.concatenate(F)
Ps *= 1 + 0.03 * np.convolve(rng.standard_normal(len(Ps)), np.ones(300) / 17, 'same')
fr_, yr = wavfile.read(os.path.join(REC, 'sandhill_real.wav')); yr = yr.astype(float)[int(2.55 * fr_):int(4.45 * fr_)]
yr = wav('sandhill_real', yr)
fig, axs = plt.subplots(3, 1, figsize=(8, 7.2), sharey=True)
spec(axs[0], yr, 44100, (300, 2200), 'Real sandhill crane (Yellowstone recording)', rng=55)
for (name, title, mm, lm), ax in zip([('sandhill_model_before', 'Model before recalibration: pitch locks to two flat tones', 1, 1),
                                      ('sandhill_model_after', 'Model after recalibration: pulses glide like the real bird', 8, 3)], axs[1:]):
    fmap, kmap = knob_map(mm); knob = np.interp(Ftarget, fmap, kmap)
    out, *_ = cm.run(fs, Ps, knob, L=1.0, a=5e-3, loss_mult=lm, t_lab=1.5e-3 * mm, turb=0.05)
    y = wav(name, decimate(decimate(out, 2), 2)); spec(ax, y, 44100, (300, 2200), title, rng=55)
axs[-1].set_xlabel('seconds'); fig.tight_layout(); fig.savefig(os.path.join(FIG, 'rattle_compare.png'), dpi=150); plt.close(fig)
print('rattle done', flush=True)

# ---------- 2. whooping crane: predict with the sandhill calibration, then check ----------
from scipy.signal import butter, sosfiltfilt
def knob_map_p(mm, P):
    n = int(1.5 * fs); fl = np.linspace(200, 1800, n); Ps = np.full(n, P); Ps[:3000] = np.linspace(0, P, 3000)
    out, *_ = cm.run(fs, Ps, fl, tube_on=False, t_lab=1.5e-3 * mm); t, f = cm.f0_track(out, fs, fmin=150, fmax=2400)
    k = np.interp(t, np.arange(n) / fs, fl); ok = np.isfinite(f)
    return np.maximum.accumulate(f[ok]), k[ok]
# 3a. sweeps: first-pass vs calibrated, 1.5 m windpipe
fig, axs = plt.subplots(1, 2, figsize=(9.5, 4.2), sharey=True)
for ax, (mm, lm, P, title) in zip(axs, [(1, 1, 3000., 'First settings: pitch captured in steps'), (8, 3, 6000., 'Sandhill-calibrated: pitch follows the source')]):
    T = 3.0; n = int(T * fs); Ps = np.full(n, P); Ps[:4000] = np.linspace(0, P, 4000); fl = np.linspace(500, 1150, n)
    fm, km = knob_map_p(mm, P); knob = np.interp(fl, fm, km)
    for nm, kw, c in [('free source (no echoes)', dict(tube_on=False), GREY), ('1.5 m windpipe', dict(L=1.5, a=6e-3), RED), ('0.75 m (neck only)', dict(L=0.75, a=6e-3), BLUE)]:
        out, *_ = cm.run(fs, Ps, knob, loss_mult=lm, t_lab=1.5e-3 * mm, turb=0.05, **kw); t, f = cm.f0_track(out, fs, fmin=300, fmax=1600)
        ax.plot(np.interp(t, np.arange(n) / fs, fl), f, '.', ms=2.5, color=c, label=nm)
    for m in range(1, 40):
        fr = (2 * m - 1) * 350 / 6.0
        if 450 < fr < 1250: ax.axhline(fr, color=RED, lw=0.5, alpha=0.3)
    ax.set_xlim(500, 1150); ax.set_ylim(450, 1250); ax.set_xlabel('source tuning (Hz, without echoes)'); ax.set_title(title, loc='left')
axs[0].set_ylabel('pitch heard (Hz)'); axs[1].legend(markerscale=5, fontsize=8, frameon=False, loc='upper left')
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'crane_sweep.png'), dpi=150); plt.close(fig)
print('whooping sweeps done', flush=True)

# 3b. real whooping crane calls (xeno-canto XC329823, CC BY-NC-SA)
hpf = butter(4, 400, 'hp', fs=44100, output='sos')
fr1, w1 = wavfile.read(os.path.join(REC, 'XC329823_whooping.wav')); w1 = w1.astype(float)
def fade(y, fs, d=0.05):
    k = int(d * fs); r = np.linspace(0, 1, k); y = y.copy(); y[:k] *= r; y[-k:] *= r[::-1]; return y
wav('whooping_real_female', fade(sosfiltfilt(hpf, w1[int(2.45 * fr1):int(7.45 * fr1)]), fr1))
call = sosfiltfilt(hpf, w1[int(2.7 * fr1):int(3.4 * fr1)])
env_r = np.sqrt(np.convolve(call ** 2, np.ones(441) / 441, 'same')); env_r /= env_r.max(); te = np.arange(len(call)) / fr1
def hprof(x, fs_, f0):
    f, P = welch(x, fs_, nperseg=8192); h = np.array([10 * np.log10(P[(f > k * f0 - 40) & (f < k * f0 + 40)].max()) for k in range(1, 6)]); return h - h[0]
real_h = []
for a in [2.7, 4.8, 6.4, 8.7, 12.1, 23.6, 27.7]:
    seg = sosfiltfilt(hpf, w1[int(a * fr1):int((a + 0.75) * fr1)]); t, f = cm.f0_track(seg, fr1, win=0.02, hop=0.0025, fmin=600, fmax=1300)
    m = np.nanmedian(f[(t > 0.25) & (t < 0.45)]); real_h.append(hprof(seg[int(0.25 * fr1):int(0.45 * fr1)], fr1, m))
real_h = np.array(real_h)

# 3c. model calls following the real contour: calibrated (heavy) and light source
def model_call(mm, lm, P=6000.):
    dur = 0.62; n = int(dur * fs); tt = np.arange(n) / fs
    target = np.interp(tt, [0, 0.03, 0.38, 0.43, 0.46], [960, 1004, 1002, 960, 900])
    env = np.interp(tt + 0.14, te, env_r); env[tt > 0.46] = 0; env = np.clip(env / env[:int(0.35 * fs)].max(), 0, 1)
    pad = int(0.1 * fs)
    Ps = np.concatenate([np.zeros(pad), P * env ** 0.5, np.zeros(int(0.15 * fs))])
    tg = np.concatenate([np.full(pad, 960.), target, np.full(int(0.15 * fs), 900.)])
    fm, km = knob_map_p(mm, P)
    out, *_ = cm.run(fs, Ps, np.interp(tg, fm, km), L=1.5, a=6e-3, loss_mult=lm, t_lab=1.5e-3 * mm, turb=0.05, seed=1)
    return decimate(decimate(out, 2), 2)
models = {}
for name, mm, lm in [('whooping_model_calibrated', 8, 3), ('whooping_model_light', 1, 3)]:
    one = model_call(mm, lm); one = one / np.max(np.abs(one))
    gap = np.zeros(int(0.9 * 44100)); seq = np.concatenate([one, gap, one * 0.9, gap, one])
    wav(name, seq); models[name] = one
    t, f = cm.f0_track(one, 44100, win=0.02, hop=0.0025, fmin=600, fmax=1300)
    st = (t > 0.16) & (t < 0.46); m = np.nanmedian(f[st])
    models[name + '_h'] = hprof(one[int(0.16 * 44100):int(0.46 * 44100)], 44100, m)
    print(name, 'f0 %.0f sd %.1f' % (m, np.nanstd(f[st])), 'harmonics', np.round(models[name + '_h']).astype(int), flush=True)

fig = plt.figure(figsize=(10, 6.4)); gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1])
for i, (y, fs_, title) in enumerate([(call, fr1, 'Real whooping crane (XC329823)'), (models['whooping_model_calibrated'], 44100, 'Model, sandhill-calibrated'), (models['whooping_model_light'], 44100, 'Model, light tissue')]):
    ax = fig.add_subplot(gs[0, i]); seg = y[:int(0.66 * fs_)]
    f, t, S = spectrogram(seg, fs_, nperseg=1024, noverlap=960); L = 10 * np.log10(S + 1e-16)
    ax.pcolormesh(t, f, L, vmin=L.max() - 50, shading='auto', cmap='magma'); ax.set_ylim(400, 5200); ax.set_title(title, loc='left')
    ax.set_xlabel('seconds'); ax.set_yticks([1000, 2000, 3000, 4000, 5000]); 
    if i == 0: ax.set_ylabel('Hz')
ax = fig.add_subplot(gs[1, :]); k = np.arange(1, 6)
ax.fill_between(k, real_h.min(0), real_h.max(0), color=GREY, alpha=0.25, lw=0, label='real calls (range of 7)')
ax.plot(k, np.median(real_h, 0), 'o-', color='#444', label='real calls (median)')
ax.plot(k, models['whooping_model_calibrated_h'], 's-', color=RED, label='model, sandhill-calibrated')
ax.plot(k, models['whooping_model_light_h'], '^-', color=BLUE, label='model, light tissue')
ax.set_xticks(k); ax.set_xticklabels(['1st\n(≈1 kHz)', '2nd', '3rd', '4th', '5th']); ax.set_ylabel('dB re 1st harmonic'); ax.set_ylim(-40, 8)
ax.set_title('Harmonic levels: the calibrated model is far duller than the bird', loc='left'); ax.legend(fontsize=8, frameon=False, ncol=2, loc='lower left')
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'whooping_compare.png'), dpi=150); plt.close(fig)
print('whooping compare done', flush=True)

# ---------- 3. Parasaurolophus ----------
FS = 88200
CRANE = dict(w_lab=8e-3, d_lab=2e-3, t_lab=12e-3, x0=0.05e-3, xnl=0.3e-3, tau=0.12e-3)
src = lambda s: {k: v * s for k, v in CRANE.items()}
AIR = {'narrow': dict(L=2.6, a=1.7e-2, a_loss=1.2e-2, loss_mult=3, band=(30., 300.)),
       'wide': dict(L=2.6, a=3.5e-2, a_loss=2.5e-2, loss_mult=3, band=(30., 300.)),
       'mouth': dict(L=0.7, a=3.5e-2, a_loss=3.5e-2, loss_mult=3, band=(30., 300.)),
       'juv': dict(L=0.40, a=0.7e-2, a_loss=0.5e-2, loss_mult=3, band=(100., 1000.))}
T = 5.0; n = int(T * FS)
Ps = np.full(n, 3500.0); Ps[:4000] = np.linspace(0, 3500, 4000); fl = np.linspace(25, 110, n)
fig, axs = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
for ax, air, label in zip(axs, ['narrow', 'wide'], ['Narrow passages (2 × 2.4 cm)', 'Wide passages (2 × 5 cm)']):
    for nm, kw, c in [('free source', dict(tube_on=False, a=AIR[air]['a']), GREY), ('through the crest', AIR[air], RED)]:
        out, *_ = cm.run(FS, Ps, fl, turb=0.05, **kw, **src(8.0))
        t, f = cm.f0_track(out, FS, win=0.15, hop=0.01, fmin=15, fmax=600)
        ax.plot(np.interp(t, np.arange(n) / FS, fl), f, '.', ms=3, color=c, label=nm)
    for m in range(1, 4): ax.axhline((2 * m - 1) * 350 / (4 * 2.6), color=RED, lw=0.5, alpha=0.3)
    ax.set_ylim(0, 200); ax.set_xlabel('source tuning (Hz)'); ax.set_title(label, loc='left')
axs[0].set_ylabel('pitch heard (Hz)'); axs[0].legend(markerscale=5, fontsize=8, frameon=False, loc='upper left')
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'dino_sweep.png'), dpi=150); plt.close(fig)
print('dino sweep done', flush=True)

def call(kp, dur, ps=3500.0):
    n = int(dur * FS); u = np.linspace(0, 1, n); knob = np.interp(u, np.linspace(0, 1, len(kp)), kp)
    env = np.clip(np.minimum(u / 0.12, (1 - u) / 0.2), 0, 1) ** 0.7; pad = int(0.3 * FS)
    return (np.concatenate([np.zeros(pad), ps * env, np.zeros(int(0.8 * FS))]),
            np.concatenate([np.full(pad, kp[0]), knob, np.full(int(0.8 * FS), kp[-1])]))
jobs = [('para_adult_narrow', 'narrow', 8.0, [45, 60, 55, 48], 2.5, 'Adult, narrow passages'),
        ('para_adult_wide', 'wide', 8.0, [45, 60, 55, 48], 2.5, 'Adult, wide passages'),
        ('para_adult_highsource', 'narrow', 8.0, [85, 105, 100, 90], 2.5, 'Adult, higher-tuned source'),
        ('para_adult_mouth_open', 'mouth', 8.0, [45, 60, 55, 48], 2.5, 'Adult, mouth open (crest bypassed)'),
        ('para_juvenile', 'juv', 1.7, [230, 300, 280, 250], 1.2, 'Juvenile')]
fig, ax = plt.subplots(figsize=(9, 4.2))
for (name, air, s, kp, dur, label), c in zip(jobs, [RED, OCH, '#7a3b8f', GREY, BLUE]):
    Ps, knob = call(kp, dur)
    out, *_ = cm.run(FS, Ps, knob, turb=0.05, **AIR[air], **src(s))
    y = wav(name, decimate(out, 2))
    fw, P = welch(y, 44100, nperseg=16384)
    ax.semilogx(fw[1:], 10 * np.log10(P[1:] / P.max()), color=c, lw=1.3 if name != 'para_adult_highsource' else 0.8, label=label)
    print(name, 'peak', round(fw[np.argmax(P)]), 'Hz', flush=True)
ax.axvline(80, color='k', ls='--', lw=1); ax.text(84, -4, 'adult best\nhearing ≈ 80 Hz', fontsize=8, va='top')
ax.axvline(1190, color='k', ls=':', lw=1); ax.text(1250, -4, 'adult upper\nlimit ≈ 1.2 kHz', fontsize=8, va='top')
ax.axvspan(295, 579, color=BLUE, alpha=0.08); ax.text(300, -57, 'juvenile best hearing', fontsize=8, color=BLUE)
ax.set_xlim(15, 5000); ax.set_ylim(-60, 3); ax.set_xlabel('frequency (Hz)'); ax.set_ylabel('level (dB re peak)')
ax.set_title('Call spectra against hearing estimated from inner ears', loc='left')
ax.legend(fontsize=8, frameon=False, loc='lower left'); fig.tight_layout()
fig.savefig(os.path.join(FIG, 'dino_hearing.png'), dpi=150); plt.close(fig)
print('all done')

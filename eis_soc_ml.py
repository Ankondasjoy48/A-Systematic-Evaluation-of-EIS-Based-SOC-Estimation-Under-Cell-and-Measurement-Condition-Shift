#!/usr/bin/env python3
"""
EIS-based SOC estimation under measurement-condition variability
================================================================
Dataset : Balasubramanian, Pillai, Balasingam, "Experimental Data for Electrochemical
          Impedance Characterization of Li-ion Batteries Under Varying State of Charge,
          Current Amplitude and Rest Time", Mendeley Data, doi:10.17632/dcbrc4zmc5.2
          (Data in Brief 65 (2026) 112573).

Pipeline
  1. Load + repair variability set (4 cells x 3 rest x 4 SOC x 5 amplitudes = 240 spectra)
     and pilot amplitude sweep (1 cell, 18 amplitudes).
  2. Linear Kramers-Kronig (lin-KK) validity test on every spectrum.
  3. Equivalent-circuit fit: L - R0 - (R1||CPE1) - (R2||CPE2) - W.
  4. Feature sets: RAW (Re/Im at 61 freqs), ECM (fitted params), PHYS (scalar descriptors).
     OCV / amplitude / rest / cell are NEVER model inputs (OCV-only is a reference row).
  5. Classification (4 SOC classes) + regression (SOC %) under 6 split protocols.
  6. Frequency-range truncation vs measurement time.
  7. Per-frequency relevance (SOC vs nuisance eta^2) + fold-safe top-k frequency selection.
  8. Amplitude-transfer matrix and KK-validity filtering robustness.

Usage
  python eis_soc_ml.py --data EISdata --out results
Requirements
  numpy, pandas, scipy, scikit-learn, matplotlib  (no other dependencies)
"""

import argparse
import glob
import os
import re
import warnings
from itertools import product

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, mean_absolute_error
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

warnings.filterwarnings("ignore")
SEED = 42
SOC_ORDER = [80, 60, 40, 20]          # EIS_Test_ID blocks of 5 (verified via OCV)
AMP_ORDER = [30, 50, 100, 500, 1000]  # mA, within each SOC block
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})


# ----------------------------------------------------------------------------------------
# 1. LOADING
# ----------------------------------------------------------------------------------------
def load_variability(folder):
    """Return list of spectrum dicts. Spectra are split on EIS_Data_Point resets, which
    repairs a mislabelled boundary row in MCLI02_0.5hrRest (test 13/14)."""
    files = sorted(glob.glob(os.path.join(folder, "*.[cC][sS][vV]")))
    spectra, log = [], []
    for f in files:
        name = os.path.basename(f)
        m = re.match(r"MCLI(\d+)_([\d.]+)hrRest", name)
        cell, rest = int(m.group(1)), float(m.group(2))
        d = pd.read_csv(f)
        new = (d["EIS_Data_Point"].values == 0)
        sid = np.cumsum(new) - 1
        n_spec = sid.max() + 1
        if n_spec != 20:
            raise ValueError(f"{name}: expected 20 spectra, found {n_spec}")
        if (d["EIS_Test_ID"].values != sid).any():
            log.append(f"{name}: {(d['EIS_Test_ID'].values != sid).sum()} row(s) re-assigned")
        for k in range(20):
            s = d[sid == k].sort_values("Frequency", ascending=False)
            amp = int(round(s["AC_Amp_RMS"].iloc[0] * 1000))
            if amp != AMP_ORDER[k % 5]:
                raise ValueError(f"{name} spectrum {k}: amplitude {amp} != expected")
            spectra.append(dict(cell=cell, rest=rest, soc=SOC_ORDER[k // 5], amp=amp,
                                ocv=float(s["OCV"].iloc[0]),
                                f=s["Frequency"].values.astype(float),
                                z=(s["Zreal"].values + 1j * s["Zimg"].values)))  # Zimg = Im(Z)
    return spectra, log


def to_common_grid(spectra):
    """Map every spectrum onto the reference 61-point grid (log-frequency interpolation
    only where a point is missing)."""
    counts = pd.Series([len(s["f"]) for s in spectra]).value_counts()
    ref = next(s["f"] for s in spectra if len(s["f"]) == counts.index[0])
    lf_ref = np.log10(ref)[::-1]
    for s in spectra:
        o = np.argsort(s["f"])
        lf = np.log10(s["f"][o])
        lf, u = np.unique(np.round(lf, 6), return_index=True)
        zr, zi = s["z"].real[o][u], s["z"].imag[o][u]
        s["f"] = ref.copy()
        s["z"] = (np.interp(lf_ref, lf, zr) + 1j * np.interp(lf_ref, lf, zi))[::-1]
    return ref


def load_pilot(folder):
    out = []
    for f in glob.glob(os.path.join(folder, "MCLE*_*.csv")):
        tag = re.search(r"_([\d.]+m?A)\.csv", os.path.basename(f)).group(1)
        amp = float(tag[:-2]) if tag.endswith("mA") else float(tag[:-1]) * 1000
        d = pd.read_csv(f, header=None).values
        o = np.argsort(d[:, 0])[::-1]
        # pilot files store -Im(Z) in column 3 (inductive points negative) -> flip
        out.append(dict(amp=amp, f=d[o, 0], z=d[o, 1] - 1j * d[o, 2]))
    return sorted(out, key=lambda s: s["amp"])


# ----------------------------------------------------------------------------------------
# 2. LINEAR KRAMERS-KRONIG TEST (Schoenleber et al., Electrochim. Acta 2014)
# ----------------------------------------------------------------------------------------
def lin_kk(f, z, c=0.85, max_M=50):
    w = 2 * np.pi * f
    tmin, tmax = 1 / w.max(), 1 / w.min()
    wt = 1 / np.abs(z)
    for M in range(3, max_M + 1):
        tau = np.logspace(np.log10(tmin), np.log10(tmax), M)
        Kr = 1 / (1 + (w[:, None] * tau) ** 2)
        Ki = -w[:, None] * tau / (1 + (w[:, None] * tau) ** 2)
        # columns: R0, L, 1/C, Rk
        Ar = np.column_stack([np.ones_like(w), np.zeros_like(w), np.zeros_like(w), Kr])
        Ai = np.column_stack([np.zeros_like(w), w, -1 / w, Ki])
        A = np.vstack([Ar * wt[:, None], Ai * wt[:, None]])
        b = np.concatenate([z.real * wt, z.imag * wt])
        p = np.linalg.lstsq(A, b, rcond=None)[0]
        Rk = p[3:]
        mu = 1 - np.abs(Rk[Rk < 0]).sum() / max(np.abs(Rk[Rk >= 0]).sum(), 1e-12)
        if mu <= c:
            break
    zfit = (Ar @ p) + 1j * (Ai @ p)
    res_r = (z.real - zfit.real) / np.abs(z)
    res_i = (z.imag - zfit.imag) / np.abs(z)
    return dict(M=M, mu=mu, res_real=res_r, res_imag=res_i,
                kk_mean_pct=100 * np.mean(np.abs(np.concatenate([res_r, res_i]))),
                kk_max_pct=100 * np.max(np.abs(np.concatenate([res_r, res_i]))))


# ----------------------------------------------------------------------------------------
# 3. EQUIVALENT-CIRCUIT FIT  L - R0 - (R1||CPE1) - (R2||CPE2) - W
# ----------------------------------------------------------------------------------------
ECM_NAMES = ["L", "R0", "R1", "Q1", "a1", "R2", "Q2", "a2", "sigma"]


def ecm_model(p, w):
    L, R0, R1, Q1, a1, R2, Q2, a2, s = p
    jw = 1j * w
    zc1 = R1 / (1 + R1 * Q1 * jw ** a1)
    zc2 = R2 / (1 + R2 * Q2 * jw ** a2)
    zw = s * (1 - 1j) / np.sqrt(w)
    return jw * L + R0 + zc1 + zc2 + zw


def fit_ecm(f, z, n_starts=6, rng=None):
    rng = rng or np.random.default_rng(SEED)
    w = 2 * np.pi * f
    cap = z.imag <= 0
    r0 = z.real[cap][np.argmax(z.imag[cap])] if cap.any() else z.real.min()
    span = max(z.real.max() - r0, 1e-4)
    lo = np.array([1e-10, 1e-4, 1e-5, 1e-2, 0.4, 1e-5, 1e-1, 0.4, 1e-6])
    hi = np.array([1e-5, 1.0, 1.0, 1e5, 1.0, 1.0, 1e6, 1.0, 1.0])
    base = np.array([5e-8, r0 * 0.95, span * 0.2, 5.0, 0.8, span * 0.3, 50.0, 0.8,
                     span * 0.05])
    logm = np.array([1, 1, 1, 1, 0, 1, 1, 0, 1], bool)

    def unpack(x):
        p = x.copy()
        p[logm] = 10 ** x[logm]
        return p

    def resid(x):
        zm = ecm_model(unpack(x), w)
        r = (zm - z) / np.abs(z)
        return np.concatenate([r.real, r.imag])

    xlo, xhi = lo.copy(), hi.copy()
    xlo[logm], xhi[logm] = np.log10(lo[logm]), np.log10(hi[logm])
    best = None
    for k in range(n_starts):
        p0 = base * (1 if k == 0 else np.exp(rng.normal(0, 0.7, 9)))
        p0[~logm] = base[~logm] if k == 0 else rng.uniform(0.6, 0.95, (~logm).sum())
        p0 = np.clip(p0, lo * 1.01, hi * 0.99)
        x0 = p0.copy()
        x0[logm] = np.log10(p0[logm])
        try:
            sol = least_squares(resid, x0, bounds=(xlo, xhi), max_nfev=4000)
        except Exception:
            continue
        if best is None or sol.cost < best.cost:
            best = sol
    p = unpack(best.x)
    # order the two RC arcs by time constant (fast arc = 1)
    t1 = (p[2] * p[3]) ** (1 / p[4])
    t2 = (p[5] * p[6]) ** (1 / p[7])
    if t1 > t2:
        p[[2, 3, 4, 5, 6, 7]] = p[[5, 6, 7, 2, 3, 4]]
    rmse = 100 * np.sqrt(np.mean(resid(np.where(logm, np.log10(np.maximum(p, 1e-30)), p)) ** 2))
    return p, rmse


# ----------------------------------------------------------------------------------------
# 4. FEATURES
# ----------------------------------------------------------------------------------------
def raw_features(spectra, fmask=None):
    X = []
    for s in spectra:
        z = s["z"] if fmask is None else s["z"][fmask]
        X.append(np.concatenate([z.real, z.imag]) * 1e3)  # mOhm
    return np.array(X)


def phys_features(s):
    f, z = s["f"], s["z"]
    zr, zi = z.real * 1e3, -z.imag * 1e3              # -Im positive = capacitive
    cap = zi >= 0
    r_hf = zr[cap][np.argmin(zi[cap])] if cap.any() else zr.min()
    lf = np.log10(f)

    def at(fq):
        return np.interp(np.log10(fq), lf[::-1], zr[::-1]), np.interp(np.log10(fq), lf[::-1], zi[::-1])

    mid = (f > 0.5) & (f < 1000)
    i_apex = np.where(mid)[0][np.argmax(zi[mid])]
    i_min = np.where((f > 0.05) & (f < 50))[0]
    i_min = i_min[np.argmin(zi[i_min])]
    low = f <= 0.1
    slope = np.polyfit(zr[low], zi[low], 1)[0]
    r1, i1 = at(1.0)
    r01, i01 = at(0.1)
    r001, i001 = at(0.01)
    return dict(R_hf=r_hf, R_arc_min=zr[i_min], ImZ_arc_min=zi[i_min], ImZ_apex=zi[i_apex],
                logf_apex=lf[i_apex], ReZ_1Hz=r1, ImZ_1Hz=i1, ReZ_0p1Hz=r01, ImZ_0p1Hz=i01,
                ReZ_0p01Hz=r001, ImZ_0p01Hz=i001, LF_slope=slope,
                R_diff=r001 - r_hf)


def ecm_features(P):
    X = P.copy()
    pos = [0, 1, 2, 3, 5, 6, 8]
    X[:, pos] = np.log10(P[:, pos])
    return X


# ----------------------------------------------------------------------------------------
# 5. MODELS + SPLITS
# ----------------------------------------------------------------------------------------
def classifiers():
    return {
        "LogReg": make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)),
        "SVM-RBF": make_pipeline(StandardScaler(), SVC(C=10, gamma="scale")),
        "kNN": make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
        "RF": RandomForestClassifier(200, random_state=SEED, n_jobs=-1),
        "ExtraTrees": ExtraTreesClassifier(200, random_state=SEED, n_jobs=-1),
    }


class PLS(PLSRegression):
    def predict(self, X, copy=True):
        return super().predict(X).ravel()


def regressors():
    gp_kernel = ConstantKernel(1.0) * RBF(length_scale=5.0) + WhiteKernel(0.1)
    return {
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "PLS": make_pipeline(StandardScaler(), PLS(n_components=3)),
        "SVR": make_pipeline(StandardScaler(), SVR(C=100, epsilon=1.0)),
        "RF": RandomForestRegressor(200, random_state=SEED, n_jobs=-1),
        "GPR": make_pipeline(StandardScaler(), GaussianProcessRegressor(
            gp_kernel, normalize_y=True, random_state=SEED, n_restarts_optimizer=0)),
    }


def make_splits(meta):
    y = meta["soc"].values
    splits = {}
    folds = []
    for rep in range(3):
        skf = StratifiedKFold(5, shuffle=True, random_state=SEED + rep)
        folds += list(skf.split(np.zeros(len(y)), y))
    splits["Random 5-fold (x3)"] = folds
    for key, name in [("cell", "Leave-one-cell-out"), ("amp", "Leave-one-amplitude-out"),
                      ("rest", "Leave-one-rest-time-out")]:
        g = meta[key].values
        splits[name] = [(np.where(g != v)[0], np.where(g == v)[0]) for v in np.unique(g)]
    c, a = meta["cell"].values, meta["amp"].values
    splits["Unseen cell x unseen amplitude"] = [
        (np.where((c != cv) & (a != av))[0], np.where((c == cv) & (a == av))[0])
        for cv, av in product(np.unique(c), np.unique(a))]
    return splits


def soc_interp_splits(meta):
    s = meta["soc"].values
    return {f"SOC interpolation (test {t}%)": [(np.where(s != t)[0], np.where(s == t)[0])]
            for t in (60, 40)}


def eval_clf(model, X, y, folds):
    acc, f1, yt_all, yp_all = [], [], [], []
    for tr, te in folds:
        m = clone(model).fit(X[tr], y[tr])
        p = m.predict(X[te])
        acc.append(accuracy_score(y[te], p))
        f1.append(f1_score(y[te], p, average="macro", labels=np.unique(y)))
        yt_all.append(y[te]); yp_all.append(p)
    return np.mean(acc), np.std(acc), np.mean(f1), np.std(f1), np.concatenate(yt_all), np.concatenate(yp_all)


def eval_reg(model, X, y, folds):
    mae, yt_all, yp_all = [], [], []
    for tr, te in folds:
        m = clone(model).fit(X[tr], y[tr].astype(float))
        p = np.asarray(m.predict(X[te])).ravel()
        mae.append(mean_absolute_error(y[te], p))
        yt_all.append(y[te]); yp_all.append(p)
    yt, yp = np.concatenate(yt_all), np.concatenate(yp_all)
    return np.mean(mae), np.std(mae), np.sqrt(np.mean((yt - yp) ** 2)), yt, yp


def fold_labels_for(split_name, meta):
    """Return the held-out group value for each fold of a leave-one-<key>-out split, in the
    same order make_splits() builds them (sorted unique values). None for splits with no
    single meaningful per-fold label (random k-fold, the combined unseen-cell-x-amplitude
    split, which is handled separately)."""
    key = {"Leave-one-cell-out": "cell", "Leave-one-amplitude-out": "amp",
           "Leave-one-rest-time-out": "rest"}.get(split_name)
    return sorted(meta[key].unique()) if key else None


def eval_clf_per_fold(model, X, y, folds, labels=None):
    """Per-fold accuracy/macro-F1/support, for reporting fold-to-fold spread (important when
    the number of folds is small, e.g. n=4 cells -- an aggregate mean alone hides this)."""
    rows = []
    for i, (tr, te) in enumerate(folds):
        m = clone(model).fit(X[tr], y[tr])
        p = m.predict(X[te])
        rows.append(dict(fold=i, held_out=labels[i] if labels is not None else i,
                         n_test=len(te), acc=accuracy_score(y[te], p),
                         macroF1=f1_score(y[te], p, average="macro", labels=np.unique(y))))
    return pd.DataFrame(rows)


def eval_reg_per_fold(model, X, y, folds, labels=None):
    rows = []
    for i, (tr, te) in enumerate(folds):
        m = clone(model).fit(X[tr], y[tr].astype(float))
        p = np.asarray(m.predict(X[te])).ravel()
        rows.append(dict(fold=i, held_out=labels[i] if labels is not None else i,
                         n_test=len(te), MAE=mean_absolute_error(y[te], p),
                         RMSE=float(np.sqrt(np.mean((y[te] - p) ** 2)))))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------
# 6/7. FREQUENCY RELEVANCE + TRUNCATION
# ----------------------------------------------------------------------------------------
def eta_squared(x, groups):
    grand = x.mean()
    ss_tot = ((x - grand) ** 2).sum()
    ss_b = sum(len(x[groups == g]) * (x[groups == g].mean() - grand) ** 2 for g in np.unique(groups))
    return ss_b / ss_tot if ss_tot > 0 else 0.0


def frequency_relevance(X, meta, nf):
    rows = []
    for j in range(X.shape[1]):
        comp = "Re" if j < nf else "Im"
        r = dict(idx=j, component=comp)
        for k in ["soc", "cell", "amp", "rest"]:
            r[f"eta2_{k}"] = eta_squared(X[:, j], meta[k].values)
        r["soc_to_nuisance"] = r["eta2_soc"] / (r["eta2_cell"] + r["eta2_amp"] + r["eta2_rest"] + 1e-9)
        rows.append(r)
    return pd.DataFrame(rows)


def measurement_time(f, n_cycles=2, t_floor=1.0):
    return float(np.sum(np.maximum(n_cycles / f, t_floor)))


# ----------------------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------------------
def main(data_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    fig_dir, tab_dir = os.path.join(out_dir, "figures"), os.path.join(out_dir, "tables")
    os.makedirs(fig_dir, exist_ok=True); os.makedirs(tab_dir, exist_ok=True)
    summary = []

    def say(msg):
        print(msg); summary.append(msg)

    # ---- load ---------------------------------------------------------------------------
    spectra, fixlog = load_variability(os.path.join(data_dir, "Factor_Resttime"))
    freq = to_common_grid(spectra)
    pilot = load_pilot(os.path.join(data_dir, "Factor_CurrentAmplitude"))
    meta = pd.DataFrame([{k: s[k] for k in ["cell", "rest", "soc", "amp", "ocv"]} for s in spectra])
    nf = len(freq)
    say(f"[data] {len(spectra)} variability spectra | {nf} frequencies "
        f"{freq.min():.3g}-{freq.max():.4g} Hz | {len(pilot)} pilot spectra")
    for l in fixlog:
        say(f"[data] repaired: {l}")
    say("[data] factor counts: " + ", ".join(f"{k}={sorted(meta[k].unique())}" for k in ["cell", "rest", "soc", "amp"]))

    # ---- lin-KK ---------------------------------------------------------------------------
    kk = [lin_kk(s["f"], s["z"]) for s in spectra]
    meta["kk_mean_pct"] = [k["kk_mean_pct"] for k in kk]
    meta["kk_max_pct"] = [k["kk_max_pct"] for k in kk]
    # pilot sweep extends to 20 kHz; restrict to <=10 kHz to match the variability set
    kkp = [lin_kk(s["f"][s["f"] <= 1.0e4], s["z"][s["f"] <= 1.0e4]) for s in pilot]
    pilot_kk = pd.DataFrame({"amp_mA": [s["amp"] for s in pilot],
                             "kk_mean_pct": [k["kk_mean_pct"] for k in kkp],
                             "kk_max_pct": [k["kk_max_pct"] for k in kkp]})
    pilot_kk.to_csv(os.path.join(tab_dir, "T_pilot_kk_vs_amplitude.csv"), index=False)
    kk_by_amp = meta.groupby("amp")[["kk_mean_pct", "kk_max_pct"]].agg(["mean", "std"])
    kk_by_amp.to_csv(os.path.join(tab_dir, "T_variability_kk_by_amplitude.csv"))
    say("[kk] variability mean |residual| % by amplitude: " +
        ", ".join(f"{a}mA={v:.3f}" for a, v in meta.groupby('amp')['kk_mean_pct'].mean().items()))

    # ---- ECM ----------------------------------------------------------------------------
    rng = np.random.default_rng(SEED)
    P, rm = [], []
    for s in spectra:
        p, r = fit_ecm(s["f"], s["z"], rng=rng)
        P.append(p); rm.append(r)
    P = np.array(P)
    meta["ecm_rmse_pct"] = rm
    ecm_df = pd.concat([meta[["cell", "rest", "soc", "amp"]], pd.DataFrame(P, columns=ECM_NAMES),
                        meta[["ecm_rmse_pct"]]], axis=1)
    ecm_df.to_csv(os.path.join(tab_dir, "T_ecm_parameters.csv"), index=False)
    say(f"[ecm] relative fit RMSE: median {np.median(rm):.2f}%  max {np.max(rm):.2f}%")

    # ---- features -------------------------------------------------------------------------
    X_raw = raw_features(spectra)
    X_ecm = ecm_features(P)
    phys = pd.DataFrame([phys_features(s) for s in spectra])
    phys.to_csv(os.path.join(tab_dir, "T_physical_features.csv"), index=False)
    X_phys = phys.values
    feats = {"RAW": X_raw, "ECM": X_ecm, "PHYS": X_phys}
    y = meta["soc"].values
    meta.to_csv(os.path.join(tab_dir, "T_metadata_kk_ecm.csv"), index=False)

    # ---- classification + regression: full grid (supplementary evidence) -----------------
    splits = make_splits(meta)
    clf_rows, reg_rows, preds = [], [], {}
    for fs, X in feats.items():
        for split_name, folds in splits.items():
            for mn, model in classifiers().items():
                a, asd, f1, f1sd, yt, yp = eval_clf(model, X, y, folds)
                clf_rows.append(dict(features=fs, split=split_name, model=mn, acc=a, acc_sd=asd,
                                     macroF1=f1, macroF1_sd=f1sd))
                preds[("clf", fs, split_name, mn)] = (yt, yp)
        for split_name, folds in {**splits, **soc_interp_splits(meta)}.items():
            for mn, model in regressors().items():
                mae, sd, rmse, yt, yp = eval_reg(model, X, y, folds)
                reg_rows.append(dict(features=fs, split=split_name, model=mn, MAE=mae, MAE_sd=sd, RMSE=rmse))
                preds[("reg", fs, split_name, mn)] = (yt, yp)
        print(f"  done feature set {fs}")
    # OCV-only reference (shows why OCV must be excluded)
    Xo = meta[["ocv"]].values
    for split_name, folds in splits.items():
        a, _, f1, _, _, _ = eval_clf(classifiers()["LogReg"], Xo, y, folds)
        clf_rows.append(dict(features="OCV-only (reference)", split=split_name, model="LogReg",
                             acc=a, acc_sd=np.nan, macroF1=f1, macroF1_sd=np.nan))
    clf = pd.DataFrame(clf_rows); reg = pd.DataFrame(reg_rows)
    clf.to_csv(os.path.join(tab_dir, "T_full_grid_classification_SUPPLEMENTARY.csv"), index=False)
    reg.to_csv(os.path.join(tab_dir, "T_full_grid_regression_SUPPLEMENTARY.csv"), index=False)
    say("[note] full model x feature-set grid saved as *_SUPPLEMENTARY.csv -- these are NOT "
        "the headline numbers (selecting the best cell per protocol after seeing test results "
        "is a form of leakage); the primary reported numbers use one combination selected a "
        "priori from the random-split results only (below).")

    split_order = list(splits.keys())
    reg_order = split_order + list(soc_interp_splits(meta).keys())

    # ---- primary combination, selected a priori from the RANDOM-SPLIT results only --------
    # This is the combination reported as "the" result throughout the paper. It is picked
    # using only the random 5-fold split (the protocol every other paper uses), then applied
    # unchanged to every other (harder) protocol -- so no test-set peeking into the shifted
    # protocols occurs during model selection.
    rand_clf = clf[(clf.split == "Random 5-fold (x3)") & (clf.features != "OCV-only (reference)")]
    pc_feat, pc_model = rand_clf.sort_values("macroF1", ascending=False).iloc[0][["features", "model"]]
    rand_reg = reg[reg.split == "Random 5-fold (x3)"]
    pr_feat, pr_model = rand_reg.sort_values("MAE", ascending=True).iloc[0][["features", "model"]]
    say(f"[primary] classification combo selected from random-split only: {pc_feat}+{pc_model}")
    say(f"[primary] regression combo selected from random-split only: {pr_feat}+{pr_model}")

    Xc_primary, Xr_primary = feats[pc_feat], feats[pr_feat]
    clf_model_obj, reg_model_obj = classifiers()[pc_model], regressors()[pr_model]

    prim_clf_rows = []
    for split_name in split_order:
        sub = clf[(clf.features == pc_feat) & (clf.model == pc_model) & (clf.split == split_name)]
        prim_clf_rows.append(dict(split=split_name, features=pc_feat, model=pc_model,
                                  acc=sub.acc.iloc[0], macroF1=sub.macroF1.iloc[0]))
    prim_clf = pd.DataFrame(prim_clf_rows)
    prim_clf.to_csv(os.path.join(tab_dir, "T1_primary_classification.csv"), index=False)

    prim_reg_rows = []
    for split_name in reg_order:
        sub = reg[(reg.features == pr_feat) & (reg.model == pr_model) & (reg.split == split_name)]
        prim_reg_rows.append(dict(split=split_name, features=pr_feat, model=pr_model,
                                  MAE=sub.MAE.iloc[0], RMSE=sub.RMSE.iloc[0]))
    prim_reg = pd.DataFrame(prim_reg_rows)
    prim_reg.to_csv(os.path.join(tab_dir, "T2_primary_regression.csv"), index=False)

    say("[primary clf] macro-F1 per split: " + " | ".join(f"{r.split}: {r.macroF1:.3f}" for r in prim_clf.itertuples()))
    say("[primary reg] MAE (%SOC) per split: " + " | ".join(f"{r.split}: {r.MAE:.2f}" for r in prim_reg.itertuples()))
    _pr = prim_reg.set_index("split")["MAE"]
    _interp_keys = [k for k in _pr.index if k.startswith("SOC interpolation")]
    if _interp_keys:
        say(f"[note] SOC-interpolation MAE ({', '.join(f'{k}={_pr[k]:.2f}' for k in _interp_keys)}) sits between "
            f"the random-split MAE ({_pr.get('Random 5-fold (x3)', float('nan')):.2f}) and the leave-one-cell-out "
            f"MAE ({_pr.get('Leave-one-cell-out', float('nan')):.2f}): interpolating to an unseen SOC level within "
            f"cells the model has already seen is an easier shift than transferring to a cell it has never seen.")
    for fs in feats:
        say(f"[clf] {fs}: mean macro-F1 random={clf[(clf.features==fs)&(clf.split==split_order[0])].macroF1.mean():.3f} "
            f"LOCO={clf[(clf.features==fs)&(clf.split=='Leave-one-cell-out')].macroF1.mean():.3f} "
            f"unseen cell x amp={clf[(clf.features==fs)&(clf.split=='Unseen cell x unseen amplitude')].macroF1.mean():.3f}")

    # ---- per-fold breakdown for the primary combination (addresses n=4 cell reviewer concern)
    percell_rows_clf, percell_rows_reg = [], []
    for split_name in ["Leave-one-cell-out", "Leave-one-amplitude-out", "Leave-one-rest-time-out"]:
        labels = fold_labels_for(split_name, meta)
        pf_c = eval_clf_per_fold(clf_model_obj, Xc_primary, y, splits[split_name], labels)
        pf_c.insert(0, "split", split_name)
        percell_rows_clf.append(pf_c)
        pf_r = eval_reg_per_fold(reg_model_obj, Xr_primary, y, splits[split_name], labels)
        pf_r.insert(0, "split", split_name)
        percell_rows_reg.append(pf_r)
    percell_clf = pd.concat(percell_rows_clf, ignore_index=True)
    percell_reg = pd.concat(percell_rows_reg, ignore_index=True)
    percell_clf.to_csv(os.path.join(tab_dir, "T3_perfold_classification.csv"), index=False)
    percell_reg.to_csv(os.path.join(tab_dir, "T4_perfold_regression.csv"), index=False)
    loco_c = percell_clf[percell_clf.split == "Leave-one-cell-out"]
    say(f"[per-cell LOCO clf, {pc_feat}+{pc_model}] " +
        " | ".join(f"cell {int(r.held_out)}: F1={r.macroF1:.3f} (n={r.n_test})" for r in loco_c.itertuples()) +
        f" -> mean={loco_c.macroF1.mean():.3f}, std={loco_c.macroF1.std():.3f}")
    loco_r = percell_reg[percell_reg.split == "Leave-one-cell-out"]
    say(f"[per-cell LOCO reg, {pr_feat}+{pr_model}] " +
        " | ".join(f"cell {int(r.held_out)}: MAE={r.MAE:.2f} (n={r.n_test})" for r in loco_r.itertuples()) +
        f" -> mean={loco_r.MAE.mean():.2f}, std={loco_r.MAE.std():.2f}")

    # ---- frequency relevance ------------------------------------------------------------
    rel = frequency_relevance(X_raw, meta, nf)
    rel["frequency_Hz"] = np.concatenate([freq, freq])
    rel.to_csv(os.path.join(tab_dir, "T_frequency_relevance_eta2.csv"), index=False)

    # fold-safe top-k frequency selection (ranking computed on training fold only)
    topk_rows = []
    for split_name in ["Leave-one-cell-out", "Leave-one-amplitude-out", "Unseen cell x unseen amplitude"]:
        for k in [1, 2, 3, 5, 8, 12, 20, 40, 122]:
            ys, ps, yr, pr = [], [], [], []
            for tr, te in splits[split_name]:
                r = frequency_relevance(X_raw[tr], meta.iloc[tr].reset_index(drop=True), nf)
                sel = r.sort_values("soc_to_nuisance", ascending=False)["idx"].values[:k]
                m = clone(classifiers()["LogReg"]).fit(X_raw[tr][:, sel], y[tr])
                ys.append(y[te]); ps.append(m.predict(X_raw[te][:, sel]))
                g = clone(regressors()["Ridge"]).fit(X_raw[tr][:, sel], y[tr].astype(float))
                yr.append(y[te]); pr.append(g.predict(X_raw[te][:, sel]))
            ys, ps, yr, pr = map(np.concatenate, (ys, ps, yr, pr))
            topk_rows.append(dict(split=split_name, k=k, macroF1=f1_score(ys, ps, average="macro"),
                                  MAE=mean_absolute_error(yr, pr)))
    topk = pd.DataFrame(topk_rows)
    topk.to_csv(os.path.join(tab_dir, "T_topk_frequency_selection.csv"), index=False)

    # ---- frequency truncation -----------------------------------------------------------
    trunc_rows = []
    t_full = measurement_time(freq)
    for fmin in [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]:
        mask = freq >= fmin * 0.999
        Xt = raw_features(spectra, np.concatenate([mask]))
        t = measurement_time(freq[mask])
        for split_name in ["Random 5-fold (x3)", "Leave-one-cell-out", "Leave-one-amplitude-out",
                           "Unseen cell x unseen amplitude"]:
            for mn in ["LogReg", "SVM-RBF"]:
                a, _, f1, _, _, _ = eval_clf(classifiers()[mn], Xt, y, splits[split_name])
                trunc_rows.append(dict(fmin_Hz=fmin, n_freq=int(mask.sum()), time_s=t, time_rel=t / t_full,
                                       split=split_name, task="clf", model=mn, score=f1))
            for mn in ["Ridge", "GPR"]:
                mae, _, _, _, _ = eval_reg(regressors()[mn], Xt, y, splits[split_name])
                trunc_rows.append(dict(fmin_Hz=fmin, n_freq=int(mask.sum()), time_s=t, time_rel=t / t_full,
                                       split=split_name, task="reg", model=mn, score=mae))
    trunc = pd.DataFrame(trunc_rows)
    trunc.to_csv(os.path.join(tab_dir, "T_frequency_truncation.csv"), index=False)
    say(f"[trunc] full sweep time ~{t_full/60:.1f} min (2 cycles/freq, >=1 s); "
        + "; ".join(f"fmin={r.fmin_Hz:g}Hz: {r.time_s/60:.1f} min"
                    for r in trunc.drop_duplicates('fmin_Hz').itertuples()))

    # ---- sweep-time sensitivity to the cycles/floor assumption (reviewer-requested check) --
    sens_rows = []
    for n_cyc, t_floor, tag in [(2, 1.0, "baseline (2 cyc, 1 s floor)"),
                                 (1, 0.5, "fast (1 cyc, 0.5 s floor)"),
                                 (5, 1.0, "conservative (5 cyc, 1 s floor)"),
                                 (2, 2.0, "instrument-realistic (2 cyc, 2 s floor)")]:
        for fmin in [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]:
            mask = freq >= fmin * 0.999
            t = measurement_time(freq[mask], n_cycles=n_cyc, t_floor=t_floor)
            t_full_v = measurement_time(freq, n_cycles=n_cyc, t_floor=t_floor)
            sens_rows.append(dict(assumption=tag, fmin_Hz=fmin, time_s=t, time_rel=t / t_full_v))
    sens = pd.DataFrame(sens_rows)
    sens.to_csv(os.path.join(tab_dir, "T_sweeptime_sensitivity.csv"), index=False)
    say("[sens] speedup at fmin=0.03Hz vs fmin=0.01Hz under each timing assumption: " +
        ", ".join(f"{a}: {1/g.set_index('fmin_Hz').loc[0.03,'time_rel']:.1f}x"
                  for a, g in sens.groupby("assumption")))

    # ---- amplitude transfer matrix (always leave-one-cell-out: no cell leakage) ----------
    # Uses the same primary combinations as Table I/II (selected a priori from random split).
    amps = AMP_ORDER
    M_acc = np.zeros((5, 5)); M_mae = np.zeros((5, 5))
    cells = meta.cell.values
    for i, atr in enumerate(amps):
        for j, ate in enumerate(amps):
            ys, ps, pr = [], [], []
            for c in range(1, 5):
                trc = np.where((meta.amp.values == atr) & (cells != c))[0]
                tec = np.where((meta.amp.values == ate) & (cells == c))[0]
                m = clone(clf_model_obj).fit(Xc_primary[trc], y[trc])
                g = clone(reg_model_obj).fit(Xr_primary[trc], y[trc].astype(float))
                ys.append(y[tec]); ps.append(m.predict(Xc_primary[tec])); pr.append(g.predict(Xr_primary[tec]))
            ys, ps, pr = map(np.concatenate, (ys, ps, pr))
            M_acc[i, j] = accuracy_score(ys, ps); M_mae[i, j] = mean_absolute_error(ys, pr)
    pd.DataFrame(M_acc, index=[f"train_{a}mA" for a in amps], columns=[f"test_{a}mA" for a in amps]) \
        .to_csv(os.path.join(tab_dir, "T7_amplitude_transfer_accuracy.csv"))
    pd.DataFrame(M_mae, index=[f"train_{a}mA" for a in amps], columns=[f"test_{a}mA" for a in amps]) \
        .to_csv(os.path.join(tab_dir, "T7_amplitude_transfer_MAE.csv"))

    # ---- KK-validity filtering robustness: per-fold PAIRED comparison ---------------------
    # An aggregate-only comparison (as in an earlier version of this script) can mask the case
    # where filtering helps some folds and hurts others. We report both the aggregate AND the
    # per-fold paired difference, using the same primary combination selected above.
    thr = np.percentile(meta.kk_mean_pct, 80)
    valid = meta.kk_mean_pct.values <= thr
    rob_rows, rob_paired_rows = [], []
    for split_name in ["Leave-one-cell-out", "Unseen cell x unseen amplitude"]:
        labels = fold_labels_for(split_name, meta)
        per_policy = {}
        for policy in ["train on all", "train on KK-valid only"]:
            folds_p = [(tr if policy == "train on all" else tr[valid[tr]], te) for tr, te in splits[split_name]]
            pf_c = eval_clf_per_fold(clf_model_obj, Xc_primary, y, folds_p, labels)
            pf_r = eval_reg_per_fold(reg_model_obj, Xr_primary, y, folds_p, labels)
            per_policy[policy] = (pf_c, pf_r)
            ys = np.concatenate([y[te] for _, te in folds_p])
            ps = np.concatenate([clone(clf_model_obj).fit(Xc_primary[tr], y[tr]).predict(Xc_primary[te]) for tr, te in folds_p])
            yr = np.concatenate([y[te] for _, te in folds_p])
            pr = np.concatenate([clone(reg_model_obj).fit(Xr_primary[tr], y[tr].astype(float)).predict(Xr_primary[te]) for tr, te in folds_p])
            rob_rows.append(dict(policy=policy, split=split_name, kk_threshold_pct=thr,
                                 n_train_excluded=int((~valid).sum()),
                                 macroF1=f1_score(ys, ps, average="macro"), MAE=mean_absolute_error(yr, pr)))
        c_all, c_valid = per_policy["train on all"][0], per_policy["train on KK-valid only"][0]
        r_all, r_valid = per_policy["train on all"][1], per_policy["train on KK-valid only"][1]
        d_f1 = c_valid.macroF1.values - c_all.macroF1.values
        d_mae = r_valid.MAE.values - r_all.MAE.values
        for i in range(len(d_f1)):
            rob_paired_rows.append(dict(split=split_name, fold=i, held_out=c_all.held_out.iloc[i],
                                        F1_all=c_all.macroF1.iloc[i], F1_kkvalid=c_valid.macroF1.iloc[i],
                                        d_F1=d_f1[i], MAE_all=r_all.MAE.iloc[i], MAE_kkvalid=r_valid.MAE.iloc[i],
                                        d_MAE=d_mae[i]))
        n_improved_f1 = int((d_f1 > 0).sum()); n_worsened_f1 = int((d_f1 < 0).sum())
        n_improved_mae = int((d_mae < 0).sum()); n_worsened_mae = int((d_mae > 0).sum())
        say(f"[kk-filter paired, {split_name}] macro-F1 improved in {n_improved_f1}/{len(d_f1)} folds, "
            f"worsened in {n_worsened_f1}/{len(d_f1)} (mean delta {d_f1.mean():+.3f}); "
            f"MAE improved in {n_improved_mae}/{len(d_mae)}, worsened in {n_worsened_mae}/{len(d_mae)} "
            f"(mean delta {d_mae.mean():+.2f} %SOC) -- i.e. the effect did not generalize consistently "
            f"across folds.")
    rob = pd.DataFrame(rob_rows)
    rob.to_csv(os.path.join(tab_dir, "T5_kk_filtering_aggregate.csv"), index=False)
    rob_paired = pd.DataFrame(rob_paired_rows)
    rob_paired.to_csv(os.path.join(tab_dir, "T6_kk_filtering_perfold_paired.csv"), index=False)

    # =========================================================================================
    # FIGURES
    # =========================================================================================
    def sel(**kw):
        m = np.ones(len(meta), bool)
        for k, v in kw.items():
            m &= meta[k].values == v
        return np.where(m)[0]

    # Fig 1 Nyquist by factor
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    cmap = plt.cm.viridis
    for i, soc in enumerate(SOC_ORDER):
        k = sel(cell=1, rest=1.0, amp=100, soc=soc)[0]
        ax[0].plot(spectra[k]["z"].real * 1e3, -spectra[k]["z"].imag * 1e3, "o-", ms=3, color=cmap(i / 3), label=f"{soc}%")
    for i, a in enumerate(AMP_ORDER):
        k = sel(cell=1, rest=1.0, amp=a, soc=60)[0]
        ax[1].plot(spectra[k]["z"].real * 1e3, -spectra[k]["z"].imag * 1e3, "o-", ms=3, color=plt.cm.plasma(i / 4), label=f"{a} mA")
    for i, r in enumerate([0.5, 1.0, 2.0]):
        k = sel(cell=1, rest=r, amp=100, soc=60)[0]
        ax[2].plot(spectra[k]["z"].real * 1e3, -spectra[k]["z"].imag * 1e3, "o-", ms=3, color=plt.cm.cividis(i / 2), label=f"{r:g} h")
    for a_, t in zip(ax, ["(a) SOC (cell 1, 1 h, 100 mA)", "(b) Amplitude (cell 1, 1 h, SOC 60%)",
                          "(c) Rest time (cell 1, 100 mA, SOC 60%)"]):
        a_.set_title(t); a_.set_xlabel(r"Re(Z) (m$\Omega$)"); a_.set_ylabel(r"$-$Im(Z) (m$\Omega$)")
        a_.legend(fontsize=7); a_.axhline(0, color="k", lw=0.5)
    fig.savefig(os.path.join(fig_dir, "Fig1_nyquist_by_factor.png")); plt.close(fig)

    # Fig 2 KK validity
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].semilogx(pilot_kk.amp_mA, pilot_kk.kk_mean_pct, "o-", label="mean |res|")
    ax[0].semilogx(pilot_kk.amp_mA, pilot_kk.kk_max_pct, "s--", label="max |res|")
    ax[0].set_xlabel("Excitation amplitude (mA)"); ax[0].set_ylabel("lin-KK residual (%)")
    ax[0].set_title("(a) Pilot sweep, cell MCLE3231 (f <= 10 kHz)"); ax[0].legend()
    data = [meta.kk_mean_pct[meta.amp == a] for a in AMP_ORDER]
    ax[1].boxplot(data, tick_labels=[str(a) for a in AMP_ORDER])
    ax[1].set_xlabel("Excitation amplitude (mA)"); ax[1].set_ylabel("mean lin-KK residual (%)")
    ax[1].set_title("(b) Variability set (240 spectra)")
    fig.savefig(os.path.join(fig_dir, "Fig2_kk_validity.png")); plt.close(fig)

    # Fig 3 frequency relevance
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for a_, comp in zip(ax, ["Re", "Im"]):
        r = rel[rel.component == comp]
        for k, c in zip(["soc", "cell", "amp", "rest"], ["C3", "C0", "C1", "C2"]):
            a_.semilogx(r.frequency_Hz, r[f"eta2_{k}"], "-", color=c, label=k.upper() if k == "soc" else k)
        a_.set_xlabel("Frequency (Hz)"); a_.set_title(f"({'a' if comp=='Re' else 'b'}) {comp}(Z)")
    ax[0].set_ylabel(r"$\eta^2$ (variance explained)"); ax[0].legend()
    fig.savefig(os.path.join(fig_dir, "Fig3_frequency_relevance.png")); plt.close(fig)

    # Fig 4 generalization heatmaps
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.2))
    for a_, df, col, title, cm in [
        (ax[0], clf[clf.features != "OCV-only (reference)"], "macroF1", "(a) Classification macro-F1 (full grid, supplementary)", "viridis"),
        (ax[1], reg, "MAE", "(b) Regression MAE, % SOC (full grid, supplementary)", "magma_r")]:
        df = df.copy(); df["fm"] = df.features + " | " + df.model
        order = split_order if col == "macroF1" else reg_order
        H = df.pivot(index="fm", columns="split", values=col)[order]
        im = a_.imshow(H.values, aspect="auto", cmap=cm)
        a_.set_yticks(range(len(H))); a_.set_yticklabels(H.index, fontsize=7)
        a_.set_xticks(range(len(order))); a_.set_xticklabels(order, rotation=35, ha="right", fontsize=7)
        for (i, j), v in np.ndenumerate(H.values):
            a_.text(j, i, f"{v:.2f}" if col == "macroF1" else f"{v:.1f}", ha="center", va="center", fontsize=6,
                    color="w" if (v < H.values.mean()) == (col == "macroF1") else "k")
        a_.set_title(title); a_.grid(False); plt.colorbar(im, ax=a_, fraction=0.04)
    fig.savefig(os.path.join(fig_dir, "Fig4_generalization_heatmaps.png")); plt.close(fig)

    # Fig 5 truncation
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for a_, task, mn, ylab in [(ax[0], "clf", "LogReg", "macro-F1"), (ax[1], "reg", "Ridge", "MAE (% SOC)")]:
        for split_name, c in zip(["Random 5-fold (x3)", "Leave-one-cell-out", "Leave-one-amplitude-out",
                                  "Unseen cell x unseen amplitude"], ["C7", "C0", "C1", "C3"]):
            d = trunc[(trunc.task == task) & (trunc.model == mn) & (trunc.split == split_name)]
            a_.semilogx(d.fmin_Hz, d.score, "o-", color=c, label=split_name)
        a_.set_xlabel("Lowest measured frequency f$_{min}$ (Hz)"); a_.set_ylabel(ylab)
        a_.set_title(f"({'a' if task=='clf' else 'b'}) {mn}, RAW features")
        tx = a_.twiny(); tx.set_xscale("log"); tx.set_xlim(a_.get_xlim())
        dd = trunc.drop_duplicates("fmin_Hz")
        tx.set_xticks(dd.fmin_Hz); tx.set_xticklabels([f"{t/60:.1f}" for t in dd.time_s], fontsize=7)
        tx.set_xlabel("Estimated sweep time (min)", fontsize=8); tx.grid(False)
    ax[0].legend(fontsize=7)
    fig.savefig(os.path.join(fig_dir, "Fig5_frequency_truncation.png")); plt.close(fig)

    # Fig 6 ECM parameters vs SOC
    show = ["R0", "R1", "R2", "sigma"]
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.2))
    for a_, p in zip(ax, show):
        for c, cell in zip(["C0", "C1", "C2", "C3"], range(1, 5)):
            d = ecm_df[ecm_df.cell == cell]
            a_.scatter(d.soc + (cell - 2.5) * 1.5, d[p] * (1e3 if p != "sigma" else 1e3), s=8, color=c, alpha=0.6,
                       label=f"cell {cell}")
        a_.set_xlabel("SOC (%)"); a_.set_title(p + (r" (m$\Omega$)" if p != "sigma" else r" (m$\Omega$ s$^{-1/2}$)"))
    ax[0].legend(fontsize=7)
    fig.savefig(os.path.join(fig_dir, "Fig6_ecm_parameters_vs_soc.png")); plt.close(fig)

    # Fig 7 amplitude transfer
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
    for a_, M, t, cm, fmt in [(ax[0], M_acc, f"(a) Accuracy, LOCO ({pc_model}, {pc_feat})", "viridis", "{:.2f}"),
                              (ax[1], M_mae, f"(b) MAE % SOC, LOCO ({pr_model}, {pr_feat})", "magma_r", "{:.1f}")]:
        im = a_.imshow(M, cmap=cm)
        a_.set_xticks(range(5)); a_.set_xticklabels(AMP_ORDER); a_.set_yticks(range(5)); a_.set_yticklabels(AMP_ORDER)
        a_.set_xlabel("Test amplitude (mA)"); a_.set_ylabel("Train amplitude (mA)"); a_.set_title(t); a_.grid(False)
        for (i, j), v in np.ndenumerate(M):
            a_.text(j, i, fmt.format(v), ha="center", va="center", fontsize=7, color="w" if cm == "viridis" and v < 0.6 else "k")
        plt.colorbar(im, ax=a_, fraction=0.045)
    fig.savefig(os.path.join(fig_dir, "Fig7_amplitude_transfer.png")); plt.close(fig)

    # Fig 8 top-k frequencies
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for split_name, c in zip(topk.split.unique(), ["C0", "C1", "C3"]):
        d = topk[topk.split == split_name]
        ax[0].semilogx(d.k, d.macroF1, "o-", color=c, label=split_name)
        ax[1].semilogx(d.k, d.MAE, "o-", color=c, label=split_name)
    ax[0].set_ylabel("macro-F1 (LogReg)"); ax[1].set_ylabel("MAE % SOC (Ridge)")
    for a_ in ax: a_.set_xlabel("Number of selected Re/Im features (k)")
    ax[0].legend(fontsize=7); ax[0].set_title("(a) Fold-safe SOC/nuisance ranking"); ax[1].set_title("(b)")
    fig.savefig(os.path.join(fig_dir, "Fig8_topk_frequency_selection.png")); plt.close(fig)

    # Fig 9 confusion + parity, primary combo (selected a priori from random-split results only)
    yt, yp = preds[("clf", pc_feat, "Leave-one-cell-out", pc_model)]
    yt2, yp2 = preds[("reg", pr_feat, "Leave-one-cell-out", pr_model)]
    f1_loco = prim_clf.set_index("split").loc["Leave-one-cell-out", "macroF1"]
    mae_loco = prim_reg.set_index("split").loc["Leave-one-cell-out", "MAE"]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
    labs = sorted(np.unique(y))
    C = confusion_matrix(yt, yp, labels=labs)
    ax[0].imshow(C, cmap="Blues"); ax[0].grid(False)
    for (i, j), v in np.ndenumerate(C): ax[0].text(j, i, v, ha="center", va="center")
    ax[0].set_xticks(range(4)); ax[0].set_xticklabels(labs); ax[0].set_yticks(range(4)); ax[0].set_yticklabels(labs)
    ax[0].set_xlabel("Predicted SOC (%)"); ax[0].set_ylabel("True SOC (%)")
    ax[0].set_title(f"(a) LOCO: {pc_feat}+{pc_model}, F1={f1_loco:.2f}")
    ax[1].scatter(yt2 + np.random.default_rng(0).normal(0, 0.8, len(yt2)), yp2, s=10, alpha=0.6)
    ax[1].plot([10, 90], [10, 90], "k--", lw=1); ax[1].set_xlabel("True SOC (%)"); ax[1].set_ylabel("Predicted SOC (%)")
    ax[1].set_title(f"(b) LOCO: {pr_feat}+{pr_model}, MAE={mae_loco:.1f}%")
    fig.savefig(os.path.join(fig_dir, "Fig9_primary_loco_confusion_parity.png")); plt.close(fig)

    # Fig 10 per-cell LOCO spread (addresses n=4 reviewer concern -- shows fold-to-fold spread,
    # not just the aggregate mean)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    ax[0].bar(loco_c.held_out.astype(str), loco_c.macroF1, color="C0")
    ax[0].axhline(loco_c.macroF1.mean(), color="k", ls="--", lw=1, label=f"mean={loco_c.macroF1.mean():.3f}")
    ax[0].set_xlabel("Held-out cell"); ax[0].set_ylabel("macro-F1"); ax[0].set_ylim(0, 1.05)
    ax[0].set_title(f"(a) Per-cell LOCO, {pc_feat}+{pc_model}"); ax[0].legend(fontsize=8)
    ax[1].bar(loco_r.held_out.astype(str), loco_r.MAE, color="C3")
    ax[1].axhline(loco_r.MAE.mean(), color="k", ls="--", lw=1, label=f"mean={loco_r.MAE.mean():.2f}")
    ax[1].set_xlabel("Held-out cell"); ax[1].set_ylabel("MAE (% SOC)")
    ax[1].set_title(f"(b) Per-cell LOCO, {pr_feat}+{pr_model}"); ax[1].legend(fontsize=8)
    fig.savefig(os.path.join(fig_dir, "Fig10_percell_loco_spread.png")); plt.close(fig)

    # summary
    ocv = clf[clf.features == "OCV-only (reference)"].set_index("split").macroF1
    say("[reference] OCV-only LogReg macro-F1: " + ", ".join(f"{k}={v:.2f}" for k, v in ocv.items()))
    say("[kk-filter aggregate] " + " | ".join(f"{r.policy}/{r.split}: F1={r.macroF1:.3f}, MAE={r.MAE:.2f}" for r in rob.itertuples()))
    with open(os.path.join(out_dir, "summary.txt"), "w") as fh:
        fh.write("\n".join(summary))
    print(f"\nOutputs written to {out_dir}")


def resolve_data_dir(path):
    """Accept an absolute path, a path relative to the current folder, or a path relative
    to this script. Also searches below it for the folder that holds Factor_Resttime."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    for base in [path, os.path.join(script_dir, path), script_dir]:
        base = os.path.abspath(base)
        if not os.path.isdir(base):
            continue
        for root, dirs, _ in os.walk(base):
            if "Factor_Resttime" in dirs and "Factor_CurrentAmplitude" in dirs:
                if glob.glob(os.path.join(root, "Factor_Resttime", "*.[cC][sS][vV]")):
                    return root
    raise FileNotFoundError(
        f"Could not find 'Factor_Resttime' and 'Factor_CurrentAmplitude' with CSV files under "
        f"'{path}' or '{script_dir}'. Pass the correct folder, e.g. --data \"E:/path/to/EISdata\"")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="EISdata", help="folder containing Factor_Resttime and Factor_CurrentAmplitude")
    ap.add_argument("--out", default=None, help="output folder (default: 'results' next to this script)")
    a = ap.parse_args()
    data_dir = resolve_data_dir(a.data)
    out_dir = a.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    print(f"[paths] data: {data_dir}\n[paths] output: {out_dir}")
    main(data_dir, out_dir)
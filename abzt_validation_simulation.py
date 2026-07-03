# -*- coding: utf-8 -*-
"""
=============================================================================
 Adaptive Behavioral Zero Trust (ABZT) Framework for Smart CCTV Streaming
 Experimental Validation & Simulation Script  (Google Colab compatible)
=============================================================================
 Validates the framework proposed in:
 "Adaptive Behavioral Zero Trust Framework with Dynamic Encryption
  Coordination for Real-Time Smart CCTV Streaming"

 The script implements four experiments:
   EXP 1 - Synthetic session dataset (5 classes: benign + 4 attack types
           from Sec. 6.3) and an AI behavioral classifier (Random Forest).
   EXP 2 - Dynamic risk engine  R(t) = f(I, D, C, B, H, T)  with thresholds
           (theta1, theta2, theta3) mapped to access decisions (Layer 5/6).
   EXP 3 - Adaptive encryption benchmark of the risk-to-cipher mapping
           (Layer 7): AES-128-GCM -> ChaCha20-Poly1305 -> AES-256-GCM with
           forward-secrecy key rotation, on video-frame-sized payloads.
   EXP 4 - Closed-loop session simulation (Layer 9 continuous feedback):
           detection latency, FPR/FNR, termination correctness, and the
           security-performance (added latency) trade-off.

 Outputs: 6 publication-ready figures (300 dpi PNG) + 3 CSV tables,
 bundled into a ZIP. In Colab the ZIP download starts automatically.
=============================================================================
"""

# ---------------------------------------------------------------------------
# 0. SETUP: package installation, environment detection, output paths
# ---------------------------------------------------------------------------
import importlib, subprocess, sys, os, time, zipfile, warnings

def _ensure(pkg, import_name=None):
    try:
        importlib.import_module(import_name or pkg)
    except ImportError:
        print(f"[setup] installing {pkg} ...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

for _pkg, _imp in [("numpy", None), ("pandas", None), ("matplotlib", None),
                   ("scikit-learn", "sklearn"), ("cryptography", None)]:
    _ensure(_pkg, _imp)

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix)
from cryptography.hazmat.primitives.ciphers.aead import AESGCM, ChaCha20Poly1305
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives import hashes

warnings.filterwarnings("ignore")
RNG = np.random.default_rng(42)

try:
    import google.colab  # noqa: F401
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

OUT_DIR = "/content/abzt_outputs" if IN_COLAB else os.path.join(os.getcwd(), "abzt_outputs")
os.makedirs(OUT_DIR, exist_ok=True)
print(f"[setup] environment: {'Google Colab' if IN_COLAB else 'local'}")
print(f"[setup] outputs -> {OUT_DIR}\n")

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 300, "font.size": 10,
    "axes.titlesize": 11, "axes.labelsize": 10, "axes.grid": True,
    "grid.alpha": 0.3, "figure.autolayout": True,
})

CLASSES = ["Benign", "MITM", "Session Hijacking", "Insider Threat", "Compromised IoT Device"]
FEATURES = [
    "hour_deviation",        # temporal context anomaly (Layer 3)
    "geo_velocity",          # impossible-travel indicator (Layer 3)
    "device_posture",        # device integrity score, higher = healthier (Layer 2)
    "ip_reputation",         # higher = better (Layer 3)
    "failed_auth_ratio",     # identity signal (Layer 2)
    "access_freq_z",         # request-rate z-score (Layer 4)
    "nav_entropy",           # navigation-pattern entropy deviation (Layer 4)
    "packet_iat_var",        # packet inter-arrival jitter (MITM proxying)
    "tls_fp_mismatch",       # TLS fingerprint mismatch score
    "bitrate_drift",         # stream bitrate drift vs. baseline
    "token_age_anomaly",     # session-token reuse / age anomaly
    "priv_request_rate",     # privilege-escalation request rate
]

# ---------------------------------------------------------------------------
# EXP 1a. SYNTHETIC SESSION DATASET
# Each class is a multivariate Gaussian (clipped to [0,1]) whose mean vector
# encodes the behavioral signature of the corresponding threat scenario.
# Overlap between classes is deliberate so the task is non-trivial.
# ---------------------------------------------------------------------------
print("=" * 70)
print("EXPERIMENT 1: synthetic dataset + behavioral classifier")
print("=" * 70)

CLASS_MEANS = {
    #                 hour geo  dpost iprep fauth freq  nav  iat  tls  brate token priv
    "Benign":                 [0.15, 0.05, 0.90, 0.90, 0.05, 0.10, 0.15, 0.10, 0.05, 0.10, 0.05, 0.05],
    "MITM":                   [0.20, 0.15, 0.80, 0.55, 0.10, 0.20, 0.20, 0.75, 0.70, 0.60, 0.15, 0.10],
    "Session Hijacking":      [0.55, 0.70, 0.75, 0.55, 0.35, 0.30, 0.45, 0.20, 0.25, 0.15, 0.75, 0.25],
    "Insider Threat":         [0.60, 0.10, 0.88, 0.88, 0.08, 0.65, 0.70, 0.12, 0.06, 0.15, 0.10, 0.70],
    "Compromised IoT Device": [0.30, 0.10, 0.25, 0.45, 0.15, 0.70, 0.35, 0.35, 0.30, 0.70, 0.20, 0.20],
}
CLASS_STD = 0.17

BENIGN_MEAN = np.array(CLASS_MEANS["Benign"])

def sample_sessions(label, n, rng):
    """Attack sessions carry a random severity in [0.55, 1.0] so that weak
    attacks overlap the benign distribution (realistic, non-trivial task)."""
    base = np.array(CLASS_MEANS[label])
    x = np.empty((n, len(FEATURES)))
    for i in range(n):
        sev = 1.0 if label == "Benign" else rng.uniform(0.55, 1.0)
        mu = BENIGN_MEAN + sev * (base - BENIGN_MEAN)
        x[i] = rng.normal(mu, CLASS_STD)
    return np.clip(x, 0.0, 1.0)

N_PER_CLASS = {"Benign": 3000, "MITM": 800, "Session Hijacking": 800,
               "Insider Threat": 800, "Compromised IoT Device": 800}

X_parts, y_parts = [], []
for lbl, n in N_PER_CLASS.items():
    X_parts.append(sample_sessions(lbl, n, RNG))
    y_parts.append(np.full(n, CLASSES.index(lbl)))
X = np.vstack(X_parts)
y = np.concatenate(y_parts)
print(f"[data] dataset: {X.shape[0]} sessions x {X.shape[1]} behavioral/contextual features")

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

# ---------------------------------------------------------------------------
# EXP 1b. BEHAVIORAL INTELLIGENCE MODEL (Layer 4)
# ---------------------------------------------------------------------------
clf = RandomForestClassifier(n_estimators=300, max_depth=None, min_samples_leaf=2,
                             random_state=42, n_jobs=-1)
t0 = time.time()
clf.fit(X_tr, y_tr)
train_time = time.time() - t0
y_pred = clf.predict(X_te)
acc = accuracy_score(y_te, y_pred)
print(f"[model] Random Forest trained in {train_time:.2f}s | test accuracy = {acc*100:.2f}%")

report = classification_report(y_te, y_pred, target_names=CLASSES, output_dict=True)
tbl1 = pd.DataFrame(report).T.round(4)
tbl1.to_csv(os.path.join(OUT_DIR, "table1_classifier_metrics.csv"))
print(classification_report(y_te, y_pred, target_names=CLASSES))

# ---- Figure 1: confusion matrix -------------------------------------------
cm = confusion_matrix(y_te, y_pred, normalize="true")
fig, ax = plt.subplots(figsize=(7.2, 6))
im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(len(CLASSES))); ax.set_yticks(range(len(CLASSES)))
short = ["Benign", "MITM", "Hijack", "Insider", "Compr. IoT"]
ax.set_xticklabels(short, rotation=30, ha="right"); ax.set_yticklabels(short)
for i in range(len(CLASSES)):
    for j in range(len(CLASSES)):
        ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center",
                color="white" if cm[i, j] > 0.5 else "black", fontsize=9)
ax.set_xlabel("Predicted class"); ax.set_ylabel("True class")
ax.set_title(f"Behavioral Classifier Confusion Matrix (accuracy = {acc*100:.1f}%)")
ax.grid(False)
fig.colorbar(im, ax=ax, fraction=0.046)
fig.savefig(os.path.join(OUT_DIR, "fig1_confusion_matrix.png")); plt.show(); plt.close(fig)

# ---- Figure 2: feature importance ------------------------------------------
imp = pd.Series(clf.feature_importances_, index=FEATURES).sort_values()
print("[model] top-5 feature importances:")
for k, v in imp.sort_values(ascending=False).head(5).items():
    print(f"        {k:<20s} {v:.4f}")
fig, ax = plt.subplots(figsize=(7.2, 4.6))
ax.barh(imp.index, imp.values, color="#2b6cb0")
ax.set_xlabel("Mean decrease in impurity")
ax.set_title("Behavioral Feature Importance (Layer 4 telemetry)")
fig.savefig(os.path.join(OUT_DIR, "fig2_feature_importance.png")); plt.show(); plt.close(fig)

# ---------------------------------------------------------------------------
# EXP 2. DYNAMIC RISK SCORING ENGINE (Layer 5)  --  R(t) = f(I,D,C,B,H,T)
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("EXPERIMENT 2: dynamic risk engine R(t) and decision thresholds")
print("=" * 70)

W = {"I": 0.12, "D": 0.12, "C": 0.12, "B": 0.45, "H": 0.07, "T": 0.12}
THETA1, THETA2, THETA3 = 0.25, 0.45, 0.62  # Low | Medium | High | Critical
TIER_NAMES = ["Low", "Medium", "High", "Critical"]
TIER_CIPHER = {0: "AES-128-GCM", 1: "ChaCha20-Poly1305",
               2: "AES-256-GCM + FS rotation", 3: "Session terminated"}

def component_scores(feat_row):
    """Map raw telemetry to the I, D, C component scores in [0,1]."""
    f = dict(zip(FEATURES, feat_row))
    I = 0.6 * f["failed_auth_ratio"] + 0.4 * f["hour_deviation"]
    D = 0.6 * (1 - f["device_posture"]) + 0.4 * f["tls_fp_mismatch"]
    C = 0.5 * f["geo_velocity"] + 0.5 * (1 - f["ip_reputation"])
    return I, D, C

def risk_score(I, D, C, B, H, T):
    return (W["I"] * I + W["D"] * D + W["C"] * C +
            W["B"] * B + W["H"] * H + W["T"] * T)

def tier_of(r):
    if r < THETA1:  return 0
    if r < THETA2:  return 1
    if r < THETA3:  return 2
    return 3

print(f"[risk] weights: {W}")
print(f"[risk] thresholds: theta1={THETA1}, theta2={THETA2}, theta3={THETA3}")
print(f"[risk] tier -> cipher mapping: {TIER_CIPHER}")

# ---------------------------------------------------------------------------
# EXP 3. ADAPTIVE ENCRYPTION BENCHMARK (Layer 7)
# Measures per-frame encryption cost of each risk tier on realistic
# CCTV frame payloads, incl. forward-secrecy key rotation (X25519 + HKDF).
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("EXPERIMENT 3: adaptive encryption tier benchmark")
print("=" * 70)

FRAME_SIZE = 60 * 1024          # ~60 KB per 1080p H.264 frame
N_FRAMES   = 600                # frames per benchmark run
ROTATE_EVERY = 30               # forward-secrecy: rotate key every 30 frames (~1 s @30fps)
payloads = [RNG.integers(0, 256, FRAME_SIZE, dtype=np.uint8).tobytes()
            for _ in range(N_FRAMES)]

def fs_rotate_key():
    """One forward-secrecy rotation: ephemeral X25519 exchange + HKDF derive."""
    a, b = X25519PrivateKey.generate(), X25519PrivateKey.generate()
    shared = a.exchange(b.public_key())
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=None,
                info=b"abzt-session-key").derive(shared)

def bench_tier(name, make_cipher, key_len, rotate=False):
    key = os.urandom(key_len)
    cipher = make_cipher(key)
    nonce_base = os.urandom(8)
    t0 = time.perf_counter()
    for i, p in enumerate(payloads):
        if rotate and i > 0 and i % ROTATE_EVERY == 0:
            cipher = make_cipher(fs_rotate_key())
        nonce = nonce_base + i.to_bytes(4, "big")
        ct = cipher.encrypt(nonce, p, None)
        cipher.decrypt(nonce, ct, None)          # round-trip, as at the sink
    dt = time.perf_counter() - t0
    ms_frame = dt / N_FRAMES * 1e3
    mbps = (FRAME_SIZE * N_FRAMES * 2) / dt / 1e6   # enc+dec bytes moved
    return ms_frame, mbps

bench_rows = []
for tier, (name, maker, klen, rot) in enumerate([
        ("AES-128-GCM",              lambda k: AESGCM(k),            16, False),
        ("ChaCha20-Poly1305",        lambda k: ChaCha20Poly1305(k),  32, False),
        ("AES-256-GCM + FS rotation", lambda k: AESGCM(k),           32, True)]):
    ms, mbps = bench_tier(name, maker, klen, rot)
    bench_rows.append({"risk_tier": TIER_NAMES[tier], "cipher_suite": name,
                       "latency_ms_per_frame": round(ms, 4),
                       "throughput_MBps": round(mbps, 1)})
    print(f"[bench] {name:<28s}  {ms:7.3f} ms/frame   {mbps:8.1f} MB/s")

tbl3 = pd.DataFrame(bench_rows)
tbl3.to_csv(os.path.join(OUT_DIR, "table3_encryption_benchmark.csv"), index=False)
TIER_LATENCY = {i: bench_rows[i]["latency_ms_per_frame"] for i in range(3)}
TIER_LATENCY[3] = 0.0   # terminated session streams nothing

# ---- Figure 4: encryption benchmark ----------------------------------------
fig, ax1 = plt.subplots(figsize=(7.2, 4.4))
names = [r["cipher_suite"] for r in bench_rows]
lat = [r["latency_ms_per_frame"] for r in bench_rows]
thr = [r["throughput_MBps"] for r in bench_rows]
xpos = np.arange(len(names))
b1 = ax1.bar(xpos - 0.18, lat, width=0.36, color="#c05621", label="Latency (ms/frame)")
ax1.set_ylabel("Encrypt + decrypt latency (ms/frame)", color="#c05621")
ax1.set_xticks(xpos); ax1.set_xticklabels(names, rotation=12, ha="right")
ax2 = ax1.twinx()
b2 = ax2.bar(xpos + 0.18, thr, width=0.36, color="#2b6cb0", label="Throughput (MB/s)")
ax2.set_ylabel("Throughput (MB/s)", color="#2b6cb0"); ax2.grid(False)
for b, v in zip(b1, lat): ax1.text(b.get_x()+b.get_width()/2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
for b, v in zip(b2, thr): ax2.text(b.get_x()+b.get_width()/2, v, f"{v:.0f}", ha="center", va="bottom", fontsize=8)
ax1.set_title(f"Risk-Tier Encryption Cost ({FRAME_SIZE//1024} KB frames, "
              f"FS rotation every {ROTATE_EVERY} frames)")
fig.savefig(os.path.join(OUT_DIR, "fig4_encryption_benchmark.png")); plt.show(); plt.close(fig)

# ---------------------------------------------------------------------------
# EXP 4. CLOSED-LOOP SESSION SIMULATION (Layer 9 continuous feedback loop)
# Sessions of T timesteps (2 s each). Attacks begin at a random onset step;
# features ramp from benign to the attack signature. At every step the
# framework recomputes B (model), I/D/C (telemetry), H (EWMA of past risk),
# T (threat intel), derives R(t), selects tier/action, and may terminate.
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("EXPERIMENT 4: closed-loop adaptive security simulation")
print("=" * 70)

N_SESS, T_STEPS, STEP_S = 400, 120, 2.0
RAMP = 5                       # steps for the attack signature to fully develop
session_types = (["Benign"] * (N_SESS // 2) +
                 [c for c in CLASSES[1:] for _ in range(N_SESS // 8)])
RNG.shuffle(session_types)

benign_mean = np.array(CLASS_MEANS["Benign"])

def gen_session(kind, rng):
    onset = rng.integers(20, 71) if kind != "Benign" else None
    sev = rng.uniform(0.70, 1.0) if kind != "Benign" else 0.0
    feats = np.empty((T_STEPS, len(FEATURES)))
    atk_mean = np.array(CLASS_MEANS[kind]) if kind != "Benign" else None
    for t in range(T_STEPS):
        if kind == "Benign" or t < onset:
            mu = benign_mean
        else:
            a = min((t - onset + 1) / RAMP, 1.0) * sev
            mu = (1 - a) * benign_mean + a * atk_mean
        feats[t] = np.clip(rng.normal(mu, CLASS_STD * 0.85), 0, 1)
    return feats, onset

all_feats, onsets = [], []
for kind in session_types:
    f, o = gen_session(kind, RNG)
    all_feats.append(f); onsets.append(o)
flat = np.vstack(all_feats)
# B = model-estimated probability that behavior is NOT benign, batched:
B_flat = 1.0 - clf.predict_proba(flat)[:, CLASSES.index("Benign")]
B_all = B_flat.reshape(N_SESS, T_STEPS)

records, trajectories = [], {}
for s in range(N_SESS):
    kind, onset = session_types[s], onsets[s]
    H, Tintel = 0.05, float(np.clip(RNG.normal(0.08, 0.02), 0, 1))
    Rs, tiers, terminated_at = [], [], None
    for t in range(T_STEPS):
        I, D, C = component_scores(all_feats[s][t])
        B = B_all[s, t]
        # Threat-intelligence score escalates while anomalous behavior
        # persists, and decays when behavior normalizes (Layer 5 input T).
        Tintel = min(1.0, Tintel + 0.06) if B > 0.6 else max(0.05, Tintel * 0.90)
        R = risk_score(I, D, C, B, H, Tintel)
        H = 0.85 * H + 0.15 * R                    # EWMA historical trust erosion
        tier = tier_of(R)
        Rs.append(R); tiers.append(tier)
        if tier == 3:
            terminated_at = t
            break
    Rs, tiers = np.array(Rs), np.array(tiers)
    hi = np.where(tiers >= 2)[0]
    first_high = int(hi[0]) if hi.size else None
    det_latency = ((first_high - onset) * STEP_S
                   if (kind != "Benign" and first_high is not None and first_high >= onset)
                   else None)
    # per-frame added encryption latency, weighted by time spent in each tier
    occ = np.array([np.mean(tiers == k) for k in range(4)])
    added_ms = float(sum(occ[k] * TIER_LATENCY[k] for k in range(4)))
    records.append({"kind": kind, "onset": onset, "first_high": first_high,
                    "detection_latency_s": det_latency,
                    "terminated": terminated_at is not None,
                    "terminated_at": terminated_at,
                    "occ_low": occ[0], "occ_med": occ[1], "occ_high": occ[2],
                    "occ_crit": occ[3], "added_enc_ms_per_frame": added_ms})
    if kind not in trajectories:                    # keep one exemplar per type
        trajectories[kind] = (Rs, onset, terminated_at)

df = pd.DataFrame(records)
ben, atk = df[df.kind == "Benign"], df[df.kind != "Benign"]

FPR  = float((ben.first_high.notna()).mean())            # benign escalated to High+
FNR  = float((atk.first_high.isna()).mean())             # attacks never reaching High
term_ok  = float(atk.terminated.mean())                  # attacks driven to termination
term_bad = float(ben.terminated.mean())                  # benign wrongly terminated
lat = atk.detection_latency_s.dropna()

print(f"[loop] sessions simulated:            {N_SESS} ({len(ben)} benign / {len(atk)} attack)")
print(f"[loop] false positive rate (benign escalated >= High): {FPR*100:5.2f}%")
print(f"[loop] false negative rate (attack never >= High):     {FNR*100:5.2f}%")
print(f"[loop] attack sessions terminated (Critical reached):  {term_ok*100:5.2f}%")
print(f"[loop] benign sessions wrongly terminated:             {term_bad*100:5.2f}%")
print(f"[loop] detection latency: mean {lat.mean():.1f}s | median {lat.median():.1f}s | p95 {lat.quantile(0.95):.1f}s")

summary_rows = [
    ("Sessions simulated", N_SESS),
    ("Behavioral classifier accuracy (%)", round(acc * 100, 2)),
    ("False positive rate - benign escalated to High+ (%)", round(FPR * 100, 2)),
    ("False negative rate - attack never High+ (%)", round(FNR * 100, 2)),
    ("Attack sessions auto-terminated (%)", round(term_ok * 100, 2)),
    ("Benign sessions wrongly terminated (%)", round(term_bad * 100, 2)),
    ("Mean detection latency (s)", round(lat.mean(), 2)),
    ("Median detection latency (s)", round(lat.median(), 2)),
    ("P95 detection latency (s)", round(lat.quantile(0.95), 2)),
    ("Mean added encryption latency, benign (ms/frame)", round(ben.added_enc_ms_per_frame.mean(), 3)),
    ("Mean added encryption latency, attack (ms/frame)", round(atk.added_enc_ms_per_frame.mean(), 3)),
]
for k in CLASSES[1:]:
    sub = df[df.kind == k].detection_latency_s.dropna()
    summary_rows.append((f"Mean detection latency - {k} (s)",
                         round(sub.mean(), 2) if len(sub) else "n/a"))
for grp, name in [(ben, "benign"), (atk, "attack")]:
    for c, tn in zip(["low", "med", "high", "crit"], TIER_NAMES):
        summary_rows.append((f"Mean {tn}-tier occupancy, {name} sessions (%)",
                             round(grp[f"occ_{c}"].mean() * 100, 2)))
tbl2 = pd.DataFrame(summary_rows, columns=["metric", "value"])
tbl2.to_csv(os.path.join(OUT_DIR, "table2_closedloop_metrics.csv"), index=False)

# ---- Figure 3: risk trajectories -------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True)
ben_R = trajectories["Benign"][0]
for ax, kind in zip(axes.ravel(), CLASSES[1:]):
    Rs, onset, term = trajectories[kind]
    tt = np.arange(len(Rs)) * STEP_S
    ax.plot(np.arange(len(ben_R)) * STEP_S, ben_R, color="grey", lw=1.2,
            alpha=0.7, label="Benign session")
    ax.plot(tt, Rs, color="#b91c1c", lw=1.8, label=f"{kind} session")
    ax.axvline(onset * STEP_S, color="k", ls=":", lw=1, label="Attack onset")
    if term is not None:
        ax.plot(term * STEP_S, Rs[-1], "x", color="#b91c1c", ms=9, mew=2.4,
                label="Session terminated")
    for th, c, nm in [(THETA1, "#38a169", r"$\theta_1$"), (THETA2, "#d69e2e", r"$\theta_2$"),
                      (THETA3, "#e53e3e", r"$\theta_3$")]:
        ax.axhline(th, color=c, ls="--", lw=0.9)
        ax.text(T_STEPS * STEP_S * 1.005, th, nm, color=c, va="center", fontsize=9)
    ax.set_title(kind); ax.set_ylim(0, 1)
    ax.legend(fontsize=7.5, loc="upper left")
for ax in axes[1]: ax.set_xlabel("Session time (s)")
for ax in axes[:, 0]: ax.set_ylabel("Risk score R(t)")
fig.suptitle("Closed-Loop Risk Trajectories per Threat Scenario", y=1.02)
fig.savefig(os.path.join(OUT_DIR, "fig3_risk_trajectories.png"),
            bbox_inches="tight"); plt.show(); plt.close(fig)

# ---- Figure 5: detection latency distribution -------------------------------
fig, ax = plt.subplots(figsize=(7.2, 4.4))
data, labels = [], []
for k in CLASSES[1:]:
    v = df[df.kind == k].detection_latency_s.dropna().values
    if len(v): data.append(v); labels.append(k.replace(" ", "\n"))
bp = ax.boxplot(data, labels=labels, patch_artist=True, showmeans=True)
for patch in bp["boxes"]: patch.set_facecolor("#bee3f8")
ax.set_ylabel("Detection latency (s)")
ax.set_title("Time from Attack Onset to High-Risk Escalation (θ₂ crossing)")
fig.savefig(os.path.join(OUT_DIR, "fig5_detection_latency.png")); plt.show(); plt.close(fig)

# ---- Figure 6: tier occupancy & security-performance trade-off --------------
fig, (axL, axR) = plt.subplots(1, 2, figsize=(11, 4.4))
kinds = ["Benign"] + CLASSES[1:]
occ_mat = np.array([[df[df.kind == k][f"occ_{c}"].mean()
                     for c in ["low", "med", "high", "crit"]] for k in kinds])
bottom = np.zeros(len(kinds))
colors = ["#38a169", "#d69e2e", "#dd6b20", "#e53e3e"]
for i, (tier, col) in enumerate(zip(TIER_NAMES, colors)):
    axL.bar([k.replace(" ", "\n") for k in kinds], occ_mat[:, i],
            bottom=bottom, color=col, label=tier)
    bottom += occ_mat[:, i]
axL.set_ylabel("Fraction of session time"); axL.set_ylim(0, 1)
axL.set_title("Risk-Tier Occupancy per Session Type")
axL.legend(fontsize=8, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.42))
enc = [df[df.kind == k].added_enc_ms_per_frame.mean() for k in kinds]
axR.bar([k.replace(" ", "\n") for k in kinds], enc, color="#2b6cb0")
for i, v in enumerate(enc): axR.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
axR.set_ylabel("Mean added encryption latency (ms/frame)")
axR.set_title("Security-Performance Trade-off (adaptive tiers)")
fig.savefig(os.path.join(OUT_DIR, "fig6_tier_occupancy_tradeoff.png"),
            bbox_inches="tight"); plt.show(); plt.close(fig)

# ---------------------------------------------------------------------------
# 5. BUNDLE OUTPUTS INTO A ZIP (auto-download in Colab)
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("Bundling outputs")
print("=" * 70)
zip_path = os.path.join(os.path.dirname(OUT_DIR), "abzt_validation_outputs.zip")
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for fn in sorted(os.listdir(OUT_DIR)):
        z.write(os.path.join(OUT_DIR, fn), arcname=fn)
        print(f"  + {fn}")
print(f"\n[done] ZIP archive -> {zip_path}")

if IN_COLAB:
    from google.colab import files
    files.download(zip_path)

print("\nAll experiments complete. Figures and tables are ready for the")
print("manuscript's experimental validation section.")

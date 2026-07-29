#!/usr/bin/env python3
"""
Stage-6 inference — from hand-labelled chips to a per-segment obstruction fraction.

Two questions are asked of every corridor chip, in this order, because the second
is only meaningful where the first is answered yes:

    1. Is the channel observable from above at all?
    2. If it is, is it clear or obstructed?

Question 1 is not a nuisance filter, it is a result. A drain that is culverted,
slabbed over, roofed, or under canopy cannot be assessed from overhead imagery at
any resolution, and the share of the network in that state is the ceiling on the
entire approach. It is reported first and separately.

Three predictors are fitted for each question and always reported together,
because a single accuracy figure here would be uninterpretable:

    majority     predict the commonest class. The floor.
    photometric  sixteen interpretable statistics of the channel band against
                 its own banks — contrast, greenness, texture, patchiness. No
                 learned representation. This is the honest baseline: if a linear
                 model on hand-built features matches the network, the network
                 has not earned its place.
    encoder      512-d global-average-pooled features from the Stage-2 production
                 ResUNet's ResNet-34 encoder (resunet_production_5site.pt),
                 frozen, with a logistic head. The encoder was fitted on this
                 exact imagery, so its features are domain-matched, but it was
                 fitted to find BUILDINGS — whether that transfers to refuse in a
                 channel is an open question this measures rather than assumes.

Everything is cross-validated with segments held out whole. Chips cut 20 m apart
on one drain share illumination, material and often the same refuse; splitting
them at random would measure memorisation, which is the trap Stage 2 documented
for tiles inside a single window.

Every score is printed beside the test-retest label-noise floor from scripts/32.
A model at the floor is not a good model, it is a model that has run out of
signal to learn from.

Inputs : accra_flood/middleodaw/channel_labels.csv       (scripts/32)
         accra_flood/middleodaw/corridors/stations.csv   (scripts/31)
         accra_flood/middleodaw/tiles/_run/resunet_production_5site.pt
Outputs: accra_flood/output/drain_obstruction.csv        per-segment, for scripts/23
         accra_flood/output/channel_model.json           scores and provenance

Run via:
    source scripts/_env.sh && .venv/bin/python scripts/33_channel_model.py
"""
import os, sys, csv, json, math, argparse, importlib.util
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
AOI = os.path.join(ROOT, "accra_flood", "middleodaw")
COR = os.path.join(AOI, "corridors")
CHIPS = os.path.join(COR, "chips")
STATIONS = os.path.join(COR, "stations.csv")
LABELS = os.path.join(AOI, "channel_labels.csv")
CKPT = os.path.join(AOI, "tiles", "_run", "resunet_production_5site.pt")
OUTDIR = os.path.join(ROOT, "accra_flood", "output")
OUTCSV = os.path.join(OUTDIR, "drain_obstruction.csv")
OUTJSON = os.path.join(OUTDIR, "channel_model.json")
FLOOR = os.path.join(OUTDIR, "channel_label_floor.json")

CHIP_ACROSS = 6.0        # m, must match scripts/31
CHIP_ALONG = 10.0
ENC_W, ENC_H = 320, 192  # encoder input, 10:6 as the chip — ~3.1 cm effective
FOLDS = 5
SEED = 20260729

# Severity weights turning an ordinal chip label into an areal obstruction. For a
# rectangular section — 59% of the assessed network, and 97% with the
# rectangular-elliptical ones — blocking a given fraction of the width to full
# depth removes the same flow area as filling that fraction of the depth, so the
# planform share read off the imagery maps to scripts/23's `fill` almost exactly
# in area. The two differ in wetted perimeter, and more importantly the imagery
# sees the channel SURFACE: refuse bridging a clear void overstates the blockage,
# silt beneath standing water understates it. Neither bias is measurable here.
SEVERITY = {"c": 0.0, "p": 0.5, "x": 1.0}


# --------------------------------------------------------------------------
# Photometric features
# --------------------------------------------------------------------------
FEATNAMES = [
    "ch_value", "ch_contrast", "ch_patchiness", "exg_mean", "exg_p90", "exg_frac",
    "sat_mean", "sat_std", "grad_mean", "grad_ratio", "bright_frac", "dark_frac",
    "trough_depth", "trough_sharp", "colour_var", "entropy",
]


def photometric(path, width_m):
    """Sixteen statistics of the channel band, referenced to its own banks.

    Every quantity is a contrast against the same chip's surroundings rather than
    an absolute level, because the four scenes were flown in different months at
    different sun angles and an absolute brightness feature would separate the
    communities rather than the channels.
    """
    a = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    H, W, _ = a.shape
    y = (np.arange(H) / max(H - 1, 1) - 0.5) * CHIP_ACROSS
    half = max(width_m / 2 if np.isfinite(width_m) else 0.25, 0.20)
    ch = np.abs(y) <= half
    far = np.abs(y) >= 2.0
    if ch.sum() < 2 or far.sum() < 2:
        ch = np.abs(y) <= 0.5
        far = np.abs(y) >= 1.8
    v = a.mean(axis=2)
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    exg = 2 * G - R - B
    mx = a.max(axis=2); mn = a.min(axis=2)
    sat = (mx - mn) / np.maximum(mx, 1e-6)
    gy, gx = np.gradient(v)
    grad = np.hypot(gx, gy)

    cv, fv = v[ch], v[far]
    prof = v.mean(axis=1)
    z = (prof - prof.mean()) / max(prof.std(), 1e-6)
    mid = np.abs(y) <= 0.35
    flank = (np.abs(y) >= 0.8) & (np.abs(y) <= 1.8)
    rowmean = v[ch].mean(axis=1) if ch.sum() else np.zeros(1)

    h, _ = np.histogram(cv, bins=16, range=(0, 1))
    p = h / max(h.sum(), 1)
    ent = float(-(p[p > 0] * np.log2(p[p > 0])).sum())

    return np.array([
        float(cv.mean()),
        float(fv.mean() - cv.mean()),
        float(rowmean.std()) if rowmean.size > 1 else 0.0,
        float(exg[ch].mean()),
        float(np.percentile(exg[ch], 90)),
        float((exg[ch] > 0.06).mean()),
        float(sat[ch].mean()),
        float(sat[ch].std()),
        float(grad[ch].mean()),
        float(grad[ch].mean() / max(grad[far].mean(), 1e-6)),
        float((cv > fv.mean() + 0.15).mean()),
        float((cv < fv.mean() - 0.25).mean()),
        float(-z[mid].min()) if mid.any() else 0.0,
        float(z[flank].mean() - z[mid].min()) if (flank.any() and mid.any()) else 0.0,
        float(a.std(axis=2)[ch].mean()),
        ent,
    ], dtype=np.float64)


# --------------------------------------------------------------------------
# Encoder features
# --------------------------------------------------------------------------
def encoder_features(paths, batch=32):
    """Frozen 512-d bottleneck features from the Stage-2 production checkpoint."""
    import torch
    spec = importlib.util.spec_from_file_location("seg", os.path.join(HERE, "09_train_unet_v3.py"))
    seg = importlib.util.module_from_spec(spec); spec.loader.exec_module(seg)
    model = seg.ResUNet()
    model.load_state_dict(torch.load(CKPT, map_location="cpu"))
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(paths), batch):
            ims = []
            for p in paths[i:i + batch]:
                im = Image.open(p).convert("RGB").resize((ENC_W, ENC_H), Image.LANCZOS)
                ims.append(np.asarray(im, dtype=np.float32) / 255.0)  # as scripts/28
            x = torch.from_numpy(np.stack(ims)).permute(0, 3, 1, 2)
            f = model.l4(model.l3(model.l2(model.l1(model.pool(model.stem(x))))))
            out.append(f.mean(dim=(2, 3)).numpy())
            print(f"    encoder {min(i+batch, len(paths))}/{len(paths)}", end="\r", flush=True)
    print(" " * 40, end="\r")
    return np.concatenate(out).astype(np.float64)


# --------------------------------------------------------------------------
# Logistic regression (numpy; the project does not carry scikit-learn)
# --------------------------------------------------------------------------
def fit_logistic(X, y, l2=1.0, iters=400):
    """L2-penalised binary logistic regression by Newton steps on standardised X."""
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = np.hstack([(X - mu) / sd, np.ones((len(X), 1))])
    w = np.zeros(Z.shape[1])
    pen = np.eye(Z.shape[1]) * l2
    pen[-1, -1] = 0.0                       # never penalise the intercept
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(Z @ w, -30, 30)))
        g = Z.T @ (p - y) + pen @ w
        s = np.clip(p * (1 - p), 1e-6, None)
        H = Z.T @ (Z * s[:, None]) + pen
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, g, rcond=None)[0]
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return {"w": w, "mu": mu, "sd": sd}


def predict_logistic(m, X):
    Z = np.hstack([(X - m["mu"]) / m["sd"], np.ones((len(X), 1))])
    return 1 / (1 + np.exp(-np.clip(Z @ m["w"], -30, 30)))


def pca(X, k):
    mu = X.mean(0)
    U, S, Vt = np.linalg.svd(X - mu, full_matrices=False)
    return {"mu": mu, "V": Vt[:k].T}


def apply_pca(p, X):
    return (X - p["mu"]) @ p["V"]


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------
def auc(y, s):
    o = np.argsort(s)
    r = np.empty(len(s), float); r[o] = np.arange(1, len(s) + 1)
    # average ranks over ties, or a constant predictor scores above 0.5
    for v in np.unique(s):
        m = s == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    n1, n0 = y.sum(), (1 - y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def grouped_folds(groups, y, k, seed=SEED):
    """K folds that never split a segment, balanced on the positive rate."""
    rng = np.random.default_rng(seed)
    uniq = np.array(sorted(set(groups)))
    rng.shuffle(uniq)
    rate = {g: y[groups == g].mean() for g in uniq}
    order = sorted(uniq, key=lambda g: -rate[g])
    assign = {}
    load = np.zeros(k)
    for i, g in enumerate(order):            # snake over folds, keeps rates close
        f = int(np.argmin(load))
        assign[g] = f
        load[f] += (groups == g).sum()
    return np.array([assign[g] for g in groups])


def evaluate(name, X, y, groups, floor=None, l2=1.0, do_pca=0):
    fold = grouped_folds(groups, y, FOLDS)
    pred = np.zeros(len(y))
    for f in range(FOLDS):
        tr, te = fold != f, fold == f
        if not te.any() or len(set(y[tr])) < 2:
            pred[te] = y[tr].mean() if tr.any() else 0.5
            continue
        Xtr, Xte = X[tr], X[te]
        if do_pca:
            p = pca(Xtr, min(do_pca, Xtr.shape[0] - 1, Xtr.shape[1]))
            Xtr, Xte = apply_pca(p, Xtr), apply_pca(p, Xte)
        m = fit_logistic(Xtr, y[tr], l2=l2)
        pred[te] = predict_logistic(m, Xte)
    hard = (pred >= 0.5).astype(float)
    acc = float((hard == y).mean())
    tpr = float(hard[y == 1].mean()) if (y == 1).any() else float("nan")
    tnr = float(1 - hard[y == 0].mean()) if (y == 0).any() else float("nan")
    bal = (tpr + tnr) / 2
    a = auc(y, pred)
    print(f"    {name:14s} acc {acc:.3f}   balanced {bal:.3f}   AUC {a:.3f}"
          f"   (sens {tpr:.2f} spec {tnr:.2f})")
    return {"model": name, "accuracy": acc, "balanced": bal, "auc": a,
            "sensitivity": tpr, "specificity": tnr, "n": int(len(y)),
            "positive_rate": float(y.mean())}


def task(title, X_photo, X_enc, y, groups, floor_txt):
    print(f"\n  {title}   n={len(y)}  positives {y.mean():.1%}  "
          f"segments {len(set(groups))}")
    maj = max(y.mean(), 1 - y.mean())
    print(f"    {'majority':14s} acc {maj:.3f}   balanced 0.500   AUC 0.500")
    res = [{"model": "majority", "accuracy": float(maj), "balanced": 0.5, "auc": 0.5,
            "n": int(len(y)), "positive_rate": float(y.mean())}]
    res.append(evaluate("photometric", X_photo, y, groups, l2=2.0))
    res.append(evaluate("encoder", X_enc, y, groups, l2=4.0, do_pca=24))
    res.append(evaluate("both", np.hstack([X_photo, apply_pca(pca(X_enc, 24), X_enc)]),
                        y, groups, l2=4.0))
    print(f"    {'label floor':14s} {floor_txt}")
    return res


# --------------------------------------------------------------------------
def diagnostics(Xp, Xe, y_lab, groups, gsd, sites):
    """Why is the obstruction task weak? Three competing explanations, tested.

    A single near-chance score is not yet a finding: it could be the resolution,
    the label quantity, or the class boundary rather than the task. Each is
    separable from the others with the data already in hand, and accepting the
    first explanation that came to mind is precisely the error this project made
    once before over Alogboshie's resampling.
    """
    print("\n" + "=" * 72)
    print("DIAGNOSTICS — is the weak obstruction score the task, or something fixable?")
    print("=" * 72)

    vis = y_lab != "n"
    yb = np.isin(y_lab, ["p", "x"]).astype(float)

    print("\n  (a) RESOLUTION. Nima is 5.2 cm and supplies over half the labels;")
    print("      Alogboshie is 2.0 cm. If refuse is legible at 2 cm and not at 5 cm,")
    print("      that is a sampling limit, not an impossibility.")
    fine = vis & (gsd <= 0.036)
    coarse = vis & (gsd > 0.036)
    for name, m in (("fine  <=3.6 cm", fine), ("coarse 5.2 cm", coarse)):
        if m.sum() < 30 or len(set(yb[m])) < 2:
            print(f"    {name}: only {m.sum()} chips, not scored")
            continue
        print(f"    {name}: n={m.sum()}, positives {yb[m].mean():.0%}, "
              f"{len(set(groups[m]))} segments")
        evaluate("  photometric", Xp[m], yb[m], groups[m], l2=2.0)
        evaluate("  encoder", Xe[m], yb[m], groups[m], l2=4.0, do_pca=16)

    print("\n  (b) CLASS BOUNDARY. `partial` is the class the annotator was least")
    print("      sure of. Dropping it asks whether the extremes are separable at all.")
    ext = np.isin(y_lab, ["c", "x"])
    if ext.sum() >= 30 and len(set(y_lab[ext])) > 1:
        ye = (y_lab[ext] == "x").astype(float)
        print(f"    clear vs choked: n={ext.sum()}, choked {ye.mean():.0%}, "
              f"{len(set(groups[ext]))} segments")
        evaluate("  photometric", Xp[ext], ye, groups[ext], l2=2.0)
    else:
        print(f"    only {ext.sum()} chips at the extremes, and choked is rare "
              f"({(y_lab == 'x').sum()} chips) — not scored")

    print("\n  (c) LABEL QUANTITY. If the score climbs with training-set size the")
    print("      answer is more annotation; if it is flat, more labels will not help.")
    rng = np.random.default_rng(SEED)
    segs = np.array(sorted(set(groups[vis])))
    for frac in (0.4, 0.6, 0.8, 1.0):
        aucs = []
        for rep in range(5):
            keep = set(rng.choice(segs, max(4, int(len(segs) * frac)), replace=False))
            m = vis & np.array([g in keep for g in groups])
            if m.sum() < 25 or len(set(yb[m])) < 2:
                continue
            fold = grouped_folds(groups[m], yb[m], min(FOLDS, len(set(groups[m]))))
            pred = np.zeros(int(m.sum()))
            Xm, ym, gm = Xp[m], yb[m], groups[m]
            for f in range(fold.max() + 1):
                tr, te = fold != f, fold == f
                if not te.any() or len(set(ym[tr])) < 2:
                    continue
                pred[te] = predict_logistic(fit_logistic(Xm[tr], ym[tr], l2=2.0), Xm[te])
            aucs.append(auc(ym, pred))
        if aucs:
            print(f"    {frac:.0%} of segments  ({int(len(segs)*frac):3d})  "
                  f"AUC {np.mean(aucs):.3f} +/- {np.std(aucs):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-encoder", action="store_true",
                    help="skip the ResUNet features (photometric baseline only)")
    ap.add_argument("--diagnostics", action="store_true",
                    help="probe why the obstruction task scores as it does")
    a = ap.parse_args()

    if not os.path.exists(LABELS):
        sys.exit(f"no labels yet: {LABELS} (run scripts/32)")
    stations = {r["chip"]: r for r in csv.DictReader(open(STATIONS)) if r["ok"] == "True"}
    lab = [r for r in csv.DictReader(open(LABELS)) if r["pass"] == "1"]
    lab = [r for r in lab if r["chip"] in stations
           and os.path.exists(os.path.join(CHIPS, r["chip"]))]
    print(f"{len(lab)} labelled chips on {len({r['osm_id'] for r in lab})} segments")

    floor = json.load(open(FLOOR)) if os.path.exists(FLOOR) else None

    paths = [os.path.join(CHIPS, r["chip"]) for r in lab]
    widths = np.array([float(stations[r["chip"]]["width_m"]) for r in lab])
    groups = np.array([r["osm_id"] for r in lab])
    y_lab = np.array([r["label"] for r in lab])

    print("computing photometric features ...")
    Xp = np.vstack([photometric(p, w) for p, w in zip(paths, widths)])
    if a.no_encoder:
        Xe = Xp.copy()
    else:
        print("computing encoder features ...")
        Xe = encoder_features(paths)

    floor_txt = "not yet measured — run scripts/32 agreement"
    if floor:
        floor_txt = (f"visible/not {floor['visible_agreement']:.3f}, "
                     f"clear-vs-obstructed {floor['binary_agreement']:.3f} "
                     f"(kappa {floor['binary_kappa']:.3f})")

    results = {}
    results["observable"] = task(
        "TASK 1  channel observable from above",
        Xp, Xe, (y_lab != "n").astype(float), groups, floor_txt)

    vis = y_lab != "n"
    results["obstructed"] = task(
        "TASK 2  obstructed vs clear, among observable chips",
        Xp[vis], Xe[vis], np.isin(y_lab[vis], ["p", "x"]).astype(float),
        groups[vis], floor_txt)

    if a.diagnostics:
        gsd = np.array([float(stations[r["chip"]]["gsd_m"]) for r in lab])
        sites = np.array([r["site"] for r in lab])
        diagnostics(Xp, Xe, y_lab, groups, gsd, sites)

    # ---- fit on everything and score the whole corridor set -----------------
    print("\nfitting final models on all labels and scoring every chip ...")
    allrows = [r for r in csv.DictReader(open(STATIONS))
               if r["ok"] == "True" and os.path.exists(os.path.join(CHIPS, r["chip"]))]
    allpaths = [os.path.join(CHIPS, r["chip"]) for r in allrows]
    allw = np.array([float(r["width_m"]) for r in allrows])
    Ap = np.vstack([photometric(p, w) for p, w in zip(allpaths, allw)])
    Ae = Ap.copy() if a.no_encoder else encoder_features(allpaths)

    def fitted(Xl, Xa, yv, l2, k=24):
        if k and Xl.shape[1] > k:
            p = pca(Xl, k)
            Xl, Xa = apply_pca(p, Xl), apply_pca(p, Xa)
        return predict_logistic(fit_logistic(Xl, yv, l2=l2), Xa)

    best_obs = max(results["observable"][1:], key=lambda r: r["balanced"])["model"]
    best_blk = max(results["obstructed"][1:], key=lambda r: r["balanced"])["model"]
    print(f"  observability model: {best_obs};  obstruction model: {best_blk}")

    def feats(which, lab_set=True):
        if which == "photometric":
            return (Xp, Ap, 2.0, 0)
        if which == "encoder":
            return (Xe, Ae, 4.0, 24)
        P = pca(Xe, 24)
        return (np.hstack([Xp, apply_pca(P, Xe)]),
                np.hstack([Ap, apply_pca(P, Ae)]), 4.0, 0)

    Xl, Xa, l2, k = feats(best_obs)
    p_vis = fitted(Xl, Xa, (y_lab != "n").astype(float), l2, k)
    Xl, Xa, l2, k = feats(best_blk)
    p_blk = fitted(Xl[vis], Xa, np.isin(y_lab[vis], ["p", "x"]).astype(float), l2, k)

    # ---- aggregate to segments --------------------------------------------
    # HAND AND MODEL ARE KEPT IN SEPARATE COLUMNS AND NEVER MERGED. The model
    # discriminates obstructed from clear at AUC ~0.63 against a label ceiling of
    # 0.85; blending its guesses into the hand reads would produce a column that
    # reads like a measurement across the whole network and is not one. The hand
    # column is a real observation on a random sample of segments; the model
    # column is published so the claim can be checked, not so it can be used.
    lab_by_chip = {r["chip"]: r["label"] for r in lab}
    segs = {}
    for r, pv, pb in zip(allrows, p_vis, p_blk):
        s = segs.setdefault(r["osm_id"], {
            "site": r["site"], "n": 0,
            "h_vis": 0, "h_n": 0, "h_obs": [],
            "m_vis": 0.0, "m_obs": [],
            "covered": r["covered"] == "True",
            "width_m": float(r["width_m"]), "depth_m": float(r["depth_m"]),
            "length_m": float(r["length_m"])})
        s["n"] += 1
        s["m_vis"] += pv
        if pv >= 0.5:
            s["m_obs"].append(pb)
        hand = lab_by_chip.get(r["chip"])
        if hand is not None:
            s["h_n"] += 1
            s["h_vis"] += (hand != "n")
            if hand != "n":
                s["h_obs"].append(SEVERITY[hand])

    os.makedirs(OUTDIR, exist_ok=True)
    # `obstruction_hand` is a mean SEVERITY (clear 0, partial 0.5, choked 1) over
    # the chips a person could read. The model emits a PROBABILITY of the binary
    # obstructed class, which is a different quantity on a coincidentally similar
    # scale, so it keeps a different name rather than inviting the comparison.
    cols = ["osm_id", "site", "n_chips", "covered", "width_m", "depth_m", "length_m",
            "n_hand", "n_hand_visible", "observable_hand", "obstruction_hand",
            "observable_model", "p_obstructed_model"]
    with open(OUTCSV, "w", newline="") as f:
        w = csv.writer(f); w.writerow(cols)
        for oid, s in sorted(segs.items()):
            hf = f"{np.mean(s['h_obs']):.4f}" if s["h_obs"] else ""
            mf = f"{np.mean(s['m_obs']):.4f}" if s["m_obs"] else ""
            w.writerow([oid, s["site"], s["n"], s["covered"], s["width_m"],
                        s["depth_m"], f"{s['length_m']:.1f}", s["h_n"], s["h_vis"],
                        f"{s['h_vis']/s['h_n']:.4f}" if s["h_n"] else "", hf,
                        f"{s['m_vis']/s['n']:.4f}", mf])

    L = np.array([s["length_m"] for s in segs.values()])
    hand_segs = {k: s for k, s in segs.items() if s["h_n"]}
    hl = np.array([s["length_m"] for s in hand_segs.values()])
    hv = np.array([s["h_vis"] / s["h_n"] for s in hand_segs.values()])
    ho = np.array([np.mean(s["h_obs"]) for s in hand_segs.values() if s["h_obs"]])

    print(f"\n--- HAND OBSERVATION (the measurement) ---")
    print(f"  random sample               {len(hand_segs)} of {len(segs)} assessed "
          f"segments, {hl.sum()/1000:.1f} of {L.sum()/1000:.1f} km")
    print(f"  chips read                  {sum(s['h_n'] for s in hand_segs.values())}")
    print(f"  channel observable          {np.average(hv, weights=hl):.1%} of sampled "
          f"length ({sum(s['h_vis'] for s in hand_segs.values())} of "
          f"{sum(s['h_n'] for s in hand_segs.values())} chips)")
    print(f"  segments with a reading     {len(ho)}")
    if len(ho):
        print(f"  obstruction fraction        median {np.median(ho):.2f}, "
              f"mean {ho.mean():.2f}, "
              + ", ".join(f"p{p} {np.percentile(ho, p):.2f}" for p in (10, 25, 75, 90)))
        se = ho.std(ddof=1) / math.sqrt(len(ho))
        print(f"                              95% CI on the mean "
              f"{ho.mean()-1.96*se:.2f} to {ho.mean()+1.96*se:.2f}")

    mo = np.array([np.mean(s["m_obs"]) for s in segs.values() if s["m_obs"]])
    print(f"\n--- MODEL EXTRAPOLATION (published for checking, NOT for use) ---")
    print(f"  segments scored             {len(mo)} of {len(segs)}")
    if len(mo):
        print(f"  P(obstructed), mean         {mo.mean():.2f} "
              f"(median {np.median(mo):.2f})")
        print(f"  hand rate on the sample     "
              f"{np.mean([v > 0 for v in ho]):.2f} of readable segments obstructed")
    print(f"  The obstruction model reaches AUC "
          f"{max(r['auc'] for r in results['obstructed']):.3f} against a label")
    print(f"  ceiling of {floor['binary_agreement']:.3f} raw agreement. It is not a "
          f"measurement instrument.")

    json.dump({"results": results, "label_floor": floor,
               "n_labelled": len(lab), "n_chips_scored": len(allrows),
               "chosen": {"observable": best_obs, "obstructed": best_blk},
               "severity_weights": SEVERITY,
               "hand": {"segments": len(hand_segs),
                        "km": float(hl.sum() / 1000),
                        "observable_fraction": float(np.average(hv, weights=hl)),
                        "obstruction_mean": float(ho.mean()) if len(ho) else None,
                        "obstruction_median": float(np.median(ho)) if len(ho) else None}},
              open(OUTJSON, "w"), indent=1)
    print(f"\nwrote {OUTCSV}\n      {OUTJSON}")


if __name__ == "__main__":
    main()

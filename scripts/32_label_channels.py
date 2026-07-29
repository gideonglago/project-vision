#!/usr/bin/env python3
"""
Stage-6 annotation — channel-state labels for the corridor chips.

There is no label source for refuse. Buildings had OSM and Google Open Buildings,
and scripts/12-13 exploited their disagreement to bound the label noise before a
single model was trained. Silt in a drain has no equivalent anywhere: no
gazetteer, no second remote-sensing product, no field inventory that is spatially
joinable to a segment. Every label used in this stage was produced by visual
interpretation of the chip alone. That is the weakest link in Stage 6 and it is
stated here rather than in a footnote.

Two consequences follow, and both are built into this script.

  * THE LABEL SET IS SAMPLED BY SEGMENT, NOT BY CHIP. Chips cut from one drain
    20 m apart share illumination, material, ground condition and often the same
    refuse. Splitting them at random across train and test would leak, exactly as
    tiles within a single 512 m window did in Stage 2. Segments are drawn first,
    stratified by community, and a segment's chips move together thereafter.

  * THE LABEL NOISE IS MEASURED, NOT ASSUMED. A random subset is re-presented
    blind in a different order and different company, and the two passes are
    compared. That test-retest agreement is the ceiling any model trained on
    these labels can be held to, and it is reported beside every score. Without
    it an accuracy figure here is uninterpretable — a mistake this project has
    already made twice.

Ordinal scheme, chosen so that the classes are separated by what is visible from
above rather than by what would be convenient hydraulically:

    c  clear        channel legible along the chip; invert, water or bare bed
                    visible; nothing occupying an appreciable share of the width
    p  partial      channel legible but refuse, sediment or rooted vegetation
                    occupies part of the width, or plugs part of the length
    x  choked       channel surface not legible for most of the chip: full-width
                    refuse, a closed vegetation mat, or sediment to the lip
    n  not visible  the channel cannot be assessed — roofed, culverted, slabbed
                    over, under canopy, in deep shadow, or not identifiable

`n` is not a failure of the annotator, it is the measurement. The share of the
network that resolves to `n` is the observability ceiling of the whole approach
and is reported as a primary result.

Subcommands:
    frame                       draw the labelling sample (segment-stratified)
    sheet   --batch N           render batch N as a contact sheet for inspection
    record  --batch N --labels  commit labels for a batch
    agreement                   test-retest agreement between pass 1 and pass 2
    status                      progress and class balance

Inputs : accra_flood/middleodaw/corridors/stations.csv    (scripts/31)
Outputs: accra_flood/middleodaw/channel_labels.csv        versioned, irreproducible
         accra_flood/middleodaw/corridors/_sheets/*.png   inspection sheets

Run via:
    source scripts/_env.sh && .venv/bin/python scripts/32_label_channels.py status
"""
import os, sys, csv, math, json, argparse, random
import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
AOI = os.path.join(ROOT, "accra_flood", "middleodaw")
COR = os.path.join(AOI, "corridors")
CHIPS = os.path.join(COR, "chips")
STATIONS = os.path.join(COR, "stations.csv")
FRAME = os.path.join(COR, "label_frame.csv")
SHEETS = os.path.join(COR, "_sheets")
LABELS = os.path.join(AOI, "channel_labels.csv")
FLOOR = os.path.join(ROOT, "accra_flood", "output", "channel_label_floor.json")

SEED = 20260729
N_SEGMENTS = 150        # segments drawn into the labelling frame
CHIPS_PER_SEG = 2       # spread across a segment's stations, not adjacent
BATCH = 15              # chips per contact sheet
# The chip is cut 6 m across so that a wide drain and both its banks always fit,
# but the outer metre on each side is street. Displaying only the central 4 m
# spends the sheet's fixed pixel budget on the channel instead, which matters:
# a Nima chip is 192x115 native and every factor lost to layout is detail the
# annotator does not get back.
DISP_ACROSS = 4.0
DISP_W, DISP_H = 640, 256
COLS = 3
CLASSES = {"c": "clear", "p": "partial", "x": "choked", "n": "not_visible"}


def load_stations():
    rows = [r for r in csv.DictReader(open(STATIONS)) if r["ok"] == "True"]
    return [r for r in rows if os.path.exists(os.path.join(CHIPS, r["chip"]))]


def load_labels():
    if not os.path.exists(LABELS):
        return []
    return list(csv.DictReader(open(LABELS)))


def save_labels(rows):
    cols = ["chip", "osm_id", "site", "batch", "pass", "label"]
    with open(LABELS, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in sorted(rows, key=lambda r: (int(r["pass"]), int(r["batch"]), r["chip"])):
            w.writerow({k: r[k] for k in cols})


# --------------------------------------------------------------------------
def cmd_frame(a):
    """Draw the labelling sample: segments first, then chips within them.

    Stratification is by community and proportional to how many assessed
    segments each contributes, so the frame inherits the network's own
    composition rather than over-weighting the site that happens to be easiest
    to read.
    """
    sts = load_stations()
    by_seg = {}
    for s in sts:
        by_seg.setdefault((s["site"], s["osm_id"]), []).append(s)
    sites = sorted({k[0] for k in by_seg})
    rng = random.Random(SEED)
    frame = []
    for site in sites:
        segs = sorted([k for k in by_seg if k[0] == site])
        n = max(1, round(N_SEGMENTS * len(segs) / len(by_seg)))
        pick = rng.sample(segs, min(n, len(segs)))
        for key in pick:
            group = sorted(by_seg[key], key=lambda r: int(r["station"]))
            if len(group) <= CHIPS_PER_SEG:
                take = group
            else:                       # spread over the segment, not consecutive
                idx = np.linspace(0, len(group) - 1, CHIPS_PER_SEG).round().astype(int)
                take = [group[i] for i in sorted(set(idx))]
            frame.extend(take)
    rng.shuffle(frame)                  # batches mix sites, so no batch is one place
    with open(FRAME, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["order", "batch", "chip", "osm_id", "site", "width_m", "depth_m",
                    "covered", "gsd_m"])
        for i, s in enumerate(frame):
            w.writerow([i, i // BATCH, s["chip"], s["osm_id"], s["site"],
                        s["width_m"], s["depth_m"], s["covered"], s["gsd_m"]])
    nseg = len({(r['site'], r['osm_id']) for r in frame})
    print(f"labelling frame: {len(frame)} chips on {nseg} segments, "
          f"{math.ceil(len(frame)/BATCH)} batches of {BATCH}")
    for site in sites:
        ss = [r for r in frame if r["site"] == site]
        print(f"  {site:12s} {len(ss):4d} chips  {len({r['osm_id'] for r in ss}):3d} segments")
    print(f"wrote {FRAME}")


def _render(rows, path, title, guides=True):
    cols = COLS
    rn = math.ceil(len(rows) / cols)
    LAB = 26
    sheet = Image.new("RGB", (cols * DISP_W, rn * (DISP_H + LAB) + LAB), (16, 16, 16))
    d = ImageDraw.Draw(sheet)
    d.text((6, 8), title, fill=(240, 240, 240))
    for j, r in enumerate(rows):
        im = Image.open(os.path.join(CHIPS, r["chip"])).convert("RGB")
        keep = int(round(im.height * DISP_ACROSS / 6.0))
        top = (im.height - keep) // 2
        im = im.crop((0, top, im.width, top + keep)).resize((DISP_W, DISP_H), Image.LANCZOS)
        cx, cy = (j % cols) * DISP_W, (j // cols) * (DISP_H + LAB) + LAB
        sheet.paste(im, (cx, cy + LAB))
        if guides:
            # the surveyed channel walls, drawn short so they mark the width
            # without masking the channel they are meant to locate
            wpx = max(2.0, float(r["width_m"]) / DISP_ACROSS * DISP_H)
            for s in (-1, 1):
                y = cy + LAB + DISP_H / 2 + s * wpx / 2
                for x in (cx + 2, cx + DISP_W - 26):
                    d.line([x, y, x + 24, y], fill=(70, 220, 255), width=1)
        # The surveyed covered/culvert tag is NOT shown. It is the only field
        # variable that predicts observability, so putting it in front of the
        # annotator turns the observability result into a restatement of the tag.
        # The completed pass of 2026-07-29 was run with the tag visible, before
        # this was noticed; the observability figures it produced are therefore
        # not independent of the survey, and are reported as such.
        d.text((cx + 5, cy + 6),
               f"{j:2d}   w={float(r['width_m']):.2f}m d={float(r['depth_m']):.2f}m"
               f"   {float(r['gsd_m'])*100:.1f}cm",
               fill=(235, 235, 235))
        d.rectangle([cx, cy, cx + DISP_W - 1, cy + LAB + DISP_H - 1], outline=(80, 80, 80))
    sheet.save(path)
    return path


def cmd_sheet(a):
    os.makedirs(SHEETS, exist_ok=True)
    frame = list(csv.DictReader(open(FRAME)))
    if a.pass_ == 2:
        # Blind re-presentation: a different random subset order and different
        # batch company, so the second reading is not a recall of the first.
        done = {r["chip"] for r in load_labels() if r["pass"] == "1"}
        pool = [r for r in frame if r["chip"] in done]
        random.Random(SEED + 977).shuffle(pool)
        pool = pool[:a.n_retest]
        rows = pool[a.batch * BATCH:(a.batch + 1) * BATCH]
        title = f"pass 2 (blind re-read)  batch {a.batch}"
        name = f"p2_batch{a.batch:02d}.png"
    else:
        rows = [r for r in frame if int(r["batch"]) == a.batch]
        title = f"pass 1  batch {a.batch}"
        name = f"p1_batch{a.batch:02d}.png"
    if not rows:
        print("no chips in this batch"); return
    p = _render(rows, os.path.join(SHEETS, name), title + f"   ({len(rows)} chips)")
    print(f"{len(rows)} chips -> {p}")
    for j, r in enumerate(rows):
        print(f"  {j:2d}  {r['chip']}")


def cmd_record(a):
    frame = list(csv.DictReader(open(FRAME)))
    if a.pass_ == 2:
        done = {r["chip"] for r in load_labels() if r["pass"] == "1"}
        pool = [r for r in frame if r["chip"] in done]
        random.Random(SEED + 977).shuffle(pool)
        pool = pool[:a.n_retest]
        rows = pool[a.batch * BATCH:(a.batch + 1) * BATCH]
    else:
        rows = [r for r in frame if int(r["batch"]) == a.batch]
    spec = a.labels.replace(",", " ").split()
    if len(spec) == 1 and len(spec[0]) == len(rows):
        spec = list(spec[0])            # compact form: "cpxncc..."
    if len(spec) != len(rows):
        sys.exit(f"got {len(spec)} labels for {len(rows)} chips")
    bad = [s for s in spec if s not in CLASSES]
    if bad:
        sys.exit(f"unknown class codes: {sorted(set(bad))}; expected {sorted(CLASSES)}")
    existing = [r for r in load_labels()
                if not (int(r["pass"]) == a.pass_ and int(r["batch"]) == a.batch)]
    for r, s in zip(rows, spec):
        existing.append({"chip": r["chip"], "osm_id": r["osm_id"], "site": r["site"],
                         "batch": str(a.batch), "pass": str(a.pass_), "label": s})
    save_labels(existing)
    n = {c: spec.count(c) for c in CLASSES}
    print(f"pass {a.pass_} batch {a.batch}: {len(spec)} labels  " +
          "  ".join(f"{CLASSES[c]}={n[c]}" for c in CLASSES))
    print(f"total labelled: {len({r['chip'] for r in existing if r['pass']=='1'})} (pass 1)")


def cmd_agreement(a):
    """Test-retest agreement — the ceiling for anything trained on these labels."""
    rows = load_labels()
    p1 = {r["chip"]: r["label"] for r in rows if r["pass"] == "1"}
    p2 = {r["chip"]: r["label"] for r in rows if r["pass"] == "2"}
    both = sorted(set(p1) & set(p2))
    if not both:
        print("no chip has been read twice yet"); return
    a1 = [p1[c] for c in both]; a2 = [p2[c] for c in both]
    order = ["c", "p", "x", "n"]
    print(f"test-retest over {len(both)} chips read twice\n")
    print("            " + "".join(f"{CLASSES[c][:9]:>10s}" for c in order) + "     pass1")
    for i in order:
        row = [sum(1 for u, v in zip(a1, a2) if u == i and v == j) for j in order]
        print(f"  {CLASSES[i]:10s}" + "".join(f"{v:10d}" for v in row) + f"{sum(row):10d}")
    print("  " + "-" * 54)
    print(f"  {'pass2':10s}" + "".join(f"{a2.count(j):10d}" for j in order))

    agree = np.mean([u == v for u, v in zip(a1, a2)])
    pe = sum((a1.count(c) / len(a1)) * (a2.count(c) / len(a2)) for c in order)
    kappa = (agree - pe) / (1 - pe) if pe < 1 else float("nan")
    print(f"\n  raw agreement, 4 classes          {agree:.3f}")
    print(f"  Cohen kappa                       {kappa:.3f}")

    # The quantity the stage actually reports is obstruction, so the binary
    # collapse is the number that bounds the deliverable.
    def binz(v):
        return None if v == "n" else ("obstructed" if v in ("p", "x") else "clear")
    b = [(binz(u), binz(v)) for u, v in zip(a1, a2)]
    bb = [(u, v) for u, v in b if u and v]
    if bb:
        ag = np.mean([u == v for u, v in bb])
        u1 = [u for u, _ in bb]; u2 = [v for _, v in bb]
        pe2 = sum((u1.count(c) / len(u1)) * (u2.count(c) / len(u2))
                  for c in ("clear", "obstructed"))
        k2 = (ag - pe2) / (1 - pe2) if pe2 < 1 else float("nan")
        print(f"\n  clear vs obstructed, on the {len(bb)} chips both passes found visible")
        print(f"  raw agreement                     {ag:.3f}")
        print(f"  Cohen kappa                       {k2:.3f}")
    nv = [(u == "n", v == "n") for u, v in zip(a1, a2)]
    vis_ag = float(np.mean([u == v for u, v in nv]))
    print(f"\n  visible/not-visible agreement     {vis_ag:.3f}")
    print("\n  This is a TEST-RETEST by one interpreter, not two independent ones.")
    print("  The second reading cannot be fully blind to the first, so these figures")
    print("  are an upper bound on label reliability and the true noise floor is worse.")

    os.makedirs(os.path.dirname(FLOOR), exist_ok=True)
    json.dump({"n_retested": len(both),
               "four_class_agreement": float(agree), "four_class_kappa": float(kappa),
               "binary_agreement": float(ag) if bb else None,
               "binary_kappa": float(k2) if bb else None,
               "binary_n": len(bb),
               "visible_agreement": vis_ag,
               "note": "intra-annotator test-retest; an upper bound on reliability"},
              open(FLOOR, "w"), indent=1)
    print(f"\n  wrote {FLOOR}")


def cmd_status(a):
    rows = load_labels()
    p1 = [r for r in rows if r["pass"] == "1"]
    p2 = [r for r in rows if r["pass"] == "2"]
    frame = list(csv.DictReader(open(FRAME))) if os.path.exists(FRAME) else []
    print(f"frame        {len(frame)} chips, {math.ceil(len(frame)/BATCH)} batches")
    print(f"pass 1       {len(p1)} chips  ({len({r['osm_id'] for r in p1})} segments)")
    print(f"pass 2       {len(p2)} chips")
    if p1:
        print("\nclass balance (pass 1)")
        for c, name in CLASSES.items():
            n = sum(1 for r in p1 if r["label"] == c)
            print(f"  {name:12s} {n:4d}  {n/len(p1):6.1%}")
        print("\nby community")
        for site in sorted({r["site"] for r in p1}):
            ss = [r for r in p1 if r["site"] == site]
            vis = sum(1 for r in ss if r["label"] != "n")
            obs = sum(1 for r in ss if r["label"] in ("p", "x"))
            print(f"  {site:12s} {len(ss):4d} chips  visible {vis/len(ss):5.1%}  "
                  f"obstructed (of visible) {obs/max(vis,1):5.1%}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("frame")
    for name in ("sheet", "record"):
        p = sub.add_parser(name)
        p.add_argument("--batch", type=int, required=True)
        p.add_argument("--pass", dest="pass_", type=int, default=1, choices=(1, 2))
        p.add_argument("--n-retest", type=int, default=100)
        if name == "record":
            p.add_argument("--labels", required=True,
                           help="one code per chip in sheet order, e.g. 'c p x n c ...' "
                                "or compact 'cpxnc...'")
    sub.add_parser("agreement")
    sub.add_parser("status")
    a = ap.parse_args()
    {"frame": cmd_frame, "sheet": cmd_sheet, "record": cmd_record,
     "agreement": cmd_agreement, "status": cmd_status}[a.cmd](a)


if __name__ == "__main__":
    main()

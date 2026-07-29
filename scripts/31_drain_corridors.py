#!/usr/bin/env python3
"""
Stage-6 corridor extraction — drain-aligned image chips at native resolution.

Stage 5 established that the surveyed drains are not undersized and that failure
is governed almost entirely by how much of the invert is occupied by silt and
refuse: 2.3% of the assessed network fails the reference storm when clean, 25.8%
at 75% siltation. That siltation fraction was swept, not observed. This stage
exists to replace it with a measurement, and this script is its first half —
getting the imagery in front of the channel.

Three decisions carry the weight:

  * CORRIDORS, NOT TILES. The survey (scripts/21) gives the centreline of every
    drain, so there is no reason to tile blindly and hope a drain falls inside.
    Each assessed segment is walked at a fixed along-track spacing and a chip is
    cut at every station, rotated so the channel runs left-to-right. The chip is
    therefore a canonical view of a fixed length of one drain, which is also the
    unit the obstruction fraction is later averaged over.

  * NATIVE GSD. The Stage-2 corpus was resampled to 5 cm because that is what the
    building model was trained at. A building is 10 m across; the median surveyed
    drain is 0.50 m, which is 10 px at 5 cm and 25 px at Alogboshie's native
    2.01 cm. Resampling to 5 cm here would discard most of the signal before the
    question is asked, so chips are cut at each scene's own resolution and the
    GSD is recorded per chip rather than normalised away.

  * WINDOWED REMOTE READS, GROUPED. The scenes are cloud-optimised and read via
    /vsicurl (scripts/24); nothing is bulk-downloaded. One remote read per station
    would pay the open cost thousands of times over, so stations are grouped into
    a coarse spatial grid and one window is fetched per occupied cell, cached on
    disk, and cut up locally. Re-runs cost no network traffic.

Coverage is bounded before the model is: a drain that is culverted, roofed over,
or under canopy is not observable from above at any resolution. Chips are emitted
for those stations regardless, flagged, and counted — the fraction of the network
that could be seen at all is a reported result of this stage, not a footnote.

Inputs : accra_flood/drains/accra_drains.json           (scripts/21)
         accra_flood/output/drain_capacity.csv          (scripts/23)
         accra_flood/middleodaw/scenes.json             (scripts/24)
Outputs: accra_flood/middleodaw/corridors/chips/*.png   drain-aligned chips
         accra_flood/middleodaw/corridors/stations.csv  chip manifest
         accra_flood/middleodaw/corridors/_cells/*.tif  cached fetch windows

Run via:
    source scripts/_env.sh && .venv/bin/python scripts/31_drain_corridors.py
    ... --site alogboshie --dry-run      # station/cell/byte budget, no network
"""
import os, sys, json, csv, math, argparse, subprocess, importlib.util
import concurrent.futures as futures
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
AOI = os.path.join(ROOT, "accra_flood", "middleodaw")
SCENES = os.path.join(AOI, "scenes.json")
DRAINS = os.path.join(ROOT, "accra_flood", "drains", "accra_drains.json")
CAPACITY = os.path.join(ROOT, "accra_flood", "output", "drain_capacity.csv")
OUT = os.path.join(AOI, "corridors")
CHIPS = os.path.join(OUT, "chips")
CELLS = os.path.join(OUT, "_cells")
MANIFEST = os.path.join(OUT, "stations.csv")
BIN = os.environ.get("BIN", "")

# Station geometry. 20 m spacing over a median 38 m segment gives two stations on
# a typical drain and proportionally more on the long ones, so a segment's
# obstruction fraction is an average over its length rather than a spot reading.
SPACING = 20.0          # m, along-track station spacing
MIN_STATIONS = 2        # even a very short segment gets two independent looks
MAX_STATIONS = 12       # and a 1 km trunk drain does not get 50
CHIP_ALONG = 10.0       # m, chip extent along the channel
CHIP_ACROSS = 6.0       # m, chip extent across it — the widest surveyed drain is
                        # 3.5 m, so this always frames both banks
CELL = 64.0             # m, fetch-window grid; one remote read per occupied cell
# Reject a chip with this much of it outside the flown footprint. The fill value
# is NOT the same across the four mosaics: Alajo pads with white, and gdalwarp
# pads with black wherever the requested window leaves the source raster
# altogether. Testing only for black passed 98% of the Alajo chips through as
# blank white images that no amount of downstream modelling would have flagged.
NODATA_FRAC = 0.35

# Remote-read tuning, as scripts/26.
os.environ.setdefault("VSI_CACHE", "TRUE")
os.environ.setdefault("VSI_CACHE_SIZE", "200000000")
os.environ.setdefault("GDAL_CACHEMAX", "1024")
os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "3")
os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "2")
os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
Image.MAX_IMAGE_PIXELS = None

_s23 = importlib.util.spec_from_file_location("s23", os.path.join(HERE, "23_drain_capacity.py"))
s23 = importlib.util.module_from_spec(_s23)
_s23.loader.exec_module(s23)
ll_to_utm30n = s23.ll_to_utm30n


def gdal(tool, *args, retries=4):
    """Run a GDAL utility, retrying on the intermittent remote-read abort.

    As scripts/26: `-of GTiff` must be passed explicitly wherever the output name
    is not a recognised extension, or gdalwarp aborts at driver selection before
    any network I/O and the failure reads exactly like throttling.
    """
    cmd = [os.path.join(BIN, tool), "-q"] + [str(a) for a in args]
    for attempt in range(1, retries + 1):
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == 0:
            return
        if attempt < retries:
            back = 10 * attempt
            tail = r.stderr.strip().splitlines()[-1][:120] if r.stderr.strip() else "no stderr"
            print(f"      {tool} failed ({attempt}/{retries}), waiting {back}s: {tail}", flush=True)
            subprocess.run(["sleep", str(back)])
    raise RuntimeError(f"{tool} failed after {retries} attempts:\n{r.stderr[-2000:]}")


# --------------------------------------------------------------------------
# Sampling frame
# --------------------------------------------------------------------------
FOOT_GSD = 4.0          # m, resolution at which the flown footprints are traced


def footprint(name, scene):
    """Boolean mask of where a scene actually holds imagery, not where its bbox is.

    The catalogue bbox is the mosaic's bounding rectangle, and for these flights
    that is a poor description of the flown area: Alajo's bbox spans 3.9 x 3.2 km
    around an irregular strip-shaped footprint covering well under half of it.
    Assigning drains by bbox therefore hands them to a scene that does not see
    them — and worse, Alajo's bbox overlaps Nima's, so drains that Nima images
    perfectly well were being claimed by Alajo and lost. One coarse read per
    scene settles it, and is cached.
    """
    cache = os.path.join(CELLS, f"_footprint_{name}.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        return z["mask"], tuple(z["te"])
    b = scene["bbox"]
    # ll_to_utm30n returns (x_array, y_array); the four bbox corners are projected
    # rather than the two diagonal ones, since a UTM rectangle is not a geographic
    # one and the difference is metres at this latitude.
    X, Y = ll_to_utm30n(np.array([b[0], b[2], b[0], b[2]]),
                        np.array([b[1], b[1], b[3], b[3]]))
    te = (float(X.min()), float(Y.min()), float(X.max()), float(Y.max()))
    tmp = os.path.join(CELLS, f"_footprint_{name}.tif")
    print(f"  tracing {name} footprint at {FOOT_GSD:.0f} m ...", flush=True)
    gdal("gdalwarp", "-overwrite", "-of", "GTiff", "-t_srs", "EPSG:32630",
         "-tr", FOOT_GSD, FOOT_GSD, "-te", *te, "-r", "average", "-ot", "Byte",
         "-co", "TILED=YES", "-co", "COMPRESS=DEFLATE", "/vsicurl/" + scene["url"], tmp)
    a = np.asarray(Image.open(tmp).convert("RGB"))
    mask = ~(((a == 0).all(axis=2)) | ((a > 250).all(axis=2)))
    os.remove(tmp)
    np.savez_compressed(cache, mask=mask, te=np.array(te))
    print(f"    {name}: {mask.mean():.1%} of the bbox is flown "
          f"({mask.sum() * FOOT_GSD**2 / 1e6:.2f} km2)")
    return mask, te


def covers(mask, te, x, y):
    """Fraction of a way's vertices that fall on flown imagery."""
    c = ((x - te[0]) / FOOT_GSD).astype(int)
    r = ((te[3] - y) / FOOT_GSD).astype(int)
    ok = (c >= 0) & (c < mask.shape[1]) & (r >= 0) & (r < mask.shape[0])
    if not ok.any():
        return 0.0
    hit = np.zeros(len(x), bool)
    hit[ok] = mask[r[ok], c[ok]]
    return float(hit.mean())


def assign_scene(x, y, scenes, masks):
    """Finest-resolution scene that actually images most of the way."""
    best = None
    for name, s in scenes.items():
        f = covers(masks[name][0], masks[name][1], x, y)
        if f <= 0.5:
            continue
        key = (-s["gsd_m"], f)          # prefer resolution, then coverage
        if best is None or key > best[0]:
            best = (key, name)
    return best[1] if best else None


def stations(scenes, sites=None, assessed_only=True):
    """Walk every assessed centreline and emit stations with a local bearing.

    The bearing is taken from the polyline edge the station sits on, which is
    what the chip is rotated by. Stations are placed at the centres of equal
    sub-intervals so no station lands exactly on a vertex, where the bearing is
    discontinuous.
    """
    cap = {r["osm_id"]: r for r in csv.DictReader(open(CAPACITY))}
    ways = json.load(open(DRAINS))["elements"]
    masks = {n: footprint(n, s) for n, s in scenes.items()}
    out = []
    unflown = []
    for w in ways:
        r = cap.get(str(w["id"]))
        g = w.get("geometry") or []
        if len(g) < 2:
            continue
        if assessed_only and (r is None or r["plausible"] != "True"):
            continue
        lon = np.array([p["lon"] for p in g])
        lat = np.array([p["lat"] for p in g])
        x, y = ll_to_utm30n(lon, lat)
        site = assign_scene(x, y, scenes, masks)
        if site is None:
            unflown.append((w["id"], float(r["length_m"]) if r else 0.0))
            continue
        if sites and site not in sites:
            continue
        seg = np.hypot(np.diff(x), np.diff(y))
        L = float(seg.sum())
        if L < 1.0:
            continue
        n = int(np.clip(round(L / SPACING), MIN_STATIONS, MAX_STATIONS))
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        t = w.get("tags", {})
        for k in range(n):
            d = (k + 0.5) / n * L
            i = int(np.clip(np.searchsorted(cum, d) - 1, 0, len(seg) - 1))
            u = (d - cum[i]) / max(seg[i], 1e-9)
            px = x[i] + u * (x[i + 1] - x[i])
            py = y[i] + u * (y[i + 1] - y[i])
            bearing = math.atan2(y[i + 1] - y[i], x[i + 1] - x[i])
            out.append({
                "chip": f"{site}_{w['id']}_{k:02d}.png",
                "osm_id": w["id"], "site": site, "station": k, "n_stations": n,
                "x": px, "y": py, "bearing": bearing,
                "length_m": L,
                "width_m": float(t.get("width", "nan") or "nan"),
                "depth_m": float(t.get("depth", "nan") or "nan"),
                "covered": (t.get("drain:profile_covered", "") == "yes"
                            or t.get("tunnel", "") == "culvert"
                            or t.get("covered", "") == "yes"),
                "material": t.get("drain:material", ""),
                "smoothness": t.get("drain:material_smoothness", ""),
                "gsd_m": scenes[site]["gsd_m"],
            })
    if unflown:
        print(f"  {len(unflown)} assessed ways ({sum(l for _, l in unflown)/1000:.2f} km) "
              f"are not imaged by any scene — no overhead observation is possible "
              f"for them at all")
    with open(os.path.join(OUT, "unflown_segments.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["osm_id", "length_m"])
        w.writerows(unflown)
    return out


# --------------------------------------------------------------------------
# Fetch and cut
# --------------------------------------------------------------------------
def cell_key(st):
    return (st["site"], int(math.floor(st["x"] / CELL)), int(math.floor(st["y"] / CELL)))


def cell_path(key):
    return os.path.join(CELLS, f"{key[0]}_{key[1]}_{key[2]}.tif")


SIDE = math.hypot(CHIP_ALONG, CHIP_ACROSS) + 1.0   # square that holds any rotation


def cell_extent(group):
    """Tight window around the stations a cell actually serves.

    Fetching the whole 64 m cell would pull four times the pixels for the mean
    of four stations strung along one drain. The bound is the stations' own
    extent grown by half the rotation square, which is by construction all the
    cut() below can reach.
    """
    xs = [s["x"] for s in group]; ys = [s["y"] for s in group]
    h = SIDE / 2 + 1.0
    return (min(xs) - h, min(ys) - h, max(xs) + h, max(ys) + h)


def georef(path):
    """(x0, y1, gsd) of a fetched window, read back rather than assumed.

    gdalwarp rounds the raster size to whole pixels, so the realised extent can
    differ from the requested `-te` by a fraction of a pixel. At 2 cm that is
    negligible in metres and fatal in indices.
    """
    j = json.loads(subprocess.run([os.path.join(BIN, "gdalinfo"), "-json", path],
                                  capture_output=True, text=True, check=True).stdout)
    gt = j["geoTransform"]
    return gt[0], gt[3], abs(gt[1])


def fetch_cell(key, group, url, gsd):
    """One windowed remote read per occupied grid cell, cached on disk.

    Timing says the cost here is per-call, not per-byte: a 20 m window at 3.22 cm
    is barely a megabyte and still takes fifteen seconds, because every gdalwarp
    re-opens the remote COG and re-reads its directory before it fetches a single
    tile of pixels. The work is therefore latency-bound and parallelises almost
    linearly — see prefetch().
    """
    path = cell_path(key)
    if not os.path.exists(path):
        part = path + ".part"
        gdal("gdalwarp", "-overwrite", "-of", "GTiff", "-t_srs", "EPSG:32630",
             "-tr", gsd, gsd, "-te", *cell_extent(group), "-r", "near", "-ot", "Byte",
             "-co", "TILED=YES", "-co", "COMPRESS=DEFLATE", "/vsicurl/" + url, part)
        if not os.path.exists(part):
            raise RuntimeError(f"{key}: warp produced no output")
        os.replace(part, path)
    return (path,) + georef(path)


def prefetch(by_cell, scenes, jobs, limit=0):
    """Fetch the missing windows concurrently; cutting stays serial and local."""
    todo = [(k, g) for k, g in sorted(by_cell.items()) if not os.path.exists(cell_path(k))]
    if limit:
        todo = todo[:limit]
    if not todo:
        return 0
    print(f"fetching {len(todo)} windows with {jobs} concurrent readers ...", flush=True)
    done = [0]

    def one(item):
        key, group = item
        fetch_cell(key, group, scenes[key[0]]["url"], scenes[key[0]]["gsd_m"])
        done[0] += 1
        if done[0] % 25 == 0 or done[0] == len(todo):
            print(f"  {done[0]}/{len(todo)} windows", flush=True)

    with futures.ThreadPoolExecutor(max_workers=jobs) as ex:
        for f in futures.as_completed([ex.submit(one, t) for t in todo]):
            f.result()
    return len(todo)


def cut(st, arr, x0, y1, gsd):
    """Rotate a station's neighbourhood so the channel is horizontal, then crop.

    A square large enough to contain the rotated chip at any bearing is taken
    first, so the crop never reaches past the fetched window. Rotation is about
    the station itself: the drain centreline ends up along the chip's mid-row.
    """
    half = SIDE / 2
    c0 = int(round((st["x"] - half - x0) / gsd))
    r0 = int(round((y1 - (st["y"] + half)) / gsd))
    n = int(round(SIDE / gsd))
    if n > arr.shape[1] or n > arr.shape[0]:
        return None
    # gdalwarp rounds the realised raster to whole pixels, so the window can come
    # back a pixel or two short of the requested extent and the outermost station
    # falls just past the edge. Clamping displaces the chip centre by centimetres;
    # dropping the station would have quietly lost 1.5% of the corridor.
    c0 = int(np.clip(c0, 0, arr.shape[1] - n))
    r0 = int(np.clip(r0, 0, arr.shape[0] - n))
    sub = Image.fromarray(arr[r0:r0 + n, c0:c0 + n])
    # Image rows run south, so a feature at UTM bearing b displays at visual angle
    # b, and PIL rotates counter-clockwise: the channel is laid horizontal by
    # -b, not +b. The sign is worth stating because getting it backwards leaves
    # the drain at 2b, which still looks plausibly channel-like on a contact
    # sheet and quietly halves the useful area of every chip.
    sub = sub.rotate(-math.degrees(st["bearing"]), resample=Image.BICUBIC)
    aw = int(round(CHIP_ALONG / gsd)); ac = int(round(CHIP_ACROSS / gsd))
    cx, cy = n // 2, n // 2
    return sub.crop((cx - aw // 2, cy - ac // 2, cx - aw // 2 + aw, cy - ac // 2 + ac))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", action="append", default=None,
                    help="restrict to one scene (repeatable)")
    ap.add_argument("--dry-run", action="store_true",
                    help="report the station/cell/byte budget without fetching")
    ap.add_argument("--limit-cells", type=int, default=0,
                    help="stop after this many newly fetched cells")
    ap.add_argument("--jobs", type=int, default=8,
                    help="concurrent remote readers; the work is latency-bound")
    a = ap.parse_args()

    scenes = json.load(open(SCENES))["scenes"]
    os.makedirs(CHIPS, exist_ok=True); os.makedirs(CELLS, exist_ok=True)

    sts = stations(scenes, set(a.site) if a.site else None)
    segs = len({s["osm_id"] for s in sts})
    print(f"{len(sts)} stations on {segs} assessed segments")
    by_cell = {}
    for s in sts:
        by_cell.setdefault(cell_key(s), []).append(s)
    print(f"{len(by_cell)} fetch cells of {CELL:.0f} m")
    for name in sorted({s["site"] for s in sts}):
        ss = [s for s in sts if s["site"] == name]
        cc = [k for k in by_cell if k[0] == name]
        g = scenes[name]["gsd_m"]
        area = sum((lambda e: (e[2] - e[0]) * (e[3] - e[1]))(cell_extent(by_cell[k])) for k in cc)
        print(f"  {name:12s} {len(ss):5d} stations  {len({x['osm_id'] for x in ss}):4d} segments  "
              f"{len(cc):4d} cells  {g*100:.2f} cm  {area/1e4:5.1f} ha  "
              f"~{area / g**2 * 3 / 1e6:.0f} MB raw")
    if a.dry_run:
        return

    fetched = prefetch(by_cell, scenes, a.jobs, a.limit_cells)

    done = skipped = dark = 0
    rows = []
    for key, group in sorted(by_cell.items()):
        if not os.path.exists(cell_path(key)):
            skipped += len(group)       # not fetched this run; a later run will cut it
            continue
        path, x0, y1, gsd = fetch_cell(key, group, scenes[key[0]]["url"],
                                       scenes[key[0]]["gsd_m"])
        arr = np.asarray(Image.open(path).convert("RGB"))
        for st in group:
            im = cut(st, arr, x0, y1, gsd)
            if im is None:
                skipped += 1
                continue
            v = np.asarray(im)
            # A fill pixel is exactly saturated in all three bands. Real ground
            # almost never is: a deep shadow keeps some channel imbalance and a
            # blown-out roof clips in one or two bands before all three.
            blank = ((v == 0).all(axis=2) | (v == 255).all(axis=2))
            frac = float(blank.mean())
            if frac > NODATA_FRAC:
                dark += 1
                st["nodata_frac"] = frac
                st["ok"] = False
                p = os.path.join(CHIPS, st["chip"])
                if os.path.exists(p):       # from a run before the fill was known
                    os.remove(p)
            else:
                im.save(os.path.join(CHIPS, st["chip"]))
                st["nodata_frac"] = frac
                st["ok"] = True
                done += 1
            st["px_w"], st["px_h"] = im.size
            rows.append(st)

    cols = ["chip", "osm_id", "site", "station", "n_stations", "x", "y", "bearing",
            "length_m", "width_m", "depth_m", "covered", "material", "smoothness",
            "gsd_m", "px_w", "px_h", "nodata_frac", "ok"]
    write_header = not os.path.exists(MANIFEST)
    prior = {}
    if not write_header:
        prior = {r["chip"]: r for r in csv.DictReader(open(MANIFEST))}
    for r in rows:
        prior[r["chip"]] = {k: r[k] for k in cols}
    with open(MANIFEST, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for k in sorted(prior):
            w.writerow(prior[k])

    print(f"\n{done} chips written, {dark} rejected as outside the flown footprint, "
          f"{skipped} not cut this run")
    for name in sorted({r["site"] for r in rows}):
        ss = [r for r in rows if r["site"] == name]
        k = sum(1 for r in ss if r["ok"])
        print(f"  {name:12s} {k:5d}/{len(ss):5d} stations usable  ({k/len(ss):5.1%})")
    print(f"{fetched} cells fetched this run "
          f"({sum(os.path.exists(cell_path(k)) for k in by_cell)}/{len(by_cell)} now cached)")
    print(f"manifest: {MANIFEST}")


if __name__ == "__main__":
    main()

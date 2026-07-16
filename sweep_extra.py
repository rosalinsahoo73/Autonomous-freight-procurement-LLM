"""Additional robustness sweeps: commission beta, auction participation pi,
and market thickness (carrier count). Reports BARTER vs SPA optimality gaps."""
import json
import numpy as np
import simulation as S

def gaps_for(seeds, horizon=40, train=80, n_carriers=40):
    gb, gs, fb_, fs_ = [], [], [], []
    for s in seeds:
        out, _, _ = S.run_replication(s, horizon=horizon, train_days=train,
                                      n_carriers=n_carriers,
                                      variants=("FB", "SPA", "BARTER"))
        gb.append(out["BARTER"]["gap"]); gs.append(out["SPA"]["gap"])
        fb_.append(out["BARTER"]["fill"]); fs_.append(out["SPA"]["fill"])
    return [float(np.mean(gb)), float(np.std(gb)), float(np.mean(gs)),
            float(np.std(gs)), float(np.mean(fb_)), float(np.mean(fs_))]

seeds = list(range(12))
res = {"beta": {}, "pi": {}, "thickness": {}}

# --- commission sweep ---
for beta in (0.00, 0.05, 0.10, 0.15):
    keep = S.COMMISSION; S.COMMISSION = beta
    res["beta"][beta] = gaps_for(seeds)
    S.COMMISSION = keep
    print("beta", beta, res["beta"][beta])

# --- auction participation sweep (patch default arg) ---
import functools
orig = S._auction_day
for pi in (0.20, 0.35, 0.50, 0.65):
    S._auction_day = functools.partial(orig, part_rate=pi)
    S.day_spa.__globals__  # no-op
    # day_spa calls _auction_day by name at module level; rebind:
    S.day_fpa = lambda l, c, r: S._auction_day(l, c, r, False)
    S.day_spa = lambda l, c, r: S._auction_day(l, c, r, True)
    res["pi"][pi] = gaps_for(seeds)
    print("pi", pi, res["pi"][pi])
S._auction_day = orig
S.day_fpa = lambda l, c, r: S._auction_day(l, c, r, False)
S.day_spa = lambda l, c, r: S._auction_day(l, c, r, True)

# --- market thickness ---
for n in (20, 40, 80):
    res["thickness"][n] = gaps_for(seeds, n_carriers=n)
    print("K", n, res["thickness"][n])

with open("sweeps2.json", "w") as f:
    json.dump(res, f, indent=1)
print("done")

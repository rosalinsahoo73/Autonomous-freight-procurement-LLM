"""
BARTER simulation: agentic truckload spot-market procurement on Indian corridors.
Generates all experimental results and figures for the TRE manuscript.

Mechanisms compared (per-load procurement):
  FB      : first-best (full-information efficient assignment)  [lower bound]
  PP      : posted-price tariff
  FPA     : first-price sealed-bid reverse auction
  SPA     : second-price (Vickrey) reverse auction
  NEG-H   : heuristic bilateral alternating-offers negotiation (static agents)
  BARTER  : proposed framework = adaptive negotiation policy (bandit over
            anchor/concession parameters, per lane-regime state)
            + Gamma-robust carrier panel pre-screening
            + offer-guardrail verification layer
Ablations: BARTER-L (no learning), BARTER-R (no robust screening),
           BARTER-G (no guardrail).
"""
import json, math, time
import numpy as np

rng_global = np.random.default_rng(2026)

# ----------------------------- Market data ---------------------------------
CORRIDORS = [
    ("Delhi", "Mumbai", 1400), ("Mumbai", "Bengaluru", 980),
    ("Delhi", "Kolkata", 1500), ("Chennai", "Bengaluru", 350),
    ("Mumbai", "Ahmedabad", 530), ("Delhi", "Chennai", 2200),
]
LANES = []
for a, b, d in CORRIDORS:
    LANES.append((f"{a}-{b}", d)); LANES.append((f"{b}-{a}", d))
N_LANES = len(LANES)
TARIFF = 38.0          # posted tariff, INR per km
BASE_LAMBDA = np.array([3.2, 2.6, 2.9, 2.1, 3.4, 2.8, 1.9, 1.6, 2.4, 3.0, 1.8, 1.5])
SURGE_MULT = 2.2
P_STAY_CALM, P_STAY_SURGE = 0.90, 0.80
FAIL_COST_MULT = 1.30  # emergency procurement premium if a load is not covered
COMMISSION = 0.10      # digital freight marketplace take rate applied to auction payments

class Carrier:
    __slots__ = ("uc", "cap", "affin", "rel")
    def __init__(self, rng, n_lanes):
        self.uc = float(np.clip(rng.normal(28.0, 4.0), 19.0, 37.0))  # INR/km private cost
        self.cap = int(rng.integers(1, 4))                            # trucks/day
        self.rel = float(np.clip(rng.beta(8, 2), 0.5, 1.0))           # execution reliability
        pref = rng.integers(0, n_lanes)
        self.affin = np.ones(n_lanes)
        self.affin[pref] = 0.88                                       # backhaul familiarity discount
    def cost(self, lane, dist):
        return self.uc * self.affin[lane] * dist

def make_carriers(rng, n, n_lanes):
    return [Carrier(rng, n_lanes) for _ in range(n)]

def sample_day(rng, regime):
    lam = BASE_LAMBDA * (SURGE_MULT if regime == 1 else 1.0)
    return rng.poisson(lam)

def step_regime(rng, regime):
    if regime == 0:
        return 0 if rng.random() < P_STAY_CALM else 1
    return 1 if rng.random() < P_STAY_SURGE else 0

# ------------------------- Per-day mechanism runs ---------------------------
def day_first_best(loads, carriers, rng):
    total, filled, demand = 0.0, 0, int(loads.sum())
    caps = np.array([c.cap for c in carriers])
    order = np.argsort(-loads * np.array([d for _, d in LANES]))  # big lanes first
    for lane in order:
        dist = LANES[lane][1]
        costs = np.array([c.cost(lane, dist) for c in carriers])
        idx = np.argsort(costs)
        need = int(loads[lane])
        for i in idx:
            if need == 0: break
            take = min(caps[i], need)
            if take > 0:
                total += costs[i] * take; caps[i] -= take; need -= take; filled += take
        total += need * TARIFF * dist * FAIL_COST_MULT  # uncovered
    return total, filled, demand

def day_posted(loads, carriers, rng):
    total, filled, demand = 0.0, 0, int(loads.sum())
    caps = np.array([c.cap for c in carriers])
    for lane in rng.permutation(N_LANES):
        dist = LANES[lane][1]; need = int(loads[lane])
        willing = [i for i, c in enumerate(carriers) if c.cost(lane, dist) < TARIFF * dist]
        rng.shuffle(willing)
        for i in willing:
            while need > 0 and caps[i] > 0:
                if rng.random() < carriers[i].rel:
                    total += TARIFF * dist; filled += 1
                else:
                    total += TARIFF * dist * FAIL_COST_MULT
                caps[i] -= 1; need -= 1
            if need == 0: break
        total += need * TARIFF * dist * FAIL_COST_MULT; need = 0
    return total, filled, demand

def _auction_day(loads, carriers, rng, second_price, part_rate=0.35):
    total, filled, demand = 0.0, 0, int(loads.sum())
    caps = np.array([c.cap for c in carriers])
    for lane in rng.permutation(N_LANES):
        dist = LANES[lane][1]; need = int(loads[lane])
        while need > 0:
            booked = False
            for attempt in range(2):                       # one re-auction on no-show
                avail = [i for i in range(len(carriers)) if caps[i] > 0]
                if not avail: break
                participants = [i for i in avail if rng.random() < part_rate]
                if not participants:
                    participants = [int(rng.choice(avail))]
                if second_price:
                    bids = {i: carriers[i].cost(lane, dist) for i in participants}
                else:
                    bids = {i: carriers[i].cost(lane, dist) * (1 + rng.uniform(0.10, 0.25))
                            for i in participants}
                bids = {i: b for i, b in bids.items() if b <= TARIFF * dist}
                if not bids: continue
                ordered = sorted(bids.items(), key=lambda kv: kv[1])
                w, wb = ordered[0]
                pay = (ordered[1][1] if len(ordered) > 1 else TARIFF * dist) if second_price else wb
                pay = min(pay, TARIFF * dist)
                if rng.random() < carriers[w].rel:          # winner shows up
                    total += pay * (1 + COMMISSION); caps[w] -= 1; filled += 1; booked = True; break
            if not booked:
                total += TARIFF * dist * FAIL_COST_MULT
            need -= 1
    return total, filled, demand

def day_fpa(l, c, r): return _auction_day(l, c, r, False)
def day_spa(l, c, r): return _auction_day(l, c, r, True)

# --------------------- Bilateral alternating-offers -------------------------
def negotiate(dist, ccost, rng, anchor_frac, conc_s, max_rounds=6,
              guardrail=True, invalid_rate=0.06, repair_rate=0.95, ask_mult=None):
    """Returns (price | None | 'bad', rounds, invalid_flag).
    'bad' = an undetected invalid offer was executed as an erroneous contract."""
    resv_s = TARIFF * dist
    lo = ask_mult if ask_mult is not None else 1.30
    ask = ccost * rng.uniform(lo - 0.06, lo + 0.06)  # carrier opening ask
    offer = anchor_frac * resv_s                      # shipper opening offer
    conc_c = rng.uniform(0.10, 0.22)                  # carrier concession rate
    for t in range(1, max_rounds + 1):
        if rng.random() < invalid_rate:               # hallucinated/inconsistent offer
            if guardrail:
                if rng.random() < repair_rate:
                    pass                              # verifier repairs, dialogue continues
                else:
                    return None, t, True              # verified breakdown, no contract
            else:
                if rng.random() < 0.5:
                    return 'bad', t, True             # executed erroneous contract
                return None, t, True
        if offer >= ask:
            return 0.5 * (offer + ask), t, False
        if ccost <= offer <= resv_s and rng.random() < 0.35:
            return offer, t, False
        ask = max(ccost * 1.02, ask - conc_c * (ask - ccost))
        offer = min(resv_s, offer + conc_s * (resv_s - offer))
        if offer >= ask:
            return 0.5 * (offer + ask), t + 1, False
    return None, max_rounds, False

def day_negotiation(loads, carriers, rng, policy=None, robust=False, guardrail=True,
                    est=None, gamma=2.0, regime=0, learner=None):
    """est: dict with arrays 'mu' (unit-price estimate) and 'n' (observations)."""
    total, filled, demand, rounds_acc, n_neg = 0.0, 0, int(loads.sum()), 0, 0
    caps = np.array([c.cap for c in carriers])
    PRIOR_MU, PRIOR_SD = TARIFF * 0.80, 6.0   # platform-listed indicative rates (optimistic)
    for lane in rng.permutation(N_LANES):
        dist = LANES[lane][1]; need = int(loads[lane])
        while need > 0:
            avail = [i for i in range(len(carriers)) if caps[i] > 0]
            if not avail:
                total += need * TARIFF * dist * FAIL_COST_MULT; need = 0; break
            # ----- panel selection -----
            if robust and est is not None:
                mu = np.where(est["n"] > 0, est["mu"], PRIOR_MU)
                sd = PRIOR_SD / np.sqrt(1.0 + est["n"])
                score = mu + gamma * sd
                k = max(4, len(avail) // 3) if regime == 0 else max(6, (2 * len(avail)) // 3)
                panel = sorted(avail, key=lambda i: score[i])[:k]
            else:
                panel = list(rng.choice(avail, size=min(5, len(avail)), replace=False))
            # ----- negotiation parameters -----
            if learner is not None:
                a_idx, (anchor, conc) = learner.select(lane, regime)
            elif policy is not None:
                anchor, conc = policy
            else:
                anchor, conc = 0.80, 0.15
            best_price, used_rounds, winner = None, 0, None
            if robust and est is not None:
                mu_o = np.where(est["n"] > 0, est["mu"], PRIOR_MU)
                sd_o = PRIOR_SD / np.sqrt(1.0 + est["n"])
                panel = sorted(panel, key=lambda i: mu_o[i] + gamma * sd_o[i])
            else:
                panel = sorted(panel, key=lambda i: (est["mu"][i] if (est is not None and est["n"][i] > 0)
                                                     else PRIOR_MU))
            for i in panel:
                if rng.random() > carriers[i].rel:      # carrier abandons negotiation
                    used_rounds += 1; continue
                am = max(1.16, 1.32 - 0.032 * (est["n"][i] if est is not None else 0))
                p, r_, inv = negotiate(dist, carriers[i].cost(lane, dist), rng,
                                       anchor, conc, guardrail=guardrail, ask_mult=am)
                used_rounds += r_
                if p == 'bad':                       # erroneous contract executes, then fails
                    total += TARIFF * dist * FAIL_COST_MULT
                    need -= 1; n_neg += 1; rounds_acc += used_rounds
                    if learner is not None:
                        learner.update(lane, regime, a_idx, reward=-(FAIL_COST_MULT - 1.0))
                    best_price = 'consumed'; break
                if p is not None and p <= TARIFF * dist:
                    best_price, winner = p, i; break
            if best_price == 'consumed':
                continue
            n_neg += 1; rounds_acc += used_rounds
            if best_price is None:
                # fallback: book cheapest-estimate available carrier at posted tariff
                j = min(avail, key=lambda i: (est["mu"][i] if (est is not None and est["n"][i] > 0)
                                              else PRIOR_MU) if robust else carriers[i].uc * rng.uniform(0.9, 1.1))
                if rng.random() < carriers[j].rel:
                    total += TARIFF * dist; caps[j] -= 1; need -= 1; filled += 1
                else:
                    total += TARIFF * dist * FAIL_COST_MULT; need -= 1
                if learner is not None:
                    learner.update(lane, regime, a_idx, reward=-0.05)
            else:
                total += best_price; caps[winner] -= 1; need -= 1; filled += 1
                if est is not None:
                    n_i = est["n"][winner]
                    est["mu"][winner] = (est["mu"][winner] * n_i + best_price / dist) / (n_i + 1)
                    est["n"][winner] += 1
                if learner is not None:
                    learner.update(lane, regime, a_idx,
                                   reward=(TARIFF * dist - best_price) / (TARIFF * dist))
    return total, filled, demand, (rounds_acc / max(n_neg, 1))

class BanditLearner:
    """Per (lane, regime) epsilon-greedy bandit over (anchor, concession) grid."""
    GRID = [(a, c) for a in (0.70, 0.76, 0.82, 0.88) for c in (0.10, 0.16, 0.22)]
    def __init__(self, rng, eps=0.10):
        self.rng = rng; self.eps = eps
        self.Q = np.zeros((N_LANES, 2, len(self.GRID)))
        self.N = np.zeros_like(self.Q)
    def select(self, lane, regime):
        if self.rng.random() < self.eps:
            a = int(self.rng.integers(len(self.GRID)))
        else:
            a = int(np.argmax(self.Q[lane, regime]))
        return a, self.GRID[a]
    def update(self, lane, regime, a, reward):
        self.N[lane, regime, a] += 1
        n = self.N[lane, regime, a]
        self.Q[lane, regime, a] += (reward - self.Q[lane, regime, a]) / n

# ------------------------------ Experiment ----------------------------------
def run_replication(seed, horizon=60, train_days=150, n_carriers=40,
                    variants=("FB", "PP", "FPA", "SPA", "NEGH", "BARTER",
                              "BARTER-L", "BARTER-R", "BARTER-G")):
    rng = np.random.default_rng(seed)
    carriers = make_carriers(rng, n_carriers, N_LANES)
    # -- pre-train BARTER learner on its own market interaction stream --
    learner = BanditLearner(np.random.default_rng(seed + 7))
    qh = {"mu": np.full(n_carriers, 0.0), "n": np.zeros(n_carriers)}
    regime, curve = 0, []
    for day in range(train_days):
        loads = sample_day(rng, regime)
        fbc, _, _ = day_first_best(loads, carriers, np.random.default_rng(seed * 91 + day))
        tot, fl, dm, _ = day_negotiation(loads, carriers, np.random.default_rng(seed * 91 + day),
                                         robust=True, guardrail=True, est=qh,
                                         regime=regime, learner=learner)
        curve.append((tot - fbc) / fbc * 100.0)
        regime = step_regime(rng, regime)
    # -- frozen evaluation over a common demand path --
    eval_rng = np.random.default_rng(seed + 500)
    regimes, all_loads = [], []
    regime = 0
    for _ in range(horizon):
        regimes.append(regime); all_loads.append(sample_day(eval_rng, regime))
        regime = step_regime(eval_rng, regime)
    res = {v: {"cost": 0.0, "fill": 0, "dem": 0, "rounds": [], "daily": []} for v in variants}
    learner.eps = 0.0                                  # exploit at evaluation
    for day in range(horizon):
        loads, rg = all_loads[day], regimes[day]
        for v in variants:
            r = np.random.default_rng(seed * 1000 + day)
            if v == "FB":    t, f, d = day_first_best(loads, carriers, r); rd = 0
            elif v == "PP":  t, f, d = day_posted(loads, carriers, r);     rd = 0
            elif v == "FPA": t, f, d = day_fpa(loads, carriers, r);        rd = 0
            elif v == "SPA": t, f, d = day_spa(loads, carriers, r);        rd = 0
            elif v == "NEGH":
                t, f, d, rd = day_negotiation(loads, carriers, r, policy=(0.80, 0.15))
            elif v == "BARTER":
                t, f, d, rd = day_negotiation(loads, carriers, r, robust=True, guardrail=True,
                                              est=qh, regime=rg, learner=learner)
            elif v == "BARTER-L":
                t, f, d, rd = day_negotiation(loads, carriers, r, policy=(0.80, 0.15),
                                              robust=True, guardrail=True, est=qh)
            elif v == "BARTER-R":
                t, f, d, rd = day_negotiation(loads, carriers, r, robust=False, guardrail=True,
                                              regime=rg, learner=learner)
            elif v == "BARTER-G":
                t, f, d, rd = day_negotiation(loads, carriers, r, robust=True, guardrail=False,
                                              est=qh, regime=rg, learner=learner)
            res[v]["cost"] += t; res[v]["fill"] += f; res[v]["dem"] += d
            res[v]["daily"].append(t)
            if rd: res[v]["rounds"].append(rd)
    out = {}
    for v in variants:
        fb = res["FB"]["cost"]
        out[v] = dict(cost=res[v]["cost"] / 1e6,
                      gap=(res[v]["cost"] - fb) / fb * 100.0,
                      fill=res[v]["fill"] / max(res[v]["dem"], 1) * 100.0,
                      rounds=float(np.mean(res[v]["rounds"])) if res[v]["rounds"] else 0.0,
                      daily=res[v]["daily"])
    return out, curve, regimes

def main():
    t0 = time.time()
    seeds = list(range(30))
    variants = ("FB", "PP", "FPA", "SPA", "NEGH", "BARTER", "BARTER-L", "BARTER-R", "BARTER-G")
    agg = {v: {"cost": [], "gap": [], "fill": [], "rounds": []} for v in variants}
    curves, daily_costs = [], {v: [] for v in variants}
    regimes_ref = None
    for s in seeds:
        out, curve, regimes = run_replication(s)
        curves.append(curve); regimes_ref = regimes
        for v in variants:
            for k in ("cost", "gap", "fill", "rounds"):
                agg[v][k].append(out[v][k])
            daily_costs[v].append(out[v]["daily"])
    summary = {v: {k: [float(np.mean(agg[v][k])), float(np.std(agg[v][k]))]
                   for k in agg[v]} for v in variants}

    # Wilcoxon signed-rank: BARTER vs each baseline on total cost
    from scipy import stats
    wil = {}
    for v in ("PP", "FPA", "SPA", "NEGH"):
        st, p = stats.wilcoxon(agg["BARTER"]["cost"], agg[v]["cost"])
        wil[v] = [float(st), float(p)]

    # Gamma sweep: worst-case (p95) daily cost of BARTER variant vs gamma
    gammas = [0.0, 1.0, 2.0, 3.0]
    gsweep = {}
    for g in gammas:
        p95s, means = [], []
        for s in seeds[:15]:
            rng = np.random.default_rng(s)
            carriers = make_carriers(rng, 40, N_LANES)
            learner = BanditLearner(np.random.default_rng(s + 7)); learner.eps = 0.05
            qh = {"mu": np.zeros(40), "n": np.zeros(40)}
            regime, dcs = 0, []
            for day in range(80):
                loads = sample_day(rng, regime)
                t, f, d, _ = day_negotiation(loads, carriers, np.random.default_rng(s * 77 + day),
                                             robust=True, guardrail=True, est=qh,
                                             gamma=g, regime=regime, learner=learner)
                dcs.append(t); regime = step_regime(rng, regime)
            surge_days = [c for c in dcs]
            p95s.append(np.percentile(dcs, 95) / 1e6); means.append(np.mean(dcs) / 1e6)
        gsweep[g] = [float(np.mean(means)), float(np.mean(p95s))]

    # Scalability: wall-clock per simulated day vs carrier count
    scal = {}
    for n in (20, 40, 80, 160):
        rng = np.random.default_rng(3)
        carriers = make_carriers(rng, n, N_LANES)
        learner = BanditLearner(np.random.default_rng(11))
        qh = {"mu": np.zeros(n), "n": np.zeros(n)}
        t1 = time.time()
        for day in range(20):
            loads = sample_day(rng, 0)
            day_negotiation(loads, carriers, np.random.default_rng(day), robust=True,
                            guardrail=True, est=qh, regime=0, learner=learner)
        scal[n] = (time.time() - t1) / 20.0

    # Surge sensitivity: fill rate vs surge multiplier
    surge_sens = {}
    for sm in (1.4, 1.8, 2.2, 2.6, 3.0):
        global SURGE_MULT
        keep = SURGE_MULT; SURGE_MULT = sm
        fr_b, fr_n, fr_p = [], [], []
        for s in seeds[:12]:
            out, _, _ = run_replication(s, horizon=40, train_days=80)
            fr_b.append(out["BARTER"]["fill"]); fr_n.append(out["NEGH"]["fill"]); fr_p.append(out["PP"]["fill"])
        surge_sens[sm] = [float(np.mean(fr_b)), float(np.mean(fr_n)), float(np.mean(fr_p))]
        SURGE_MULT = keep

    results = dict(summary=summary, wilcoxon=wil, gamma_sweep=gsweep,
                   scalability=scal, surge_sens=surge_sens,
                   curve_mean=list(np.mean(np.array(curves), axis=0)),
                   curve_sd=list(np.std(np.array(curves), axis=0)),
                   runtime_min=(time.time() - t0) / 60.0)
    with open("results.json", "w") as f:
        json.dump(results, f, indent=1)
    print(json.dumps({k: v for k, v in results.items() if k != "curve_mean" and k != "curve_sd"}, indent=1))
    print("runtime min:", results["runtime_min"])

if __name__ == "__main__":
    main()

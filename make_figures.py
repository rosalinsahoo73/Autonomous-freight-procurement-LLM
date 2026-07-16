"""Publication-grade figures for the BARTER TRE manuscript.
Saves each figure as vector PDF (for LaTeX) and 400-dpi PNG (for separate use)."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "Times New Roman", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 10,
    "axes.labelsize": 10.5,
    "axes.titlesize": 11,
    "legend.fontsize": 9,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.9,
    "xtick.major.width": 0.9,
    "ytick.major.width": 0.9,
    "grid.linestyle": ":",
    "grid.linewidth": 0.65,
    "grid.alpha": 0.55,
    "legend.frameon": False,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})
BLUE, ORANGE, GREEN, PINK, YELLOW, SKY, VERM, BLACK = (
    "#0072B2", "#E69F00", "#009E73", "#CC79A7", "#F0E442", "#56B4E9", "#D55E00", "#000000")

R = json.load(open("results.json"))
T = json.load(open("robust_extra.json"))
W = json.load(open("sweeps2.json"))
S = R["summary"]

def save(fig, name):
    fig.savefig(f"figures/{name}.pdf")
    fig.savefig(f"figures_png/{name}.png", dpi=400)
    plt.close(fig)

# ================= 1. corridor network =================
CITIES = {"Delhi": (77.21, 28.61), "Mumbai": (72.88, 19.08), "Bengaluru": (77.59, 12.97),
          "Kolkata": (88.36, 22.57), "Chennai": (80.27, 13.08), "Ahmedabad": (72.57, 23.02)}
CORR = [("Delhi","Mumbai",1400,5.8,0.62,(0.9,0)), ("Mumbai","Bengaluru",980,5.0,0.5,(-1.3,0)),
        ("Delhi","Kolkata",1500,6.2,0.5,(0,0.7)), ("Chennai","Bengaluru",350,3.5,0.5,(0.4,1.3)),
        ("Mumbai","Ahmedabad",530,5.4,0.5,(-1.6,0)), ("Delhi","Chennai",2200,3.3,0.42,(1.5,0))]
LBL = {"Delhi":(0,0.6,"center"), "Mumbai":(-0.35,-1.0,"center"), "Bengaluru":(-1.0,-1.1,"center"),
       "Kolkata":(0,0.6,"center"), "Chennai":(1.35,-0.15,"left"), "Ahmedabad":(-0.35,0.6,"center")}
fig, ax = plt.subplots(figsize=(4.4, 4.0))
for a, b, d, lam, fr, (ox, oy) in CORR:
    xa, ya = CITIES[a]; xb, yb = CITIES[b]
    ax.plot([xa, xb], [ya, yb], color=BLUE, lw=0.55*lam, alpha=0.75,
            solid_capstyle="round", zorder=1)
    lx, ly = xa + fr*(xb-xa) + ox, ya + fr*(yb-ya) + oy
    ax.annotate(f"{d} km, $\\lambda$={lam:.1f}/d", (lx, ly), fontsize=7.6, ha="center",
                va="center", color="#333333",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#bbbbbb", lw=0.4, alpha=0.95))
for c, (x, y) in CITIES.items():
    ax.scatter([x], [y], s=52, color=VERM, edgecolor="white", lw=0.9, zorder=3)
    dx, dy, ha = LBL[c]
    ax.annotate(c, (x+dx, y+dy), ha=ha, va="center", fontsize=9.5, fontweight="bold")
ax.set_xlabel("Longitude ($^\\circ$E)"); ax.set_ylabel("Latitude ($^\\circ$N)")
ax.set_xlim(70.3, 91.3); ax.set_ylim(10.6, 30.6); ax.grid(True)
save(fig, "fig_network")

# ================= 2. learning curve =================
cm = np.array(R["curve_mean"]); cs = np.array(R["curve_sd"]); days = np.arange(1, len(cm)+1)
fig, ax = plt.subplots(figsize=(3.7, 2.85))
ax.fill_between(days, cm-cs, cm+cs, color=BLUE, alpha=0.18, lw=0, label="$\\pm$1 s.d. (30 reps)")
ax.plot(days, cm, color=BLUE, lw=1.7, label="Mean daily gap")
ax.axhline(S["BARTER"]["gap"][0], color=VERM, lw=1.2, ls="--",
           label=f"Converged policy ({S['BARTER']['gap'][0]:.1f}%)")
ax.set_xlabel("Training market day"); ax.set_ylabel("Optimality gap to first-best (%)")
ax.set_xlim(1, len(cm)); ax.grid(True); ax.legend(loc="upper right")
save(fig, "fig_learning")

# ================= 3. mechanism gap comparison =================
mechs = ["PP", "FPA", "SPA", "NEGH", "BARTER"]
labels = ["PP", "FPA", "SPA", "NEG-H", "BARTER"]
gaps = [S[m]["gap"][0] for m in mechs]; sds = [S[m]["gap"][1] for m in mechs]
cols = [PINK, ORANGE, SKY, GREEN, BLUE]
fig, ax = plt.subplots(figsize=(3.7, 2.85))
bars = ax.bar(labels, gaps, yerr=sds, color=cols, width=0.62, capsize=3.5,
              error_kw=dict(lw=1.0, capthick=1.0), edgecolor="white", lw=0.5)
for b, g in zip(bars, gaps):
    ax.annotate(f"{g:.1f}", (b.get_x()+b.get_width()/2, g+max(sds)*1.15),
                ha="center", fontsize=9, fontweight="bold")
ax.set_ylabel("Optimality gap to first-best (%)")
ax.set_ylim(0, 84); ax.grid(True, axis="y")
save(fig, "fig_gap")

# ================= 4. ablation =================
abl = ["BARTER", "BARTER-L", "BARTER-R", "BARTER-G"]
albl = ["Full", "$-$Learning", "$-$Robust", "$-$Guardrail"]
ag = [S[m]["gap"][0] for m in abl]; asd = [S[m]["gap"][1] for m in abl]
af = [S[m]["fill"][0] for m in abl]; afs = [S[m]["fill"][1] for m in abl]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.75))
a1.bar(albl, ag, yerr=asd, color=[BLUE, SKY, SKY, SKY], width=0.6, capsize=3.5,
       error_kw=dict(lw=1.0, capthick=1.0), edgecolor="white", lw=0.5)
for i, g in enumerate(ag):
    a1.annotate(f"{g:.1f}", (i, g+max(asd)*1.15), ha="center", fontsize=9, fontweight="bold")
a1.set_ylabel("Optimality gap (%)"); a1.set_ylim(0, 33); a1.grid(True, axis="y")
a1.set_title("(a) Cost efficiency", fontsize=10)
a2.bar(albl, af, yerr=afs, color=[BLUE, SKY, SKY, SKY], width=0.6, capsize=3.5,
       error_kw=dict(lw=1.0, capthick=1.0), edgecolor="white", lw=0.5)
for i, g in enumerate(af):
    a2.annotate(f"{g:.1f}", (i, g+0.65), ha="center", fontsize=9, fontweight="bold")
a2.set_ylabel("Load coverage (%)"); a2.set_ylim(90, 101.8); a2.grid(True, axis="y")
a2.set_title("(b) Service reliability", fontsize=10)
fig.tight_layout(w_pad=2.2)
save(fig, "fig_ablation")

# ================= 5. tail risk =================
mm = ["SPA", "NEGH", "BARTER-R", "BARTER"]
ml = ["SPA", "NEG-H", "BARTER$-$R", "BARTER"]
x = np.arange(len(mm)); w = 0.36
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.75))
for ax_, reg, ttl in ((a1, "calm", "(a) Calm-regime days"), (a2, "surge", "(b) Surge-regime days")):
    means = [T[m][reg][0] for m in mm]; p95 = [T[m][reg][1] for m in mm]
    ax_.bar(x-w/2, means, w, color=BLUE, label="Mean", edgecolor="white", lw=0.5)
    ax_.bar(x+w/2, p95, w, color=ORANGE, label="95th percentile", edgecolor="white", lw=0.5)
    ax_.set_xticks(x); ax_.set_xticklabels(ml, fontsize=9)
    ax_.set_title(ttl, fontsize=10); ax_.grid(True, axis="y")
a1.set_ylabel("Daily procurement cost (INR million)")
a1.legend(loc="upper left")
fig.tight_layout(w_pad=2.2)
save(fig, "fig_tail")

# ================= 6. gamma sweep =================
gs = R["gamma_sweep"]; gv = sorted(float(k) for k in gs)
key = lambda g: str(g) if str(g) in gs else f"{g:.1f}"
fig, ax = plt.subplots(figsize=(3.7, 2.85))
ax.plot(gv, [gs[key(g)][0] for g in gv], "o-", color=BLUE, lw=1.6, ms=5.5, label="Mean daily cost")
ax.plot(gv, [gs[key(g)][1] for g in gv], "s--", color=ORANGE, lw=1.6, ms=5.5, label="95th percentile")
ax.set_xlabel("Robustness budget $\\Gamma$"); ax.set_ylabel("Daily cost (INR million)")
ax.set_xticks(gv); ax.set_ylim(1.0, 2.9); ax.grid(True); ax.legend(loc="center right")
save(fig, "fig_gamma")

# ================= 7. scalability =================
sc = R["scalability"]; ks = sorted(int(k) for k in sc)
fig, ax = plt.subplots(figsize=(3.7, 2.85))
ax.plot(ks, [sc[str(k)]*1000 for k in ks], "o-", color=BLUE, lw=1.7, ms=5.5)
for k in ks:
    ax.annotate(f"{sc[str(k)]*1000:.2f}", (k, sc[str(k)]*1000+0.07), ha="center", fontsize=9)
ax.set_xlabel("Carrier population $K$"); ax.set_ylabel("Decision latency per market day (ms)")
ax.set_xticks(ks); ax.set_ylim(0.7, 2.6); ax.grid(True)
save(fig, "fig_scal")

# ================= 8. surge sensitivity =================
ss = R["surge_sens"]; kap = sorted(float(k) for k in ss)
kk = lambda k: str(k) if str(k) in ss else f"{k:.1f}"
get = lambda i: [ss[kk(k)][i] for k in kap]
fig, ax = plt.subplots(figsize=(3.7, 2.85))
ax.plot(kap, get(0), "o-", color=BLUE, lw=1.7, ms=5.5, label="BARTER")
ax.plot(kap, get(1), "s--", color=GREEN, lw=1.6, ms=5.5, label="NEG-H")
ax.plot(kap, get(2), "^:", color=PINK, lw=1.6, ms=5.5, label="PP")
ax.set_xlabel("Surge demand multiplier $\\kappa$"); ax.set_ylabel("Load coverage (%)")
ax.set_xticks(kap); ax.set_ylim(72, 102); ax.grid(True); ax.legend(loc="center left")
save(fig, "fig_surge")

# ================= 9. boundary conditions =================
fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(7.3, 2.55))
bkey = lambda d, v: str(v) if str(v) in d else f"{v}"
bv = sorted(float(k) for k in W["beta"])
gb  = [W["beta"][bkey(W["beta"], b)][0] for b in bv]
gbs = [W["beta"][bkey(W["beta"], b)][1] for b in bv]
gs_ = [W["beta"][bkey(W["beta"], b)][2] for b in bv]
gss = [W["beta"][bkey(W["beta"], b)][3] for b in bv]
a1.errorbar(bv, gb, yerr=gbs, fmt="o-", color=BLUE, lw=1.5, ms=4.5, capsize=3, label="BARTER")
a1.errorbar(bv, gs_, yerr=gss, fmt="s--", color=SKY, lw=1.5, ms=4.5, capsize=3, label="SPA")
a1.set_xlabel("Commission $\\beta$"); a1.set_ylabel("Optimality gap (%)")
a1.set_title("(a) Marketplace take rate", fontsize=9.5); a1.set_xticks(bv)
pv = sorted(float(k) for k in W["pi"])
gp = [W["pi"][bkey(W["pi"], p)] for p in pv]
a2.errorbar(pv, [g[0] for g in gp], yerr=[g[1] for g in gp], fmt="o-", color=BLUE, lw=1.5, ms=4.5, capsize=3)
a2.errorbar(pv, [g[2] for g in gp], yerr=[g[3] for g in gp], fmt="s--", color=SKY, lw=1.5, ms=4.5, capsize=3)
a2.set_xlabel("Auction participation $\\pi$")
a2.set_title("(b) Auction thickness", fontsize=9.5); a2.set_xticks(pv)
kv = sorted(int(k) for k in W["thickness"])
gk = [W["thickness"][str(k)] for k in kv]
a3.errorbar(kv, [g[0] for g in gk], yerr=[g[1] for g in gk], fmt="o-", color=BLUE, lw=1.5, ms=4.5, capsize=3, label="BARTER")
a3.errorbar(kv, [g[2] for g in gk], yerr=[g[3] for g in gk], fmt="s--", color=SKY, lw=1.5, ms=4.5, capsize=3, label="SPA")
a3.set_xlabel("Carrier population $K$")
a3.set_title("(c) Market thickness", fontsize=9.5); a3.set_xticks(kv)
for a in (a1, a2, a3):
    a.grid(True); a.set_ylim(12, 36)
a3.legend(loc="lower right", fontsize=8.5)
fig.tight_layout(w_pad=1.6)
save(fig, "fig_boundary")

print("figures regenerated (PDF + PNG)")

"""Build the journal Source Data files (one .xlsx per main figure, Figs 2-6).

Each workbook has a README sheet (what each sheet contains, units, n, original inputs) followed by
one or more sheets per panel. Numbers are recomputed from the raw results with the same logic as
the figure notebooks (cited per sheet), so the plotted values can be verified from the data points.

Inputs: results/extracted/** (from scripts 01-03) and the original result folders under the project root.
Output: results/source_data/Source_Data_Fig{2..6}.xlsx  +  results/extracted/figure_value_checks.csv
"""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Font

from _common import EXTRACTED, NOTEBOOKS, ROOT, SOURCE_DATA, read_csv, write_csv

CHEM_ACC_MEV = 43.4
# notebook unit handling: eV -> meV x1000; otherwise orbitall get_unit_conversion (hartree base)
UNIT_TO_MEV = {"eV": 1000.0, "meV": 1.0, "mhartree": 27211.396641308 / 1000.0, "hartree": 27211.396641308}
MODELS7 = ["schnet", "painn", "dimenetpp", "spookynet", "nequip", "equiformerv2", "orbspin"]
NAME_DELTA = {"schnet": "SchNet-SC(Δ)", "painn": "PaiNN-SC(Δ)", "dimenetpp": "DimeNet++-SC(Δ)",
              "spherenet": "SphereNet-SC(Δ)", "spookynet": "SpookyNet(Δ)", "nequip": "NequIP-SC(Δ)",
              "equiformerv2": "EquiformerV2-SC(Δ)", "orbspin": "OrbitAll(Δ)"}
NAME_DIRECT = {"schnet": "SchNet-SC(D)", "painn": "PaiNN-SC(D)", "dimenetpp": "DimeNet++-SC(D)",
               "spherenet": "SphereNet-SC(D)", "spookynet": "SpookyNet(D)", "nequip": "NequIP-SC(D)",
               "equiformerv2": "EquiformerV2-SC(D)", "orbspin": "OrbitAll(Δ)"}
N_PARAMS = {"SchNet-SC(Δ)": "617K", "PaiNN-SC(Δ)": "723K", "DimeNet++-SC(Δ)": "1.4M", "SphereNet-SC(Δ)": "2.0M",
            "SpookyNet(Δ)": "3.7M", "NequIP-SC(Δ)": "1.4M", "EquiformerV2-SC(Δ)": "9.5M", "OrbitAll(Δ)": "2.1M"}

RES_Q = ROOT / "results_qm9star" / "results_qm9star"
RES_Q_COST = ROOT / "results_qm9star_cost_acc" / "results_qm9star_cost_acc"
RES_P_DELTA = ROOT / "results_polypeptides_neareq_b3lyp_opt"
RES_P_COST = ROOT / "results_polypeptides_eq_b3lyp_opt_cost_acc" / "results_polypeptides_eq_b3lyp_opt_cost_acc"

checks: list[dict] = []   # recomputed value vs value printed in the submitted figure / text


def sem(x) -> float:
    x = np.asarray(x, float)
    return float(np.std(x, ddof=1) / math.sqrt(len(x))) if len(x) > 1 else float("nan")


def load_results(path: Path) -> list[dict]:
    rows = read_csv(path)
    scale = UNIT_TO_MEV[rows[0]["unit"]]
    for r in rows:
        r["ae_meV"] = abs(float(r["y"]) - float(r["pred"])) * scale
        if "time" in r and r["time"] != "":
            r["time_s"] = float(r["time"])
    return rows


def result_file(base: Path, model: str, ntrain: int = 400000) -> Path:
    return base / model / f"{model}_qm9star_{ntrain}" / f"{model}_qm9star_{ntrain}_all.csv"


def bin_label(lo, hi):
    return f"({lo}, {hi}]"


class Book:
    def __init__(self, title: str):
        self.wb = Workbook()
        self.readme = self.wb.active
        self.readme.title = "README"
        self.readme.append([title])
        self.readme["A1"].font = Font(bold=True, size=13)
        self.readme.append([])
        self.readme.column_dimensions["A"].width = 32
        self.readme.column_dimensions["B"].width = 140

    def note(self, key: str, text: str):
        self.readme.append([key, text])

    def sheet(self, name: str, header: list[str], rows: list[list], description: str):
        ws = self.wb.create_sheet(name[:31])
        ws.append(header)
        for c in ws[1]:
            c.font = Font(bold=True)
        for r in rows:
            ws.append(r)
        for i, h in enumerate(header):
            ws.column_dimensions[ws.cell(1, i + 1).column_letter].width = max(12, min(40, len(str(h)) + 2))
        self.note(f"Sheet '{name[:31]}'", description)

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.wb.save(path)
        print(f"wrote {path.relative_to(SOURCE_DATA.parent)}")


# =====================================================================================  Fig. 2
def fig2():
    b = Book("Source Data for Fig. 2 - Transition-state search for the Claisen rearrangement of allyl p-tolyl ether")
    b.note("Units", "Energies in Hartree (absolute) and kcal/mol (relative; 1 Ha = 627.509474 kcal/mol). Distances in Å. Times in s.")
    b.note("Ref.", "wB97M-V/def2-TZVPD/SMD with GPU4PySCF (density fitting); NEB with 8 intermediate images, FIRE, "
                   "pre-relaxation to Fmax < 0.2 eV/Å then climbing-image NEB to Fmax < 0.05 eV/Å; endpoints optimized with BFGS (Fmax < 0.02 eV/Å).")
    b.note("OrbitAll", "OrbitAll-T1xSolv model (g-xTB/GBE features); same NEB protocol (8 intermediate images, FIRE); endpoints optimized with FIRE (Fmax < 0.02 eV/Å).")
    b.note("TS", "TS = highest-energy image of the converged climbing-image band. r_CO: breaking C-O bond (atoms 7-8, 1-based); "
                 "r_CC: forming C-C bond (atoms 2-10, 1-based). RMSD: Kabsch-aligned all-atom RMSD to the Ref. TS.")
    b.note("Statistics", "Single calculation per method and solvent (n = 1); no error bars.")

    en = [r for r in read_csv(EXTRACTED / "neb" / "claisen_energetics.csv") if r["solvent"] in ("water", "methanol", "toluene")]
    b.sheet("Fig2D-F_energetics",
            ["Solvent", "Method", "E_reactant (Ha)", "E_TS (Ha)", "E_product (Ha)",
             "Reaction barrier ΔE‡ (kcal/mol)", "Reaction energy ΔrE (kcal/mol)"],
            [[r["solvent"], r["method"],
              float(r["E_reactant_Ha"]), float(r["E_TS_Ha"]), float(r["E_product_Ha"]),
              round(float(r["barrier_kcal_mol"]), 2), round(float(r["reaction_energy_kcal_mol"]), 2)] for r in en],
            "Energies of reactant, TS and product and the derived barrier/reaction energy shown in the energy diagrams "
            "of Fig. 2D-F (one diagram per solvent).")
    tm = [r for r in read_csv(EXTRACTED / "neb" / "claisen_ts_metrics.csv") if r["solvent"] in ("water", "methanol", "toluene")]
    b.sheet("Fig2D-F_TS_geometry", ["Solvent", "Method", "r_CO (Å)", "r_CC (Å)", "RMSD vs Ref. TS (Å)"],
            [[r["solvent"], r["method"], float(r["r_CO_A"]), float(r["r_CC_A"]), float(r["RMSD_vs_Ref_A"])] for r in tm],
            "TS bond lengths and RMSD shown in the inset tables of Fig. 2D-F.")

    # ---- Fig. 2G wall times
    wt = read_csv(EXTRACTED / "neb" / "claisen_walltimes.csv")
    uma = read_csv(EXTRACTED / "uma" / "uma_walltime_totals.csv")
    rows, stage_rows = [], []
    for solvent in ("water", "methanol", "toluene"):
        ref = [r for r in wt if r["solvent"] == solvent and r["method"] == "Ref." and r["stage"] != "total_job"]
        job = next(r for r in wt if r["solvent"] == solvent and r["method"] == "Ref." and r["stage"] == "total_job")
        rows.append(["Ref. (NEB, implicit SMD)", solvent, float(job["span_plus_one_step_s"]),
                     "whole SLURM job: NEB pre-relaxation + CI-NEB + endpoint optimizations + TS extraction "
                     f"({job['source']})", job["hardware"], 1])
        orb = [r for r in wt if r["solvent"] == solvent and r["method"] == "OrbitAll" and r["stage"] != "total_job"]
        ojob = next(r for r in wt if r["solvent"] == solvent and r["method"] == "OrbitAll" and r["stage"] == "total_job")
        rows.append(["OrbitAll (NEB, implicit GBE)", solvent, float(ojob["span_plus_one_step_s"]),
                     "whole SLURM job: NEB pre-relaxation + CI-NEB + endpoint optimizations + TS extraction "
                     f"({ojob['source']})", ojob["hardware"], 1])
        u = next(r for r in uma if r["solvent"] == solvent)
        rows.append(["UMA-s-1p2 (umbrella sampling, explicit solvent)", solvent, float(u["wall_total_sum_s"]),
                     "sum over 31 umbrella windows (5 ps equilibration + 10 ps production each)", u["hardware"], 1])
        for r in ref + orb:
            stage_rows.append([r["method"], solvent, r["stage"], r["optimizer"], r["n_steps"],
                               float(r["span_plus_one_step_s"]) if r["span_plus_one_step_s"] else "not recorded"])
    b.sheet("Fig2G_walltime", ["Method", "Solvent", "Wall time (s)", "Definition", "Hardware", "n (runs)"], rows,
            "Total wall time per method and solvent (Fig. 2G).")
    b.sheet("Fig2G_NEB_stages", ["Method", "Solvent", "Stage", "Optimizer", "Optimizer steps", "Wall time (s)"], stage_rows,
            "Stage breakdown of the NEB jobs in Fig2G_walltime, from optimizer timestamps in the ASE log files or the SLURM "
            "stdout (span between first and last step + one mean step). Stages add up to within 1.5% of the job totals; "
            "the remainder is program start-up and model loading.")
    win = read_csv(EXTRACTED / "uma" / "uma_windows.csv")
    b.sheet("Fig2G_UMA_windows", ["Solvent", "Window", "Center ξ (Å)", "k (eV/Å²)", "Initial structure",
                                  "Wall time total (s)", "Equilibration (s)", "Production (s)"],
            [[r["solvent"], r["window"], float(r["center_xi_A"]), float(r["k_eV_per_A2"]), r["initial_structure"],
              float(r["wall_total_s"]), float(r["wall_equilibration_s"]), float(r["wall_production_s"])] for r in win],
            "Per-window wall times of the UMA umbrella sampling (31 windows per solvent); their sum is the UMA bar in Fig. 2G.")
    b.save(SOURCE_DATA / "Source_Data_Fig2.xlsx")

    # checks vs values typed in the submitted figure notebooks
    submitted_ref = {"water": 9347, "methanol": 9269, "toluene": 8974}
    hardcoded_orb = {"water": 3500, "methanol": 3125, "toluene": 2327}
    for r in rows:
        if r[0].startswith("Ref."):
            checks.append({"figure": "2G", "item": f"Ref. wall time {r[1]} (s)", "submitted": submitted_ref[r[1]],
                           "recomputed": r[2], "note": "H200 walltime.json (neb_real); the 'placeholder' comment in "
                                                       "aggregate_walltimes.ipynb is stale"})
        if r[0].startswith("OrbitAll"):
            checks.append({"figure": "2G", "item": f"OrbitAll wall time {r[1]} (s)", "submitted": hardcoded_orb[r[1]],
                           "recomputed": r[2], "note": "H200 walltime.json (neb_example)"})
    by = {(r[0].split()[0], r[1]): r[2] for r in rows}
    ratios = [by[("UMA-s-1p2", s)] / by[("OrbitAll", s)] for s in ("water", "methanol", "toluene")]
    checks.append({"figure": "2G / abstract", "item": "UMA / OrbitAll wall-time ratio (water, methanol, toluene)",
                   "submitted": "about 100x", "recomputed": " / ".join(f"{x:.0f}" for x in ratios),
                   "note": f"mean {np.mean(ratios):.0f}x"})
    tol = {(r["method"]): r for r in en if r["solvent"] == "toluene"}
    for meth, (ts, p) in {"Ref.": (38.98, 6.76), "OrbitAll": (38.11, 5.59)}.items():
        checks.append({"figure": "2F", "item": f"{meth} toluene barrier (kcal/mol)", "submitted": ts,
                       "recomputed": round(float(tol[meth]["barrier_kcal_mol"]), 2), "note": "gen_figure_with_UMA.ipynb"})
        checks.append({"figure": "2F", "item": f"{meth} toluene reaction energy (kcal/mol)", "submitted": p,
                       "recomputed": round(float(tol[meth]["reaction_energy_kcal_mol"]), 2), "note": "gen_figure_with_UMA.ipynb"})


# =====================================================================================  Fig. 3
TEST_N = {"all": 75280, "neutral": 15280, "radical": 20000, "cation": 20000, "anion": 20000}


def fig3():
    b = Book("Source Data for Fig. 3 - QM9star benchmarks with delta-learning")
    b.note("Units", "Mean absolute error (MAE) in meV.")
    b.note("Test sets", "Fixed QM9star test sets: all = 75,280 molecules (15,280 neutral, 20,000 radical, 20,000 cation, 20,000 anion).")
    b.note("Statistics", "Each point is a single training run (n = 1, random seed 42); the MAE is the mean over all test molecules.")
    rows = []
    for cat in ["all", "neutral", "radical", "cation", "anion"]:
        for r in read_csv(NOTEBOOKS / "delta_maes" / f"{cat}_maes.csv"):
            if r["model"] == "OrbitAll (Direct)":
                continue
            rows.append([cat, r["model"], N_PARAMS.get(r["model"], ""), int(r["train_size"]),
                         float(r["mae"]) * UNIT_TO_MEV[r["unit"]], TEST_N[cat]])
    b.sheet("Fig3A_learning_curves", ["Category", "Model", "Learnable parameters", "Training size N",
                                      "Test MAE E_tot (meV)", "n test molecules"], rows,
            "Learning curves (Fig. 3A). Training sets contain N/4 neutrals, radicals, cations and anions. Source: notebooks/delta_maes/*_maes.csv.")
    keep = ["SchNet-SC(Δ)", "PaiNN-SC(Δ)", "SphereNet-SC(Δ)", "DimeNet++-SC(Δ)", "EquiformerV2-SC(Δ)", "OrbitAll(Δ)"]
    prop = {"E_alpha_homo": "E_HOMO (α)", "E_alpha_lumo": "E_LUMO (α)", "E_beta_homo": "E_HOMO (β)", "E_beta_lumo": "E_LUMO (β)"}
    rows = [[r["model"], prop.get(r["prop"], r["prop"]), float(r["mae"]) * UNIT_TO_MEV[r["unit"]], TEST_N["radical"]]
            for r in read_csv(NOTEBOOKS / "homo_lumo_results" / "maes.csv") if r["model"] in keep]
    b.sheet("Fig3B_HOMO_LUMO", ["Model", "Property", "Test MAE (meV)", "n test radicals"], rows,
            "Frontier-orbital energy MAEs of radicals, models trained on 100K radicals (Fig. 3B). Source: notebooks/homo_lumo_results/maes.csv. "
            "Test set: the 20,000 radicals of the QM9star radical test split.")
    b.save(SOURCE_DATA / "Source_Data_Fig3.xlsx")


# =====================================================================================  Fig. 4
def fig4():
    b = Book("Source Data for Fig. 4 - Cost, accuracy and data-efficiency comparisons on QM9star")
    b.note("Units", "MAE in meV; time in s per molecule.")
    b.note("Statistics", "Learning-curve points: single training run each (n = 1, seed 42), MAE over 75,280 test molecules. "
                         "Times: mean over n = 500 randomly selected QM9star molecules (one single-point per molecule); SEM = SD/sqrt(n).")
    direct = read_csv(NOTEBOOKS / "direct_maes" / "all_maes.csv")
    delta = read_csv(NOTEBOOKS / "delta_maes" / "all_maes.csv")
    rows = []
    for m in ["schnet", "painn", "dimenetpp", "spherenet", "spookynet", "nequip", "equiformerv2"]:
        for r in direct:
            if r["model"] == NAME_DIRECT[m] and r["mae"] != "":
                rows.append([NAME_DIRECT[m], "direct (D)", int(r["train_size"]), float(r["mae"]) * UNIT_TO_MEV[r["unit"]], 75280])
    for r in delta:
        if r["model"] == "OrbitAll(Δ)":
            rows.append(["OrbitAll(Δ)", "delta (Δ)", int(r["train_size"]), float(r["mae"]) * UNIT_TO_MEV[r["unit"]], 75280])
    b.sheet("Fig4A_learning_curves", ["Model", "Learning", "Training size N", "Test MAE E_tot (meV)", "n test molecules"], rows,
            "Learning curves of direct-learning baselines and delta-learning OrbitAll (Fig. 4A). Sources: notebooks/direct_maes/all_maes.csv, notebooks/delta_maes/all_maes.csv.")

    meta = {r["id"]: r for r in read_csv(EXTRACTED / "metadata" / "qm9star_timing500_metadata.csv")}
    ids = sorted(meta)
    per_mol = {i: [i, int(meta[i]["n_atoms"]), float(meta[i]["time_B3LYP_singlepoint_s"])] for i in ids}
    summary = []
    models = ["schnet", "painn", "dimenetpp", "spherenet", "spookynet", "nequip", "equiformerv2", "orbspin"]
    for m in models:
        res = {r["name"]: r for r in load_results(result_file(RES_Q_COST, m))}
        t = [res[i]["time_s"] for i in ids]
        for i in ids:
            per_mol[i].append(res[i]["time_s"])
        src = delta if m == "orbspin" else direct
        mae400 = next((float(r["mae"]) for r in src if r["model"] == NAME_DIRECT[m] and r["train_size"] == "400000" and r["mae"]), "")
        summary.append([NAME_DIRECT[m], float(np.mean(t)), sem(t), len(t), mae400, 75280])
    bt = [float(meta[i]["time_B3LYP_singlepoint_s"]) for i in ids]
    summary.append(["B3LYP-D3(BJ)/6-311+G(d,p)", float(np.mean(bt)), sem(bt), len(bt), 0.0, ""])
    b.sheet("Fig4B_summary", ["Method", "Mean time per molecule (s)", "SEM time (s)", "n molecules (timing)",
                              "Test MAE at N = 400K (meV)", "n test molecules (MAE)"], summary,
            "Cost-accuracy points of Fig. 4B: x = mean inference time over 500 molecules; y = 400K-training-set test MAE.")
    b.sheet("Fig4B_per_molecule_time", ["Molecule id", "n atoms", "B3LYP-D3(BJ)/6-311+G(d,p) time (s)"] +
            [f"{NAME_DIRECT[m]} time (s)" for m in models], [per_mol[i] for i in ids],
            "Per-molecule timings behind the means in Fig4B_summary. Sources: results_qm9star_cost_acc/*/..._all.csv (column 'time'), qm9star_rand_500xyzs.hdf5.")
    b.save(SOURCE_DATA / "Source_Data_Fig4.xlsx")
    orb_t = summary[models.index("orbspin")][1]
    checks.append({"figure": "4B", "item": "B3LYP / OrbitAll mean time ratio", "submitted": "~1,000x",
                   "recomputed": round(float(np.mean(bt) / orb_t)), "note": "text: '1,000 times speedup'"})


# =====================================================================================  Fig. 5
def fig5():
    b = Book("Source Data for Fig. 5 - Size-wise extrapolation on 151 polypeptides")
    b.note("Units", "Absolute errors / MAE in meV; MAE/N_heavy in meV per heavy atom; time in s.")
    b.note("Models", "All models trained on the 400K QM9star training set. Panels A-B: delta-learning (Δ) models; panel C: direct-learning (D) "
                     "baselines and OrbitAll(Δ) (as labelled in the figure). SpookyNet is not shown in panel C.")
    b.note("Error bars (A)", "Mean of |error|/N_heavy over the molecules in each bin ± standard error of the mean (SEM = SD/sqrt(n)); n per bin given.")
    b.note("Binning (A)", "QM9star test molecules binned by N_heavy into (4,5], (5,6], ..., (8,9] (plotted at 5..9; N_heavy <= 4 not shown); "
                          "polypeptides binned into (15,18], (18,21], ..., (33,36] (plotted at 17, 20, ..., 35).")
    nh_q = {r["id"]: int(r["n_heavy"]) for r in read_csv(EXTRACTED / "metadata" / "qm9star_test_nheavy.csv")}
    pmeta = {r["id"]: r for r in read_csv(EXTRACTED / "metadata" / "polypeptide_metadata.csv")}
    nh_p = {k: int(v["n_heavy"]) for k, v in pmeta.items()}

    bins_q = list(range(4, 10))
    bins_p = list(range(15, 37, 3))

    def binned(ae: dict, nh: dict, edges):
        out = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            vals = [ae[k] / nh[k] for k in ae if k in nh and lo < nh[k] <= hi]
            out.append((lo, hi, len(vals), float(np.mean(vals)) if vals else float("nan"), sem(vals)))
        return out

    rows_q, rows_p, rows_b = [], [], []
    per_q = defaultdict(dict)
    per_p = defaultdict(dict)
    for m in MODELS7:
        q = {r["name"]: r["ae_meV"] for r in load_results(result_file(RES_Q, m))}
        for k, v in q.items():
            per_q[k][m] = v
        for lo, hi, n, mu, s in binned(q, nh_q, bins_q):
            rows_q.append([NAME_DELTA[m], bin_label(lo, hi), hi, n, mu, s])
        p = {r["name"]: r["ae_meV"] for r in load_results(result_file(RES_P_DELTA, m)) if r["name"] in nh_p}
        for k, v in p.items():
            per_p[k][m] = v
        for lo, hi, n, mu, s in binned(p, nh_p, bins_p):
            rows_p.append([NAME_DELTA[m], bin_label(lo, hi), hi - 1, n, mu, s])
        inbin = [k for k in p if bins_p[0] < nh_p[k] <= bins_p[-1]]
        n_ok = sum(p[k] < CHEM_ACC_MEV for k in inbin)
        rows_b.append([NAME_DELTA[m], n_ok, len(inbin), 100.0 * n_ok / len(inbin)])
    b.sheet("Fig5A_QM9star_bins", ["Model", "N_heavy bin", "Plotted x", "n molecules", "Mean MAE/N_heavy (meV/atom)", "SEM (meV/atom)"],
            rows_q, "QM9star test-set points (left part of Fig. 5A). Source: results_qm9star/<model>/<model>_qm9star_400000_all.csv.")
    b.sheet("Fig5A_polypeptide_bins", ["Model", "N_heavy bin", "Plotted x", "n polypeptides", "Mean MAE/N_heavy (meV/atom)", "SEM (meV/atom)"],
            rows_p, "Polypeptide points (right part of Fig. 5A). Source: results_polypeptides_neareq_b3lyp_opt/<model>/..._400000_all.csv, "
                    "restricted to the 151 polypeptides in polypeptide.hdf5.")
    b.sheet("Fig5B_within_chem_acc", ["Model", "n with |error| < 43.4 meV", "n polypeptides", "Fraction (%)"], rows_b,
            "Fraction of polypeptide predictions within chemical accuracy (1 kcal/mol = 43.4 meV) (Fig. 5B).")
    b.sheet("Fig5AB_per_polypeptide",
            ["Polypeptide id", "N_heavy", "N_atoms", "Charge", "Net spin (N_alpha - N_beta)"] + [f"|error| {NAME_DELTA[m]} (meV)" for m in MODELS7],
            [[k, nh_p[k], int(pmeta[k]["n_atoms"]), int(pmeta[k]["charge"]), int(pmeta[k]["net_spin"])] + [per_p[k].get(m, "") for m in MODELS7]
             for k in sorted(per_p)],
            "All per-polypeptide absolute errors used in Fig. 5A (polypeptide bins) and Fig. 5B.")
    b.sheet("Fig5A_per_QM9star_molecule", ["Molecule id", "N_heavy"] + [f"|error| {NAME_DELTA[m]} (meV)" for m in MODELS7],
            [[k, nh_q.get(k, "")] + [per_q[k].get(m, "") for m in MODELS7] for k in sorted(per_q)],
            "All per-molecule absolute errors on the QM9star test set (n = 75,280) used for the QM9star bins of Fig. 5A.")

    # ---- panel C
    ids = sorted(pmeta)
    summary, per_c = [], {i: [i] for i in ids}
    cmodels = ["schnet", "painn", "dimenetpp", "nequip", "equiformerv2", "orbspin"]
    for m in cmodels:
        res = {r["name"]: r for r in load_results(result_file(RES_P_COST, m))}
        ae = [res[i]["ae_meV"] for i in ids]
        t = [res[i]["time_s"] for i in ids]
        for i in ids:
            per_c[i] += [res[i]["ae_meV"], res[i]["time_s"]]
        summary.append([NAME_DIRECT[m], float(np.mean(t)), sem(t), float(np.mean(ae)), sem(ae), len(ids)])
    bt = [float(pmeta[i]["time_B3LYP_singlepoint_s"]) for i in ids]
    summary.append(["B3LYP-D3(BJ)/6-311+G(d,p)", float(np.mean(bt)), sem(bt), 0.0, "", len(bt)])
    for i in ids:
        per_c[i].append(float(pmeta[i]["time_B3LYP_singlepoint_s"]))
    b.sheet("Fig5C_summary", ["Method", "Mean time per molecule (s)", "SEM time (s)", "MAE (meV)", "SEM MAE (meV)", "n polypeptides"],
            summary, "Cost-accuracy points of Fig. 5C (means over the 151 polypeptides). Source: results_polypeptides_eq_b3lyp_opt_cost_acc/<model>/..._400000_all.csv.")
    hdr = ["Polypeptide id"]
    for m in cmodels:
        hdr += [f"|error| {NAME_DIRECT[m]} (meV)", f"time {NAME_DIRECT[m]} (s)"]
    b.sheet("Fig5C_per_polypeptide", hdr + ["time B3LYP-D3(BJ)/6-311+G(d,p) (s)"], [per_c[i] for i in ids],
            "Per-polypeptide errors and timings behind Fig. 5C.")
    b.save(SOURCE_DATA / "Source_Data_Fig5.xlsx")

    orb = next(r for r in summary if r[0] == "OrbitAll(Δ)")
    checks.append({"figure": "5C", "item": "OrbitAll polypeptide MAE (meV)", "submitted": 48.6, "recomputed": round(orb[3], 1), "note": "caption"})
    checks.append({"figure": "5C", "item": "B3LYP / OrbitAll mean time ratio", "submitted": "~10,000x",
                   "recomputed": round(float(np.mean(bt) / orb[1])), "note": "caption"})
    orb_b = next(r for r in rows_b if r[0] == "OrbitAll(Δ)")
    best_other = max(r[3] for r in rows_b if r[0] != "OrbitAll(Δ)")
    checks.append({"figure": "5B", "item": "OrbitAll fraction within chem. acc. / next best", "submitted": "1.5x",
                   "recomputed": round(orb_b[3] / best_other, 2), "note": "caption"})


# =====================================================================================  Fig. 6
def fig6():
    b = Book("Source Data for Fig. 6 - OrbitAll on Hessian QM9 (wB97x/6-31G*) in four solvents")
    b.note("Units", "Energies in mHa (as in the evaluation files); errors in meV (1 mHa = 27.2114 meV, as in hessian_qm9_results.ipynb).")
    b.note("Statistics", "One trained model (128K training molecules, 32K per solvent). Panel A: distribution of signed errors over all test molecules. "
                         "Panel B: MAE ± SEM (SEM = SD(|error|)/sqrt(n)), n = test molecules per solvent.")
    rows, summ = [], []
    allerr = []
    for solv, fn in [("Vacuum", "vacuum"), ("Toluene", "toluene"), ("THF", "thf"), ("Water", "water")]:
        err = []
        for r in read_csv(NOTEBOOKS / "hessian_qm9_results" / f"eval_test_{fn}.csv"):
            e = (float(r["pred"]) - float(r["y"])) * 27.2114
            err.append(e)
            rows.append([r["name"], solv, float(r["y"]), float(r["pred"]), e])
        ae = np.abs(err)
        summ.append([solv, len(ae), float(ae.mean()), sem(ae)])
        allerr += list(ae)
    summ.append(["All", len(allerr), float(np.mean(allerr)), sem(allerr)])
    b.sheet("Fig6A_per_molecule", ["Molecule id", "Solvent", "Reference energy (mHa)", "Predicted energy (mHa)", "Signed error (meV)"], rows,
            "All per-molecule test errors (Fig. 6A violins; Fig. 6B is computed from the same data). Source: notebooks/hessian_qm9_results/eval_test_<solvent>.csv.")
    b.sheet("Fig6B_MAE", ["Solvent", "n test molecules", "MAE (meV)", "SEM (meV)"], summ, "Values plotted in Fig. 6B.")
    b.save(SOURCE_DATA / "Source_Data_Fig6.xlsx")
    for (solv, n, mae, s), sub in zip(summ, [7.43, 7.38, 7.64, 8.12, 7.64]):
        checks.append({"figure": "6B", "item": f"MAE {solv} (meV)", "submitted": sub, "recomputed": round(mae, 2),
                       "note": f"SEM {s:.2f}, n = {n}"})


if __name__ == "__main__":
    fig2(); fig3(); fig4(); fig5(); fig6()
    write_csv(EXTRACTED / "figure_value_checks.csv", checks)
    for c in checks:
        print(c)

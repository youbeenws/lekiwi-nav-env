#!/usr/bin/env python3
"""Paper figures (paper §10 Phase 6) from whatever arms exist; a figure without data is skipped.

  fig1_success_by_condition : S2 success per condition and judge (restart), 95% Wilson CI
  fig2_error_curve          : C0 success vs judge error rate (NoisyGT symmetric / false-alarm only / miss only;
                              per lift window for Jd, per decision for J1/J3), real judges at their measured
                              per-window error rate (false alarm + miss)
  fig3_failure_state        : failure type x object state at the first failure decision, per condition
                              (recoverable = holding or standing)
  fig4_retry_by_action      : episode success after the first recovery, by recovery action x failure type (GT judge)
Colours: reference categorical slots 1-4 in fixed order (validated: dataviz validate_palette.js, light, adjacent; slots
1-3 also all-pairs), no-detection / non-recoverable in neutral grey. Values are labelled on the marks (contrast relief);
the numbers are also in thesis/results/exp1_tables.md. Output: thesis/results/figs/*.png (300 dpi) and *.pdf."""
from __future__ import annotations

import collections
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_rec import wilson  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(REPO, "thesis", "results")
OUT = os.path.join(RES, "figs")
SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600"]
GREY, GREY_L = "#8a8a8a", "#cfcfcf"
INK, INK2 = "#191919", "#666666"
CONDS = ["c0", "c1", "c2", "c3"]
MIN_N = 50
JUDGES = [("gt", "GT"), ("exec", "ExecFeedback"), ("vlm", "VLM"), ("fusion", "Fusion")]

LANG = "en"
KO = {"No detection": "감지 없음", "ExecFeedback": "실행 피드백", "Exec": "실행 피드백", "S2 success (%)": "S2 성공률 (%)",
      "symmetric": "대칭 오류", "false alarms only": "오경보만", "misses only": "놓침만",
      "no detection": "감지 없음", "FA": "오경보", "miss": "놓침",
      "judge error rate (per lift window for Jd, per decision for J1/J3)":
          "판정 오류율 (Jd는 들어 올리는 구간당, J1·J3는 판정당)",
      "grasp fail": "파지 실패", "lift drop": "들기 중 낙하", "false alarm": "오경보",
      "holding (recoverable)": "쥐고 있음 (복구 가능)", "standing (recoverable)": "서 있음 (복구 가능)",
      "toppled (not recoverable)": "쓰러짐 (복구 불가)", "recoverable": "복구 가능",
      "episodes (first failure decision, GT arm)": "에피소드 수 (첫 실패 판정 시점, GT 판정 arm)",
      "restart": "재시작", "backtrack": "되짚기", "select": "선택형",
      "episode success after\nthe first recovery (%)": "첫 복구 후\n에피소드 성공률 (%)"}


def tr(s):
    return KO.get(s, s) if LANG == "ko" else s


def title(ax, s):
    if LANG != "ko":          # Korean thesis: captions go under the figure ([그림 6-1]), no title in the image
        ax.set_title(s, fontsize=9, loc="left")


plt.rcParams.update({"font.size": 9, "axes.edgecolor": GREY_L, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "legend.frameon": False, "text.color": INK})



def complete(jsonl_path, n_rows):
    """True when the run has all the episodes its config asked for (arms still running are left out of every table)."""
    cfg = jsonl_path[:-len(".jsonl")] + ".config.json"
    try:
        return n_rows >= int(json.load(open(cfg))["n"])
    except (OSError, KeyError, ValueError):
        return False

def load(name):
    p = os.path.join(RES, f"{name}.jsonl")
    if not os.path.exists(p):
        return None
    R = [json.loads(l) for l in open(p) if l.strip()]
    return R if complete(p, len({r["seed"] for r in R})) else None     # arms still running are left out


def sr(R):
    k, n = sum(r["success"] for r in R), len(R)
    lo, hi = wilson(k, n)
    return 100 * k / n, lo, hi, n


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def fig1():
    conds = [c for c in CONDS if load(f"e1_{c}_none")]
    if not conds:
        return
    arms = [("none", "No detection", GREY)] + [(j, lab, SLOT[i]) for i, (j, lab) in enumerate(JUDGES)]
    arms = [a for a in arms if any(load(f"e1_{c}_{a[0]}") for c in conds)]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    w = 0.8 / len(arms)
    for i, (j, lab, col) in enumerate(arms):
        xs, ys, los, his = [], [], [], []
        for ci, c in enumerate(conds):
            R = load(f"e1_{c}_{j}")
            if R is None:
                continue
            p, lo, hi, _ = sr(R)
            xs.append(ci - 0.4 + w * (i + 0.5)); ys.append(p); los.append(p - lo); his.append(hi - p)
        ax.errorbar(xs, ys, yerr=[los, his], fmt="o", ms=6, color=col, ecolor=col, elinewidth=1.5, capsize=0,
                    label=tr(lab), mec="white", mew=1.0)
        for x, y, h in zip(xs, ys, his):   # above the CI top: beside the marker it collides with the next arm
            ax.annotate(f"{y:.1f}", (x, y + h), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom",
                        fontsize=6, color=INK2)
    ax.set_xticks(range(len(conds)), [c.upper() for c in conds])
    ax.set_xlim(-0.5, len(conds) - 0.5)
    ax.set_ylabel(tr("S2 success (%)"))
    ax.set_ylim(0, 80)
    title(ax, "S2 success by condition and judge (restart recovery, N = 200 per arm, 95% CI)")
    ax.legend(ncol=len(arms), loc="upper left", fontsize=8, handletextpad=0.2, columnspacing=1.0)
    save(fig, "fig1_success_by_condition")


def windows(R):
    """Per lift window (Jd checks numbered from 1): (false alarm before any GT drop, GT drop present, GT drop
    never detected in the window)."""
    out = []
    for r in R:
        cur = None
        for e in r["events"]:
            if e["pt"] != "Jd":
                continue
            if e["check"] == 1:
                if cur:
                    out.append(cur)
                cur = {"fa": False, "drop": False, "det": False}
            if e["gt"] == "ok" and e["dec"] == "dropped" and not cur["drop"]:
                cur["fa"] = True
            if e["gt"] == "dropped":
                cur["drop"] = True
                cur["det"] = cur["det"] or e["dec"] == "dropped"
        if cur:
            out.append(cur)
    n = len(out)
    nd = sum(w["drop"] for w in out)
    fa = sum(w["fa"] for w in out) / max(1, n)
    miss = sum(1 for w in out if w["drop"] and not w["det"]) / max(1, nd)
    return fa, miss


def fig2():
    base, gt = load("e1_c0_none"), load("e1_c0_gt")
    if base is None or gt is None:
        return
    modes = [("nsym", "symmetric", SLOT[0]), ("nfa", "false alarms only", SLOT[1]), ("nmiss", "misses only", SLOT[2])]
    have = [m for m in modes if any(load(f"e1_c0_{m[0]}{p}") for p in ("01", "03"))]
    if not have:
        return
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    g = sr(gt)[0]
    ax.axhline(sr(base)[0], color=GREY, lw=1.2, ls="--")
    ax.annotate(f"{tr('no detection')} {sr(base)[0]:.1f}%", (0.31, sr(base)[0]), xytext=(0, -3), textcoords="offset points",
                ha="right", va="top", fontsize=7, color=INK2)
    ends = []
    for m, lab, col in have:
        xs, ys = [0.0], [g]
        for p, x in (("01", 0.1), ("03", 0.3)):
            R = load(f"e1_c0_{m}{p}")
            if R is not None:
                xs.append(x); ys.append(sr(R)[0])
        ax.plot(xs, ys, "-o", color=col, lw=2, ms=6, mec="white", mew=1.0, label=tr(lab))
        ends.append([ys[-1], ys[-1], lab, xs[-1]])
    ends.sort()                                   # end labels: keep >= 3 pp apart so they never overlap
    for i in range(1, len(ends)):
        ends[i][1] = max(ends[i][1], ends[i - 1][1] + 3.0)
    for y0, yl, lab, x0 in ends:
        ax.annotate(tr(lab), (x0, y0), xytext=(x0 + 0.008, yl), textcoords="data", va="center", fontsize=7, color=INK)
    nj = 0
    for j, lab in (("exec", "Exec"), ("vlm", "VLM"), ("fusion", "Fusion")):
        R = load(f"e1_c0_{j}")
        if R is None:
            continue
        fa, miss = windows(R)
        x, y = fa + miss, sr(R)[0]
        ax.plot([x], [y], marker="D", ms=7, color=INK, mec="white", mew=1.0, ls="none")
        # each label beside its own marker (leader lines never cross): Exec below the curves, Fusion above, VLM upper right
        lx, ly, ha = {"exec": (0.0, 30.0, "left"), "fusion": (x, y + 10.0, "center"), "vlm": (x + 0.006, y + 5.0, "left")}[j]
        ax.annotate(f"{tr(lab)} ({tr('FA')} {fa:.2f}, {tr('miss')} {miss:.2f})", (x, y), xytext=(lx, ly), textcoords="data",
                    va="center", ha=ha, fontsize=6.5, color=INK,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6, shrinkA=2, shrinkB=5))
        nj += 1
    ax.annotate(f"GT {g:.1f}%", (0, g), xytext=(-3, 6), textcoords="offset points", fontsize=7, color=INK2)
    ax.set_xlabel(tr("judge error rate (per lift window for Jd, per decision for J1/J3)"))
    ax.set_ylabel(tr("S2 success (%)"))
    ax.set_xlim(-0.02, 0.36)
    ax.set_ylim(0, 60)
    title(ax, "C0 success vs judge error rate (NoisyGT, restart; ◆ real judges)")
    save(fig, "fig2_error_curve")


def first_state(R):
    c = collections.Counter()
    for r in R:
        j3 = [e for e in r["events"] if e["pt"] == "J3"]
        if j3:
            c[(j3[0]["ftype"], j3[0]["ostate"])] += 1
    return c


def fig3():
    conds = [c for c in CONDS if load(f"e1_{c}_gt")]
    if not conds:
        return
    cats = [("holding", "holding (recoverable)", SLOT[2]), ("standing", "standing (recoverable)", SLOT[0]),
            ("toppled", "toppled (not recoverable)", GREY_L)]
    rows = []
    for c in conds:
        st = first_state(load(f"e1_{c}_gt"))
        for ft in ("grasp_fail", "lift_drop", "false_alarm"):
            n = sum(v for (f, _), v in st.items() if f == ft)
            if n:
                rows.append((f"{c.upper()} {tr(ft.replace('_', ' '))}", ft, st, n))
    fig, ax = plt.subplots(figsize=(6.0, 0.42 * len(rows) + 1.0))
    for i, (lab, ft, st, n) in enumerate(rows):
        left = 0
        for k, _, col in cats:
            v = st.get((ft, k), 0)
            if v:
                ax.barh(i, v, left=left, color=col, height=0.62, edgecolor="white", linewidth=2)
                if v >= 4:
                    ax.text(left + v / 2, i, str(v), ha="center", va="center", fontsize=7, color=INK)
                left += v
        rec = st.get((ft, "holding"), 0) + st.get((ft, "standing"), 0)
        ax.text(left + 1, i, f"{100 * rec / n:.0f}% {tr('recoverable')}", va="center", fontsize=7, color=INK2)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_xlim(0, 1.25 * max(r[3] for r in rows))      # room for the "% recoverable" labels
    ax.invert_yaxis()
    cats = [cc for cc in cats if any(st.get((ft, cc[0]), 0) for _, ft, st, _ in rows)]   # legend: present states only
    ax.set_xlabel(tr("episodes (first failure decision, GT arm)"))
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=col) for _, _, col in cats], labels=[tr(l) for _, l, _ in cats],
              ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18 if len(rows) > 4 else -0.3), fontsize=7)
    title(ax, "Object state at the first failure decision, by failure type and condition")
    save(fig, "fig3_failure_state")


def fig4():
    acts = [("restart", "e1_{c}_gt", SLOT[0]), ("backtrack", "e1b_{c}_bt_gt", SLOT[1]),
            ("select", "e1b_{c}_sel_gt", SLOT[2])]
    conds = [c for c in CONDS if any(load(a[1].format(c=c)) for a in acts[1:])]
    if not conds:
        return
    groups = [(c, ft) for c in conds for ft in ("grasp_fail", "lift_drop")]
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    w = 0.8 / len(acts)
    for i, (lab, pat, col) in enumerate(acts):
        for gi, (c, ft) in enumerate(groups):
            R = load(pat.format(c=c))
            if R is None:
                continue
            E = [r for r in R if r["recs"] and r["recs"][0]["ftype"] == ft]
            if not E:
                continue
            k = sum(r["success"] for r in E)
            x = gi - 0.4 + w * (i + 0.5)
            ax.bar(x, 100 * k / len(E), width=0.8 * w, color=col, edgecolor="white", linewidth=2,
                   label=tr(lab) if gi == 0 else None)
            ax.text(x, 100 * k / len(E) + 1, f"{k}/{len(E)}", ha="center", fontsize=6.5, color=INK2)
    ax.set_xticks(range(len(groups)), [f"{c.upper()}\n{tr(ft.replace('_', ' '))}" for c, ft in groups])
    ax.set_ylabel(tr("episode success after\nthe first recovery (%)"))
    ax.set_xlim(-0.5, len(groups) - 0.5)
    ax.set_ylim(0, 100)
    ax.legend(ncol=3, loc="upper right", fontsize=8)
    title(ax, "Success after recovery, by recovery action and failure type (GT judge)")
    save(fig, "fig4_retry_by_action")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["en", "ko"], default="en", help="ko: Korean labels, no in-image titles, figs/ko/")
    LANG = ap.parse_args().lang
    if LANG == "ko":
        OUT = os.path.join(OUT, "ko")
        from matplotlib import font_manager
        font_manager.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
        plt.rcParams["font.family"] = [font_manager.FontProperties(
            fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc").get_name()]
        plt.rcParams["axes.unicode_minus"] = False
    for f in (fig1, fig2, fig3, fig4):
        f()

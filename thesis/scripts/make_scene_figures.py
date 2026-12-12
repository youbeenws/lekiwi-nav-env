#!/usr/bin/env python3
"""Thesis scene figures from rendered frames (Korean labels, 300 dpi PNG + PDF, thesis/results/figs/ko/).

  fig6_4_camera_lag   : same moment, wrist and base cameras: before the move (reference), after the move with 2
                        renders (old capture: still shows the previous state) and with 6 renders (current capture).
                        Source: thesis/scripts/cam_latency_diag.py --save_dir thesis/data/figsrc/camlag (trial 0).
  fig6_5_same_seed    : the same test seed (illustrative example) without detection and with GT restart, frames at
                        chosen steps. Source: thesis/scripts/render_episode_frames.py -> thesis/data/figsrc/frames/.
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from PIL import Image  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(REPO, "thesis", "data", "figsrc")
OUT = os.path.join(REPO, "thesis", "results", "figs", "ko")
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
font_manager.fontManager.addfont(FONT)
plt.rcParams.update({"font.family": [font_manager.FontProperties(fname=FONT).get_name()], "font.size": 9,
                     "axes.unicode_minus": False})


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def fig6_4(trial=0):
    d = os.path.join(SRC, "camlag")
    cols = [("before_move", "이동 전 (기준 장면)"), ("render02", "이동 후 렌더 2회\n(보정 전: 이전 장면이 나옴)"),
            ("render06", "이동 후 렌더 6회\n(보정 후: 현재 장면)")]
    rows = [("wrist", "손목 카메라"), ("base", "베이스 카메라")]
    fig, axs = plt.subplots(len(rows), len(cols), figsize=(6.3, 3.0))
    for i, (cam, rl) in enumerate(rows):
        for j, (k, cl) in enumerate(cols):
            ax = axs[i][j]
            ax.imshow(Image.open(os.path.join(d, f"t{trial}_{cam}_{k}.png")))
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if i == 0:
                ax.set_title(cl, fontsize=8)
            if j == 0:
                ax.set_ylabel(rl, fontsize=8)
    fig.subplots_adjust(wspace=0.04, hspace=0.06)
    save(fig, "fig6_4_camera_lag")


def crop_box(paths, pad=0.08):
    """One crop for all frames of a row: the union of non-background pixels (robot + bottle), padded."""
    import numpy as np
    x0 = y0 = 10 ** 9
    x1 = y1 = 0
    for p in paths:
        a = np.asarray(Image.open(p).convert("L"), dtype=np.int16)
        bg = np.median(a)
        m = np.abs(a - bg) > 25
        ys, xs = np.nonzero(m)
        if len(xs):
            x0, x1 = min(x0, xs.min()), max(x1, xs.max())
            y0, y1 = min(y0, ys.min()), max(y1, ys.max())
    w, h = x1 - x0, y1 - y0
    W, H = Image.open(paths[0]).size
    return (int(max(0, x0 - pad * w)), int(max(0, y0 - pad * h)), int(min(W, x1 + pad * w)),
            int(min(H, y1 + pad * h)))


def bottle_xy(img):
    """Centroid of the bottle's blue label (the only saturated blue in the grey scene), or None."""
    import numpy as np
    a = np.asarray(img.convert("RGB"), dtype=np.int16)
    m = (a[..., 2] - a[..., 0] > 40) & (a[..., 2] - a[..., 1] > 25)
    ys, xs = np.nonzero(m)
    return (float(xs.mean()), float(ys.mean())) if len(xs) >= 6 else None


def fig6_5(seed, none_steps, gt_steps, none_lab, gt_lab):
    rows = [(f"c0_none_{seed}", none_steps, none_lab, "감지 없음"), (f"c0_gt_{seed}", gt_steps, gt_lab, "GT 판정\n+ 재시작")]
    n = max(len(none_steps), len(gt_steps))
    allp = [os.path.join(SRC, "frames", d, f"{t:05d}.png") for d, ts, _, _ in rows for t in ts]
    box = crop_box(allp)
    fig, axs = plt.subplots(2, n, figsize=(6.3, 2.6))
    for i, (d, ts, labs, rl) in enumerate(rows):
        for j in range(n):
            ax = axs[i][j]
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if j < len(ts):
                im = Image.open(os.path.join(SRC, "frames", d, f"{ts[j]:05d}.png")).crop(box)
                ax.imshow(im)
                b = bottle_xy(im)
                if b is not None:        # mark the bottle: small and often partly hidden by the arm
                    ax.add_patch(plt.Circle(b, radius=0.06 * im.size[0], fill=False, ec="#f47230", lw=1.2))
                ax.set_title(f"{ts[j]}스텝\n{labs[j]}", fontsize=7)
            if j == 0:
                ax.set_ylabel(rl, fontsize=8)
    fig.subplots_adjust(wspace=0.04, hspace=0.35)
    fig.text(0.5, 0.0, "주황색 원: 약병 위치", ha="center", fontsize=7, color="#666666")
    save(fig, "fig6_5_same_seed")


def fig4_1():
    """Robot renders (front / side / front-left), rendered by render_episode_frames.py --portrait."""
    d = os.path.join(SRC, "robot")
    views = [("front", "(a) 정면"), ("side", "(b) 측면"), ("front_left", "(c) 대각")]
    ims = [Image.open(os.path.join(d, f"robot_{v}.png")) for v, _ in views]
    box = crop_box([os.path.join(d, f"robot_{v}.png") for v, _ in views], pad=0.12)
    fig, axs = plt.subplots(1, 3, figsize=(6.3, 1.9))
    os.makedirs(OUT, exist_ok=True)
    for ax, im, (v, lab) in zip(axs, ims, views):
        c = im.crop(box)
        c.save(os.path.join(OUT, f"fig4_1_robot_{v}.png"), dpi=(300, 300))
        ax.imshow(c)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_xlabel(lab, fontsize=8)
    fig.subplots_adjust(wspace=0.04)
    save(fig, "fig4_1_robot")


def fig4_4(d="s4_cal_100000", s2_steps=440):
    """S4 place phases of one calibration seed (100000, place_rest), world-fixed camera placed at the hand-off.
    Frame names are global steps (S2 440 + S4); the S4 step is shown. Phase steps from the trace
    (thesis/data/traces/figframes_s4/100000.npz): phase B 392, bottle on the floor 1042, gripper opens 1120,
    place_rest 1630."""
    steps = [500, 830, 1440, 1560, 2070]
    labs = ["병을 든 채 컵으로 접근", "컵 앞 도착", "팔을 내려 병을 바닥에", "그리퍼 열기", "팔을 거둠, 병 서 있음"]
    paths = [os.path.join(SRC, "frames", d, f"{t:05d}.png") for t in steps]
    box = (230, 250, 1170, 600)       # fixed: robot path + cup + bottle (crop_box keeps the whole floor here)
    fig, axs = plt.subplots(1, len(steps), figsize=(6.3, 1.55))
    for ax, t, lab, pth in zip(axs, steps, labs, paths):
        im = Image.open(pth).crop(box)
        ax.imshow(im)
        b = bottle_xy(im)
        if b is not None:
            ax.add_patch(plt.Circle(b, radius=0.06 * im.size[0], fill=False, ec="#f47230", lw=1.2))
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(f"S4 {t - s2_steps}스텝\n{lab}", fontsize=7)
    fig.subplots_adjust(wspace=0.04)
    fig.text(0.5, 0.2, "주황색 원: 약병 위치 (보정 시드 100000, 성공)", ha="center", fontsize=7, color="#666666")
    save(fig, "fig4_4_place_phases")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="fig6_4 or fig6_5")
    a = ap.parse_args()
    if a.only in ("", "fig4_1"):
        fig4_1()
    if a.only in ("", "fig4_4"):
        fig4_4()
    if a.only in ("", "fig6_4"):
        fig6_4()
    if a.only in ("", "fig6_5"):
        # test seed 300054 (illustrative example). Steps from the experiment records: held 208-214, GT Jd drop
        # decision 232, restart 141 steps, success 779; no detection: toppled 484, stopped 584 (= topple + 100).
        fig6_5(300054, [210, 230, 400, 490, 580], [210, 230, 320, 560, 770],
               ["파지", "들기 중 낙하", "정책이 계속 시도", "병이 쓰러짐", "종료(쓰러진 뒤 100스텝)"],
               ["파지", "낙하 판정(232)", "재시작: 주행", "다시 파지", "성공(779)"])

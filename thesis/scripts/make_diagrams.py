#!/usr/bin/env python3
"""Thesis diagrams (Korean, 300 dpi PNG + PDF, thesis/results/figs/ko/). Content follows the code:
  fig5_2_recovery_fsm : thesis/src/rec_runner.py (J1 / Jd decision, J3, retry limits, recovery actions, budget)
  fig4_2_task_flow    : the S1-S4 task and where this thesis acts on each skill
  fig1_1_concept      : skill policy + judges + recovery loop
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(REPO, "thesis", "results", "figs", "ko")
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
font_manager.fontManager.addfont(FONT)
plt.rcParams.update({"font.family": [font_manager.FontProperties(fname=FONT).get_name()], "font.size": 8,
                     "axes.unicode_minus": False})
BLUE, ORANGE, GREEN, GREY, LGREY, INK = "#257de0", "#f47230", "#00b894", "#8a8a8a", "#cfcfcf", "#333333"


def box(ax, x, y, w, h, text, ec=INK, fc="white", lw=1.0, fs=8, bold=False, round_=0.02):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={round_}",
                                ec=ec, fc=fc, lw=lw))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=INK, fontweight="bold" if bold else "normal",
            linespacing=1.3)


def arrow(ax, p, q, label="", lpos=0.5, loff=(0.0, 0.0), color=INK, rad=0.0, fs=7):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, lw=0.9, color=color,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))
    if label:
        x = p[0] + (q[0] - p[0]) * lpos + loff[0]
        y = p[1] + (q[1] - p[1]) * lpos + loff[1]
        ax.text(x, y, label, ha="center", va="center", fontsize=fs, color=INK,
                bbox=dict(fc="white", ec="none", pad=0.6))


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def fig5_2():
    fig, ax = canvas(6.3, 5.0)
    # column x positions
    xl, xc, xr = 1.2, 3.15, 5.25
    box(ax, xc, 4.65, 1.9, 0.42, "S2 정책 실행\n(확산 정책 + 잔차 정책)", ec=BLUE, lw=1.4)
    box(ax, xr, 4.65, 1.45, 0.42, "성공\n200스텝 연속 쥐기", ec=GREEN, lw=1.4)
    arrow(ax, (xc + 0.95, 4.65), (xr - 0.725, 4.65), "계속 쥠", loff=(0, 0.2))
    box(ax, xc, 3.75, 2.6, 0.55,
        "실패 판정\nJ1: 시도 끝(그리퍼 닫힘·팔 정지) 파지 여부\nJd: 들어 올리는 중 낙하 여부", ec=ORANGE, lw=1.4, fs=7.5)
    arrow(ax, (xc, 4.44), (xc, 4.03))
    box(ax, xc, 2.75, 2.2, 0.5, "J3: 물체 상태\n(서 있음 / 쓰러짐 / 미상)", ec=ORANGE, lw=1.4)
    arrow(ax, (xc, 3.47), (xc, 3.0), "실패", loff=(0.22, 0))
    # no failure -> back to policy
    arrow(ax, (xc - 1.3, 3.75), (xc - 0.95, 4.55), "실패 아님", lpos=0.45, loff=(-0.45, 0), rad=-0.35)
    box(ax, xr, 2.75, 1.2, 0.42, "종료 (실패)", ec=GREY, fc="#f3f3f3")
    arrow(ax, (xc + 1.1, 2.75), (xr - 0.6, 2.75), "쓰러짐", loff=(0, 0.2))
    box(ax, xc, 1.85, 2.6, 0.5, "재시도 한도 확인\n들기 중 낙하·미상 1회, 파지 실패 2회", lw=1.0, fs=7.5)
    arrow(ax, (xc, 2.5), (xc, 2.1), "서 있음·미상", loff=(0.45, 0))
    arrow(ax, (xc + 1.3, 1.85), (xr, 2.54), "초과", lpos=0.45, loff=(0.1, 0.12), rad=0.25)
    # recovery actions
    box(ax, xc, 0.72, 4.9, 0.95, "", ec=BLUE, lw=1.4)
    ax.text(xc, 1.08, "복구 동작 (모두 env.step으로만 실행, 순간이동 없음)", ha="center", va="center", fontsize=7.5)
    box(ax, xc - 1.6, 0.6, 1.5, 0.5, "재시작\n그리퍼 열고 팔 초기 자세,\n관측된 물체 쪽으로 주행", fs=6.5)
    box(ax, xc, 0.6, 1.5, 0.5, "되짚기\n최근 K = 25스텝의 팔·그리퍼\n위치와 베이스 명령을 역순으로", fs=6.0)
    box(ax, xc + 1.6, 0.6, 1.5, 0.5, "선택형\n물체가 그리퍼 가까이면\n되짚기, 아니면 재시작", fs=6.5)
    arrow(ax, (xc, 1.6), (xc, 1.2), "한도 이내", loff=(0.4, 0))
    # back to policy (left side)
    ax.add_patch(FancyArrowPatch((xc - 2.45, 0.72), (xc - 0.95, 4.75), arrowstyle="-|>", mutation_scale=8, lw=0.9,
                                 color=BLUE, connectionstyle="arc3,rad=-0.55", shrinkA=0, shrinkB=0))
    ax.text(0.95, 2.0, "정책으로\n복귀", ha="center", va="center", fontsize=7, color=INK)
    ax.text(xr, 4.05, "어느 단계든 총 예산\n4200스텝을 넘기면\n종료 (실패)", ha="center", va="center", fontsize=6.5, color=GREY)
    save(fig, "fig5_2_recovery_fsm")


def fig4_2():
    fig, ax = canvas(6.3, 2.3)
    xs = [0.85, 2.4, 3.95, 5.5]
    names = ["S1 탐색", "S2 접근·파지", "S3 운반", "S4 접근·놓기"]
    ends = ["시작: 임의 위치\n끝: VLM이 약병 발견", "끝: 200스텝\n연속 쥐기", "끝: VLM이\n컵 발견", "끝: 컵 옆에 놓고\n팔 정리"]
    for x, n, e in zip(xs, names, ends):
        box(ax, x, 1.55, 1.3, 0.5, n, ec=BLUE, lw=1.4, fs=8.5, bold=True)
        ax.text(x, 0.98, e, ha="center", va="center", fontsize=6.5, color=INK, linespacing=1.3)
    for a, b in zip(xs[:-1], xs[1:]):
        arrow(ax, (a + 0.65, 1.55), (b - 0.65, 1.55))
    # what this thesis does on each skill
    tag = [(xs[1], "실패 감지·복구\n(실험 1·1b, 재학습 없음)", ORANGE), (xs[2], "실패 원인 분석 →\n재학습(4장 5절)", GREEN),
           (xs[3], "재학습 + 실패 감지·복구\n(실험 2)", GREEN)]
    for x, t, c in tag:
        box(ax, x, 0.32, 1.45, 0.42, t, ec=c, lw=1.2, fs=6.3)
    ax.text(xs[0], 0.32, "이 논문에서 다루지 않음", ha="center", va="center", fontsize=6.3, color=GREY)
    save(fig, "fig4_2_task_flow")


def fig1_1():
    fig, ax = canvas(6.3, 2.6)
    ax.set_xlim(0, 6.6)
    box(ax, 1.0, 1.9, 1.5, 0.55, "스킬 정책\n(모방학습 + 잔차 RL)", ec=BLUE, lw=1.4)
    box(ax, 3.15, 1.9, 1.5, 0.55, "로봇·환경\n(Isaac Sim)", lw=1.0)
    arrow(ax, (1.75, 1.95), (2.4, 1.95), "행동", loff=(0, 0.13))
    arrow(ax, (2.4, 1.8), (1.75, 1.8), "관측", loff=(0, -0.13))
    box(ax, 5.3, 2.15, 1.6, 0.42, "실행 피드백\n(그리퍼·접촉력)", ec=ORANGE, lw=1.2, fs=7)
    box(ax, 5.3, 1.6, 1.6, 0.42, "VLM\n(카메라 이미지)", ec=ORANGE, lw=1.2, fs=7)
    arrow(ax, (3.9, 2.0), (4.5, 2.15))
    arrow(ax, (3.9, 1.8), (4.5, 1.6))
    box(ax, 5.3, 0.6, 1.6, 0.5, "판정\n실패? 물체 상태?", ec=ORANGE, lw=1.4, fs=7)
    arrow(ax, (5.3, 1.39), (5.3, 0.85))
    arrow(ax, (6.1, 2.15), (6.1, 0.65), rad=-0.45)     # execution feedback also feeds the decision
    box(ax, 2.1, 0.6, 2.2, 0.5, "복구 동작\n재시작 / 되짚기 / 선택형 / 종료", ec=BLUE, lw=1.4, fs=7)
    arrow(ax, (4.5, 0.6), (3.2, 0.6), "실패", loff=(0, 0.13))
    arrow(ax, (1.0, 0.85), (1.0, 1.62), "정책 재개", loff=(-0.42, 0))
    save(fig, "fig1_1_concept")


def fig5_1():
    """Failure taxonomy (paper.md §6 table): type, GT definition, the judgment point that catches it; object state."""
    fig, ax = canvas(6.3, 4.1)
    box(ax, 1.55, 3.8, 2.9, 0.36, "S2 접근·파지 실패", ec=BLUE, lw=1.4, bold=True)
    box(ax, 4.75, 3.8, 2.9, 0.36, "S4 접근·놓기 실패", ec=BLUE, lw=1.4, bold=True)
    s2 = [("잡기 실패", "그리퍼는 닫혔지만 쥐지 못함", "J1"), ("들다 떨어뜨림", "쥐었다가 놓침", "Jd"),
          ("접근 중 넘어뜨림", "그리퍼가 닫히기 전에 쓰러짐", "J1\n(시도 한도)"), ("시간 초과", "한도 안에 그리퍼를 닫지 않음", "J1\n(시도 한도)")]
    s4 = [("쥔 채 정지·시간 초과", "단계가 오래 멈춤", "Js"), ("떨어뜨림", "놓기 단계 전에 놓침", "Jd"),
          ("잘못 놓음", "놓은 뒤 컵 0.18 m 안에 서 있지 않음", "J4")]
    for col, items in ((1.55, s2), (4.75, s4)):
        for i, (n, d, j) in enumerate(items):
            y = 3.25 - i * 0.55
            box(ax, col - 0.35, y, 2.2, 0.42, f"{n}\n{d}", fs=6.8)
            box(ax, col + 1.1, y, 0.62, 0.38, j, ec=ORANGE, lw=1.1, fs=6.0)
    # object state at the failure decision
    box(ax, 3.15, 0.75, 6.0, 1.0, "", ec=INK, lw=0.8)
    ax.text(3.15, 1.08, "실패 판정 시점의 물체 상태 (J3, 직립도 0.7 기준)", ha="center", va="center", fontsize=7.5)
    box(ax, 1.25, 0.72, 1.6, 0.34, "쥐고 있음", ec=GREEN, lw=1.3, fs=7.5)
    box(ax, 3.15, 0.72, 1.6, 0.34, "서 있음", ec=GREEN, lw=1.3, fs=7.5)
    box(ax, 5.05, 0.72, 1.6, 0.34, "쓰러짐", ec=GREY, fc="#f3f3f3", lw=1.3, fs=7.5)
    ax.text(2.2, 0.42, "복구 가능 (학습한 시작 상태로 되돌릴 수 있음)", ha="center", va="center", fontsize=6.5, color=INK)
    ax.text(5.05, 0.42, "복구 불가 (새 스킬 필요)", ha="center", va="center", fontsize=6.5, color=INK)
    arrow(ax, (3.15, 1.5), (3.15, 1.27))
    save(fig, "fig5_1_failure_taxonomy")


def fig2_1():
    """Diffusion policy inference: noise -> K denoising steps conditioned on the observation -> action chunk -> execute 8."""
    fig, ax = canvas(6.3, 1.85)
    box(ax, 0.7, 1.45, 1.1, 0.5, "관측 o_t\n(관절·물체·베이스)", fs=7)
    box(ax, 0.7, 0.55, 1.1, 0.42, "가우시안 잡음\nA^K ~ N(0, I)", fs=7)
    xs = [2.05, 3.05, 4.05]
    labs = ["A^K", "A^(K−1)", "A^0"]
    for x, l in zip(xs, labs):
        box(ax, x, 0.55, 0.75, 0.42, l, ec=BLUE, lw=1.2, fs=7.5)
    arrow(ax, (1.25, 0.55), (xs[0] - 0.375, 0.55))
    arrow(ax, (xs[0] + 0.375, 0.55), (xs[1] - 0.375, 0.55))
    arrow(ax, (xs[1] + 0.375, 0.55), (xs[2] - 0.375, 0.55))
    ax.text((xs[1] + xs[2]) / 2, 0.68, "⋯", ha="center", va="center", fontsize=9)
    box(ax, 3.05, 1.45, 2.6, 0.42, "잡음 예측망 ε_θ(A^k, k, o_t) (1차원 U-Net)", ec=BLUE, lw=1.2, fs=7)
    arrow(ax, (1.25, 1.45), (1.75, 1.45))
    for x in xs[:2]:
        arrow(ax, (x + 0.2, 1.24), (x + 0.45, 0.78), color=GREY)
    box(ax, 5.45, 0.55, 1.35, 0.6, "행동 청크 16스텝\n중 앞 8스텝 실행\n(행동 큐)", ec=GREEN, lw=1.2, fs=6.8)
    arrow(ax, (xs[2] + 0.375, 0.55), (5.45 - 0.675, 0.55))
    ax.text(3.05, 0.12, "잡음 제거를 K번 반복 (학습: 확산 단계 100, 실행: 추론 단계 4)", ha="center", va="center", fontsize=6.5, color=GREY)
    save(fig, "fig2_1_diffusion_policy")


def fig2_2():
    """Residual policy (ResiP): a = a_base + s * a_res, base = frozen diffusion BC, residual = PPO Gaussian policy."""
    fig, ax = canvas(6.3, 2.0)
    box(ax, 0.7, 1.0, 1.0, 0.45, "관측 o_t", fs=7.5)
    box(ax, 2.35, 1.5, 1.7, 0.5, "확산 정책 (고정)\n기본 행동 a_base", ec=BLUE, lw=1.2, fs=7)
    box(ax, 2.35, 0.45, 1.7, 0.55, "잔차 정책 (PPO 학습)\n입력: 정규화 관측 + a_base\n출력: a_res", ec=ORANGE, lw=1.2, fs=6.8)
    arrow(ax, (1.2, 1.1), (1.5, 1.45))
    arrow(ax, (1.2, 0.9), (1.5, 0.5))
    arrow(ax, (2.35, 1.25), (2.35, 0.73), color=GREY)
    ax.text(4.0, 1.0, "+", ha="center", va="center", fontsize=14)
    arrow(ax, (3.2, 1.5), (3.85, 1.1))
    arrow(ax, (3.2, 0.45), (3.85, 0.9))
    ax.text(3.78, 0.5, "× 스케일 s", ha="left", va="center", fontsize=6.5, color=INK)
    box(ax, 5.35, 1.0, 1.6, 0.55, "a = a_base + s · a_res\nS2 학습 s: 팔 0.20,\n그리퍼 0.30, 베이스 0.35", ec=GREEN, lw=1.2, fs=6.6)
    arrow(ax, (4.15, 1.0), (4.55, 1.0))
    save(fig, "fig2_2_residual_policy")


def fig4_3():
    """VIVA: VLM-driven skill state machine (vllm/vlm_orchestrator.py VIVAOrchestrator)."""
    fig, ax = canvas(6.3, 2.7)
    box(ax, 3.15, 2.35, 5.6, 0.48, "VLM (Qwen3-VL) — 입력: 베이스 카메라 이미지 + 로봇 상태 텍스트\n출력: 이동 명령 또는 TARGET_FOUND", ec=ORANGE, lw=1.3, fs=7)
    xs = [0.75, 2.35, 3.95, 5.55]
    names = ["S1 탐색", "S2 접근·파지", "S3 운반", "S4 접근·놓기"]
    for x, n in zip(xs, names):
        box(ax, x, 1.3, 1.25, 0.45, n, ec=BLUE, lw=1.3, fs=8, bold=True)
    conds = ["약병\nTARGET_FOUND", "들어 올린 자세\n+ 접촉 확인", "컵\nTARGET_FOUND"]
    for a, b, c in zip(xs[:-1], xs[1:], conds):
        arrow(ax, (a + 0.625, 1.3), (b - 0.625, 1.3))
        ax.text((a + b) / 2, 0.88, c, ha="center", va="center", fontsize=6.3, color=INK)
    for x in (xs[0], xs[2]):
        arrow(ax, (x, 2.1), (x, 1.53), color=ORANGE)
    ax.text(xs[3], 1.78, "그리퍼 열림 + 접촉 없음\n10스텝 → 완료", ha="center", va="center", fontsize=6.3)
    ax.text(3.15, 0.32, "실패를 판정하는 단계가 없다. S2는 병을 놓쳐도 완료 조건(들어 올린 자세 + 접촉)이나 시간 한도(1000스텝)까지 계속 돌고,",
            ha="center", va="center", fontsize=6.4, color=INK)
    ax.text(3.15, 0.12, "한도에 닿으면 과제 전체가 끝난다. S4는 병이 어디에 놓였는지 보지 않고 그리퍼가 열리면 완료로 본다.",
            ha="center", va="center", fontsize=6.4, color=INK)
    save(fig, "fig4_3_viva")


if __name__ == "__main__":
    fig2_1()
    fig2_2()
    fig4_3()
    fig5_1()
    fig5_2()
    fig4_2()
    fig1_1()

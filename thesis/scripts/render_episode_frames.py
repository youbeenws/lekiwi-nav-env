#!/usr/bin/env python3
"""Third-person frames of one Exp1 episode, for thesis figures, WITHOUT changing the experiment code.

Runs the unmodified thesis/src/rec_runner.py (via runpy) with all its arguments, after putting a stand-in `cams`
module in sys.modules. The stand-in loads the real thesis/src/cams.py lazily (it needs the running Kit app) and
returns RobotCams with the third-person camera enabled; it also wraps env.step so that every --frame_every steps a
third-person frame is rendered and saved. Rendering does not change physics (the GT arm with cameras is bitwise equal
to the no-detection arm without them up to the first decision, RESULTS §3), so the episode is the same one as in the
experiment. The camera is world-fixed for the whole episode: placed at the first frame, looking at the midpoint of
robot and bottle from the side.

  run_isaac601.sh thesis/scripts/render_episode_frames.py --frame_every 20 --frame_dir thesis/data/figsrc/frames \
      -- --headless --enable_cameras --cams 1 --name figframes_c0_gt --split test --seed_list 300012 --judge gt ...
Arguments after "--" go to rec_runner.py unchanged. Use a --name not used by any experiment (its result files are
scratch).
"""
import importlib.util
import os
import runpy
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
SRC = os.path.join(REPO, "thesis", "src")

argv = sys.argv[1:]
if "--" not in argv:
    sys.exit("usage: render_episode_frames.py --frame_every K --frame_dir DIR -- <rec_runner args>")
mine, rest = argv[:argv.index("--")], argv[argv.index("--") + 1:]
opt = dict(zip(mine[::2], mine[1::2]))
EVERY = int(opt.get("--frame_every", 20))
FDIR = opt.get("--frame_dir", os.path.join(REPO, "thesis", "data", "figsrc", "frames"))
DIST = float(opt.get("--cam_dist", 1.9))
HEIGHT = float(opt.get("--cam_height", 1.3))
SCRIPT = opt.get("--script", "rec_runner.py")       # runner under thesis/src (rec_runner.py or rec_s4_runner.py)
CAM_MODE = opt.get("--cam_mode", "first")            # first: place at the first frame (robot-object); cup: place when
                                                     # the cup is within 1.5 m of the robot (S4 hand-off), frames from then
PORTRAIT = [v for v in opt.get("--portrait", "").split(",") if v]   # e.g. front,side: robot views at the first frame, then exit


def _real_cams():
    spec = importlib.util.spec_from_file_location("thesis_cams_real", os.path.join(SRC, "cams.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class _CamsModule(types.ModuleType):
    def __getattr__(self, name):
        if name != "RobotCams":
            return getattr(_real_cams(), name)
        real = _real_cams()

        class RobotCamsWithFrames(real.RobotCams):
            def __init__(self, env, *a, **kw):
                kw["third"] = True
                super().__init__(env, *a, **kw)
                self._t = 0
                self._placed = False
                self._seed_tag = "ep"
                orig = env.step

                def step(action, *sa, **skw):
                    out = orig(action, *sa, **skw)
                    self._t += 1
                    if self._t % EVERY == 0:
                        self._frame()
                    return out
                env.step = step

            def _frame(self):
                import numpy as np
                from PIL import Image
                env = self.env
                if PORTRAIT:
                    self._portrait()
                    return
                if CAM_MODE == "cup":
                    r = env.robot.data.root_pos_w[0, :3].detach().cpu().numpy()
                    cup = env.dest_object_pos_w[0, :3].detach().cpu().numpy()
                    if not self._placed and float(np.hypot(*(cup[:2] - r[:2]))) > 1.5:
                        return
                if not self._placed:
                    r = env.robot.data.root_pos_w[0, :3].detach().cpu().numpy()
                    o = (env.dest_object_pos_w if CAM_MODE == "cup" else env.object_pos_w)[0, :3].detach().cpu().numpy()
                    c = (r + o) / 2.0
                    d = o[:2] - r[:2]
                    n = np.array([-d[1], d[0]]) / max(1e-6, float(np.hypot(*d)))   # side view, perpendicular
                    eye = (c[0] + DIST * n[0], c[1] + DIST * n[1], HEIGHT)
                    self.set_third_person(eye, (float(c[0]), float(c[1]), 0.15))
                    self._placed = True
                img = self.capture(keys=("third",), n_render=6).get("third")
                if img is not None:
                    os.makedirs(FDIR, exist_ok=True)
                    a = np.asarray(img)[..., :3].astype(np.uint8)
                    Image.fromarray(a).save(os.path.join(FDIR, f"{self._t:05d}.png"))

            def _portrait(self):
                """Robot-centred views (front = along the robot's forward axis, side = along its right axis)."""
                import numpy as np
                from PIL import Image
                from isaaclab.utils.math import quat_apply
                env = self.env
                r = env.robot.data.root_pos_w[0, :3]
                q = env.robot.data.root_quat_w[0:1]
                ax = {"front": quat_apply(q, r.new_tensor([[0.0, 1.0, 0.0]]))[0],     # body +y = forward
                      "side": quat_apply(q, r.new_tensor([[1.0, 0.0, 0.0]]))[0],      # body +x = right
                      "front_left": quat_apply(q, r.new_tensor([[-0.6, 0.8, 0.0]]))[0]}
                c = r.detach().cpu().numpy()
                os.makedirs(FDIR, exist_ok=True)
                for v in PORTRAIT:
                    d = ax[v].detach().cpu().numpy()
                    d = d[:2] / max(1e-6, float(np.hypot(*d[:2])))
                    self.set_third_person((c[0] + DIST * d[0], c[1] + DIST * d[1], HEIGHT),
                                          (float(c[0]), float(c[1]), 0.12))
                    img = self.capture(keys=("third",), n_render=8).get("third")
                    if img is not None:
                        Image.fromarray(np.asarray(img)[..., :3].astype(np.uint8)).save(os.path.join(FDIR, f"robot_{v}.png"))
                print("[portrait] saved", PORTRAIT, flush=True)
                os._exit(0)

        return RobotCamsWithFrames


sys.modules["cams"] = _CamsModule("cams")
sys.argv = [os.path.join(SRC, SCRIPT)] + rest
sys.path.insert(0, SRC)
runpy.run_path(os.path.join(SRC, SCRIPT), run_name="__main__")

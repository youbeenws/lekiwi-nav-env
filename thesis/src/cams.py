"""Robot cameras for the VLM judge and judgment-point images (paper §7.4, §9: render only at judgment steps).

  base  : created at runtime at the RealSense D455 mount of the robot USD (base_plate_layer1_v5, local
          (0, 0.124, 0.047); the D455 itself is a remote reference that does not load offline), looking forward
          (+y body) and pitched down by `pitch_deg`. Pinhole ~ D455 colour FOV (90 deg horizontal).
  wrist : the robot USD's wrist_camera prim.
  third : optional world-fixed third-person view (demo videos), placed by set_third_person().
Needs the app launched with --enable_cameras. capture() renders once (env.sim.render) and returns uint8 RGB arrays.
"""
from __future__ import annotations

import math

import numpy as np


class RobotCams:
    def __init__(self, env, width=640, height=400, pitch_deg=30.0, robot_prim="/World/envs/env_0/Robot", third=False):
        import omni.replicator.core as rep
        import omni.usd
        from pxr import Gf, UsdGeom

        self.env = env
        stage = omni.usd.get_context().get_stage()
        base_path = f"{robot_prim}/base_plate_layer1_v5/thesis_base_cam"
        cam = UsdGeom.Camera.Define(stage, base_path)
        cam.CreateFocalLengthAttr(10.0)
        cam.CreateHorizontalApertureAttr(20.0)     # 2*atan(10/10) = 90 deg horizontal
        cam.CreateVerticalApertureAttr(20.0 * height / width)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 50.0))
        xf = UsdGeom.Xformable(cam.GetPrim())
        xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.124, 0.047))
        a = math.radians(90.0 - pitch_deg)        # camera -Z -> body +Y, tilted down by pitch
        xf.AddOrientOp().Set(Gf.Quatf(math.cos(a / 2), math.sin(a / 2), 0.0, 0.0))
        wrist_path = f"{robot_prim}/Wrist_Roll_08c_v1/visuals/mesh_002_3/wrist_camera"
        self.paths = {"base": base_path, "wrist": wrist_path}
        if third:
            tp = "/World/thesis_third_cam"
            tc = UsdGeom.Camera.Define(stage, tp)
            tc.CreateFocalLengthAttr(18.0)
            tc.CreateHorizontalApertureAttr(20.955)
            tc.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100.0))
            self.paths["third"] = tp
            self._third = UsdGeom.Xformable(tc.GetPrim())
        self.rps, self.annots = {}, {}
        for k, pth in self.paths.items():
            res = (1280, 720) if k == "third" else (width, height)
            rp = rep.create.render_product(pth, res)
            an = rep.AnnotatorRegistry.get_annotator("rgb")
            an.attach([rp])
            self.rps[k], self.annots[k] = rp, an

    def set_third_person(self, eye, target):
        """Place the third-person camera at `eye` looking at `target` (world coordinates)."""
        from pxr import Gf
        e, t = np.asarray(eye, float), np.asarray(target, float)
        fwd = t - e
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, [0, 0, 1.0])
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        m = Gf.Matrix4d(right[0], right[1], right[2], 0, up[0], up[1], up[2], 0, -fwd[0], -fwd[1], -fwd[2], 0,
                        e[0], e[1], e[2], 1)
        self._third.ClearXformOpOrder()
        self._third.AddTransformOp().Set(m)

    def capture(self, keys=("base", "wrist"), n_render=2):
        for _ in range(n_render):        # first render after a pose change can lag one frame
            self.env.sim.render()
        out = {}
        for k in keys:
            d = self.annots[k].get_data()
            if d is None:
                out[k] = None
                continue
            a = np.asarray(d)
            out[k] = a[..., :3].astype(np.uint8) if a.ndim == 3 and a.size else None
        return out

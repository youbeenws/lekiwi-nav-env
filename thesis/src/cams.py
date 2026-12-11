"""Robot cameras for the VLM judge and judgment-point images (paper §7.4, §9: render only at judgment steps).

  base  : created at runtime at the RealSense D455 mount of the robot USD (base_plate_layer1_v5, local
          (0, 0.124, 0.047); the D455 itself is a remote reference that does not load offline), looking forward
          (+y body) and pitched down by `pitch_deg`. Pinhole ~ D455 colour FOV (90 deg horizontal).
  wrist : the robot USD's wrist_camera prim.
  third : optional world-fixed third-person view (demo videos), placed by set_third_person().
Needs the app launched with --enable_cameras. capture() renders 6 times (annotator latency, see capture) and returns uint8 RGB arrays.
"""
from __future__ import annotations

import math

import numpy as np


class RobotCams:
    def __init__(self, env, width=640, height=400, pitch_deg=30.0, robot_prim="/World/envs/env_0/Robot", third=False,
                 offset=(0.0, 0.15, 0.09)):
        import omni.replicator.core as rep
        import omni.usd
        from pxr import Gf, UsdGeom

        self.env = env
        stage = omni.usd.get_context().get_stage()
        # a camera prim created under a rigid body after the simulation started is not moved by physics (it stayed at
        # the robot's initial pose), so the base camera is a world prim posed from the base body before every capture
        base_path = "/World/thesis_base_cam"
        names = list(env.robot.data.body_names)
        self.base_body = names.index("base_plate_layer1_v5") if "base_plate_layer1_v5" in names else 0
        self.pitch = math.radians(pitch_deg)
        # base-body local eye position: just in front of / above the D455 mount (0, 0.124, 0.047), which is inside the
        # base plate mesh of this USD (renders black)
        self.offset = offset
        cam = UsdGeom.Camera.Define(stage, base_path)
        cam.CreateFocalLengthAttr(10.0)
        cam.CreateHorizontalApertureAttr(20.0)     # 2*atan(10/10) = 90 deg horizontal
        cam.CreateVerticalApertureAttr(20.0 * height / width)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 50.0))
        self._base_xf = UsdGeom.Xformable(cam.GetPrim())
        self._base_xf.ClearXformOpOrder()
        self._base_t = self._base_xf.AddTranslateOp()
        self._base_r = self._base_xf.AddOrientOp()
        self._base_t.Set(Gf.Vec3d(0.0, 0.0, 0.3))
        self._base_r.Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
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

    def world_pose(self, key="base"):
        import omni.usd
        from pxr import Usd, UsdGeom
        prim = omni.usd.get_context().get_stage().GetPrimAtPath(self.paths[key])
        m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        t = m.ExtractTranslation()
        fwd = m.TransformDir((0, 0, -1))
        return [round(float(x), 3) for x in t], [round(float(x), 3) for x in fwd]

    def _pose_base(self):
        """D455 mount: base-body local (0, 0.124, 0.047), looking along body +y, pitched down."""
        import torch
        from pxr import Gf
        d = self.env.robot.data
        p = d.body_pos_w[0, self.base_body].detach().cpu().double().numpy()
        q = d.body_quat_w[0, self.base_body].detach().cpu().double().numpy()   # w, x, y, z
        w, x, y, z = q
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        eye = p + R @ np.array(self.offset)
        c, s_ = math.cos(self.pitch), math.sin(self.pitch)
        fwd_b = np.array([0.0, c, -s_])          # body +y, tilted down
        up_b = np.array([0.0, s_, c])
        fwd, up = R @ fwd_b, R @ up_b
        right = np.cross(fwd, up)
        m = Gf.Matrix4d(right[0], right[1], right[2], 0, up[0], up[1], up[2], 0, -fwd[0], -fwd[1], -fwd[2], 0,
                        0, 0, 0, 1)
        qd = m.ExtractRotationQuat()
        im = qd.GetImaginary()
        self._base_t.Set(Gf.Vec3d(float(eye[0]), float(eye[1]), float(eye[2])))
        self._base_r.Set(Gf.Quatf(float(qd.GetReal()), float(im[0]), float(im[1]), float(im[2])))
        del torch

    def capture(self, keys=("base", "wrist"), n_render=6):
        if "base" in keys:
            self._pose_base()
        # the rgb annotators lag the scene: measured (thesis/scripts/cam_latency_diag.py, 3 trials) renders 1-2 after a
        # change return the previous frame, render 3 is mixed, from render 4 the image shows the current state (then
        # anti-aliasing settles: mean |diff| to the converged image <= 0.4 gray levels at 5-6). With the old n_render=2
        # every capture showed the state of the PREVIOUS capture.
        for _ in range(n_render):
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

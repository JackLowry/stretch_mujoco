"""Headless render test for world-fixed **auxiliary cameras**.

Exercises ``MujocoServerCameraManagerSync._render_aux_cameras`` directly (no full
``MujocoServer`` subprocess) against a tiny model that injects two extra cameras into the
worldbody, asserting the shared cameras dict is populated with correctly-shaped RGB /
depth / intrinsics and that the depth is physically sane (a camera 1.5 m above the floor
looking straight down reads ~1.5 m).

Requires an EGL-capable GPU (``MUJOCO_GL=egl``); run inside the spark/sim container::

    MUJOCO_GL=egl python -m pytest tests/test_aux_cameras.py -s
    # or plainly:
    MUJOCO_GL=egl python tests/test_aux_cameras.py
"""

import numpy as np

from stretch_mujoco.mujoco_server_camera_manager import MujocoServerCameraManagerSync


# A camera 1.5 m over the floor with default orientation looks straight down (-Z), so it
# sees the floor at ~1.5 m and a 0.2 m-tall box top at ~1.3 m. A second, RGB-only camera
# validates the modality gating.
_XML = """
<mujoco model="aux_cam_test">
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1"/>
    <geom name="floor" size="2 2 0.05" type="plane" rgba="0.3 0.3 0.3 1"/>
    <body name="box" pos="0 0 0.1">
      <geom type="box" size="0.1 0.1 0.1" rgba="0.8 0.2 0.2 1"/>
    </body>
    <camera name="aux_top" pos="0 0 1.5" fovy="58"/>
    <camera name="aux_top_rgbonly" pos="0 0 1.5" fovy="58"/>
  </worldbody>
</mujoco>
"""


class _FakeProxies:
    def __init__(self):
        self._cameras = {}


class _FakeServer:
    """Minimal stand-in for MujocoServer: just the attributes the camera manager reads."""

    def __init__(self, xml: str):
        import mujoco

        self.mjmodel = mujoco.MjModel.from_xml_string(xml)
        self.mjdata = mujoco.MjData(self.mjmodel)
        mujoco.mj_forward(self.mjmodel, self.mjdata)
        self.data_proxies = _FakeProxies()


def test_render_aux_cameras():
    server = _FakeServer(_XML)
    # cameras_to_use=[] -> no robot renderers created, so no StretchCameras model setup.
    mgr = MujocoServerCameraManagerSync(camera_hz=30, cameras_to_use=[], mujoco_server=server)

    cams = server.data_proxies._cameras
    cams["want_aux_cameras"] = True
    cams["aux_camera_specs"] = [
        {"name": "aux_top", "width": 320, "height": 240, "fovy": 58.0,
         "want_rgb": True, "want_depth": True, "depth_limit_m": None, "use_for_grasp": True},
        {"name": "aux_top_rgbonly", "width": 160, "height": 120, "fovy": 58.0,
         "want_rgb": True, "want_depth": False, "depth_limit_m": None, "use_for_grasp": False},
    ]

    mgr._render_aux_cameras()

    # RGB+depth camera at requested resolution.
    rgb = cams.get("aux_top_rgb")
    depth = cams.get("aux_top_depth")
    K = cams.get("aux_top_K")
    assert rgb is not None and rgb.shape == (240, 320, 3), f"rgb shape {None if rgb is None else rgb.shape}"
    assert rgb.dtype == np.uint8
    assert depth is not None and depth.shape == (240, 320), f"depth shape {None if depth is None else depth.shape}"
    assert depth.dtype == np.float32
    assert K is not None and np.asarray(K).shape == (3, 3)
    # Principal point == render center; focal from fovy+height.
    K = np.asarray(K)
    assert abs(K[0, 2] - 160) < 1e-6 and abs(K[1, 2] - 120) < 1e-6, f"cx/cy off: {K}"

    # Physical sanity: floor is 1.5 m below the camera, box top 1.3 m below.
    finite = depth[np.isfinite(depth) & (depth > 0)]
    assert finite.size > 0, "no valid depth pixels"
    assert 1.2 < float(np.median(finite)) < 1.6, f"median depth {np.median(finite):.3f} not ~1.3-1.5"
    assert float(finite.min()) < 1.45, "expected the nearer box top (~1.3 m) somewhere"

    # RGB-only camera: image present, depth absent.
    rgb2 = cams.get("aux_top_rgbonly_rgb")
    assert rgb2 is not None and rgb2.shape == (120, 160, 3)
    assert cams.get("aux_top_rgbonly_depth") is None, "rgb-only camera must not publish depth"
    assert cams.get("aux_top_rgbonly_K") is not None

    mgr.close()
    print("[ok] aux cameras render RGB+depth+K with sane depth; modality gating respected")


def test_want_gate_and_missing_camera():
    """No rendering when the want-flag is off; a spec naming an absent camera is skipped."""
    server = _FakeServer(_XML)
    mgr = MujocoServerCameraManagerSync(camera_hz=30, cameras_to_use=[], mujoco_server=server)
    cams = server.data_proxies._cameras

    # Want-flag off -> nothing rendered even with specs present.
    cams["aux_camera_specs"] = [
        {"name": "aux_top", "width": 64, "height": 48, "want_rgb": True, "want_depth": False}
    ]
    mgr._render_aux_cameras()
    assert cams.get("aux_top_rgb") is None, "want-gate should suppress rendering"

    # Enable, but include a bogus camera name: the good one still renders, no raise.
    cams["want_aux_cameras"] = True
    cams["aux_camera_specs"] = [
        {"name": "does_not_exist", "width": 64, "height": 48, "want_rgb": True, "want_depth": False},
        {"name": "aux_top", "width": 64, "height": 48, "want_rgb": True, "want_depth": False},
    ]
    mgr._render_aux_cameras()
    assert cams.get("aux_top_rgb") is not None and cams["aux_top_rgb"].shape == (48, 64, 3)
    assert cams.get("does_not_exist_rgb") is None

    mgr.close()
    print("[ok] want-gate + absent-camera resilience")


def main() -> int:
    test_render_aux_cameras()
    test_want_gate_and_missing_camera()
    print("\nALL FORK AUX-CAMERA RENDER CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

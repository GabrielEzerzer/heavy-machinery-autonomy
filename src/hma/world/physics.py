"""Fixed-step rigid bodies with a native MuJoCo snapshot for the viewer."""

import math
import re
from numbers import Real

import mujoco
import numpy as np

_STATE = mujoco.mjtState.mjSTATE_TIME | mujoco.mjtState.mjSTATE_PHYSICS
_SCENES = {
    "empty": ("", ""),
    "drop": (
        """
        <body name="ball" pos="0 0 2.5">
          <freejoint/>
          <geom type="sphere" size=".3" material="orange"/>
        </body>
        """,
        "",
    ),
    "slide": (
        """
        <body name="block" pos="-1.25 0 .25">
          <freejoint/>
          <geom type="box" size=".5 .35 .25" material="steel"
                priority="1" friction=".125" solref=".05 1"/>
        </body>
        """,
        'qvel="2.5 0 0 0 0 0"',
    ),
    "collision": (
        """
        <body name="striker" pos="-1.5 0 .375">
          <freejoint/>
          <geom type="sphere" size=".375" material="orange" condim="1"/>
        </body>
        <body name="target" pos=".25 0 .375">
          <freejoint/>
          <geom type="sphere" size=".375" material="steel" condim="1"/>
        </body>
        """,
        'qvel="2 0 0 0 0 0 0 0 0 0 0 0"',
    ),
}


def scene_xml(scene: str) -> str:
    if scene not in _SCENES:
        raise ValueError(f"Unknown scene {scene!r}")
    bodies, velocity = _SCENES[scene]
    return f"""
    <mujoco>
      <option timestep="{1 / 256}" gravity="0 0 -9.81" cone="elliptic"/>
      <statistic center="0 0 .75" extent="4.7"/>
      <visual>
        <headlight ambient=".45 .45 .45" diffuse=".18 .18 .18" specular="0 0 0"/>
        <quality shadowsize="2048"/>
      </visual>
      <asset>
        <texture name="grid" type="2d" builtin="flat" width="128" height="128"
                 rgb1=".75 .76 .77" mark="edge" markrgb=".55 .57 .59"/>
        <material name="floor" texture="grid" texuniform="true" texrepeat="2 2" specular="0"/>
        <material name="orange" rgba=".89 .42 .16 1" specular=".15"/>
        <material name="steel" rgba=".24 .45 .62 1" specular=".15"/>
      </asset>
      <default>
        <geom mass="1" solref=".012 1"/>
      </default>
      <worldbody>
        <light type="directional" pos="-3 -4 6" dir="3 4 -6" diffuse=".55 .54 .52"
               castshadow="true"/>
        <geom name="ground" type="plane" pos=".5 .5 0" size="0 0 .1" material="floor" condim="1"/>
        {bodies}
      </worldbody>
      <keyframe><key {velocity}/></keyframe>
    </mujoco>
    """


class _Cuda:
    def __init__(self, model: mujoco.MjModel, device: str):
        try:
            import mujoco_warp as mjw
            import warp as wp
        except ModuleNotFoundError as error:
            if error.name not in {"mujoco_warp", "warp"}:
                raise
            raise RuntimeError(
                'Install the GPU extra with python -m pip install -e ".[gpu]" '
                "or run with --device cpu."
            ) from error

        try:
            self.device = wp.get_device(device)
        except ValueError as error:
            raise RuntimeError(
                f"Cannot use {device}. Check the CUDA driver or run with --device cpu."
            ) from error
        with wp.ScopedDevice(self.device):
            self.model = mjw.put_model(model)
            self.data = (
                mjw.make_data(model, nconmax=128, njmax=400) if model.nu else mjw.make_data(model)
            )
            self.state = wp.empty((1, mujoco.mj_stateSize(model, _STATE)), dtype=float)
            with wp.ScopedCapture() as capture:
                mjw.step(self.model, self.data)
                mjw.get_state(self.model, self.data, self.state, _STATE)
            self.graph = capture.graph
            wp.capture_launch(self.graph)
            wp.synchronize_device(self.device)

    def reset(self) -> None:
        import mujoco_warp as mjw
        import warp as wp

        with wp.ScopedDevice(self.device):
            mjw.reset_data_keyframe(self.model, self.data, 0)

    def step(self, count: int, ctrl: np.ndarray | None = None) -> np.ndarray:
        import warp as wp

        with wp.ScopedDevice(self.device):
            if ctrl is not None:
                self.data.ctrl.assign(ctrl[None, :].astype(np.float32))
            for _ in range(count):
                wp.capture_launch(self.graph)
            if ctrl is not None and (flags := int(self.data.overflow.numpy()[0])):
                raise RuntimeError(f"CUDA dynamics overflow (flags {flags}). Discard this run.")
            return self.state.numpy()[0].astype(np.float64)


class World:
    """Advance on CUDA by default. The CPU reference runs only with device="cpu"."""

    def __init__(
        self,
        scene: str = "empty",
        *,
        device: str = "cuda:0",
        side_reach: bool = False,
        timestep: float | None = None,
    ):
        if device != "cpu" and not re.fullmatch(r"cuda:[0-9]+", device):
            raise ValueError("Expected cpu or cuda:<index>")
        if timestep is not None and (
            isinstance(timestep, bool)
            or not isinstance(timestep, Real)
            or not math.isfinite(timestep)
            or timestep <= 0
        ):
            raise ValueError("Expected a positive finite timestep")
        self.scene = scene
        self.side_reach = side_reach
        if scene == "support":
            from hma.world.support import support_model

            self.model = support_model(side_reach=side_reach)
        else:
            if side_reach:
                raise ValueError("Side reach requires the support scene")
            self.model = mujoco.MjModel.from_xml_string(scene_xml(scene))
        if timestep is not None:
            self.model.opt.timestep = timestep
        self.data = mujoco.MjData(self.model)
        self._cuda = None if device == "cpu" else _Cuda(self.model, device)
        self.reset()

    def reset(self) -> None:
        if self._cuda is not None:
            self._cuda.reset()
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        mujoco.mj_forward(self.model, self.data)

    def step(self, count: int = 1) -> None:
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError("Step count must be a positive integer")
        if self._cuda is None:
            mujoco.mj_step(self.model, self.data, nstep=count)
        else:
            state = self._cuda.step(count)
            mujoco.mj_setState(self.model, self.data, state, _STATE)
        mujoco.mj_forward(self.model, self.data)

"""Inspect a range of recorded dig states without advancing physics."""

from hma.world.dig import Dig


class Playback(Dig):
    def __init__(self, path, *, lane=0, tick=0, until=None):
        self.lane = lane
        self.start = tick
        self.until = until
        super().__init__(replay=path, lane=lane)

    def reset(self):
        if self.until is None:
            self.until = len(self.commands)
        if not 0 <= self.start <= self.until <= len(self.commands):
            raise ValueError(f"Expected 0 <= tick <= until <= {len(self.commands)}")
        self.seek(self.start)

    def seek(self, tick):
        """Rebuild the bed in recording order, including all intervening changes."""
        if not 0 <= tick <= self.until:
            raise ValueError("Tick outside playback range")
        super().reset()
        if tick:
            super().step(tick)

    @property
    def finished(self):
        return self.index == self.until

    def step(self, count=1):
        if not self.finished:
            super().step(min(count, self.until - self.index))

    def sample(self):
        return dict(
            source="recorded",
            lane=self.lane,
            tick=self.index,
            time_s=self.data.time,
            base_m=self.data.qpos[:3].tolist(),
            rotation_wxyz=self.data.qpos[3:7].tolist(),
            joints_rad=self.data.qpos[7:11].tolist(),
            excavated_kg=self.inventory[0],
            carried_kg=self.inventory[1],
            spilled_kg=self.inventory[2],
            released_kg=self.inventory[3],
            airborne_kg=self.airborne,
            track_loads_n=self.loads.tolist(),
            tool_force_n=self.tool_force,
        )

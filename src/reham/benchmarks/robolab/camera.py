"""Check the policy's live RGB-D stream on the RoboLab host thread."""
from __future__ import annotations

import gc

import torch

from reham.robots.droid.droid_sim import LEFT_CAMERA, RIGHT_CAMERA, ROBOLAB_CAMERA_MAP


class CameraUnavailable(RuntimeError):
    """No current view of the workspace. Do not publish a new move or decide from this frame."""


class CameraGuard:
    """Refresh a missing foreground without stepping physics or changing the camera mounts."""

    def __init__(self, env):
        self.env = env
        self.cameras = {view: env.scene[name] for view, name in ROBOLAB_CAMERA_MAP.items()}
        self.events = []
        self.available = False
        self._last = None

    def coverage(self):
        """Fraction of sampled depth rays returning within the robot's working range."""
        samples = []
        for camera in self.cameras.values():
            depth = camera.data.output["distance_to_image_plane"]
            # Isaac Lab's ProxyArray exposes a zero-copy torch view. Only transfer the counts.
            d = torch.as_tensor(getattr(depth, "torch", depth))[0, ::8, ::8]
            samples.append(((d > .02) & (d < 2.5)).float().mean())
        return dict(zip(self.cameras, torch.stack(samples).tolist()))

    @staticmethod
    def _visible(coverage):
        # A room-only RTX image still has textured RGB, but the sky behind a missing
        # table/arm has no near depth. Allow a single occluded view and any wrist angle.
        return max(coverage[LEFT_CAMERA], coverage[RIGHT_CAMERA]) >= .01

    def _clock(self):
        return int(self.env.episode_length_buf[0].item()), self.env.sim.get_physics_step_count()

    def _frames(self):
        frames = [camera.frame for camera in self.cameras.values()]
        values = [torch.as_tensor(getattr(f, "torch", f)).reshape(()) for f in frames]
        return torch.stack(values).tolist()

    def _release_cuda_cache(self):
        """Give RTX room to reload geometry without releasing any live tensors."""
        device = torch.device(self.env.device)

        def snapshot():
            return dict(reserved_bytes=torch.cuda.memory_reserved(device),
                        allocated_bytes=torch.cuda.memory_allocated(device),
                        free_bytes=torch.cuda.mem_get_info(device)[0])

        # Mirror RoboLab's periodic recorder cleanup once per loss of foreground.
        with torch.cuda.device(device):
            before = snapshot()
            gc.collect()
            torch.cuda.empty_cache()
            return dict(before=before, after=snapshot())

    def refresh(self):
        """Force one new three-view exposure at the current physical state."""
        sim = self.env.sim
        self.available = False
        before = self._clock()
        generation = sim.render_generation
        frames = self._frames()
        # RTX deduplicates Kit updates by (sim, physics step, render generation).
        sim.render()
        if sim.render_generation <= generation:
            raise CameraUnavailable("render generation did not advance")
        for camera in self.cameras.values():
            # SensorBase.update(0, force_recompute=True) alone skips up-to-date
            # cameras. Invalidate only the image, preserving both sensor clocks.
            camera._is_outdated.fill_(True)
            camera.update(0., force_recompute=True)
        if self._clock() != before:
            raise RuntimeError("camera refresh changed the RoboLab or physics step")
        if any(new <= old for new, old in zip(self._frames(), frames)):
            raise CameraUnavailable("camera did not produce a new frame")

    def check(self, step=None):
        self.available = False
        if step is None:
            step = self._clock()[0]
        first = current = self.coverage()
        frames = self._frames()
        stale = (self._last is not None and step != self._last[0]
                 and any(new <= old for new, old in zip(frames, self._last[1])))
        if not stale and self._visible(first):
            self._last = step, frames
            self.available = True
            return True
        _, physics_step = self._clock()
        error = "missing workspace depth"
        cuda_memory = None
        for attempt in range(1, 5):
            if cuda_memory is None and not self._visible(current) and str(self.env.device).startswith("cuda"):
                cuda_memory = self._release_cuda_cache()
            try:
                self.refresh()
            except CameraUnavailable as exc:
                error = str(exc)
                break
            current = self.coverage()
            if self._visible(current):
                self._last = step, self._frames()
                self.available = True
                error = None
                break
        self.events.append(dict(step=step, physics_step=physics_step, attempts=attempt, before=first,
                                after=current, stale=stale, recovered=self.available, error=error,
                                cuda_memory=cuda_memory))
        return self.available

    def require(self):
        if not self.available:
            raise CameraUnavailable("no fresh workspace observation")

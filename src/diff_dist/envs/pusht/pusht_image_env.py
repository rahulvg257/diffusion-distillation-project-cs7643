# Vendored from real-stanford/diffusion_policy (MIT), file
# diffusion_policy/env/pusht/pusht_image_env.py at the commit recorded in NOTICE.md.
# Modifications relative to upstream are listed in NOTICE.md and marked "PORT:" below.

from gymnasium import spaces
from diff_dist.envs.pusht.pusht_env import PushTEnv
import numpy as np
import cv2


class PushTImageEnv(PushTEnv):
    # PORT: gymnasium metadata keys.
    metadata = {"render_modes": ["rgb_array"], "render_fps": 10}

    def __init__(self, legacy=False, block_cog=None, damping=None, render_size=96):
        super().__init__(
            legacy=legacy,
            block_cog=block_cog,
            damping=damping,
            render_size=render_size,
            render_action=False,
        )
        ws = self.window_size
        self.observation_space = spaces.Dict(
            {
                "image": spaces.Box(
                    low=0, high=1, shape=(3, render_size, render_size), dtype=np.float32
                ),
                "agent_pos": spaces.Box(low=0, high=ws, shape=(2,), dtype=np.float32),
            }
        )
        self.render_cache = None

    def _get_obs(self):
        img = super()._render_frame(mode="rgb_array")

        agent_pos = np.array(self.agent.position)
        img_obs = np.moveaxis(img.astype(np.float32) / 255, -1, 0)
        obs = {"image": img_obs, "agent_pos": agent_pos}

        # draw action
        if self.latest_action is not None:
            action = np.array(self.latest_action)
            coord = (action / 512 * 96).astype(np.int32)
            marker_size = int(8 / 96 * self.render_size)
            thickness = int(1 / 96 * self.render_size)
            cv2.drawMarker(
                img,
                coord,
                color=(255, 0, 0),
                markerType=cv2.MARKER_CROSS,
                markerSize=marker_size,
                thickness=thickness,
            )
        self.render_cache = img

        return obs

    def render(self, mode="rgb_array"):
        assert mode == "rgb_array"

        if self.render_cache is None:
            self._get_obs()

        return self.render_cache

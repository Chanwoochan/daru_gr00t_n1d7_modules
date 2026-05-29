# SPDX-License-Identifier: Apache-2.0

"""
ROS2 client for running DARU with the GR00T N1.7 policy server.

Example:
python daru/daru_gr00t_n1d7_client.py \
  --policy_host=localhost \
  --policy_port=5555 \
  --lang_instruction="Pick up the drink and place it in the box." \
  --hz=15 \
  --show_images=false \
  --dummy_data=false
"""

from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional

import cv2
import draccus
from gr00t.policy.server_client import PolicyClient
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, JointState
from std_msgs.msg import String


LEFT_ARM_JOINTS = [
    "left_shoulder_pitch",
    "left_shoulder_roll",
    "left_shoulder_yaw",
    "left_elbow_pitch",
    "left_elbow_yaw",
    "left_wrist_roll",
    "left_wrist_pitch",
]
RIGHT_ARM_JOINTS = [
    "right_shoulder_pitch",
    "right_shoulder_roll",
    "right_shoulder_yaw",
    "right_elbow_pitch",
    "right_elbow_yaw",
    "right_wrist_roll",
    "right_wrist_pitch",
]
LEFT_HAND_JOINTS = [f"left_hand_{i}" for i in range(1, 7)]
RIGHT_HAND_JOINTS = [f"right_hand_{i}" for i in range(1, 7)]
HEAD_JOINTS = ["head_yaw", "head_pitch"]
WAIST_JOINTS = ["waist_yaw"]
MOB_COMP_JOINTS = ["left_ee_x_comp", "left_ee_y_comp", "left_ee_z_comp", "right_ee_x_comp", "right_ee_y_comp", "right_ee_z_comp"]

ALL_JOINT_NAMES = (
    LEFT_ARM_JOINTS
    + RIGHT_ARM_JOINTS
    + LEFT_HAND_JOINTS
    + RIGHT_HAND_JOINTS
    + HEAD_JOINTS
    + WAIST_JOINTS
    + MOB_COMP_JOINTS
)

STATE_KEYS = ["left_arm", "right_arm", "left_hand", "right_hand", "head", "waist"]
ACTION_KEYS = STATE_KEYS + ["mob_comp"]
SMOOTH_ACTION_KEYS = ["left_arm", "right_arm", "head", "waist"]
ACTION_DIMS = {
    "left_arm": 7,
    "right_arm": 7,
    "left_hand": 6,
    "right_hand": 6,
    "head": 2,
    "waist": 1,
    "mob_comp": 6,
}


@dataclass
class ClientConfig:
    policy_host: str = "localhost"
    policy_port: int = 5555
    timeout_ms: int = 15000
    action_horizon: int = 16
    smooth: bool = False
    lang_instruction: str = "Pick up the drink and place it in the box."
    show_images: bool = False
    hz: float = 15.0
    fc_hz: float = 5.0
    dummy_data: bool = False
    freshness_sec: float = 0.5
    action_clamp_dataset_path: str = ""


def _normalize_cli_bool_flags(argv: List[str]) -> List[str]:
    normalized: List[str] = []
    bool_flags = {"--smooth", "--show_images", "--dummy_data"}
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg in bool_flags:
            next_arg = argv[i + 1] if i + 1 < len(argv) else None
            if next_arg is None or next_arg.startswith("--"):
                normalized.append(f"{arg}=true")
            else:
                normalized.append(arg)
            i += 1
            continue
        normalized.append(arg)
        i += 1
    return normalized


def add_batch_time_dims(obs: Dict[str, Any]) -> Dict[str, Any]:
    """Convert raw nested obs to GR00T server shape: batch=1, time=1."""
    result: Dict[str, Any] = {}
    for key, value in obs.items():
        if isinstance(value, dict):
            result[key] = add_batch_time_dims(value)
        elif isinstance(value, np.ndarray):
            result[key] = value[np.newaxis, np.newaxis, ...]
        else:
            result[key] = [[value]]
    return result


class DaruN1d7InferenceClient(Node):
    def __init__(self, cfg: ClientConfig):
        super().__init__("daru_gr00t_n1d7_client")
        self.cfg = cfg

        self.image_h = 224
        self.image_w = 224
        self.period = 1.0 / max(1e-6, float(cfg.hz))
        self.win_name = "DARU GR00T N1.7 Camera"

        self.camera_topic_names = [
            "/zedm/zed_node/left/color/rect/image/compressed",
            "/zedm/zed_node/right/color/rect/image/compressed",
            # "/zed_left/image_raw/compressed",
            # "/zed_right/image_raw/compressed",
            "/camera/left_hand/color/image_rect_raw/compressed",
            "/camera/right_hand/color/image_rect_raw/compressed",
        ]
        self.camera_rotation_deg = [0, 0, 270, 270]
        self.camera_keys = ["head_left", "head_right", "hand_left", "hand_right"]

        self.policy_topic_name = "/gr00t/action"
        self.lang_instruction_topic = "/gr00t/lang_instruction"

        qos_joint_sub = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self.pub_action_js = self.create_publisher(JointState, self.policy_topic_name, 10)
        self.sub_joint = self.create_subscription(
            JointState, "/gr00t/state", self.cb_joint_states, qos_joint_sub
        )
        self.sub_lang = self.create_subscription(
            String,
            self.lang_instruction_topic,
            self.cb_lang_instruction,
            10,
        )
        self.sub_cam = [
            self.create_subscription(
                CompressedImage,
                topic,
                lambda msg, cam_idx=i: self.cb_compressed_image(msg, cam_idx),
                qos_profile_sensor_data,
            )
            for i, topic in enumerate(self.camera_topic_names)
        ]

        self.policy = PolicyClient(
            host=cfg.policy_host,
            port=cfg.policy_port,
            timeout_ms=cfg.timeout_ms,
            strict=False,
        )

        self.joint_pos: Dict[str, float] = {}
        self.joint_stamp = 0.0
        self.have_state = False

        self.zero_img = np.zeros((self.image_h, self.image_w, 3), dtype=np.uint8)
        self.latest_cam_frames: List[Optional[np.ndarray]] = [None, None, None, None]
        self.cam_stamps: List[float] = [0.0, 0.0, 0.0, 0.0]

        self.current_lang_instruction = cfg.lang_instruction
        self.act_buf: Optional[Dict[str, np.ndarray]] = None
        self.step_idx = 0
        self.horizon = 0
        self.prev_chunk_last_action: Optional[Dict[str, np.ndarray]] = None
        self.lpf_state: Optional[np.ndarray] = None
        self.action_clamp_min: Optional[np.ndarray] = None
        self.action_clamp_max: Optional[np.ndarray] = None
        self.smooth_action_mask = np.asarray(
            [
                name not in (LEFT_HAND_JOINTS + RIGHT_HAND_JOINTS + MOB_COMP_JOINTS)
                for name in ALL_JOINT_NAMES
            ],
            dtype=bool,
        )
        self._last_clamp_log_time = 0.0
        self._load_action_clamp_bounds(cfg.action_clamp_dataset_path)

        if cfg.fc_hz <= 0.0:
            self.alpha = 1.0
        else:
            tau = 1.0 / (2.0 * np.pi * cfg.fc_hz)
            self.alpha = self.period / (tau + self.period)

        self.timer = self.create_timer(self.period, self.step)
        self.get_logger().info(
            f"GR00T N1.7 client ready: tcp://{cfg.policy_host}:{cfg.policy_port}, "
            f"hz={1.0 / self.period:.1f}, action_horizon={cfg.action_horizon}"
        )
        self.get_logger().info(
            f'Initial language instruction: "{self.current_lang_instruction}" '
            f"(update via {self.lang_instruction_topic})"
        )

    def _load_action_clamp_bounds(self, dataset_path: str):
        if not dataset_path:
            return

        path = Path(dataset_path).expanduser()
        stats_path = path if path.name == "stats.json" else path / "meta" / "stats.json"
        if path.name == "meta":
            stats_path = path / "stats.json"

        if not stats_path.exists():
            raise FileNotFoundError(f"Action clamp stats not found: {stats_path}")

        with open(stats_path, "r") as f:
            stats = json.load(f)
        if "action" not in stats:
            raise KeyError(f"'action' stats not found in {stats_path}")

        action_stats = stats["action"]
        action_min = np.asarray(action_stats["min"], dtype=np.float64).reshape(-1)
        action_max = np.asarray(action_stats["max"], dtype=np.float64).reshape(-1)

        expected_dim = len(ALL_JOINT_NAMES)
        if action_min.shape != (expected_dim,) or action_max.shape != (expected_dim,):
            raise ValueError(
                f"Action clamp stats dim mismatch: min={action_min.shape}, "
                f"max={action_max.shape}, expected=({expected_dim},)"
            )

        self.action_clamp_min = action_min
        self.action_clamp_max = action_max
        self.get_logger().info(f"Action clamp enabled from dataset stats: {stats_path}")

    def _clamp_action_vector(self, cmd_vec: np.ndarray) -> np.ndarray:
        if self.action_clamp_min is None or self.action_clamp_max is None:
            return cmd_vec

        clamped = np.clip(cmd_vec, self.action_clamp_min, self.action_clamp_max)
        changed = np.abs(clamped - cmd_vec) > 1e-9
        if np.any(changed):
            now = time.time()
            if now - self._last_clamp_log_time >= 1.0:
                changed_indices = np.where(changed)[0]
                details = [
                    f"{ALL_JOINT_NAMES[idx]}:{cmd_vec[idx]:.4f}->{clamped[idx]:.4f}"
                    for idx in changed_indices[:6]
                ]
                suffix = "" if len(changed_indices) <= 6 else f", +{len(changed_indices) - 6} more"
                self.get_logger().warn(
                    f"Clamped action to dataset min/max: {', '.join(details)}{suffix}"
                )
                self._last_clamp_log_time = now
        return clamped

    def cb_joint_states(self, msg: JointState):
        if msg.position and len(msg.position) == len(msg.name):
            for name, position in zip(msg.name, msg.position):
                self.joint_pos[name] = float(position)
            self.joint_stamp = time.time()
            self.have_state = True

    def cb_lang_instruction(self, msg: String):
        instruction = msg.data.strip()
        if not instruction:
            self.get_logger().warn("Ignoring empty language instruction.")
            return
        self.current_lang_instruction = instruction
        self.get_logger().info(f'Language instruction updated: "{instruction}"')

    @staticmethod
    def _rotate_image(img: np.ndarray, rotation_deg: int) -> np.ndarray:
        if rotation_deg == 0:
            return img
        if rotation_deg == 90:
            return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        if rotation_deg == 180:
            return cv2.rotate(img, cv2.ROTATE_180)
        if rotation_deg == 270:
            return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
        raise ValueError(f"Unsupported rotation: {rotation_deg}")

    def cb_compressed_image(self, msg: CompressedImage, cam_idx: int = 0):
        if self.cfg.dummy_data:
            self.latest_cam_frames[cam_idx] = self.zero_img
            self.cam_stamps[cam_idx] = time.time()
            return

        try:
            np_arr = np.frombuffer(msg.data, dtype=np.uint8)
            img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if img_bgr is None:
                return
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            img_rgb = self._rotate_image(img_rgb, self.camera_rotation_deg[cam_idx])
            img_rgb = cv2.resize(
                img_rgb,
                (self.image_w, self.image_h),
                interpolation=cv2.INTER_AREA,
            )
            self.latest_cam_frames[cam_idx] = img_rgb.astype(np.uint8)
            self.cam_stamps[cam_idx] = time.time()
        except Exception as exc:
            self.get_logger().warn(
                f"Failed to decode camera {cam_idx}: {exc}",
                throttle_duration_sec=2.0,
            )

    def _gather(self, names: List[str], dim: int, label: str) -> np.ndarray:
        values = np.zeros((dim,), dtype=np.float32)
        missing = []
        for i, name in enumerate(names[:dim]):
            if name in self.joint_pos:
                values[i] = self.joint_pos[name]
            else:
                missing.append(name)
        if missing:
            self.get_logger().warn(
                f"Missing {label} joints: {missing}",
                throttle_duration_sec=5.0,
            )
        return values

    def _current_state(self) -> Dict[str, np.ndarray]:
        if self.cfg.dummy_data:
            if self.act_buf is not None and self.horizon > 0:
                last_idx = min(self.horizon - 1, len(self.act_buf["left_arm"]) - 1)
                return {
                    key: np.asarray(self.act_buf[key][last_idx], dtype=np.float32)
                    for key in STATE_KEYS
                }
            return {
                "left_arm": np.zeros((7,), dtype=np.float32),
                "right_arm": np.zeros((7,), dtype=np.float32),
                "left_hand": np.zeros((6,), dtype=np.float32),
                "right_hand": np.zeros((6,), dtype=np.float32),
                "head": np.zeros((2,), dtype=np.float32),
                "waist": np.zeros((1,), dtype=np.float32),
            }

        return {
            "left_arm": self._gather(LEFT_ARM_JOINTS, 7, "left_arm"),
            "right_arm": self._gather(RIGHT_ARM_JOINTS, 7, "right_arm"),
            "left_hand": self._gather(LEFT_HAND_JOINTS, 6, "left_hand"),
            "right_hand": self._gather(RIGHT_HAND_JOINTS, 6, "right_hand"),
            "head": self._gather(HEAD_JOINTS, 2, "head"),
            "waist": self._gather(WAIST_JOINTS, 1, "waist"),
        }

    def _current_video(self) -> Dict[str, np.ndarray]:
        if self.cfg.dummy_data:
            return {key: self.zero_img for key in self.camera_keys}
        return {
            key: frame if frame is not None else self.zero_img
            for key, frame in zip(self.camera_keys, self.latest_cam_frames)
        }

    def _build_policy_observation(self) -> Dict[str, Any]:
        state = self._current_state()
        if self.cfg.smooth and self.prev_chunk_last_action is not None:
            state = state.copy()
            for key in SMOOTH_ACTION_KEYS:
                state[key] = np.asarray(self.prev_chunk_last_action[key], dtype=np.float32)

        raw_obs = {
            "video": self._current_video(),
            "state": state,
            "language": {
                "annotation.human.task_description": self.current_lang_instruction,
            },
        }
        return add_batch_time_dims(raw_obs)

    def _inputs_ready(self) -> bool:
        if self.cfg.dummy_data:
            return True
        now = time.time()
        cam_fresh = [(now - stamp) <= self.cfg.freshness_sec for stamp in self.cam_stamps]
        cam_ok = all(cam_fresh)
        state_ok = self.have_state and ((now - self.joint_stamp) <= self.cfg.freshness_sec)

        if not cam_ok:
            self.get_logger().warn("Waiting for fresh camera frames.", throttle_duration_sec=2.0)
        if not state_ok:
            self.get_logger().warn("Waiting for fresh JointState.", throttle_duration_sec=2.0)
        return cam_ok and state_ok

    def _normalize_action_chunk(self, chunk: Dict[str, Any]) -> Dict[str, np.ndarray]:
        if not all(key in chunk for key in ACTION_KEYS):
            missing = [key for key in ACTION_KEYS if key not in chunk]
            raise KeyError(f"Policy action chunk missing keys: {missing}")

        normalized: Dict[str, np.ndarray] = {}
        horizon: Optional[int] = None
        for key in ACTION_KEYS:
            arr = np.asarray(chunk[key], dtype=np.float64)
            if arr.ndim == 3:
                arr = arr[0]
            elif arr.ndim == 2:
                pass
            elif arr.ndim == 1 and ACTION_DIMS[key] == 1:
                arr = arr[:, None]
            else:
                raise ValueError(f"Unexpected action shape for {key}: {arr.shape}")

            if arr.shape[-1] != ACTION_DIMS[key]:
                raise ValueError(
                    f"Unexpected action dim for {key}: {arr.shape[-1]} != {ACTION_DIMS[key]}"
                )
            if horizon is None:
                horizon = int(arr.shape[0])
            elif int(arr.shape[0]) != horizon:
                raise ValueError(f"Mismatched action horizon for {key}: {arr.shape[0]} != {horizon}")
            normalized[key] = arr

        assert horizon is not None and horizon > 0
        horizon_limit = int(self.cfg.action_horizon) if self.cfg.action_horizon > 0 else horizon
        t_use = min(horizon, horizon_limit)
        normalized = {key: value[:t_use] for key, value in normalized.items()}

        if self.cfg.smooth and self.prev_chunk_last_action is not None:
            normalized = self._blend_chunk_with_prev_last(normalized, self.prev_chunk_last_action)
        return normalized

    def _blend_chunk_with_prev_last(
        self,
        current_chunk: Dict[str, np.ndarray],
        prev_last_action: Dict[str, np.ndarray],
    ) -> Dict[str, np.ndarray]:
        t_use = int(current_chunk["left_arm"].shape[0])
        if t_use <= 0:
            return current_chunk
        if t_use == 1:
            blend_prev = np.zeros((1, 1), dtype=np.float64)
        else:
            blend_prev = np.linspace(1.0, 0.0, t_use, dtype=np.float64).reshape(t_use, 1)
        blend_cur = 1.0 - blend_prev

        blended: Dict[str, np.ndarray] = {}
        for key, current in current_chunk.items():
            if key not in SMOOTH_ACTION_KEYS:
                blended[key] = current
                continue
            previous = np.asarray(prev_last_action[key], dtype=np.float64).reshape(1, -1)
            blended[key] = blend_prev * previous + blend_cur * current
        return blended

    def _fill_action_buffer(self) -> bool:
        try:
            obs = self._build_policy_observation()
            action_chunk, _info = self.policy.get_action(obs)
            self.act_buf = self._normalize_action_chunk(action_chunk)
            self.step_idx = 0
            self.horizon = int(self.act_buf["left_arm"].shape[0])
            return True
        except Exception as exc:
            self.get_logger().error(f"policy.get_action failed: {exc}")
            self.act_buf = None
            self.step_idx = 0
            self.horizon = 0
            return False

    def _store_prev_chunk_last_action(self):
        if self.act_buf is None or self.horizon <= 0:
            return
        last_idx = min(self.horizon - 1, len(self.act_buf["left_arm"]) - 1)
        self.prev_chunk_last_action = {
            key: np.asarray(value[last_idx], dtype=np.float64).copy()
            for key, value in self.act_buf.items()
        }

    def _publish_position_command(self, cmd_vec: np.ndarray):
        cmd_vec = self._clamp_action_vector(cmd_vec)

        if self.lpf_state is None or self.lpf_state.shape != cmd_vec.shape:
            self.lpf_state = cmd_vec.copy()
        else:
            filtered = self.alpha * cmd_vec + (1.0 - self.alpha) * self.lpf_state
            self.lpf_state = np.where(self.smooth_action_mask, filtered, cmd_vec)
            self.lpf_state = self._clamp_action_vector(self.lpf_state)

        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = ALL_JOINT_NAMES
        msg.position = self.lpf_state.tolist()
        self.pub_action_js.publish(msg)

    def _show_window(self):
        if not self.cfg.show_images:
            return
        frame = next((img for img in self.latest_cam_frames if img is not None), None)
        if frame is None:
            return
        cv2.imshow(self.win_name, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            rclpy.shutdown()

    def step(self):
        if not self._inputs_ready():
            self._show_window()
            return

        if self.act_buf is None or self.step_idx >= self.horizon:
            if not self._fill_action_buffer():
                self._show_window()
                return

        i = self.step_idx
        try:
            cmd_vec = np.concatenate(
                [
                    np.atleast_1d(self.act_buf["left_arm"][i]),
                    np.atleast_1d(self.act_buf["right_arm"][i]),
                    np.atleast_1d(self.act_buf["left_hand"][i]),
                    np.atleast_1d(self.act_buf["right_hand"][i]),
                    np.atleast_1d(self.act_buf["head"][i]),
                    np.atleast_1d(self.act_buf["waist"][i]),
                    np.atleast_1d(self.act_buf["mob_comp"][i]),
                ]
            ).astype(np.float64)
        except Exception as exc:
            self.get_logger().error(f"Action buffer indexing failed at step {i}: {exc}")
            self.act_buf = None
            self.step_idx = 0
            self.horizon = 0
            self._show_window()
            return

        self._publish_position_command(cmd_vec)

        self.step_idx += 1
        if self.step_idx >= self.horizon:
            self._store_prev_chunk_last_action()
            self.act_buf = None

        self._show_window()

    def destroy_node(self):
        self.get_logger().info("Shutting down DARU GR00T N1.7 client.")
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        return super().destroy_node()


@draccus.wrap()
def main(cfg: ClientConfig):
    rclpy.init()
    node = DaruN1d7InferenceClient(cfg)
    executor = rclpy.executors.MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    sys.argv = [sys.argv[0], *_normalize_cli_bool_flags(sys.argv[1:])]
    main()

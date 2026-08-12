#!/usr/bin/env python3
"""Read an AlohaMini2Pro follower arm and map encoder ticks to URDF joints.

The default mode is read-only: it never writes a goal position or enables
torque.  A mapping becomes geometrically meaningful only after the operator
captures the physical URDF zero pose and confirms each joint's sign.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LEROBOT_ROOT = Path("/home/anncatto/lerobot_alohamini")
DEFAULT_LEROBOT_PYTHON = Path("/home/anncatto/miniconda3/envs/lerobot_alohamini/bin/python")
DEFAULT_CONFIG_DIR = ROOT / "assets/embodiments/alohamini2pro/config"


@dataclass(frozen=True)
class JointSpec:
    short_name: str
    motor_id: int
    model: str


JOINT_SPECS = (
    JointSpec("shoulder_pan", 1, "sts3250"),
    JointSpec("shoulder_lift", 2, "sts3095"),
    JointSpec("elbow_flex", 3, "sts3095"),
    JointSpec("wrist_flex", 4, "sts3250"),
    JointSpec("wrist_yaw", 5, "sts3250"),
    JointSpec("wrist_roll", 6, "sts3250"),
    JointSpec("gripper", 7, "sts3250"),
)
BODY_JOINT_NAMES = tuple(spec.short_name for spec in JOINT_SPECS[:-1])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="只读采集 AlohaMini2Pro 从臂编码器，并映射到 RoboTwin URDF 关节。"
    )
    parser.add_argument("--port", default="/dev/ttyACM0")
    parser.add_argument("--side", choices=("left", "right"), required=True)
    parser.add_argument("--config", type=Path, help="硬件映射 YAML；默认按 side 选择。")
    parser.add_argument("--lerobot-root", type=Path, default=DEFAULT_LEROBOT_ROOT)
    parser.add_argument(
        "--lerobot-python",
        type=Path,
        default=DEFAULT_LEROBOT_PYTHON,
        help="当前 Python <3.12 时自动切换到这个解释器。",
    )
    parser.add_argument("--once", action="store_true", help="读取一帧后退出。")
    parser.add_argument("--rate-hz", type=float, default=10.0)
    parser.add_argument("--duration-s", type=float, default=0.0, help="0 表示持续到 Ctrl+C。")
    parser.add_argument("--json-lines", action="store_true", help="每帧输出一行 JSON。")
    parser.add_argument("--csv", type=Path, help="可选 CSV 记录路径。")
    parser.add_argument(
        "--disable-torque",
        action="store_true",
        help="显式关闭 1~7 号舵机扭矩以便手动摆姿；默认不改变扭矩状态。",
    )
    parser.add_argument(
        "--capture-zero",
        action="store_true",
        help="把当前 1~6 号关节 tick 写为 URDF 零位；要求机械臂已人工对准零位。",
    )
    parser.add_argument(
        "--yes-i-confirm-zero-pose",
        action="store_true",
        help="配合 --capture-zero，确认当前实物姿态确实是 URDF 零位。",
    )
    parser.add_argument(
        "--capture-reference-q",
        type=float,
        nargs=6,
        metavar=("PAN", "LIFT", "ELBOW", "WFLEX", "WYAW", "WROLL"),
        help="把当前 tick 对应到给定的 6 个 URDF q(rad)，无需摆成全零。",
    )
    parser.add_argument(
        "--yes-i-confirm-reference-pose",
        action="store_true",
        help="配合 --capture-reference-q，确认实物姿态与给定 URDF q 一致。",
    )
    parser.add_argument(
        "--capture-gripper",
        choices=("closed", "open"),
        help="记录当前 ID 7 tick 为真实安全闭合或张开端点。",
    )
    parser.add_argument(
        "--yes-i-confirm-gripper-endpoint",
        action="store_true",
        help="配合 --capture-gripper，确认当前确实是相应安全端点。",
    )
    parser.add_argument(
        "--capture-positive-direction",
        choices=BODY_JOINT_NAMES,
        help="当前关节已从参考姿态沿 URDF 正方向小幅移动；据 tick 增减保存 sign。",
    )
    parser.add_argument(
        "--yes-i-confirm-positive-direction",
        action="store_true",
        help="配合 --capture-positive-direction，确认移动方向确为 URDF 正方向。",
    )
    parser.add_argument(
        "--capture-limit",
        nargs=2,
        metavar=("JOINT", "MIN_OR_MAX"),
        help="记录一个关节当前姿态为安全 min/max，不允许用机械撞停位置。",
    )
    parser.add_argument(
        "--yes-i-confirm-safe-limit",
        action="store_true",
        help="配合 --capture-limit，确认当前是留有余量的安全工作限位。",
    )
    return parser.parse_args()


def load_lerobot(lroot: Path):
    src = lroot.expanduser().resolve() / "src"
    if not src.exists():
        raise FileNotFoundError(f"LeRobot src 不存在：{src}")
    sys.path.insert(0, str(src))
    from lerobot.motors import Motor, MotorNormMode
    from lerobot.motors.feetech import FeetechMotorsBus

    return Motor, MotorNormMode, FeetechMotorsBus


def default_config(side: str) -> Path:
    return DEFAULT_CONFIG_DIR / f"hardware_joint_map_{side}.yaml"


def load_mapping(path: Path, side: str) -> dict:
    with path.open(encoding="utf-8") as file:
        data = yaml.safe_load(file)
    if data.get("side") != side:
        raise ValueError(f"映射文件 side={data.get('side')!r}，命令行 side={side!r}")
    inherited = data.get("inherits")
    if inherited is None:
        return data

    source_path = (path.parent / inherited).resolve()
    if source_path == path.resolve():
        raise ValueError(f"映射文件不能继承自身：{path}")
    if source_path.parent != path.resolve().parent:
        raise ValueError(f"映射继承必须位于同一 config 目录：{source_path}")
    with source_path.open(encoding="utf-8") as file:
        source = yaml.safe_load(file)
    if source.get("inherits") is not None:
        raise ValueError(f"不支持多级映射继承：{source_path}")
    if source.get("robot_model") != data.get("robot_model"):
        raise ValueError(
            f"继承映射 robot_model 不一致：{data.get('robot_model')} != {source.get('robot_model')}"
        )

    # The installed side changes only ROS/URDF key prefixes. Encoder references,
    # signs and limits intentionally remain the single measured source values.
    resolved = dict(source)
    resolved["side"] = side
    resolved["calibration_source_side"] = data.get(
        "calibration_source_side", source.get("side")
    )
    resolved["_read_only_calibration_alias"] = str(source_path)
    return resolved


def save_mapping(path: Path, mapping: dict) -> None:
    path.write_text(yaml.safe_dump(mapping, allow_unicode=True, sort_keys=False), encoding="utf-8")


def build_bus(port: str, side: str, mapping: dict, motor_cls, norm_mode, bus_cls):
    motors = {}
    for spec in JOINT_SPECS:
        entry = mapping["joints"][spec.short_name]
        if int(entry["id"]) != spec.motor_id or entry["model"].lower() != spec.model:
            raise ValueError(
                f"{spec.short_name} 模板应为 id={spec.motor_id}, model={spec.model}，"
                f"当前为 {entry}"
            )
        name = f"arm_{side}_{spec.short_name}"
        mode = norm_mode.RANGE_0_100 if spec.short_name == "gripper" else norm_mode.DEGREES
        motors[name] = motor_cls(spec.motor_id, spec.model, mode)
    return bus_cls(port=port, motors=motors), motors


def signed_tick_delta(raw: int, zero: int, period: int = 4096) -> int:
    """Shortest signed delta; suitable for joints whose safe range is < one turn."""
    return int((int(raw) - int(zero) + period // 2) % period - period // 2)


def mapped_body_q(tick: int, entry: dict, ticks_per_revolution: int) -> float | None:
    reference_tick = entry.get("reference_tick", entry.get("zero_tick"))
    reference_q = entry.get("reference_q_rad", 0.0)
    sign = entry.get("sign")
    if reference_tick is None or reference_q is None or sign not in (-1, 1):
        return None
    delta = signed_tick_delta(tick, int(reference_tick), int(ticks_per_revolution))
    return float(reference_q) + float(sign) * delta * 2.0 * math.pi / float(ticks_per_revolution)


def mapped_gripper_q(tick: int, entry: dict, ticks_per_revolution: int) -> float | None:
    """Map raw output-shaft ticks to the effective URDF jaw angle.

    Prefer a physical reference pose and encoder scale. The old endpoint
    normalization remains only as a compatibility fallback for incomplete
    calibration files.
    """
    reference_tick = entry.get("reference_tick")
    reference_q = entry.get("reference_q_rad")
    sign = entry.get("sign")
    ratio = entry.get("joint_per_encoder_ratio")
    if (
        reference_tick is not None
        and reference_q is not None
        and sign in (-1, 1)
        and ratio is not None
    ):
        delta = signed_tick_delta(tick, int(reference_tick), ticks_per_revolution)
        return (
            float(reference_q)
            + float(sign) * delta * 2.0 * math.pi / float(ticks_per_revolution) * float(ratio)
        )

    closed = entry.get("closed_tick")
    opened = entry.get("open_tick")
    if closed is None or opened is None or int(opened) == int(closed):
        return None
    command = (tick - int(closed)) / (int(opened) - int(closed))
    command = min(1.0, max(0.0, command))
    return float(entry["urdf_closed_rad"]) + command * (
        float(entry["urdf_open_rad"]) - float(entry["urdf_closed_rad"])
    )


def map_frame(raw: dict[str, int], mapping: dict, side: str) -> dict:
    result = {}
    for spec in JOINT_SPECS:
        bus_name = f"arm_{side}_{spec.short_name}"
        entry = mapping["joints"][spec.short_name]
        tick = int(raw[bus_name])
        q = None
        if spec.short_name == "gripper":
            q = mapped_gripper_q(tick, entry, int(mapping["ticks_per_revolution"]))
        else:
            q = mapped_body_q(tick, entry, int(mapping["ticks_per_revolution"]))
        result[f"{side}_{'wrist_yaw_joint' if spec.short_name == 'wrist_yaw' else spec.short_name}"] = {
            "id": spec.motor_id,
            "model": spec.model,
            "tick": tick,
            "q_rad": q,
        }
    return result


def verify_hardware(bus, motors: dict) -> None:
    failures = []
    for name, motor in motors.items():
        try:
            model_number = bus.ping(motor.id, num_retry=2)
            if model_number is None:
                failures.append(f"{name}: ID {motor.id} 无响应")
            else:
                try:
                    detected = bus._model_nb_to_model(model_number)
                except Exception:
                    detected = str(model_number)
                print(f"[PING] {name}: id={motor.id}, expected={motor.model}, detected={detected}")
                if str(detected).lower() != str(motor.model).lower():
                    failures.append(
                        f"{name}: ID {motor.id} 型号不符，expected={motor.model}, detected={detected}"
                    )
        except Exception as exc:
            failures.append(f"{name}: {exc}")
    if failures:
        raise RuntimeError(
            "硬件检查失败：\n  "
            + "\n  ".join(failures)
            + "\n请检查从臂独立供电、USB-TTL 三线连接和急停状态；串口已打开不代表舵机总线有电。"
        )


def capture_zero(path: Path, mapping: dict, raw: dict[str, int], side: str) -> None:
    for spec in JOINT_SPECS:
        if spec.short_name == "gripper":
            continue
        entry = mapping["joints"][spec.short_name]
        entry["zero_tick"] = int(raw[f"arm_{side}_{spec.short_name}"])
        entry["reference_tick"] = entry["zero_tick"]
        entry["reference_q_rad"] = 0.0
    mapping["zero_capture"] = {
        "timestamp_unix": time.time(),
        "note": "Operator explicitly confirmed physical URDF zero pose.",
    }
    save_mapping(path, mapping)
    print(f"[WRITE] 已保存 1~6 号关节零位：{path}")
    print("[NEXT] 仍须逐关节确认 sign=+1/-1；未确认前 q_rad 保持 null。")


def capture_reference(
    path: Path,
    mapping: dict,
    raw: dict[str, int],
    side: str,
    q_values: list[float],
) -> None:
    for spec, q_value in zip(JOINT_SPECS[:-1], q_values, strict=True):
        entry = mapping["joints"][spec.short_name]
        entry["zero_tick"] = None
        entry["reference_tick"] = int(raw[f"arm_{side}_{spec.short_name}"])
        entry["reference_q_rad"] = float(q_value)
    mapping.pop("zero_capture", None)
    mapping["reference_capture"] = {
        "timestamp_unix": time.time(),
        "q_rad": [float(value) for value in q_values],
        "note": "Operator explicitly confirmed physical pose matches the listed URDF q.",
    }
    save_mapping(path, mapping)
    print(f"[WRITE] 已保存已知 URDF 参考姿态：{path}")
    print("[NEXT] 仍须逐关节确认 sign=+1/-1；未确认前 q_rad 保持 null。")


def capture_gripper_endpoint(
    path: Path,
    mapping: dict,
    raw: dict[str, int],
    side: str,
    endpoint: str,
) -> None:
    key = "closed_tick" if endpoint == "closed" else "open_tick"
    tick = int(raw[f"arm_{side}_gripper"])
    mapping["joints"]["gripper"][key] = tick
    entry = mapping["joints"]["gripper"]
    if endpoint == "closed" and entry.get("urdf_closed_rad") is not None:
        entry["reference_tick"] = tick
        entry["reference_q_rad"] = float(entry["urdf_closed_rad"])
    if (
        endpoint == "open"
        and entry.get("reference_tick") is not None
        and entry.get("reference_q_rad") is not None
        and entry.get("sign") in (-1, 1)
        and entry.get("joint_per_encoder_ratio") is not None
    ):
        entry["urdf_open_rad"] = mapped_gripper_q(
            tick, entry, int(mapping["ticks_per_revolution"])
        )
    mapping.setdefault("gripper_capture", {})[endpoint] = {
        "tick": tick,
        "timestamp_unix": time.time(),
    }
    save_mapping(path, mapping)
    print(f"[WRITE] 已保存夹爪 {endpoint} 端点：tick={tick}，文件={path}")
    other = "open_tick" if endpoint == "closed" else "closed_tick"
    if mapping["joints"]["gripper"].get(other) is None:
        print(f"[NEXT] 还需采集 {other}，两个端点齐全后才能输出 gripper q_rad。")


def capture_positive_direction(
    path: Path,
    mapping: dict,
    raw: dict[str, int],
    side: str,
    joint_name: str,
) -> None:
    entry = mapping["joints"][joint_name]
    reference_tick = entry.get("reference_tick", entry.get("zero_tick"))
    if reference_tick is None or entry.get("reference_q_rad") is None:
        raise RuntimeError(f"{joint_name} 尚未采集已知参考姿态")
    current_tick = int(raw[f"arm_{side}_{joint_name}"])
    delta = signed_tick_delta(current_tick, int(reference_tick), int(mapping["ticks_per_revolution"]))
    if abs(delta) < 5:
        raise RuntimeError(
            f"{joint_name} 相对参考点只变化 {delta} tick，过小；请沿 URDF 正方向移动约 5~10°"
        )
    sign = 1 if delta > 0 else -1
    entry["sign"] = sign
    entry["positive_direction_sample_tick"] = current_tick
    entry["positive_direction_delta_tick"] = delta
    save_mapping(path, mapping)
    print(
        f"[WRITE] {joint_name}: reference_tick={reference_tick}, "
        f"positive_sample_tick={current_tick}, delta={delta}, sign={sign:+d}"
    )


def capture_safe_limit(
    path: Path,
    mapping: dict,
    raw: dict[str, int],
    side: str,
    joint_name: str,
    endpoint: str,
) -> None:
    if joint_name not in BODY_JOINT_NAMES:
        raise RuntimeError(f"未知关节 {joint_name!r}；可选：{', '.join(BODY_JOINT_NAMES)}")
    if endpoint not in ("min", "max"):
        raise RuntimeError("--capture-limit 第二个参数必须是 min 或 max")
    entry = mapping["joints"][joint_name]
    tick = int(raw[f"arm_{side}_{joint_name}"])
    q = mapped_body_q(tick, entry, int(mapping["ticks_per_revolution"]))
    if q is None:
        raise RuntimeError(f"{joint_name} 尚未完成参考姿态和 sign，不能计算安全 q 限位")
    entry[f"safe_{endpoint}_tick"] = tick
    entry[f"safe_q_{endpoint}_rad"] = float(q)
    if entry.get("safe_q_min_rad") is not None and entry.get("safe_q_max_rad") is not None:
        if float(entry["safe_q_min_rad"]) >= float(entry["safe_q_max_rad"]):
            raise RuntimeError(
                f"{joint_name} 得到 q_min={entry['safe_q_min_rad']:.4f} >= "
                f"q_max={entry['safe_q_max_rad']:.4f}；请检查 sign 或 min/max 姿态"
            )
    save_mapping(path, mapping)
    print(f"[WRITE] {joint_name} safe_{endpoint}: tick={tick}, q={q:+.6f} rad")


def print_frame(frame: dict, json_lines: bool) -> None:
    if json_lines:
        print(json.dumps({"time": time.time(), "joints": frame}, ensure_ascii=False), flush=True)
        return
    print("\nURDF joint                         ID model     tick       q_rad")
    for name, state in frame.items():
        q_text = "UNMAPPED" if state["q_rad"] is None else f"{state['q_rad']:+.6f}"
        print(f"{name:<34} {state['id']:>2} {state['model']:<8} {state['tick']:>6}  {q_text}")


def main() -> None:
    args = parse_args()
    if sys.version_info < (3, 12):
        target_python = args.lerobot_python.expanduser().resolve()
        if not target_python.exists():
            raise RuntimeError(
                f"当前 Python {sys.version.split()[0]} 无法解析 LeRobot 的 Python 3.12 语法，"
                f"且目标解释器不存在：{target_python}"
            )
        print(
            f"[PYTHON] 当前 {sys.version.split()[0]}；切换到 LeRobot 解释器 {target_python}",
            flush=True,
        )
        os.execv(
            str(target_python),
            [str(target_python), str(Path(__file__).resolve()), *sys.argv[1:]],
        )
    if args.rate_hz <= 0:
        raise ValueError("--rate-hz 必须 > 0")
    capture_count = sum(
        value is not None and value is not False
        for value in (
            args.capture_zero,
            args.capture_reference_q,
            args.capture_gripper,
            args.capture_positive_direction,
            args.capture_limit,
        )
    )
    if capture_count > 1:
        raise RuntimeError("一次只能执行一种采集：zero、reference-q 或 gripper endpoint")
    if args.capture_zero and not args.yes_i_confirm_zero_pose:
        raise RuntimeError("--capture-zero 必须同时提供 --yes-i-confirm-zero-pose")
    if args.capture_reference_q is not None and not args.yes_i_confirm_reference_pose:
        raise RuntimeError("--capture-reference-q 必须同时提供 --yes-i-confirm-reference-pose")
    if args.capture_gripper is not None and not args.yes_i_confirm_gripper_endpoint:
        raise RuntimeError("--capture-gripper 必须同时提供 --yes-i-confirm-gripper-endpoint")
    if args.capture_positive_direction is not None and not args.yes_i_confirm_positive_direction:
        raise RuntimeError(
            "--capture-positive-direction 必须同时提供 --yes-i-confirm-positive-direction"
        )
    if args.capture_limit is not None and not args.yes_i_confirm_safe_limit:
        raise RuntimeError("--capture-limit 必须同时提供 --yes-i-confirm-safe-limit")

    config_path = (args.config or default_config(args.side)).expanduser().resolve()
    mapping = load_mapping(config_path, args.side)
    if capture_count and mapping.get("_read_only_calibration_alias"):
        raise RuntimeError(
            f"{config_path} 固定继承单臂校准 {mapping['_read_only_calibration_alias']}，"
            "不能单独采集或覆盖左侧映射；请更新唯一校准源。"
        )
    motor_cls, norm_mode, bus_cls = load_lerobot(args.lerobot_root)
    bus, motors = build_bus(args.port, args.side, mapping, motor_cls, norm_mode, bus_cls)

    csv_file = None
    writer = None
    try:
        bus.connect(handshake=False)
        print(f"[CONNECTED] {args.port}; 默认只读，不发送位置目标。")
        verify_hardware(bus, motors)
        if args.disable_torque:
            bus.disable_torque(list(motors))
            print("[SAFETY] 已按显式请求关闭 1~7 号舵机扭矩，请支撑机械臂。")

        raw = bus.sync_read("Present_Position", list(motors), normalize=False)
        if args.capture_zero:
            capture_zero(config_path, mapping, raw, args.side)
            return
        if args.capture_reference_q is not None:
            capture_reference(config_path, mapping, raw, args.side, args.capture_reference_q)
            return
        if args.capture_gripper is not None:
            capture_gripper_endpoint(config_path, mapping, raw, args.side, args.capture_gripper)
            return
        if args.capture_positive_direction is not None:
            capture_positive_direction(
                config_path,
                mapping,
                raw,
                args.side,
                args.capture_positive_direction,
            )
            return
        if args.capture_limit is not None:
            capture_safe_limit(
                config_path,
                mapping,
                raw,
                args.side,
                args.capture_limit[0],
                args.capture_limit[1],
            )
            return

        if args.csv:
            args.csv.parent.mkdir(parents=True, exist_ok=True)
            csv_file = args.csv.open("w", newline="", encoding="utf-8")
            fields = ["time"] + [f"{name}.{kind}" for name in map_frame(raw, mapping, args.side) for kind in ("tick", "q_rad")]
            writer = csv.DictWriter(csv_file, fieldnames=fields)
            writer.writeheader()

        start = time.monotonic()
        while True:
            raw = bus.sync_read("Present_Position", list(motors), normalize=False)
            frame = map_frame(raw, mapping, args.side)
            print_frame(frame, args.json_lines)
            if writer:
                row = {"time": time.time()}
                for name, state in frame.items():
                    row[f"{name}.tick"] = state["tick"]
                    row[f"{name}.q_rad"] = state["q_rad"]
                writer.writerow(row)
                csv_file.flush()
            if args.once or (args.duration_s > 0 and time.monotonic() - start >= args.duration_s):
                break
            time.sleep(1.0 / args.rate_hz)
    except KeyboardInterrupt:
        print("\n[STOP] Ctrl+C")
    finally:
        if csv_file:
            csv_file.close()
        if bus.is_connected:
            # Read-only cleanup: never change torque state unless the operator
            # explicitly requested --disable-torque above.
            bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        raise SystemExit(2) from None

import sys

sys.path.append("./")

import sapien.core as sapien
from sapien.render import clear_cache
from collections import OrderedDict
import pdb
from envs import *
import yaml
import importlib
import json
import traceback
import os
import time
from argparse import ArgumentParser

current_file_path = os.path.abspath(__file__)
parent_directory = os.path.dirname(current_file_path)


def class_decorator(task_name):
    envs_module = importlib.import_module(f"envs.{task_name}")
    try:
        env_class = getattr(envs_module, task_name)
        env_instance = env_class()
    except:
        raise SystemExit("No such task")
    return env_instance


def get_embodiment_config(robot_file):
    robot_config_file = os.path.join(robot_file, "config.yml")
    with open(robot_config_file, "r", encoding="utf-8") as f:
        embodiment_args = yaml.load(f.read(), Loader=yaml.FullLoader)
    return embodiment_args


def _parse_task_params(entries):
    """Parse repeatable KEY=YAML_VALUE task parameters from the CLI."""
    result = {}
    for entry in entries or []:
        if "=" not in entry:
            raise ValueError(f"Invalid --task-param {entry!r}; expected KEY=VALUE")
        key, raw_value = entry.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError("--task-param key cannot be empty")
        result[key] = yaml.safe_load(raw_value)
    return result


def main(task_name=None, task_config=None, diagnostic_seed=None, task_params=None):

    task = class_decorator(task_name)
    config_path = f"./task_config/{task_config}.yml"

    with open(config_path, "r", encoding="utf-8") as f:
        args = yaml.load(f.read(), Loader=yaml.FullLoader)

    if diagnostic_seed is not None:
        args["diagnostic_seed"] = int(diagnostic_seed)
    if task_params:
        args["task_parameters"] = {
            **args.get("task_parameters", {}),
            **task_params,
        }

    args['task_name'] = task_name

    embodiment_type = args.get("embodiment")
    embodiment_config_path = os.path.join(CONFIGS_PATH, "_embodiment_config.yml")

    with open(embodiment_config_path, "r", encoding="utf-8") as f:
        _embodiment_types = yaml.load(f.read(), Loader=yaml.FullLoader)

    def get_embodiment_file(embodiment_type):
        robot_file = _embodiment_types[embodiment_type]["file_path"]
        if robot_file is None:
            raise "missing embodiment files"
        return robot_file

    if len(embodiment_type) == 1:
        args["left_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["right_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["dual_arm_embodied"] = True
    elif len(embodiment_type) == 3:
        args["left_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["right_robot_file"] = get_embodiment_file(embodiment_type[1])
        args["embodiment_dis"] = embodiment_type[2]
        args["dual_arm_embodied"] = False
    else:
        raise "number of embodiment config parameters should be 1 or 3"

    args["left_embodiment_config"] = get_embodiment_config(args["left_robot_file"])
    args["right_embodiment_config"] = get_embodiment_config(args["right_robot_file"])

    if len(embodiment_type) == 1:
        embodiment_name = str(embodiment_type[0])
    else:
        embodiment_name = str(embodiment_type[0]) + "+" + str(embodiment_type[1])

    # show config
    print("============= Config =============\n")
    print("\033[95mMessy Table:\033[0m " + str(args["domain_randomization"]["cluttered_table"]))
    print("\033[95mRandom Background:\033[0m " + str(args["domain_randomization"]["random_background"]))
    if args["domain_randomization"]["random_background"]:
        print(" - Clean Background Rate: " + str(args["domain_randomization"]["clean_background_rate"]))
    print("\033[95mRandom Light:\033[0m " + str(args["domain_randomization"]["random_light"]))
    if args["domain_randomization"]["random_light"]:
        print(" - Crazy Random Light Rate: " + str(args["domain_randomization"]["crazy_random_light_rate"]))
    print("\033[95mRandom Table Height:\033[0m " + str(args["domain_randomization"]["random_table_height"]))
    print("\033[95mRandom Head Camera Distance:\033[0m " + str(args["domain_randomization"]["random_head_camera_dis"]))

    print("\033[94mHead Camera Config:\033[0m " + str(args["camera"]["head_camera_type"]) + f", " +
          str(args["camera"]["collect_head_camera"]))
    print("\033[94mWrist Camera Config:\033[0m " + str(args["camera"]["wrist_camera_type"]) + f", " +
          str(args["camera"]["collect_wrist_camera"]))
    print("\033[94mEmbodiment Config:\033[0m " + embodiment_name)
    print("\n==================================")

    args["embodiment_name"] = embodiment_name
    args['task_config'] = task_config
    args["save_path"] = os.path.join(args["save_path"], str(args["task_name"]), args["task_config"])
    run(task, args)


def run(TASK_ENV, args):
    diagnostic_seed = args.get("diagnostic_seed")
    epid = int(diagnostic_seed) if diagnostic_seed is not None else 0
    suc_num, fail_num, seed_list = 0, 0, []

    print(f"Task Name: \033[34m{args['task_name']}\033[0m")

    # =========== Collect Seed ===========
    os.makedirs(args["save_path"], exist_ok=True)

    if not args["use_seed"]:
        print("\033[93m" + "[Start Seed and Pre Motion Data Collection]" + "\033[0m")
        args["need_plan"] = True

        if diagnostic_seed is None and os.path.exists(os.path.join(args["save_path"], "seed.txt")):
            with open(os.path.join(args["save_path"], "seed.txt"), "r") as file:
                seed_list = file.read().split()
                if len(seed_list) != 0:
                    seed_list = [int(i) for i in seed_list]
                    suc_num = len(seed_list)
                    epid = max(seed_list) + 1
            print(f"Exist seed file, Start from: {epid} / {suc_num}")

        while suc_num < args["episode_num"]:
            try:
                TASK_ENV.setup_demo(now_ep_num=suc_num, seed=epid, **args)
                TASK_ENV.play_once()

                task_success = TASK_ENV.check_success() if TASK_ENV.plan_success else False
                if TASK_ENV.plan_success and task_success:
                    print(f"simulate data episode {suc_num} success! (seed = {epid})")
                    seed_list.append(epid)
                    TASK_ENV.save_traj_data(suc_num)
                    suc_num += 1
                else:
                    print(f"simulate data episode {suc_num} fail! (seed = {epid})")
                    if diagnostic_seed is not None:
                        left_status = [result.get("status", "Unknown") for result in TASK_ENV.left_joint_path]
                        right_status = [result.get("status", "Unknown") for result in TASK_ENV.right_joint_path]
                        left_failures = [
                            {"segment": index, "reason": result.get("failure_reason", "unknown")}
                            for index, result in enumerate(TASK_ENV.left_joint_path)
                            if result.get("status") != "Success"
                        ]
                        right_failures = [
                            {"segment": index, "reason": result.get("failure_reason", "unknown")}
                            for index, result in enumerate(TASK_ENV.right_joint_path)
                            if result.get("status") != "Success"
                        ]

                        def wrist_roll_summary(paths):
                            summary = []
                            for index, result in enumerate(paths):
                                positions = result.get("position")
                                if result.get("status") != "Success" or positions is None or len(positions) == 0:
                                    summary.append({"segment": index, "status": result.get("status", "Unknown")})
                                    continue
                                # Planner paths contain the six arm joints in
                                # arm_joints_name order; wrist_roll is last.
                                wrist = positions[:, -1]
                                summary.append({
                                    "segment": index,
                                    "start": round(float(wrist[0]), 4),
                                    "end": round(float(wrist[-1]), 4),
                                    "range": [round(float(wrist.min()), 4), round(float(wrist.max()), 4)],
                                    "travel": round(float(abs(wrist[1:] - wrist[:-1]).sum()), 4),
                                })
                            return summary

                        print(
                            "Diagnostic result: "
                            f"plan_success={TASK_ENV.plan_success}, "
                            f"task_success={task_success}, "
                            f"left_plan_status={left_status}, "
                            f"right_plan_status={right_status}"
                        )
                        print(f"Diagnostic left wrist_roll: {wrist_roll_summary(TASK_ENV.left_joint_path)}")
                        print(f"Diagnostic right wrist_roll: {wrist_roll_summary(TASK_ENV.right_joint_path)}")
                        print(f"Diagnostic planner failures: left={left_failures}, right={right_failures}")

                        gripper_state = {}
                        for side in ("left", "right"):
                            joint = TASK_ENV.robot.left_entity.find_joint_by_name(f"{side}_gripper")
                            if joint is None:
                                continue
                            entity = TASK_ENV.robot.left_entity
                            active_joints = entity.get_active_joints()
                            qpos = entity.get_qpos()[active_joints.index(joint)]
                            gripper_state[side] = {
                                "qpos": round(float(qpos), 5),
                                "drive_target": round(float(joint.get_drive_target()[0]), 5),
                            }
                        hammer_contacts = []
                        for contact in TASK_ENV.scene.get_contacts():
                            names = [body.entity.name for body in contact.bodies]
                            if "020_hammer" not in names:
                                continue
                            impulses = [float(np.linalg.norm(point.impulse)) for point in contact.points]
                            hammer_contacts.append({
                                "pair": names,
                                "max_impulse": round(max(impulses, default=0.0), 7),
                            })
                        print(f"Diagnostic gripper joints: {gripper_state}")
                        print(f"Diagnostic hammer contacts after planning stopped: {hammer_contacts}")
                    fail_num += 1

                TASK_ENV.close_env()

                if args["render_freq"]:
                    TASK_ENV.viewer.close()
            except UnStableError as e:
                print(" -------------")
                print(f"simulate data episode {suc_num} fail! (seed = {epid})")
                print("Error: ", e)
                print(" -------------")
                fail_num += 1
                TASK_ENV.close_env()

                if args["render_freq"]:
                    TASK_ENV.viewer.close()
                time.sleep(0.3)
            except Exception as e:
                # stack_trace = traceback.format_exc()
                print(" -------------")
                print(f"simulate data episode {suc_num} fail! (seed = {epid})")
                print("Error: ", e)
                print(" -------------")
                fail_num += 1
                TASK_ENV.close_env()

                if args["render_freq"]:
                    TASK_ENV.viewer.close()
                time.sleep(1)

            epid += 1

            if diagnostic_seed is None:
                with open(os.path.join(args["save_path"], "seed.txt"), "w") as file:
                    for sed in seed_list:
                        file.write("%s " % sed)
            else:
                print(f"Diagnostic seed test complete; seed.txt was not modified (seed={diagnostic_seed}).")
                break

        tries = 1 if diagnostic_seed is not None else epid
        print(f"\nComplete simulation, failed \033[91m{fail_num}\033[0m times / {tries} tries \n")
    else:
        print("\033[93m" + "Use Saved Seeds List".center(30, "-") + "\033[0m")
        with open(os.path.join(args["save_path"], "seed.txt"), "r") as file:
            seed_list = file.read().split()
            seed_list = [int(i) for i in seed_list]

    # =========== Collect Data ===========

    if args["collect_data"]:
        print("\033[93m" + "[Start Data Collection]" + "\033[0m")

        args["need_plan"] = False
        args["render_freq"] = 0
        args["save_data"] = True

        clear_cache_freq = args["clear_cache_freq"]

        st_idx = 0

        def exist_hdf5(idx):
            file_path = os.path.join(args["save_path"], 'data', f'episode{idx}.hdf5')
            return os.path.exists(file_path)

        while exist_hdf5(st_idx):
            st_idx += 1

        for episode_idx in range(st_idx, args["episode_num"]):
            print(f"\033[34mTask name: {args['task_name']}\033[0m")

            TASK_ENV.setup_demo(now_ep_num=episode_idx, seed=seed_list[episode_idx], **args)

            traj_data = TASK_ENV.load_tran_data(episode_idx)
            args["left_joint_path"] = traj_data["left_joint_path"]
            args["right_joint_path"] = traj_data["right_joint_path"]
            TASK_ENV.set_path_lst(args)

            info_file_path = os.path.join(args["save_path"], "scene_info.json")

            if not os.path.exists(info_file_path):
                with open(info_file_path, "w", encoding="utf-8") as file:
                    json.dump({}, file, ensure_ascii=False)

            with open(info_file_path, "r", encoding="utf-8") as file:
                info_db = json.load(file)

            info = TASK_ENV.play_once()
            info_db[f"episode_{episode_idx}"] = info

            with open(info_file_path, "w", encoding="utf-8") as file:
                json.dump(info_db, file, ensure_ascii=False, indent=4)

            TASK_ENV.close_env(clear_cache=((episode_idx + 1) % clear_cache_freq == 0))
            TASK_ENV.merge_pkl_to_hdf5_video()
            TASK_ENV.remove_data_cache()
            assert TASK_ENV.check_success(), "Collect Error"

        command = f"cd description && bash gen_episode_instructions.sh {args['task_name']} {args['task_config']} {args['language_num']}"
        os.system(command)


if __name__ == "__main__":
    from test_render import Sapien_TEST
    Sapien_TEST()

    import torch.multiprocessing as mp
    mp.set_start_method("spawn", force=True)

    parser = ArgumentParser()
    parser.add_argument("task_name", type=str)
    parser.add_argument("task_config", type=str)
    parser.add_argument(
        "--diagnostic-seed",
        type=int,
        default=None,
        help="Run exactly one seed during pre-motion planning and do not modify seed.txt.",
    )
    parser.add_argument(
        "--task-param",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override a task-specific parameter; VALUE is parsed as YAML. Repeat as needed.",
    )
    parser = parser.parse_args()
    task_name = parser.task_name
    task_config = parser.task_config

    main(
        task_name=task_name,
        task_config=task_config,
        diagnostic_seed=parser.diagnostic_seed,
        task_params=_parse_task_params(parser.task_param),
    )

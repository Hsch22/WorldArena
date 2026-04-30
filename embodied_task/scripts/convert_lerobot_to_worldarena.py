import argparse
import json
import os
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import pandas as pd


STATE_KEY = "observation.state"
ACTION_KEY = "action"
CAMERA_DIR = "observation.images.cam_high"


def read_jsonl(path: Path):
    if not path.is_file():
        return []
    rows = []
    with path.open("r") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def stack_column(df: pd.DataFrame, column: str, path: Path) -> np.ndarray:
    if column not in df.columns:
        raise KeyError(f"{path} is missing column {column!r}")
    rows = [np.asarray(value, dtype=np.float32) for value in df[column].to_list()]
    if not rows:
        raise ValueError(f"{path} column {column!r} is empty")
    values = np.stack(rows, axis=0)
    if values.ndim != 2 or values.shape[1] != 14:
        raise ValueError(f"{path} column {column!r} has shape {values.shape}, expected (N, 14)")
    return values


def count_video_frames(path: Path) -> int:
    reader = imageio.get_reader(str(path))
    try:
        return int(reader.count_frames())
    finally:
        reader.close()


def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        return
    try:
        os.symlink(src, dst)
    except OSError:
        import shutil

        shutil.copy2(src, dst)


def task_prompt_maps(task_root: Path):
    tasks_by_index = {}
    for item in read_jsonl(task_root / "meta" / "tasks.jsonl"):
        if "task_index" in item and "task" in item:
            tasks_by_index[int(item["task_index"])] = str(item["task"])

    episodes_by_index = {}
    for item in read_jsonl(task_root / "meta" / "episodes.jsonl"):
        if "episode_index" in item:
            episodes_by_index[int(item["episode_index"])] = item

    return tasks_by_index, episodes_by_index


def episode_prompt(df: pd.DataFrame, episode_meta: dict, tasks_by_index: dict[int, str]) -> str:
    tasks = episode_meta.get("tasks") if episode_meta else None
    if tasks:
        return str(tasks[0]).strip()
    if "task_index" in df.columns and len(df) > 0:
        task_index = int(df["task_index"].iloc[0])
        prompt = tasks_by_index.get(task_index)
        if prompt:
            return prompt.strip()
    return ""


def convert_task(source_root: Path, output_root: Path, task: str) -> dict:
    task_root = source_root / task
    if not task_root.is_dir():
        raise FileNotFoundError(f"Missing task directory: {task_root}")

    data_dir = task_root / "data" / "chunk-000"
    video_dir = task_root / "videos" / "chunk-000" / CAMERA_DIR
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Missing parquet directory: {data_dir}")
    if not video_dir.is_dir():
        raise FileNotFoundError(f"Missing camera video directory: {video_dir}")

    demo_dir = output_root / task / "aloha-agilex_clean_50" / "aloha-agilex_clean_50"
    out_video_dir = demo_dir / "video"
    out_states_dir = demo_dir / "states"
    out_actions_dir = demo_dir / "actions"
    out_instr_dir = demo_dir / "instructions"
    for directory in (out_video_dir, out_states_dir, out_actions_dir, out_instr_dir):
        directory.mkdir(parents=True, exist_ok=True)

    tasks_by_index, episodes_by_index = task_prompt_maps(task_root)
    metadata = []
    skipped = []

    for parquet_path in sorted(data_dir.glob("episode_*.parquet")):
        try:
            episode_index = int(parquet_path.stem.split("_")[-1])
        except ValueError:
            skipped.append({"path": str(parquet_path), "reason": "could not parse episode index"})
            continue

        src_video_path = video_dir / f"episode_{episode_index:06d}.mp4"
        if not src_video_path.is_file():
            skipped.append({"episode_index": episode_index, "reason": f"missing video {src_video_path}"})
            continue

        try:
            df = pd.read_parquet(parquet_path)
            states = stack_column(df, STATE_KEY, parquet_path)
            actions = stack_column(df, ACTION_KEY, parquet_path)
            video_frames = count_video_frames(src_video_path)
        except Exception as exc:
            skipped.append({"episode_index": episode_index, "reason": str(exc)})
            continue

        n_frames = min(int(states.shape[0]), int(actions.shape[0]), video_frames)
        if n_frames < 45:
            skipped.append({"episode_index": episode_index, "reason": f"too short: {n_frames} frames"})
            continue

        states = states[:n_frames]
        actions = actions[:n_frames]
        ep_name = f"episode{episode_index}"
        dst_video_path = out_video_dir / f"{ep_name}.mp4"
        link_or_copy(src_video_path.resolve(), dst_video_path)

        np.save(out_states_dir / f"{ep_name}.npy", states)
        np.save(out_actions_dir / f"{ep_name}.npy", actions)
        prompt = episode_prompt(df, episodes_by_index.get(episode_index, {}), tasks_by_index)
        if not prompt:
            prompt = task.replace("_", " ")
        with (out_instr_dir / f"{ep_name}.json").open("w") as f:
            json.dump({"instruction": prompt}, f, ensure_ascii=False)

        metadata.append(
            {
                "task": task,
                "episode_index": episode_index,
                "video_path": str(dst_video_path.absolute()),
                "n_frames": n_frames,
                "source_parquet_path": str(parquet_path.resolve()),
                "source_video_path": str(src_video_path.resolve()),
            }
        )

    return {"task": task, "metadata": metadata, "skipped": skipped}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source_root",
        default="/share/project/tanhuajie/dataset/RoboTwin2_lerobot/Clean",
        help="LeRobot Clean root containing task directories.",
    )
    parser.add_argument(
        "--output_root",
        default="/share/project/husicheng/WorldArena/embodied_task/data/robotwin2_lerobot_worldarena",
    )
    parser.add_argument("--tasks", nargs="+", default=["adjust_bottle"])
    parser.add_argument("--metadata_name", default="robotwin_metadata.json")
    return parser.parse_args()


def main():
    args = parse_args()
    source_root = Path(args.source_root).resolve()
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    all_metadata = []
    summary = {"source_root": str(source_root), "output_root": str(output_root), "tasks": {}}
    for task in args.tasks:
        result = convert_task(source_root, output_root, task)
        all_metadata.extend(result["metadata"])
        summary["tasks"][task] = {
            "episodes": len(result["metadata"]),
            "skipped": result["skipped"],
            "chunks_45_sliding": sum(item["n_frames"] - 45 + 1 for item in result["metadata"]),
        }

    metadata_path = output_root / args.metadata_name
    with metadata_path.open("w") as f:
        json.dump(all_metadata, f, indent=2)
    summary["metadata_path"] = str(metadata_path)

    summary_path = output_root / "conversion_summary.json"
    with summary_path.open("w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
verify_tartanair.py
Quick verification of downloaded TartanAir V1 data.
Checks structure, image resolution, depth format, pose format, frame counts.

Usage:
    python verify_tartanair.py /path/to/data/tartanair

Run this BEFORE writing any pipeline code to confirm your data is sane.
"""

import sys
import os
import glob
import numpy as np

def check_image(path):
    """Check a single image, return (height, width, channels)."""
    try:
        import cv2
        img = cv2.imread(path)
        if img is None:
            return None, f"cv2.imread returned None for {path}"
        return img.shape, None
    except Exception as e:
        return None, str(e)

def check_depth(path):
    """Check a single depth file, return (shape, dtype, min, max, mean)."""
    try:
        depth = np.load(path)
        return {
            "shape": depth.shape,
            "dtype": str(depth.dtype),
            "min": float(np.min(depth)),
            "max": float(np.max(depth)),
            "mean": float(np.mean(depth)),
        }, None
    except Exception as e:
        return None, str(e)

def check_pose(path):
    """Check pose file, return (num_lines, sample_line, format_ok)."""
    try:
        with open(path, 'r') as f:
            lines = f.readlines()
        num_lines = len(lines)
        if num_lines == 0:
            return None, "Empty pose file"

        # Parse first line
        parts = lines[0].strip().split()
        num_values = len(parts)
        values = [float(p) for p in parts]

        # Expected: tx ty tz qx qy qz qw (7 values)
        format_ok = num_values == 7

        # Check quaternion norm (should be ~1.0)
        if format_ok:
            quat = values[3:]
            quat_norm = np.sqrt(sum(q**2 for q in quat))
        else:
            quat_norm = None

        return {
            "num_poses": num_lines,
            "values_per_line": num_values,
            "format_ok": format_ok,
            "first_pose": values,
            "quat_norm": quat_norm,
        }, None
    except Exception as e:
        return None, str(e)


def main():
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <tartanair_root>")
        sys.exit(1)

    root = sys.argv[1]
    if not os.path.isdir(root):
        print(f"Error: {root} is not a directory")
        sys.exit(1)

    print(f"\n{'='*60}")
    print(f"  TartanAir V1 Data Verification")
    print(f"  Root: {root}")
    print(f"{'='*60}\n")

    # Find all environments
    envs = sorted([d for d in os.listdir(root)
                    if os.path.isdir(os.path.join(root, d))])

    if not envs:
        print("  No environment directories found!")
        sys.exit(1)

    print(f"Found {len(envs)} environments: {', '.join(envs)}\n")

    intrinsics_determined = False
    img_shape = None

    for env in envs:
        env_dir = os.path.join(root, env)
        print(f"--- {env} ---")

        for diff in ["Easy", "Hard"]:
            diff_dir = os.path.join(env_dir, diff)
            if not os.path.isdir(diff_dir):
                print(f"  {diff}: [NOT FOUND]")
                continue

            trajs = sorted(glob.glob(os.path.join(diff_dir, "P*")))
            if not trajs:
                print(f"  {diff}: [NO TRAJECTORIES]")
                continue

            print(f"  {diff}: {len(trajs)} trajectories")

            # Check first trajectory in detail
            traj = trajs[0]
            traj_name = os.path.basename(traj)

            # Images
            img_dir = os.path.join(traj, "image_left")
            if os.path.isdir(img_dir):
                imgs = sorted(glob.glob(os.path.join(img_dir, "*.png")))
                num_imgs = len(imgs)

                if imgs and not intrinsics_determined:
                    shape, err = check_image(imgs[0])
                    if shape is not None:
                        img_shape = shape
                        h, w = shape[0], shape[1]
                        print(f"    {traj_name}/image_left: {num_imgs} frames, "
                              f"resolution {w}x{h}")
                        intrinsics_determined = True
                    else:
                        print(f"    {traj_name}/image_left: {num_imgs} frames, "
                              f"[READ ERROR: {err}]")
                else:
                    print(f"    {traj_name}/image_left: {num_imgs} frames")
            else:
                print(f"    {traj_name}/image_left: [MISSING]")

            # Depth
            depth_dir = os.path.join(traj, "depth_left")
            if os.path.isdir(depth_dir):
                depths = sorted(glob.glob(os.path.join(depth_dir, "*.npy")))
                num_depths = len(depths)

                if depths:
                    info, err = check_depth(depths[0])
                    if info is not None:
                        print(f"    {traj_name}/depth_left: {num_depths} frames, "
                              f"shape={info['shape']}, dtype={info['dtype']}, "
                              f"range=[{info['min']:.2f}, {info['max']:.2f}]m")
                    else:
                        print(f"    {traj_name}/depth_left: {num_depths} frames, "
                              f"[READ ERROR: {err}]")
                else:
                    print(f"    {traj_name}/depth_left: [EMPTY]")
            else:
                print(f"    {traj_name}/depth_left: [MISSING]")

            # Pose
            pose_file = os.path.join(traj, "pose_left.txt")
            if os.path.isfile(pose_file):
                info, err = check_pose(pose_file)
                if info is not None:
                    ok_str = "OK" if info["format_ok"] else "UNEXPECTED"
                    qn = info["quat_norm"]
                    qn_str = f", quat_norm={qn:.6f}" if qn else ""
                    print(f"    {traj_name}/pose_left.txt: {info['num_poses']} poses, "
                          f"{info['values_per_line']} values/line [{ok_str}]{qn_str}")
                else:
                    print(f"    {traj_name}/pose_left.txt: [READ ERROR: {err}]")
            else:
                print(f"    {traj_name}/pose_left.txt: [MISSING]")

            # Frame count consistency
            if os.path.isdir(img_dir) and os.path.isfile(pose_file):
                imgs = glob.glob(os.path.join(img_dir, "*.png"))
                info, _ = check_pose(pose_file)
                if info:
                    if len(imgs) == info["num_poses"]:
                        print(f"    Frame count: {len(imgs)} images = "
                              f"{info['num_poses']} poses [CONSISTENT]")
                    else:
                        print(f"    Frame count: {len(imgs)} images != "
                              f"{info['num_poses']} poses [MISMATCH!]")

        print()

    # Summary
    print(f"{'='*60}")
    print(f"  SUMMARY")
    print(f"{'='*60}")

    if img_shape is not None:
        h, w = img_shape[0], img_shape[1]
        print(f"\n  Image resolution: {w} x {h}")
        print(f"\n  Intrinsic matrix K (VERIFY - based on TartanAir docs):")
        cx = w / 2
        cy = h / 2
        fx = fy = 320  # documented focal length for TartanAir
        print(f"    K = [[{fx},   0, {cx}],")
        print(f"         [  0, {fy}, {cy}],")
        print(f"         [  0,   0,   1]]")
        print(f"\n  For cv2.findEssentialMat:")
        print(f"    focal = {fx}")
        print(f"    pp = ({cx}, {cy})")
    else:
        print("\n  [WARNING] Could not determine image resolution.")
        print("  Install opencv-python: pip install opencv-python")

    print(f"\n  Pose format: NED frame")
    print(f"    tx ty tz qx qy qz qw")
    print(f"    x=forward, y=right, z=down")
    print(f"    Use tartanair_tools/evaluation/trajectory_transform.py")
    print(f"    for cam2ned conversion if needed.\n")

    # Disk usage
    total_size = 0
    for dirpath, dirnames, filenames in os.walk(root):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            if os.path.isfile(fp):
                total_size += os.path.getsize(fp)

    print(f"  Total disk usage: {total_size / (1024**3):.2f} GB\n")


if __name__ == "__main__":
    main()

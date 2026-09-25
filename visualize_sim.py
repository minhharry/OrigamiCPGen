"""Script to scan inference outputs and generate folding simulation HTMLs."""

import argparse
import glob
import os
import torch

from data import get_data_extended
from solver import OrigamiObjectMatrix
from visualization import visualize_simulation


def main():
    """Main function to scan and visualize simulations."""
    parser = argparse.ArgumentParser(
        description="Generate simulation HTML files for crease pattern JSONs"
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        default="inference_output",
        help="Directory containing inference JSON outputs",
    )
    parser.add_argument(
        "--num_steps",
        type=int,
        default=10000,
        help="Number of simulation steps to run",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force regeneration of HTML files even if they exist",
    )
    args = parser.parse_args()

    if not os.path.exists(args.input_dir):
        print(f"Input directory does not exist: {args.input_dir}")
        return

    search_pattern = os.path.join(args.input_dir, "**", "*.json")
    json_paths = sorted(glob.glob(search_pattern, recursive=True))

    if not json_paths:
        print(f"No JSON files found in {args.input_dir}")
        return

    print(f"Found {len(json_paths)} JSON files in {args.input_dir}.")

    for json_path in json_paths:
        base_path = os.path.splitext(json_path)[0]
        html_path = f"{base_path}_sim{args.num_steps}.html"

        if os.path.exists(html_path) and not args.force:
            print(f"Skipping: {html_path} already exists.")
            continue

        print(f"Simulating: {json_path} -> {html_path}")
        try:
            points, lines, faces, target_theta, _ = get_data_extended(json_path)

            if faces.shape[0] == 0:
                print(f"Skipping {json_path}: No faces defined.")
                continue

            ori = OrigamiObjectMatrix(
                points.clone().unsqueeze(0),
                lines,
                faces,
                target_theta.unsqueeze(0),
            )

            visualize_simulation(
                ori,
                num_steps=args.num_steps,
                run_all_steps=True,
                save_path=html_path,
                show=False,
            )
            print(f"Successfully saved simulation to {html_path}")

        except Exception as e:
            print(f"Error processing {json_path}: {e}")


if __name__ == "__main__":
    main()

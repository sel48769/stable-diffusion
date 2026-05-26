import os
import csv
import random
import subprocess
from pathlib import Path

PROMPT_FILE = "caramel/proxy_prompts.csv"
OUTPUT_DIR = Path("caramel/proxy_retain")
IMAGE_DIR = OUTPUT_DIR / "images"
LABELS_FILE = OUTPUT_DIR / "labels.csv"

IMAGE_DIR.mkdir(parents=True, exist_ok=True)

rows_out = []
image_id = 0

with open(PROMPT_FILE, "r") as f:
    reader = csv.DictReader(f)

    for row in reader:
        label = int(row["label"])
        prompt = row["prompt"]
        num_images = int(row["num_images"])

        for _ in range(num_images):
            filename = f"{image_id:05d}.png"

            # Random seed for diversity
            seed = random.randint(0, 999999)

            cmd = [
                "python",
                "scripts/txt2img.py",
                "--prompt", prompt,
                "--ddim_steps", "20",
                "--n_samples", "1",
                "--n_iter", "1",
                "--scale", "7.5",
                "--seed", str(seed),
                "--outdir", str(OUTPUT_DIR / "raw_outputs"),
            ]

            print(f"Generating {filename}: {prompt} (seed={seed})")

            subprocess.run(cmd, check=True)

            # Stable Diffusion saves samples here
            samples_dir = OUTPUT_DIR / "raw_outputs" / "samples"
            sample_files = sorted(samples_dir.glob("*.png"))

            if not sample_files:
                raise RuntimeError("No generated image found.")

            newest = sample_files[-1]

            final_path = IMAGE_DIR / filename

            newest.rename(final_path)

            rows_out.append({
                "filename": filename,
                "label": label,
                "prompt": prompt,
            })

            image_id += 1

with open(LABELS_FILE, "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["filename", "label", "prompt"]
    )

    writer.writeheader()
    writer.writerows(rows_out)

print(f"\nSaved proxy dataset to: {OUTPUT_DIR}")
print(f"Saved labels to: {LABELS_FILE}")
print(f"Total images generated: {image_id}")

"""Download and cache official public LLMBar and MT-Bench Human Agreement datasets."""

import json
from pathlib import Path
import urllib.request

BASE_URL = "https://raw.githubusercontent.com/princeton-nlp/LLMBar/main/Dataset/"

DATASETS = {
    "llmbar_adversarial_manual": ("LLMBar/Adversarial/Manual/dataset.json", "datasets/external/llmbar/adversarial_manual.json"),
    "llmbar_adversarial_neighbor": ("LLMBar/Adversarial/Neighbor/dataset.json", "datasets/external/llmbar/adversarial_neighbor.json"),
    "llmbar_adversarial_gptinst": ("LLMBar/Adversarial/GPTInst/dataset.json", "datasets/external/llmbar/adversarial_gptinst.json"),
    "llmbar_adversarial_gptout": ("LLMBar/Adversarial/GPTOut/dataset.json", "datasets/external/llmbar/adversarial_gptout.json"),
    "llmbar_natural": ("LLMBar/Natural/dataset.json", "datasets/external/llmbar/natural.json"),
    "mt_bench_human": ("Processed/MT-Bench/dataset.json", "datasets/external/mt_bench_human/dataset.json"),
}


def main():
    dest_dir = Path("datasets/external")
    dest_dir.mkdir(parents=True, exist_ok=True)

    summary = {}
    for name, (remote_rel, local_rel) in DATASETS.items():
        url = BASE_URL + remote_rel
        out_path = Path(local_rel)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        print(f"Downloading {name} from {url}...")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (ARBITER Benchmark Downloader)"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

        summary[name] = len(data)
        print(f"  [+] Saved {len(data)} items to {out_path}")

    print("\nPublic benchmark caching complete!")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

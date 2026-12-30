"""Optional explicit download of supplementary public linguistic resources."""
import subprocess

if __name__ == "__main__":
    root = "https://raw.githubusercontent.com/Andrea-de-Varda/partially-canonical-axes/88c0d4221f5bcf1270f45b0f5ee04dd818e7035b/"
    for path in [
        "data/perceptual.csv",
        "data/language_data/hypernymy_pairs.jsonl",
        "data/language_data/wug_pairs.jsonl",
        "LANG_selectivity.py",
        "feature_data.py",
        "data/README.md",
    ]:
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--max-time",
                "60",
                root + path,
                "-o",
                "inputs/" + path.split("/")[-1],
            ],
            check=True,
        )

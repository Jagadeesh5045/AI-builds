"""Run the full index-tuning lab and write report.md + results.json."""

from index_tuning_lab import run

if __name__ == "__main__":
    summary = run(out_dir=".")
    print(summary["report"])
    print("Wrote report.md and results.json")

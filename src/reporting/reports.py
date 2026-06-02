import argparse
import json
from pathlib import Path
import sys


SRC_DIR = next(parent for parent in Path(__file__).resolve().parents if parent.name == "src")
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


from config import project_path, save_json


def read_json(path):
    path = Path(path)
    return json.loads(path.read_text(encoding = "utf-8"))


def load_run(run_dir):
    run_dir = project_path(run_dir)
    metrics = read_json(run_dir / "metrics.json")
    return run_dir.name, metrics


def metric(metrics, key):
    return "%.4f" % float(metrics.get(key, 0.0))


def write_markdown(rows, output_dir):
    lines = [
        "# QueryForge Alignment Report",
        "",
        "| run | rows | execution accuracy | valid SQL | exact SQL | mean latency |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, metrics in rows:
        latency = metrics.get("latency", {})
        lines.append(
            "| %s | %d | %s | %s | %s | %s |" % (
                name,
                metrics.get("rows", 0),
                metric(metrics, "execution_accuracy"),
                metric(metrics, "valid_sql_rate"),
                metric(metrics, "exact_sql_rate"),
                "%.4f" % float(latency.get("mean", 0.0)),
            )
        )
    report_path = output_dir / "alignment_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding = "utf-8")
    return report_path


def compare_runs(run_dirs, output_dir):
    output_dir = project_path(output_dir)
    output_dir.mkdir(parents = True, exist_ok = True)
    rows = [load_run(run_dir) for run_dir in run_dirs]
    report_path = write_markdown(rows, output_dir)
    payload = {
        "runs": [
            {
                "name": name,
                "metrics": metrics,
            }
            for name, metrics in rows
        ],
        "report": str(report_path),
    }
    save_json(payload, output_dir / "alignment_report.json")
    return payload


def build_arg_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action = "append", required = True)
    parser.add_argument("--output-dir", default = "reports/spider")
    return parser


def main():
    args = build_arg_parser().parse_args()
    result = compare_runs(args.run, args.output_dir)
    print(json.dumps(result, indent = 2, sort_keys = True))


if __name__ == "__main__":
    main()


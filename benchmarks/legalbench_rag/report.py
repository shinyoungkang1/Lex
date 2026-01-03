"""
Report generator for LegalBench-RAG evaluation.

Generates JSON and HTML reports from evaluation results.
"""

import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

from .metrics import EvaluationReport


def generate_report(report: EvaluationReport, output_path: Path) -> None:
    """Generate evaluation report in JSON and HTML formats."""
    # Generate JSON report
    json_path = output_path.with_suffix(".json")
    generate_json_report(report, json_path)

    # Generate HTML report
    html_path = output_path.with_suffix(".html")
    generate_html_report(report, html_path)


def generate_json_report(report: EvaluationReport, output_path: Path) -> None:
    """Generate JSON report."""
    # Convert to dict, excluding large query_results
    data = {
        "retriever_type": report.retriever_type,
        "timestamp": datetime.now().isoformat(),
        "total_queries": report.total_queries,
        "total_corpus_chars": report.total_corpus_chars,
        "timing": {
            "total_seconds": report.total_time_seconds,
            "avg_query_ms": report.avg_query_time_ms,
        },
        "precision": {
            "@10": report.avg_precision_at_10,
            "@20": report.avg_precision_at_20,
        },
        "recall": {
            "@10": report.avg_recall_at_10,
            "@20": report.avg_recall_at_20,
        },
        "character_level": {
            "precision": report.avg_char_precision,
            "recall": report.avg_char_recall,
            "f1": report.avg_char_f1,
        },
        "by_dataset": report.dataset_metrics,
        "target_comparison": {
            "target": 0.696,
            "achieved": report.avg_recall_at_10,
            "passed": report.avg_recall_at_10 >= 0.696,
        },
    }

    output_path.write_text(json.dumps(data, indent=2))
    print(f"[report] JSON saved to {output_path}")


def generate_html_report(report: EvaluationReport, output_path: Path) -> None:
    """Generate HTML report."""
    target = 0.696
    passed = report.avg_recall_at_10 >= target
    status_class = "pass" if passed else "fail"
    status_emoji = "✅" if passed else "❌"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>LegalBench-RAG Evaluation Report</title>
    <style>
        :root {{
            --bg: #0d1117;
            --fg: #c9d1d9;
            --border: #30363d;
            --accent: #58a6ff;
            --pass: #3fb950;
            --fail: #f85149;
        }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: var(--bg);
            color: var(--fg);
            max-width: 900px;
            margin: 0 auto;
            padding: 2rem;
            line-height: 1.6;
        }}
        h1 {{ color: var(--accent); border-bottom: 1px solid var(--border); padding-bottom: 0.5rem; }}
        h2 {{ color: var(--fg); margin-top: 2rem; }}
        .summary {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 1rem;
            margin: 1.5rem 0;
        }}
        .card {{
            background: #161b22;
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 1rem;
        }}
        .card h3 {{
            margin: 0 0 0.5rem 0;
            font-size: 0.9rem;
            color: #8b949e;
        }}
        .card .value {{
            font-size: 2rem;
            font-weight: bold;
            color: var(--accent);
        }}
        .status {{
            padding: 1rem;
            border-radius: 8px;
            margin: 1rem 0;
            font-size: 1.2rem;
        }}
        .status.pass {{
            background: rgba(63, 185, 80, 0.1);
            border: 1px solid var(--pass);
            color: var(--pass);
        }}
        .status.fail {{
            background: rgba(248, 81, 73, 0.1);
            border: 1px solid var(--fail);
            color: var(--fail);
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 1rem 0;
        }}
        th, td {{
            padding: 0.75rem;
            text-align: left;
            border-bottom: 1px solid var(--border);
        }}
        th {{
            background: #161b22;
            color: #8b949e;
            font-weight: 500;
        }}
        .metric-bar {{
            background: #21262d;
            border-radius: 4px;
            height: 8px;
            overflow: hidden;
        }}
        .metric-bar-fill {{
            height: 100%;
            background: var(--accent);
            border-radius: 4px;
        }}
        .timestamp {{
            color: #8b949e;
            font-size: 0.85rem;
        }}
    </style>
</head>
<body>
    <h1>LegalBench-RAG Evaluation Report</h1>
    <p class="timestamp">Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>

    <div class="status {status_class}">
        {status_emoji} Target: {target:.1%} | Achieved: {report.avg_recall_at_10:.1%}
    </div>

    <div class="summary">
        <div class="card">
            <h3>Retriever</h3>
            <div class="value">{report.retriever_type}</div>
        </div>
        <div class="card">
            <h3>Queries</h3>
            <div class="value">{report.total_queries:,}</div>
        </div>
        <div class="card">
            <h3>Corpus Size</h3>
            <div class="value">{report.total_corpus_chars / 1_000_000:.1f}M</div>
        </div>
        <div class="card">
            <h3>Avg Query Time</h3>
            <div class="value">{report.avg_query_time_ms:.0f}ms</div>
        </div>
    </div>

    <h2>Precision Metrics</h2>
    <table>
        <tr>
            <th>K</th>
            <th>Precision</th>
            <th>Visual</th>
        </tr>
        <tr>
            <td>@10</td>
            <td>{report.avg_precision_at_10:.2%}</td>
            <td><div class="metric-bar"><div class="metric-bar-fill" style="width: {report.avg_precision_at_10 * 100}%"></div></div></td>
        </tr>
        <tr>
            <td>@20</td>
            <td>{report.avg_precision_at_20:.2%}</td>
            <td><div class="metric-bar"><div class="metric-bar-fill" style="width: {report.avg_precision_at_20 * 100}%"></div></div></td>
        </tr>
    </table>

    <h2>Recall Metrics</h2>
    <table>
        <tr>
            <th>K</th>
            <th>Recall</th>
            <th>Visual</th>
        </tr>
        <tr>
            <td>@10</td>
            <td>{report.avg_recall_at_10:.2%}</td>
            <td><div class="metric-bar"><div class="metric-bar-fill" style="width: {report.avg_recall_at_10 * 100}%"></div></div></td>
        </tr>
        <tr>
            <td>@20</td>
            <td>{report.avg_recall_at_20:.2%}</td>
            <td><div class="metric-bar"><div class="metric-bar-fill" style="width: {report.avg_recall_at_20 * 100}%"></div></div></td>
        </tr>
    </table>

    {generate_dataset_table(report)}

    <h2>Timing</h2>
    <table>
        <tr>
            <th>Metric</th>
            <th>Value</th>
        </tr>
        <tr>
            <td>Total Time</td>
            <td>{report.total_time_seconds:.1f}s</td>
        </tr>
        <tr>
            <td>Average Query Time</td>
            <td>{report.avg_query_time_ms:.0f}ms</td>
        </tr>
        <tr>
            <td>Queries/Second</td>
            <td>{report.total_queries / report.total_time_seconds if report.total_time_seconds > 0 else 0:.1f}</td>
        </tr>
    </table>

    <footer style="margin-top: 3rem; padding-top: 1rem; border-top: 1px solid var(--border); color: #8b949e; font-size: 0.85rem;">
        <p>Lex Legal Assistance Platform | LegalBench-RAG Evaluation</p>
    </footer>
</body>
</html>
"""

    output_path.write_text(html)
    print(f"[report] HTML saved to {output_path}")


def generate_dataset_table(report: EvaluationReport) -> str:
    """Generate dataset breakdown table."""
    if not report.dataset_metrics:
        return ""

    rows = ""
    for dataset, metrics in report.dataset_metrics.items():
        rows += f"""
        <tr>
            <td>{dataset}</td>
            <td>{metrics.get('count', 0)}</td>
            <td>{metrics.get('precision_at_10', 0):.2%}</td>
            <td>{metrics.get('recall_at_10', 0):.2%}</td>
        </tr>
        """

    return f"""
    <h2>By Dataset</h2>
    <table>
        <tr>
            <th>Dataset</th>
            <th>Queries</th>
            <th>P@10</th>
            <th>R@10</th>
        </tr>
        {rows}
    </table>
    """


def print_console_report(report: EvaluationReport) -> None:
    """Print report to console."""
    target = 0.696

    print("\n" + "=" * 60)
    print("LegalBench-RAG Evaluation Results")
    print("=" * 60)
    print(f"Retriever: {report.retriever_type}")
    print(f"Queries:   {report.total_queries:,}")
    print(f"Corpus:    {report.total_corpus_chars / 1_000_000:.1f}M characters")
    print()

    print("┌─────────────────┬──────────┬──────────┐")
    print("│ K               │ Precision│ Recall   │")
    print("├─────────────────┼──────────┼──────────┤")
    print(f"│ @10             │ {report.avg_precision_at_10:>7.1%} │ {report.avg_recall_at_10:>7.1%} │")
    print(f"│ @20             │ {report.avg_precision_at_20:>7.1%} │ {report.avg_recall_at_20:>7.1%} │")
    print("└─────────────────┴──────────┴──────────┘")
    print()

    if report.dataset_metrics:
        print("By Dataset:")
        for dataset, metrics in report.dataset_metrics.items():
            print(f"  {dataset}: P@10={metrics.get('precision_at_10', 0):.1%}, R@10={metrics.get('recall_at_10', 0):.1%}")
        print()

    print(f"Timing: {report.total_time_seconds:.1f}s total, {report.avg_query_time_ms:.0f}ms/query")
    print()

    if report.avg_recall_at_10 >= target:
        print(f"✅ PASSED: {report.avg_recall_at_10:.1%} >= {target:.1%} target")
    else:
        print(f"❌ FAILED: {report.avg_recall_at_10:.1%} < {target:.1%} target")

    print("=" * 60)

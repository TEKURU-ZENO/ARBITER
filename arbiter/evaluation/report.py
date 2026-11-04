"""HTML and JSON Evaluation Report Generators."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from arbiter.judges.base import EvaluationVerdict


class EvaluationReport(BaseModel):
    """Aggregate evaluation report for one or more evaluated instances."""
    title: str = "ARBITER Evaluation Report"
    timestamp: str
    total_evaluations: int
    mean_score: float
    mean_confidence: float
    pass_rate: float
    verdicts: List[EvaluationVerdict]
    metadata: Dict[str, Any] = Field(default_factory=dict)

    def to_json(self, indent: int = 2) -> str:
        """Export report as formatted JSON string."""
        return self.model_dump_json(indent=indent)

    def save_json(self, path: str | Path) -> None:
        """Save report to JSON file."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(self.to_json())

    def to_html(self) -> str:
        """Generate a modern, responsive HTML report."""
        verdict_rows = []
        for i, v in enumerate(self.verdicts, 1):
            badge_class = "pass" if v.passed else "fail"
            criteria_items = "".join(
                f"<span class='crit-pill'>{k}: <b>{val:.1f}</b></span>"
                for k, val in v.criteria_breakdown.items()
            )
            strengths_items = "".join(f"<li>{s}</li>" for s in v.strengths)
            weaknesses_items = "".join(f"<li>{w}</li>" for w in v.weaknesses)

            row = f"""
            <div class="verdict-card">
              <div class="card-header">
                <div>
                  <span class="index">#{i}</span>
                  <strong>{v.judge_name}</strong>
                  <span class="badge {badge_class}">{'PASSED' if v.passed else 'FAILED'}</span>
                </div>
                <div class="score-box">
                  <span class="score">{v.score:.1f}</span>
                  <span class="scale">/100</span>
                </div>
              </div>
              <div class="card-body">
                <p class="explanation"><b>Analysis:</b> {v.explanation}</p>
                {f'<div class="criteria-container">{criteria_items}</div>' if criteria_items else ''}
                <div class="feedback-grid">
                  {f'<div class="strengths"><h5>Strengths</h5><ul>{strengths_items}</ul></div>' if strengths_items else ''}
                  {f'<div class="weaknesses"><h5>Weaknesses</h5><ul>{weaknesses_items}</ul></div>' if weaknesses_items else ''}
                </div>
              </div>
              <div class="card-footer">
                <span>Confidence: <b>{v.confidence * 100:.0f}%</b></span>
                <span>Latency: <b>{v.latency_ms:.1f} ms</b></span>
                <span>Tokens: <b>{v.tokens_used}</b></span>
              </div>
            </div>
            """
            verdict_rows.append(row)

        verdicts_html = "\n".join(verdict_rows)

        html_template = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>{self.title}</title>
  <style>
    :root {{
      --bg: #0d1117;
      --card-bg: #161b22;
      --border: #30363d;
      --text: #c9d1d9;
      --text-bright: #f0f6fc;
      --accent: #58a6ff;
      --pass: #238636;
      --fail: #da3633;
    }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      background: var(--bg);
      color: var(--text);
      margin: 0;
      padding: 30px;
    }}
    .container {{
      max-width: 900px;
      margin: 0 auto;
    }}
    header {{
      border-bottom: 1px solid var(--border);
      padding-bottom: 20px;
      margin-bottom: 30px;
    }}
    h1 {{ color: var(--text-bright); margin: 0 0 10px 0; }}
    .summary-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 15px;
      margin-bottom: 30px;
    }}
    .metric-card {{
      background: var(--card-bg);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 15px;
      text-align: center;
    }}
    .metric-value {{
      font-size: 28px;
      font-weight: bold;
      color: var(--accent);
      margin-top: 5px;
    }}
    .verdict-card {{
      background: var(--card-bg);
      border: 1px solid var(--border);
      border-radius: 8px;
      margin-bottom: 20px;
      overflow: hidden;
    }}
    .card-header {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 15px 20px;
      background: rgba(255, 255, 255, 0.02);
      border-bottom: 1px solid var(--border);
    }}
    .index {{ color: #8b949e; margin-right: 8px; font-weight: bold; }}
    .badge {{
      display: inline-block;
      padding: 3px 8px;
      border-radius: 12px;
      font-size: 12px;
      font-weight: bold;
      margin-left: 10px;
      color: #fff;
    }}
    .badge.pass {{ background: var(--pass); }}
    .badge.fail {{ background: var(--fail); }}
    .score {{ font-size: 24px; font-weight: bold; color: var(--text-bright); }}
    .scale {{ color: #8b949e; font-size: 14px; }}
    .card-body {{ padding: 20px; }}
    .explanation {{ line-height: 1.5; margin: 0 0 15px 0; }}
    .criteria-container {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 15px; }}
    .crit-pill {{
      background: #21262d;
      border: 1px solid var(--border);
      padding: 4px 10px;
      border-radius: 6px;
      font-size: 12px;
    }}
    .feedback-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 15px; }}
    h5 {{ margin: 0 0 8px 0; color: var(--text-bright); font-size: 13px; text-transform: uppercase; }}
    ul {{ margin: 0; padding-left: 20px; font-size: 13px; }}
    .card-footer {{
      display: flex;
      justify-content: space-between;
      padding: 10px 20px;
      background: rgba(0, 0, 0, 0.2);
      border-top: 1px solid var(--border);
      font-size: 12px;
      color: #8b949e;
    }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>ARBITER Evaluation Report</h1>
      <div>Generated at: <b>{self.timestamp}</b> | Evaluator Trust Engine</div>
    </header>

    <div class="summary-grid">
      <div class="metric-card">
        <div>Total Instances</div>
        <div class="metric-value">{self.total_evaluations}</div>
      </div>
      <div class="metric-card">
        <div>Mean Score</div>
        <div class="metric-value">{self.mean_score:.1f}</div>
      </div>
      <div class="metric-card">
        <div>Pass Rate</div>
        <div class="metric-value">{self.pass_rate * 100:.0f}%</div>
      </div>
      <div class="metric-card">
        <div>Mean Confidence</div>
        <div class="metric-value">{self.mean_confidence * 100:.0f}%</div>
      </div>
    </div>

    <div class="verdicts-section">
      {verdicts_html}
    </div>
  </div>
</body>
</html>
"""
        return html_template

    def save_html(self, path: str | Path) -> None:
        """Save report to HTML file."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(self.to_html())

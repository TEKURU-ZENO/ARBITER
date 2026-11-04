"""Unit tests for ARBITER Explainability & Monitoring Dashboard."""

from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from arbiter.api.main import app
from arbiter.api.routes import get_dashboard


def test_dashboard_file_integrity():
    html_path = Path("dashboard/index.html")
    assert html_path.exists()
    assert html_path.is_file()

    content = html_path.read_text(encoding="utf-8")
    assert "ARBITER" in content
    assert "plotly-heatmap" in content
    assert "plotly-ece" in content
    assert "plotly-drift" in content
    assert "plotly-redteam" in content
    assert "d3-graph-svg" in content
    assert "Live Evaluation & Verification Inspector" in content


def test_dashboard_route_direct():
    response = get_dashboard()
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "ARBITER Control Center" in response.body.decode("utf-8")


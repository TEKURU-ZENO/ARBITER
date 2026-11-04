"""Pytest configuration and environment overrides."""

import os

# Disable any external telemetry/tracing attempting outbound network connections in sandbox
os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGSMITH_API_KEY"] = ""
os.environ["LOGFIRE_IGNORE_NO_CONFIG"] = "1"

# telemetry.py - import this FIRST in app.py (Part G2)
import os

from azure.monitor.opentelemetry import configure_azure_monitor


def init_telemetry():
    """Call this before any other setup in your application."""
    connection_string = os.environ.get("APPLICATIONINSIGHTS_CONNECTION_STRING")
    if not connection_string:
        print("WARNING: APPLICATIONINSIGHTS_CONNECTION_STRING not set - "
              "telemetry will NOT be sent to Application Insights.")
        return
    configure_azure_monitor(connection_string=connection_string)
    print("Application Insights initialized.")

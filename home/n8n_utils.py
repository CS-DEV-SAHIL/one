import json
import os
import urllib.error
import urllib.request
from decouple import config


def notify_n8n_meeting_request(payload: dict) -> tuple[bool, str]:
    """
    Sends a meeting request payload to an n8n webhook.
    Set N8N_MEETING_WEBHOOK_URL in the environment.
    """
    webhook_url = config("N8N_MEETING_WEBHOOK_URL", default=os.environ.get("N8N_MEETING_WEBHOOK_URL", "")).strip()
    if not webhook_url:
        return False, "N8N_MEETING_WEBHOOK_URL is not configured"

    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        webhook_url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=12) as response:
            response_text = response.read().decode("utf-8", errors="ignore")
            return True, response_text
    except urllib.error.HTTPError as error:
        error_text = error.read().decode("utf-8", errors="ignore") if error.fp else str(error)
        return False, error_text
    except Exception as error:
        return False, str(error)

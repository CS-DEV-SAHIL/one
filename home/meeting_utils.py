import re
from typing import Iterable


MEETING_KEYWORDS = (
    "schedule",
    "meeting",
    "interview",
    "call",
    "meet",
    "book",
    "appointment",
    "availability",
    "available",
    "demo",
    "connect",
)

MEETING_TYPE_KEYWORDS = [
    ("interview", "interview"),
    ("recruit", "recruiter"),
    ("hiring manager", "recruiter"),
    ("client", "client"),
    ("project", "client"),
    ("demo", "client"),
    ("call", "meeting"),
    ("meeting", "meeting"),
]

PROFILE_QUERY_KEYWORDS = (
    "who is sahil",
    "about sahil",
    "introduce sahil",
    "who are you",
    "resume",
    "cv",
    "curriculum vitae",
    "tech stack",
    "stack",
    "technologies",
    "tools",
    "projects",
    "experience",
    "education",
    "ai tools",
    "ai expertise",
    "llm",
    "agent",
    "automation",
    "n8n",
    "contact sahil",
    "hire sahil",
    "work with sahil",
    "reach sahil",
    "connect with sahil",
    "contact him",
    "contact him directly",
)

NAME_PATTERNS = [
    r"\b(?:my name is|i am|i'm|this is)\s+([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+){0,3})\b",
    r"\b(?:name[:\-]\s*)([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+){0,3})\b",
]

COMPANY_PATTERNS = [
    r"\b(?:from|at|with)\s+([A-Z][a-zA-Z0-9&.,'\-\s]{1,60})",
    r"\bcompany[:\-]\s*([A-Z][a-zA-Z0-9&.,'\-\s]{1,60})",
]

EMAIL_PATTERN = r"[\w\.-]+@[\w\.-]+\.\w+"
PHONE_PATTERN = r"(?:\+?\d[\d\s().-]{7,}\d)"
TIME_HINT_PATTERN = r"(?:on|for|at|around)\s+([^.!?\n]{3,80})"


def _clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip()


def _first_match(patterns: Iterable[str], text: str, flags=re.IGNORECASE) -> str:
    for pattern in patterns:
        match = re.search(pattern, text, flags)
        if match:
            return _clean_text(match.group(1))
    return ""


def _extract_preferred_time(text: str) -> str:
    lowered = text.lower()
    direct_time_match = re.search(TIME_HINT_PATTERN, text, re.IGNORECASE)
    if direct_time_match:
        candidate = _clean_text(direct_time_match.group(1))
        if any(token in candidate.lower() for token in ("am", "pm", ":", "today", "tomorrow", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "next")):
            return candidate

    simple_time_match = re.search(
        r"\b(?:today|tomorrow|this\s+(?:evening|morning|afternoon)|next\s+\w+|\w+day)\b.*",
        lowered,
        re.IGNORECASE,
    )
    if simple_time_match:
        return _clean_text(simple_time_match.group(0))

    return ""


def get_combined_message_text(chat_history: list, current_message: str) -> str:
    history_text = " ".join(
        str(item.get("content", ""))
        for item in chat_history
        if isinstance(item, dict) and item.get("role") == "user"
    )
    return _clean_text(" ".join([history_text, current_message]))


def is_meeting_intent(text: str) -> bool:
    lowered = text.lower()
    return any(keyword in lowered for keyword in MEETING_KEYWORDS)


def infer_meeting_type(text: str) -> str:
    lowered = text.lower()
    for keyword, meeting_type in MEETING_TYPE_KEYWORDS:
        if keyword in lowered:
            return meeting_type
    return "meeting"


def is_profile_query(text: str) -> bool:
    lowered = (text or "").lower()
    return any(keyword in lowered for keyword in PROFILE_QUERY_KEYWORDS)


def extract_meeting_details(chat_history: list, current_message: str) -> dict:
    combined_text = get_combined_message_text(chat_history, current_message)
    current_text = _clean_text(current_message)

    # Extract purpose loosely based on 'discuss' keyword, or fallback to the current text if it's substantial
    purpose_match = re.search(r'(?:discuss|regarding|about)\s+(.+?)(?:,|\.|$)', combined_text, re.IGNORECASE)
    purpose = purpose_match.group(1).strip()[:100] if purpose_match else ""
    if not purpose and len(current_text) > 15 and not re.match(r'^(my name is|i am|i want to)', current_text, re.IGNORECASE):
        purpose = current_text[:100]
    if not purpose:
        purpose = "Meeting Request"

    details = {
        "is_meeting_request": is_meeting_intent(combined_text),
        "full_name": _first_match(NAME_PATTERNS, combined_text) or _first_match(NAME_PATTERNS, current_text),
        "email": re.search(EMAIL_PATTERN, combined_text, re.IGNORECASE).group(0) if re.search(EMAIL_PATTERN, combined_text, re.IGNORECASE) else "",
        "phone": re.search(PHONE_PATTERN, combined_text, re.IGNORECASE).group(0) if re.search(PHONE_PATTERN, combined_text, re.IGNORECASE) else "",
        "company": _first_match(COMPANY_PATTERNS, combined_text) or _first_match(COMPANY_PATTERNS, current_text),
        "purpose": purpose,
        "meeting_type": infer_meeting_type(combined_text),
        "preferred_time": _extract_preferred_time(combined_text),
        "timezone": "",
        "notes": current_text,
    }

    purpose_patterns = [
        r"\b(?:for|about|regarding)\s+([^.!?\n]{8,120})",
        r"\bpurpose[:\-]\s*([^.!?\n]{5,120})",
        r"\b(?:to)\s+(schedule|discuss|talk about|review|interview|meet)\s+([^.!?\n]{5,120})",
    ]
    purpose = _first_match(purpose_patterns, combined_text)
    if purpose:
        details["purpose"] = purpose
    elif details["meeting_type"] == "interview":
        details["purpose"] = "Interview discussion"
    elif details["meeting_type"] == "recruiter":
        details["purpose"] = "Recruiter introduction"
    elif details["meeting_type"] == "client":
        details["purpose"] = "Client project discussion"
    elif details["is_meeting_request"]:
        details["purpose"] = "Meeting request"

    timezone_match = re.search(r"\b(?:IST|UTC|GMT|EST|PST|CST|MST|Asia/Kolkata|Asia/Calcutta)\b", combined_text, re.IGNORECASE)
    if timezone_match:
        details["timezone"] = timezone_match.group(0)

    return details


def missing_meeting_fields(details: dict) -> list[str]:
    missing = []
    if not details.get("full_name"):
        missing.append("your name")
    if not details.get("email") and not details.get("phone"):
        missing.append("your email or phone number")
    if not details.get("purpose"):
        missing.append("the purpose of the meeting")
    if not details.get("preferred_time"):
        missing.append("your preferred meeting/interview time")
    return missing


def build_schedule_prompt(details: dict, audience: str = "general") -> str:
    missing = missing_meeting_fields(details)
    if not missing:
        return ""

    lead_lines = {
        "recruiter": "Certainly, I can help schedule an interview.",
        "client": "Certainly, I can help arrange a meeting.",
        "meeting": "Certainly, I can help schedule this.",
        "general": "Certainly, I can help schedule this.",
    }
    lead = lead_lines.get(audience, lead_lines["general"])

    missing_str = ", ".join(missing[:-1]) + f" and {missing[-1]}" if len(missing) > 1 else missing[0]
    question = f"Could you please share your {missing_str} so I can set this up for you?"

    known_parts = []
    if details.get("full_name"):
        known_parts.append(f"name: {details['full_name']}")
    if details.get("company"):
        known_parts.append(f"company: {details['company']}")
    if details.get("purpose"):
        known_parts.append(f"purpose: {details['purpose']}")
    if details.get("preferred_time"):
        known_parts.append(f"time: {details['preferred_time']}")

    context_line = f"I have {', '.join(known_parts)}. " if known_parts else ""
    return f"{lead} {context_line}{question}"

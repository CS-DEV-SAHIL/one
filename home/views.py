import json
import os
import uuid

from django.http import FileResponse, Http404, JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.csrf import csrf_exempt

from .ai_agents import RecruiterAgent
from .meeting_utils import extract_meeting_details, is_profile_query, missing_meeting_fields
from .models import (
    Blog,
    ContactItem,
    Education,
    Experience,
    Profile,
    Project,
    SkillCategory,
    SocialLink,
    Stat,
    TypedRole,
    VisitorMeeting,
    WhatsAppChat,
)


ROLE_VALUES = {"client", "recruiter", "visitor"}
ROLE_PROMPT = "Hello! I am Sahil's AI assistant. To ensure I provide the most relevant information, could you tell me if you are connecting as a Recruiter, a Client/Service Inquiry, or just exploring?"


def _normalize_role(value: str) -> str:
    value = (value or "").strip().lower()
    return value if value in ROLE_VALUES else ""


def _get_stored_role(history: list) -> str:
    for item in history:
        if isinstance(item, dict) and item.get("role") == "meta" and item.get("key") == "visitor_role":
            return _normalize_role(item.get("value", ""))
    return ""


def _set_stored_role(history: list, role: str) -> list:
    role = _normalize_role(role)
    filtered = [
        item
        for item in history
        if not (isinstance(item, dict) and item.get("role") == "meta" and item.get("key") == "visitor_role")
    ]
    if role:
        filtered.insert(0, {"role": "meta", "key": "visitor_role", "value": role})
    return filtered


def _get_stored_flow(history: list) -> str:
    for item in history:
        if isinstance(item, dict) and item.get("role") == "meta" and item.get("key") == "chat_flow":
            return str(item.get("value", "") or "")
    return ""


def _set_stored_flow(history: list, flow: str) -> list:
    flow = (flow or "").strip()
    filtered = [
        item
        for item in history
        if not (isinstance(item, dict) and item.get("role") == "meta" and item.get("key") == "chat_flow")
    ]
    if flow:
        filtered.insert(0, {"role": "meta", "key": "chat_flow", "value": flow})
    return filtered


def _recent_chat_messages(history: list, limit: int = 10) -> list:
    messages = [item for item in history if isinstance(item, dict) and item.get("role") in {"user", "ai"}]
    return messages[-limit:]


def index(request):
    """Render the portfolio homepage with all dynamic data from DB."""
    typed_roles = list(TypedRole.objects.values_list("title", flat=True))
    social_links = SocialLink.objects.all()
    stats = Stat.objects.all()
    skill_categories = SkillCategory.objects.prefetch_related("skills").all()
    experiences = Experience.objects.prefetch_related("projects", "achievements", "techs").all()
    projects = Project.objects.prefetch_related("techs").all()
    educations = Education.objects.prefetch_related("scores").all()
    contact_items = ContactItem.objects.all()
    blogs = Blog.objects.prefetch_related("tags").filter(is_published=True, is_featured=True).order_by("order", "-published_date")[:3]

    context = {
        "typed_roles_json": json.dumps(typed_roles),
        "social_links": social_links,
        "stats": stats,
        "skill_categories": skill_categories,
        "experiences": experiences,
        "projects": projects,
        "educations": educations,
        "blogs": blogs,
        "contact_items": contact_items,
    }
    return render(request, "index.html", context)


def blog_list(request):
    """Render all published blogs."""
    blogs = Blog.objects.prefetch_related("tags").filter(is_published=True).order_by("-published_date")
    return render(request, "blog_list.html", {"blogs": blogs})


def blog_detail(request, slug):
    """Render a single blog detail page."""
    blog = get_object_or_404(Blog, slug=slug, is_published=True)
    return render(request, "blog_detail.html", {"blog": blog})


def visitors_list(request):
    """Render the visitors / meetings page."""
    meetings = VisitorMeeting.objects.all()
    return render(request, "visitors.html", {"meetings": meetings})


def resume_download(request):
    """Serve the uploaded resume PDF as a downloadable file."""
    profile = Profile.objects.first()
    if not profile:
        raise Http404("Resume not available")

    if profile.resume_file:
        profile.resume_file.open("rb")
        filename = os.path.basename(profile.resume_file.name)
        return FileResponse(profile.resume_file, as_attachment=True, filename=filename)

    if profile.resume_url:
        return redirect(profile.resume_url)

    raise Http404("Resume not available")


@csrf_exempt
def web_chat(request):
    """Frontend AI chat endpoint."""
    if request.method != "POST":
        return JsonResponse({"error": "Method not allowed"}, status=405)

    try:
        data = json.loads(request.body or b"{}")
        incoming_msg = (data.get("message") or "").strip()
        session_id = (data.get("session_id") or "").strip() or f"web_{uuid.uuid4().hex[:10]}"
        visitor_role = _normalize_role(data.get("visitor_role") or "")

        chat, _created = WhatsAppChat.objects.get_or_create(phone_number=session_id)
        history = chat.history if isinstance(chat.history, list) else json.loads(chat.history or "[]")

        stored_role = _get_stored_role(history)
        if visitor_role:
            stored_role = visitor_role
            history = _set_stored_role(history, visitor_role)
            chat.history = history
            chat.save(update_fields=["history", "last_updated"])
        else:
            visitor_role = stored_role

        if not visitor_role:
            return JsonResponse(
                {
                    "needs_role": True,
                    "response": ROLE_PROMPT,
                    "role_options": [
                        {"label": "Client", "value": "client"},
                        {"label": "Recruiter", "value": "recruiter"},
                        {"label": "Just Exploring", "value": "visitor"},
                    ],
                    "session_id": session_id,
                }
            )

        if not incoming_msg:
            return JsonResponse({"error": "No message provided", "session_id": session_id}, status=400)

        agent = RecruiterAgent(phone_number=session_id, request=request)
        flow_state = _get_stored_flow(history)
        if is_profile_query(incoming_msg):
            history = _set_stored_flow(history, "")
            flow_state = ""

        meeting_details = extract_meeting_details(history, incoming_msg)
        ai_response = agent.process_message(incoming_msg, history, audience=visitor_role)

        history.append({"role": "user", "content": incoming_msg})
        ai_flow = ""
        if is_profile_query(incoming_msg):
            ai_flow = ""
        elif meeting_details.get("is_meeting_request") or flow_state == "meeting_details":
            ai_flow = "meeting_details" if missing_meeting_fields(meeting_details) else ""
        elif "request has been submitted" in ai_response.lower():
            ai_flow = "meeting_submitted"

        history = _set_stored_flow(history, ai_flow)
        history.append({"role": "ai", "content": ai_response, "flow": ai_flow})
        chat.history = history
        chat.save(update_fields=["history", "last_updated"])

        return JsonResponse({"response": ai_response, "session_id": session_id, "visitor_role": visitor_role})
    except Exception as e:
        import traceback

        traceback.print_exc()
        return JsonResponse({"error": str(e)}, status=500)

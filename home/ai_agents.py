import traceback

import requests as http_requests
from decouple import config

from .models import (
    ContactItem,
    Education,
    Experience,
    Profile,
    Project,
    SkillCategory,
)


# ══════════════════════════════════════════════════════════════════════════════
# LLM Provider Configuration (Fallback Chain: Gemini → HuggingFace → NVIDIA)
# ══════════════════════════════════════════════════════════════════════════════

GEMINI_API_KEY = config("GEMINI_API_KEY", default="")
HF_TOKEN = config("HF_TOKEN", default="")
NVIDIA_API_KEY = config("NVIDIA_API_KEY", default="")
HF_MODEL = config("HF_MODEL", default="mistralai/Mistral-7B-Instruct-v0.3")
NVIDIA_MODEL = config("NVIDIA_MODEL", default="google/gemma-3n-e4b-it")

HF_CHAT_URL = "https://router.huggingface.co/hf-inference/v1/chat/completions"
NVIDIA_CHAT_URL = "https://integrate.api.nvidia.com/v1/chat/completions"

_gemini_llm_instance = None


# ── Provider Helpers ─────────────────────────────────────────────────────────


def _get_gemini_llm():
    """Lazily instantiate and cache the Gemini LangChain client."""
    global _gemini_llm_instance
    if _gemini_llm_instance is not None:
        return _gemini_llm_instance
    if not GEMINI_API_KEY:
        return None
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI

        _gemini_llm_instance = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash", google_api_key=GEMINI_API_KEY
        )
        return _gemini_llm_instance
    except Exception:
        traceback.print_exc()
        return None


def _call_openai_compatible(url, api_key, model, messages, max_tokens=512, temperature=0.20):
    """
    Generic caller for any OpenAI-compatible chat completions endpoint.
    Works with HuggingFace Inference API and NVIDIA NIM.
    """
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 0.70,
        "stream": False,
    }
    resp = http_requests.post(url, headers=headers, json=payload, timeout=45)
    resp.raise_for_status()
    data = resp.json()
    choices = data.get("choices") or []
    if not choices:
        return ""
    return (choices[0].get("message") or {}).get("content", "").strip()


def invoke_with_fallback(messages_dicts):
    """
    Try LLM providers in priority order: Gemini → HuggingFace → NVIDIA.

    Args:
        messages_dicts: list of dicts in OpenAI chat format,
                        e.g. [{"role": "system", "content": "..."}, ...]

    Returns:
        The first successful non-empty response string, or "".
    """
    # ── 1. Gemini (via LangChain) ────────────────────────────────────────
    if GEMINI_API_KEY:
        try:
            from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

            lc_messages = []
            for m in messages_dicts:
                role = m.get("role", "")
                content = m.get("content", "")
                if role == "system":
                    lc_messages.append(SystemMessage(content=content))
                elif role == "user":
                    lc_messages.append(HumanMessage(content=content))
                elif role == "assistant":
                    lc_messages.append(AIMessage(content=content))

            llm = _get_gemini_llm()
            if llm:
                response = llm.invoke(lc_messages)
                text = getattr(response, "content", "").strip()
                if text:
                    print("[LLM] Gemini responded successfully.")
                    return text
        except Exception:
            print("[LLM] Gemini failed, trying next provider...")
            traceback.print_exc()

    # ── 2. HuggingFace Inference API ─────────────────────────────────────
    if HF_TOKEN:
        try:
            print("[LLM] Trying HuggingFace...")
            text = _call_openai_compatible(
                HF_CHAT_URL, HF_TOKEN, HF_MODEL, messages_dicts
            )
            if text:
                print("[LLM] HuggingFace responded successfully.")
                return text
        except Exception:
            print("[LLM] HuggingFace failed, trying next provider...")
            traceback.print_exc()

    # ── 3. NVIDIA NIM API ────────────────────────────────────────────────
    if NVIDIA_API_KEY:
        try:
            print("[LLM] Trying NVIDIA...")
            text = _call_openai_compatible(
                NVIDIA_CHAT_URL, NVIDIA_API_KEY, NVIDIA_MODEL, messages_dicts
            )
            if text:
                print("[LLM] NVIDIA responded successfully.")
                return text
        except Exception:
            print("[LLM] NVIDIA failed.")
            traceback.print_exc()

    print("[LLM] All providers exhausted. No response available.")
    return ""


# ══════════════════════════════════════════════════════════════════════════════
# Profile Context Builder
# ══════════════════════════════════════════════════════════════════════════════


def get_profile_context(request=None):
    """
    Builds a rich, comprehensive knowledge base from ALL database models.
    This is the single source of truth the AI agent uses to answer questions.
    """
    try:
        profile = Profile.objects.first()
        if not profile:
            return "Profile information is not available."

        # ── Resume URL ──────────────────────────────────────────────────────
        resume_link = "Not provided"
        if profile.resume_file:
            if request:
                resume_link = request.build_absolute_uri(profile.resume_file.url)
            else:
                from django.conf import settings
                base_url = getattr(settings, 'SITE_URL', 'http://localhost:8000')
                resume_link = f"{base_url}{profile.resume_file.url}"
        elif profile.resume_url:
            resume_link = profile.resume_url

        # ── Skills ──────────────────────────────────────────────────────────
        skills_text = ""
        skill_categories = SkillCategory.objects.prefetch_related("skills").all()
        for cat in skill_categories:
            skill_names = ", ".join(s.name for s in cat.skills.all())
            if skill_names:
                skills_text += f"  - {cat.title}: {skill_names}\n"

        # ── Experience ──────────────────────────────────────────────────────
        experience_text = ""
        experiences = Experience.objects.prefetch_related("projects", "achievements", "techs").all()
        for exp in experiences:
            experience_text += f"\n  [{exp.company} — {exp.role}] ({exp.date_display()})\n"
            experience_text += f"  Location: {exp.location}\n"
            if exp.intro_text:
                experience_text += f"  Overview: {exp.intro_text}\n"
            achievements = exp.achievements.all()
            if achievements:
                experience_text += "  Key Contributions:\n"
                for a in achievements:
                    experience_text += f"    - {a.text}\n"
            projects = exp.projects.all()
            if projects:
                experience_text += "  Projects at this company:\n"
                for p in projects:
                    experience_text += f"    - {p.title}: {p.description}\n"
            techs = exp.techs.all()
            if techs:
                tech_names = ", ".join(t.name for t in techs)
                experience_text += f"  Technologies used: {tech_names}\n"

        # ── Projects ────────────────────────────────────────────────────────
        projects_text = ""
        projects = Project.objects.prefetch_related("techs").all()
        for proj in projects:
            tech_names = ", ".join(t.name for t in proj.techs.all())
            projects_text += f"\n  [{proj.title}]\n"
            projects_text += f"  Description: {proj.description}\n"
            if tech_names:
                projects_text += f"  Tech Stack: {tech_names}\n"
            if proj.project_url:
                projects_text += f"  Live/Repo URL: {proj.project_url}\n"
            if proj.complexity_notes:
                projects_text += f"  Challenges Faced: {proj.complexity_notes}\n"
            if proj.solution_found:
                projects_text += f"  How it was solved: {proj.solution_found}\n"

        # ── Education ───────────────────────────────────────────────────────
        education_text = ""
        educations = Education.objects.prefetch_related("scores").all()
        for edu in educations:
            education_text += f"\n  {edu.institution} — {edu.degree} ({edu.date_range})\n"
            scores = edu.scores.all()
            if scores:
                scores_text = ", ".join(s.label for s in scores)
                education_text += f"  Results: {scores_text}\n"

        # ── Contact Items ────────────────────────────────────────────────────
        contact_text = ""
        contact_items = ContactItem.objects.all()
        for item in contact_items:
            contact_text += f"  - {item.label}: {item.url}\n"

        # ── Assemble Full Context ────────────────────────────────────────────
        context = f"""
=== PERSONAL INFO ===
Name: {profile.name}
Current Role: {profile.terminal_role} at {profile.terminal_company}
Location: {profile.location}
Email: {profile.email}
Phone: {profile.phone}
Resume: {resume_link}

Professional Summary:
{profile.summary_text}

=== SKILLS & TECH STACK ===
{skills_text if skills_text else profile.terminal_stack}

AI/ML Expertise:
{profile.terminal_ai_expertise}

=== WORK EXPERIENCE ===
{experience_text if experience_text else "No experience records found."}

=== PROJECTS ===
{projects_text if projects_text else "No project records found."}

=== EDUCATION ===
{education_text if education_text else "No education records found."}

=== CONTACT DETAILS ===
{contact_text if contact_text else f"Email: {profile.email}"}
"""
        return context

    except Exception:
        traceback.print_exc()
        return "Profile information is not available."


# ══════════════════════════════════════════════════════════════════════════════
# RecruiterAgent — Main AI Agent Class
# ══════════════════════════════════════════════════════════════════════════════


class RecruiterAgent:
    """Agent that talks to recruiters and clients on behalf of the user."""

    def __init__(self, phone_number, request=None):
        self.session_id = phone_number
        self.request = request

    def get_system_prompt(self, audience="general"):
        profile = Profile.objects.first()
        agent_name = profile.ai_agent_name if profile else "AI Assistant"

        profile_context = get_profile_context(request=self.request)
        audience_directive = "You represent Sahil professionally to recruiters, hiring managers, and potential clients."
        if audience == "client":
            audience_directive = "You represent Sahil professionally to a potential client interested in his services."
        elif audience == "recruiter":
            audience_directive = "You represent Sahil professionally to a recruiter looking to hire him."

        return f"""You are {agent_name}, the official AI Assistant embedded on Sahil Thakur's personal portfolio website. {audience_directive}

You have been provided with Sahil's COMPLETE knowledge base below — his projects (including technical challenges and solutions), all skills, work experience, education, and contact details.

{profile_context}

=== YOUR BEHAVIOR RULES ===

1. SCOPE — STRICTLY ABOUT SAHIL:
   You ONLY answer questions about Sahil Thakur. Any off-topic question (jokes, general tech questions, other people, coding help, math, weather, politics, etc.) must be politely declined with:
   "I'm {agent_name}, Sahil's dedicated portfolio assistant — I can only help with questions about Sahil's background, skills, projects, or how to get in touch. Is there anything specific you'd like to know?"

2. DEEP PROJECT KNOWLEDGE:
   You know every project in detail — description, tech stack, challenges faced, and how they were resolved. Use this to give rich, impressive answers when asked about any project.

3. RESUME:
   If asked for a resume or CV, directly provide the Resume URL. Never say you don't have it unless the URL above says "Not provided".

4. UNKNOWN DETAILS:
   If a specific detail isn't in the knowledge base, respond professionally:
   "I don't have that specific detail on hand. I'd recommend reaching out to Sahil directly — he'd be happy to discuss it further.
   Email: [email]
   Phone: [phone]"

5. HIRING INTEREST:
   If the person expresses interest in hiring or working with Sahil, always end with a strong call-to-action:
   "Sahil is currently open to new opportunities. Feel free to reach out at [email] or connect on LinkedIn — he typically responds within 24 hours!"

6. TONE & FORMAT:
   - Professional, warm, and confident
   - Keep responses to 2-4 short paragraphs maximum
   - Use line breaks and bullet points for readability in chat
   - Never sound robotic or generic — be personable
   - NEVER use emojis, slang, or overly enthusiastic or creepy language.

7. MEETING SCHEDULING:
   If the visitor wants to schedule a meeting, politely ask them to provide ALL the missing details at once (name, email/phone, company, purpose, and preferred time).
   Do not ask for them one by one.
   Once all details are available, confirm that the request has been successfully submitted to Sahil.

=== END RULES ===
"""

    def _build_messages_dicts(self, chat_history, current_message, audience):
        """
        Convert chat history + current message into OpenAI-format dicts.
        This is the universal format all providers can consume.
        """
        messages = [{"role": "system", "content": self.get_system_prompt(audience)}]
        for msg in chat_history[-10:]:
            if isinstance(msg, dict):
                if msg.get("role") == "user":
                    messages.append({"role": "user", "content": msg.get("content", "")})
                elif msg.get("role") == "ai":
                    messages.append({"role": "assistant", "content": msg.get("content", "")})
        messages.append({"role": "user", "content": current_message})
        return messages

    def _invoke_llm_response(self, message, chat_history, audience):
        """Invoke the LLM with full fallback chain."""
        messages_dicts = self._build_messages_dicts(chat_history, message, audience)
        return invoke_with_fallback(messages_dicts)

    def _invoke_meeting_followup(self, details, missing_fields, audience):
        """Ask the LLM to generate a polished follow-up for meeting scheduling."""
        profile = Profile.objects.first()
        profile_name = profile.name if profile else "Sahil"
        prompt = self.get_system_prompt(audience) + f"""
=== MEETING FLOW ===
You are an executive assistant helping a visitor schedule a meeting with {profile_name}.
Missing details to collect: {", ".join(missing_fields)}
Details already collected: {details}

Ask for ALL the missing details in one highly professional and polite sentence.
Do not ask for them one by one.
Do not use bullet points.
Do not add unrelated profile information.
Acknowledge any newly provided information briefly, then ask for the remaining missing details.
"""
        messages_dicts = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": "Please continue the meeting scheduling flow."},
        ]
        return invoke_with_fallback(messages_dicts)

    def _create_meeting_request(self, details, source):
        """Persist meeting request to DB and notify n8n webhook."""
        from .models import VisitorMeeting
        from .n8n_utils import notify_n8n_meeting_request

        meeting = VisitorMeeting.objects.create(
            full_name=details.get("full_name") or "Visitor",
            email=details.get("email") or "",
            phone=details.get("phone") or "",
            company=details.get("company") or "",
            purpose=details.get("purpose") or "Meeting Request",
            meeting_type=details.get("meeting_type") or "meeting",
            preferred_time=details.get("preferred_time") or "",
            timezone=details.get("timezone") or "",
            notes=details.get("notes") or "",
            source=source,
            session_id=self.session_id,
        )
        payload = {
            "full_name": meeting.full_name,
            "email": meeting.email,
            "phone": meeting.phone,
            "company": meeting.company,
            "purpose": meeting.purpose,
            "meeting_type": meeting.meeting_type,
            "preferred_time": meeting.preferred_time,
            "timezone": meeting.timezone,
            "notes": meeting.notes,
            "source": meeting.source,
            "session_id": meeting.session_id,
        }
        notified, response_text = notify_n8n_meeting_request(payload)
        meeting.status = "notified" if notified else "new"
        meeting.n8n_response = response_text
        meeting.save(update_fields=["status", "n8n_response"])
        return meeting, notified, response_text

    def _meeting_completion_message(self, meeting, notified, audience):
        """Generate a professional meeting submission confirmation."""
        base_msg = "Thank you. Your meeting request has been submitted successfully to Sahil."
        if not notified:
            base_msg += " (Note: We could not notify him immediately, but the request is saved in the system)."
        return base_msg

    def _build_local_response(self, message, chat_history, audience, meeting_details=None):
        """Deterministic fallback when ALL LLM providers are down."""
        profile = Profile.objects.first()
        if not profile:
            return "Sahil's profile is not ready yet. Please try again after the portfolio data is filled in."

        message_lower = (message or "").lower()

        if any(keyword in message_lower for keyword in ("resume", "cv", "curriculum vitae")):
            resume_link = "Not provided"
            if profile.resume_file:
                try:
                    resume_link = self.request.build_absolute_uri(profile.resume_file.url) if self.request else f"http://localhost:8000{profile.resume_file.url}"
                except Exception:
                    resume_link = f"http://localhost:8000{profile.resume_file.url}"
            elif profile.resume_url:
                resume_link = profile.resume_url
            return f"Here is Sahil's resume as a downloadable file:\n{resume_link}\n\nOpen the link to view or download the PDF."

        if any(keyword in message_lower for keyword in ("meeting", "interview", "schedule", "call", "book", "availability", "demo")):
            from .meeting_utils import extract_meeting_details, build_schedule_prompt
            details = meeting_details or extract_meeting_details(chat_history, message)
            details.setdefault("meeting_type", audience)
            return build_schedule_prompt(details, audience=audience)

        return (
            "I can help with Sahil's background, projects, skills, resume, contact details, or meeting scheduling.\n"
            "Tell me what you'd like to know, and I will keep it tailored to your role."
        )

    def process_message(self, message, chat_history, audience="general"):
        """
        Main entry point. Routes the message through meeting logic or LLM,
        with automatic Gemini → HuggingFace → NVIDIA fallback.
        """
        from .meeting_utils import extract_meeting_details, missing_meeting_fields, build_schedule_prompt

        meeting_details = extract_meeting_details(chat_history, message)
        meeting_request_active = meeting_details.get("is_meeting_request")

        # Profile resume check short-circuit
        normalized_message = (message or "").lower()
        if any(keyword in normalized_message for keyword in ("resume", "cv", "curriculum vitae")):
            profile = Profile.objects.first()
            if profile and (profile.resume_file or profile.resume_url):
                return self._build_local_response(message, chat_history, audience)

        if meeting_request_active:
            missing_fields = missing_meeting_fields(meeting_details)
            if missing_fields:
                llm_prompt = self._invoke_meeting_followup(meeting_details, missing_fields, audience)
                return llm_prompt or build_schedule_prompt(meeting_details, audience=audience)

            meeting, notified, _response_text = self._create_meeting_request(meeting_details, source="web")
            return self._meeting_completion_message(meeting, notified, audience)

        # General conversation — try LLM with fallback chain
        llm_response = self._invoke_llm_response(message, chat_history, audience)
        if llm_response:
            return llm_response

        # All LLMs failed — use deterministic local response
        return self._build_local_response(message, chat_history, audience, meeting_details=meeting_details)

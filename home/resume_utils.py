from django.conf import settings
from django.urls import reverse


def get_resume_download_url(request=None):
    path = reverse("resume_download")
    if request:
        return request.build_absolute_uri(path)

    site_url = getattr(settings, "SITE_URL", "http://localhost:8000").rstrip("/")
    return f"{site_url}{path}"


def get_resume_reference(profile, request=None):
    if not profile:
        return "Not provided"

    if profile.resume_file:
        return get_resume_download_url(request=request)

    if profile.resume_url:
        return profile.resume_url

    return "Not provided"

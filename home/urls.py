from django.urls import path
from . import views

urlpatterns = [
    path("", views.index, name="index"),
    path("blog/", views.blog_list, name="blog_list"),
    path("blog/<slug:slug>/", views.blog_detail, name="blog_detail"),
    path("visitors/", views.visitors_list, name="visitors_list"),
    path("resume/", views.resume_download, name="resume_download"),
    path("api/web-chat/", views.web_chat, name="web_chat"),
]

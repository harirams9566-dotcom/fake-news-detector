from django.urls import path
from . import views

urlpatterns = [
    # Public
    path('', views.landing, name='landing'),
    path('register/', views.register_view, name='register'),
    path('login/', views.login_view, name='login'),
    path('logout/', views.logout_view, name='logout'),

    # Dashboard
    path('dashboard/', views.dashboard, name='dashboard'),

    # Scan
    path('scan/', views.scan_news, name='scan_news'),
    path('scan/text/', views.process_text, name='process_text'),
    path('scan/image/', views.process_image, name='process_image'),
    path('scan/camera/', views.process_camera, name='process_camera'),

    # Results
    path('result/<int:scan_id>/', views.result_view, name='result'),
    path('result/<int:scan_id>/download/', views.download_report, name='download_report'),
    path('result/<int:scan_id>/delete/', views.delete_scan, name='delete_scan'),

    # History
    path('history/', views.history_view, name='history'),

    # API
    path('api/stats/', views.api_stats, name='api_stats'),
    path('api/classify/', views.api_quick_classify, name='api_classify'),

    # Admin
    path('admin-overview/', views.admin_overview, name='admin_overview'),
]

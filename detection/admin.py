from django.contrib import admin
from .models import NewsScan, UserProfile


@admin.register(NewsScan)
class NewsScanAdmin(admin.ModelAdmin):
    list_display = ['id', 'user', 'classification_result', 'confidence_score',
                    'detected_language', 'scan_source', 'date_time']
    list_filter = ['classification_result', 'detected_language', 'scan_source', 'date_time']
    search_fields = ['user__username', 'extracted_text', 'input_text']
    readonly_fields = ['date_time', 'processing_time']
    ordering = ['-date_time']


@admin.register(UserProfile)
class UserProfileAdmin(admin.ModelAdmin):
    list_display = ['user', 'total_scans', 'fake_detected', 'real_detected', 'created_at']
    search_fields = ['user__username']

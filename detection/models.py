from django.db import models
from django.contrib.auth.models import User
import os


def upload_to(instance, filename):
    return f'uploads/{instance.user.username}/{filename}'


class NewsScan(models.Model):
    RESULT_CHOICES = [
        ('FAKE', 'Fake News'),
        ('REAL', 'Real News'),
        ('UNCERTAIN', 'Uncertain'),
    ]

    LANGUAGE_CHOICES = [
        ('en', 'English'),
        ('ta', 'Tamil'),
        ('hi', 'Hindi'),
        ('unknown', 'Unknown'),
    ]

    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='scans')
    uploaded_image = models.ImageField(upload_to=upload_to, null=True, blank=True)
    input_text = models.TextField(null=True, blank=True)
    extracted_text = models.TextField(null=True, blank=True)
    detected_language = models.CharField(max_length=20, choices=LANGUAGE_CHOICES, default='unknown')
    classification_result = models.CharField(max_length=20, choices=RESULT_CHOICES, default='UNCERTAIN')
    confidence_score = models.FloatField(default=0.0)
    fake_prob = models.FloatField(default=0.0)
    real_prob = models.FloatField(default=0.0)
    ocr_error = models.TextField(null=True, blank=True)
    scan_source = models.CharField(max_length=20, default='image',
                                   choices=[('image', 'Image Upload'), ('camera', 'Camera'), ('text', 'Direct Text')])
    date_time = models.DateTimeField(auto_now_add=True)
    processing_time = models.FloatField(default=0.0)  # seconds

    class Meta:
        ordering = ['-date_time']
        verbose_name = 'News Scan'
        verbose_name_plural = 'News Scans'

    def __str__(self):
        return f"[{self.classification_result}] {self.user.username} - {self.date_time.strftime('%Y-%m-%d %H:%M')}"

    @property
    def short_text(self):
        if self.extracted_text:
            return self.extracted_text[:200] + '...' if len(self.extracted_text) > 200 else self.extracted_text
        return ''

    @property
    def result_color(self):
        colors = {'FAKE': 'danger', 'REAL': 'success', 'UNCERTAIN': 'warning'}
        return colors.get(self.classification_result, 'secondary')

    @property
    def is_fake(self):
        return self.classification_result == 'FAKE'

    @property
    def is_real(self):
        return self.classification_result == 'REAL'

    @property
    def is_uncertain(self):
        return self.classification_result == 'UNCERTAIN'

    @property
    def confidence_percent(self):
        return round((self.confidence_score or 0.0) * 100, 1)

    @property
    def fake_percent(self):
        return round((self.fake_prob or 0.0) * 100, 1)

    @property
    def real_percent(self):
        return round((self.real_prob or 0.0) * 100, 1)


class UserProfile(models.Model):
    user = models.OneToOneField(User, on_delete=models.CASCADE, related_name='profile')
    avatar = models.ImageField(upload_to='avatars/', null=True, blank=True)
    bio = models.TextField(blank=True)
    total_scans = models.IntegerField(default=0)
    fake_detected = models.IntegerField(default=0)
    real_detected = models.IntegerField(default=0)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"Profile of {self.user.username}"

    def update_stats(self):
        scans = self.user.scans.all()
        self.total_scans = scans.count()
        self.fake_detected = scans.filter(classification_result='FAKE').count()
        self.real_detected = scans.filter(classification_result='REAL').count()
        self.save()

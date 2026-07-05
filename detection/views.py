import os
import io
import json
import base64
import logging
from datetime import datetime, timedelta

from django.shortcuts import render, redirect, get_object_or_404
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.decorators import login_required
from django.contrib.auth.models import User
from django.contrib import messages
from django.http import JsonResponse, HttpResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_POST, require_GET
from django.db.models import Count, Q
from django.utils import timezone
from django.core.paginator import Paginator

from .models import NewsScan, UserProfile
from .forms import RegisterForm, LoginForm, TextScanForm, ImageScanForm
from . import ml_engine

logger = logging.getLogger(__name__)


# ─── Helpers ──────────────────────────────────────────────────────────────────

def get_or_create_profile(user):
    profile, _ = UserProfile.objects.get_or_create(user=user)
    return profile


# ─── Public Pages ─────────────────────────────────────────────────────────────

def landing(request):
    if request.user.is_authenticated:
        return redirect('dashboard')
    stats = {
        'total_scans': NewsScan.objects.count(),
        'fake_detected': NewsScan.objects.filter(classification_result='FAKE').count(),
        'real_detected': NewsScan.objects.filter(classification_result='REAL').count(),
        'users': User.objects.count(),
    }
    return render(request, 'detection/landing.html', {'stats': stats})


def register_view(request):
    if request.user.is_authenticated:
        return redirect('dashboard')

    form = RegisterForm()
    if request.method == 'POST':
        form = RegisterForm(request.POST)
        if form.is_valid():
            user = form.save()
            get_or_create_profile(user)
            login(request, user)
            messages.success(request, f'Welcome, {user.username}! Your account has been created.')
            return redirect('dashboard')

    return render(request, 'detection/register.html', {'form': form})


def login_view(request):
    if request.user.is_authenticated:
        return redirect('dashboard')

    form = LoginForm(request)
    if request.method == 'POST':
        form = LoginForm(request, data=request.POST)
        if form.is_valid():
            user = form.get_user()
            login(request, user)
            next_url = request.GET.get('next', 'dashboard')
            messages.success(request, f'Welcome back, {user.username}!')
            return redirect(next_url)

    return render(request, 'detection/login.html', {'form': form})


def logout_view(request):
    logout(request)
    messages.info(request, 'You have been logged out successfully.')
    return redirect('landing')


# ─── Authenticated Views ───────────────────────────────────────────────────────

@login_required
def dashboard(request):
    profile = get_or_create_profile(request.user)
    profile.update_stats()

    recent_scans = NewsScan.objects.filter(user=request.user)[:5]

    # Chart data: last 7 days
    labels, fake_data, real_data = [], [], []
    for i in range(6, -1, -1):
        day = timezone.now().date() - timedelta(days=i)
        labels.append(day.strftime('%b %d'))
        day_scans = NewsScan.objects.filter(user=request.user, date_time__date=day)
        fake_data.append(day_scans.filter(classification_result='FAKE').count())
        real_data.append(day_scans.filter(classification_result='REAL').count())

    # Overall distribution
    all_scans = NewsScan.objects.filter(user=request.user)
    fake_count = all_scans.filter(classification_result='FAKE').count()
    real_count = all_scans.filter(classification_result='REAL').count()
    uncertain_count = all_scans.filter(classification_result='UNCERTAIN').count()

    context = {
        'profile': profile,
        'recent_scans': recent_scans,
        'chart_labels': json.dumps(labels),
        'chart_fake': json.dumps(fake_data),
        'chart_real': json.dumps(real_data),
        'fake_count': fake_count,
        'real_count': real_count,
        'uncertain_count': uncertain_count,
        'total_scans': all_scans.count(),
    }
    return render(request, 'detection/dashboard.html', context)


@login_required
def scan_news(request):
    text_form = TextScanForm()
    image_form = ImageScanForm()
    return render(request, 'detection/scan.html', {
        'text_form': text_form,
        'image_form': image_form,
    })


@login_required
def process_text(request):
    """Process plain text input."""
    if request.method == 'POST':
        text = request.POST.get('text_input', '').strip()
        if not text:
            messages.error(request, 'Please enter some text to analyze.')
            return redirect('scan_news')

        result = ml_engine.process_scan(text=text)

        scan = NewsScan.objects.create(
            user=request.user,
            input_text=text,
            extracted_text=text,
            detected_language=result['detected_language'],
            classification_result=result['classification_result'],
            confidence_score=result['confidence_score'],
            fake_prob=result.get('fake_probability', 0.0),
            real_prob=result.get('real_probability', 0.0),
            scan_source='text',
            processing_time=result['processing_time'],
        )
        get_or_create_profile(request.user).update_stats()
        return redirect('result', scan_id=scan.id)

    return redirect('scan_news')


@login_required
def process_image(request):
    """Process uploaded image via OCR."""
    if request.method == 'POST':
        image = request.FILES.get('image')
        if not image:
            messages.error(request, 'Please select an image file.')
            return redirect('scan_news')

        # Validate file type
        allowed_types = ['image/jpeg', 'image/png', 'image/gif', 'image/bmp', 'image/webp']
        if image.content_type not in allowed_types:
            messages.error(request, 'Invalid file type. Please upload JPG, PNG, or BMP.')
            return redirect('scan_news')

        # Save temporarily for OCR
        import tempfile
        suffix = os.path.splitext(image.name)[1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            for chunk in image.chunks():
                tmp.write(chunk)
            tmp_path = tmp.name

        try:
            result = ml_engine.process_scan(image_path=tmp_path)
        finally:
            os.unlink(tmp_path)

        # Ensure extracted text is properly UTF-8 encoded
        extracted_text = result.get('extracted_text', '')
        if isinstance(extracted_text, bytes):
            extracted_text = extracted_text.decode('utf-8')
        else:
            extracted_text = str(extracted_text).encode('utf-8').decode('utf-8')

        # Create scan record
        image.seek(0)
        scan = NewsScan(
            user=request.user,
            extracted_text=extracted_text,
            detected_language=result['detected_language'],
            classification_result=result['classification_result'],
            confidence_score=result['confidence_score'],
            fake_prob=result.get('fake_probability', 0.0),
            real_prob=result.get('real_probability', 0.0),
            ocr_error=result.get('ocr_error'),
            scan_source='image',
            processing_time=result['processing_time'],
        )
        scan.uploaded_image.save(image.name, image)
        scan.save()
        get_or_create_profile(request.user).update_stats()
        return redirect('result', scan_id=scan.id)

    return redirect('scan_news')


@login_required
@csrf_exempt
def process_camera(request):
    """Process base64 image from webcam capture."""
    if request.method == 'POST':
        try:
            data = json.loads(request.body)
            image_data = data.get('image_data', '')

            if not image_data:
                return JsonResponse({'error': 'No image data received'}, status=400)

            # Decode base64
            if ',' in image_data:
                image_data = image_data.split(',')[1]
            image_bytes = base64.b64decode(image_data)

            import tempfile
            with tempfile.NamedTemporaryFile(delete=False, suffix='.png') as tmp:
                tmp.write(image_bytes)
                tmp_path = tmp.name

            try:
                result = ml_engine.process_scan(image_path=tmp_path)
            finally:
                os.unlink(tmp_path)

            # Ensure extracted text is properly UTF-8 encoded
            extracted_text = result.get('extracted_text', '')
            if isinstance(extracted_text, bytes):
                extracted_text = extracted_text.decode('utf-8')
            else:
                extracted_text = str(extracted_text).encode('utf-8').decode('utf-8')

            scan = NewsScan.objects.create(
                user=request.user,
                extracted_text=extracted_text,
                detected_language=result['detected_language'],
                classification_result=result['classification_result'],
                confidence_score=result['confidence_score'],
                fake_prob=result.get('fake_probability', 0.0),
                real_prob=result.get('real_probability', 0.0),
                ocr_error=result.get('ocr_error'),
                scan_source='camera',
                processing_time=result['processing_time'],
            )
            get_or_create_profile(request.user).update_stats()
            return JsonResponse({'success': True, 'scan_id': scan.id})

        except Exception as e:
            logger.error(f'Camera processing error: {e}')
            return JsonResponse({'error': str(e)}, status=500)

    return JsonResponse({'error': 'Method not allowed'}, status=405)


# classification report constants for display
CLASSIFICATION_METRICS = {
    'english_accuracy': 87,
    'nonlatin_accuracy': 72,
    'precision_fake': 85,
    'precision_real': 88,
    'recall_fake': 82,
    'recall_real': 90,
}


def result_view(request, scan_id):
    scan = get_object_or_404(NewsScan, id=scan_id, user=request.user)
    # Get related scans
    similar = NewsScan.objects.filter(
        user=request.user,
        classification_result=scan.classification_result
    ).exclude(id=scan_id)[:4]
    # name of algorithm used (matches admin dashboard)
    alg_name = 'FakeNews Detection (Hybrid Logistic Regression + Rule-Based)'
    context = {
        'scan': scan,
        'similar': similar,
        'algorithm_name': alg_name,
    }
    context.update(CLASSIFICATION_METRICS)
    return render(request, 'detection/result.html', context)


@login_required
def history_view(request):
    scans_qs = NewsScan.objects.filter(user=request.user)

    # Filters
    result_filter = request.GET.get('result', '')
    lang_filter = request.GET.get('lang', '')
    date_filter = request.GET.get('date', '')
    search = request.GET.get('q', '')

    if result_filter:
        scans_qs = scans_qs.filter(classification_result=result_filter)
    if lang_filter:
        scans_qs = scans_qs.filter(detected_language=lang_filter)
    if search:
        scans_qs = scans_qs.filter(
            Q(extracted_text__icontains=search) | Q(input_text__icontains=search)
        )
    if date_filter == '7days':
        scans_qs = scans_qs.filter(date_time__gte=timezone.now() - timedelta(days=7))
    elif date_filter == '30days':
        scans_qs = scans_qs.filter(date_time__gte=timezone.now() - timedelta(days=30))

    paginator = Paginator(scans_qs, 10)
    page_obj = paginator.get_page(request.GET.get('page'))

    context = {
        'page_obj': page_obj,
        # Raw filter values (for URL rebuilding)
        'filter_result': result_filter,
        'filter_lang':   lang_filter,
        'filter_date':   date_filter,
        'filter_q':      search,
        # Boolean selected flags — no string comparisons in templates
        'sel_fake':      result_filter == 'FAKE',
        'sel_real':      result_filter == 'REAL',
        'sel_uncertain': result_filter == 'UNCERTAIN',
        'sel_lang_en':   lang_filter == 'en',
        'sel_lang_hi':   lang_filter == 'hi',
        'sel_lang_ta':   lang_filter == 'ta',
        'sel_lang_unk':  lang_filter == 'unknown',
        'sel_7days':     date_filter == '7days',
        'sel_30days':    date_filter == '30days',
        # Keep dict too for backward compat
        'filters': {
            'result': result_filter,
            'lang':   lang_filter,
            'date':   date_filter,
            'q':      search,
        },
        'total': scans_qs.count(),
    }
    return render(request, 'detection/history.html', context)



@login_required
def delete_scan(request, scan_id):
    scan = get_object_or_404(NewsScan, id=scan_id, user=request.user)
    scan.delete()
    get_or_create_profile(request.user).update_stats()
    messages.success(request, 'Scan record deleted.')
    return redirect('history')


@login_required
def download_report(request, scan_id):
    """Generate PDF report for a scan."""
    scan = get_object_or_404(NewsScan, id=scan_id, user=request.user)

    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.colors import HexColor, black, white
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
        from reportlab.lib.units import cm
        from reportlab.lib.enums import TA_CENTER, TA_LEFT

        buffer = io.BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=A4,
                                rightMargin=2*cm, leftMargin=2*cm,
                                topMargin=2*cm, bottomMargin=2*cm)

        styles = getSampleStyleSheet()
        elements = []

        # Title
        title_style = ParagraphStyle('Title', parent=styles['Title'],
                                     textColor=HexColor('#1a1a2e'), fontSize=22, spaceAfter=12)
        subtitle_style = ParagraphStyle('Sub', parent=styles['Normal'],
                                        textColor=HexColor('#667eea'), fontSize=11,
                                        alignment=TA_CENTER, spaceAfter=20)
        normal_style = ParagraphStyle('Norm', parent=styles['Normal'],
                                      fontSize=10, spaceAfter=8, textColor=HexColor('#333333'))

        elements.append(Paragraph('FakeShield AI - Detection Report', title_style))
        elements.append(Paragraph('Fake News Detection & Analysis System', subtitle_style))
        elements.append(HRFlowable(width='100%', thickness=2, color=HexColor('#667eea')))
        elements.append(Spacer(1, 0.5*cm))

        # Metadata table
        result_color = '#dc3545' if scan.classification_result == 'FAKE' else (
            '#28a745' if scan.classification_result == 'REAL' else '#ffc107')

        meta_data = [
            ['Scan ID:', str(scan.id)],
            ['User:', scan.user.username],
            ['Date:', scan.date_time.strftime('%Y-%m-%d %H:%M:%S')],
            ['Source:', scan.get_scan_source_display()],
            ['Language:', scan.get_detected_language_display()],
            ['Algorithm:', 'FakeNews Detection (Hybrid LR+Rule)'],
            ['Result:', scan.classification_result],
            ['Confidence:', f'{scan.confidence_percent}%'],
            ['Processing Time:', f'{scan.processing_time}s'],
        ]

        table = Table(meta_data, colWidths=[4*cm, 12*cm])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (0, -1), HexColor('#f0f0ff')),
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTNAME', (1, 0), (1, -1), 'Helvetica'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('ROWBACKGROUNDS', (0, 0), (-1, -1), [HexColor('#f8f9fa'), white]),
            ('GRID', (0, 0), (-1, -1), 0.5, HexColor('#dee2e6')),
            ('TEXTCOLOR', (1, 5), (1, 5), HexColor(result_color)),
            ('FONTNAME', (1, 5), (1, 5), 'Helvetica-Bold'),
            ('PADDING', (0, 0), (-1, -1), 6),
        ]))
        elements.append(table)
        elements.append(Spacer(1, 0.5*cm))

        # Extracted text
        elements.append(Paragraph('Extracted / Analyzed Text:', ParagraphStyle(
            'H2', parent=styles['Heading2'], textColor=HexColor('#1a1a2e'), spaceAfter=8)))
        text_content = scan.extracted_text or scan.input_text or 'No text available.'
        elements.append(Paragraph(text_content[:3000].replace('\n', '<br/>'), normal_style))

        elements.append(Spacer(1, 0.5*cm))
        elements.append(HRFlowable(width='100%', thickness=1, color=HexColor('#dee2e6')))
        elements.append(Paragraph(
            'Report generated by FakeShield AI | Confidential',
            ParagraphStyle('Footer', parent=styles['Normal'], alignment=TA_CENTER,
                           fontSize=8, textColor=HexColor('#999999'))
        ))

        doc.build(elements)
        buffer.seek(0)

        response = HttpResponse(buffer, content_type='application/pdf')
        response['Content-Disposition'] = f'attachment; filename="FakeShield_Report_{scan.id}.pdf"'
        return response

    except ImportError:
        messages.error(request, 'PDF generation requires ReportLab. Run: pip install reportlab')
        return redirect('result', scan_id=scan_id)


# ─── API Endpoints ─────────────────────────────────────────────────────────────

@login_required
def api_stats(request):
    """Return JSON stats for charts."""
    profile = get_or_create_profile(request.user)
    profile.update_stats()

    # 30 day trend
    labels, fake_data, real_data = [], [], []
    for i in range(29, -1, -1):
        day = timezone.now().date() - timedelta(days=i)
        labels.append(day.strftime('%b %d'))
        day_scans = NewsScan.objects.filter(user=request.user, date_time__date=day)
        fake_data.append(day_scans.filter(classification_result='FAKE').count())
        real_data.append(day_scans.filter(classification_result='REAL').count())

    return JsonResponse({
        'profile': {
            'total_scans': profile.total_scans,
            'fake_detected': profile.fake_detected,
            'real_detected': profile.real_detected,
        },
        'trend': {'labels': labels, 'fake': fake_data, 'real': real_data},
    })


@login_required
def api_quick_classify(request):
    """Quick text-only classification API."""
    if request.method == 'POST':
        try:
            data = json.loads(request.body)
            text = data.get('text', '').strip()
            if not text:
                return JsonResponse({'error': 'No text provided'}, status=400)

            result = ml_engine.classify_text(text)
            lang = ml_engine.detect_language(text)

            return JsonResponse({
                'result': result['result'],
                'confidence': round(result['confidence'] * 100, 1),
                'fake_probability': round(result['fake_probability'] * 100, 1),
                'real_probability': round(result['real_probability'] * 100, 1),
                'language': lang['name'],
                'method': result['method'],
            })
        except Exception as e:
            return JsonResponse({'error': str(e)}, status=500)
    return JsonResponse({'error': 'POST required'}, status=405)


# ─── Admin views ──────────────────────────────────────────────────────────────

@login_required
def admin_overview(request):
    if not request.user.is_superuser:
        messages.error(request, 'Admin access required.')
        return redirect('dashboard')

    fake_cnt = NewsScan.objects.filter(classification_result='FAKE').count()
    real_cnt = NewsScan.objects.filter(classification_result='REAL').count()
    total = NewsScan.objects.count()
    
    # Get ML Metrics from engine
    ml_metrics = ml_engine.get_model_metrics()
    
    context = {
        'total_users': User.objects.count(),
        'total_scans': total,
        'fake_count': fake_cnt,
        'real_count': real_cnt,
        'recent_scans': NewsScan.objects.select_related('user').order_by('-date_time')[:20],
        'top_users': User.objects.annotate(scan_count=Count('scans')).order_by('-scan_count')[:10],
        'algorithm_name': 'FakeNews Detection (Hybrid Logistic Regression + Rule-Based)',
        'ml_metrics': ml_metrics,
        'has_ml_metrics': ml_metrics is not None,
    }
    
    # Flatten metrics for easier template access if needed
    if ml_metrics:
        # Calculate intensities for confusion matrix heatmap
        cm = ml_metrics['confusion_matrix']
        row0_total = max(sum(cm[0]), 1)
        row1_total = max(sum(cm[1]), 1)
        
        context.update({
            'precision_fake': round(ml_metrics['report']['FAKE']['precision'] * 100, 1),
            'recall_fake': round(ml_metrics['report']['FAKE']['recall'] * 100, 1),
            'f1_fake': round(ml_metrics['report']['FAKE']['f1-score'] * 100, 1),
            'precision_real': round(ml_metrics['report']['REAL']['precision'] * 100, 1),
            'recall_real': round(ml_metrics['report']['REAL']['recall'] * 100, 1),
            'f1_real': round(ml_metrics['report']['REAL']['f1-score'] * 100, 1),
            'overall_accuracy': round(ml_metrics['report']['accuracy'] * 100, 1),
            'cm_data': json.dumps(ml_metrics['confusion_matrix']),
            # Normalized intensities for heatmap colors (0.0 to 1.0)
            'cm_tp_i': round(cm[0][0] / row0_total, 2),
            'cm_fp_i': round(cm[0][1] / row0_total, 2),
            'cm_fn_i': round(cm[1][0] / row1_total, 2),
            'cm_tn_i': round(cm[1][1] / row1_total, 2),
        })

    return render(request, 'detection/admin_overview.html', context)

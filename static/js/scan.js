/* ════════════════════════════════════════
   Scan Page JavaScript
   - Tab switching
   - Text char/word count
   - Image drag-drop
   - Camera capture
════════════════════════════════════════ */

document.addEventListener('DOMContentLoaded', function () {

    // ══════════════════════════ TAB HANDLING ══
    const tabs = document.querySelectorAll('.scan-tab');
    const panels = document.querySelectorAll('.scan-panel');

    tabs.forEach(tab => {
        tab.addEventListener('click', () => {
            const target = tab.dataset.tab;

            tabs.forEach(t => t.classList.remove('active'));
            panels.forEach(p => p.classList.remove('active'));

            tab.classList.add('active');
            const panel = document.getElementById('panel-' + target);
            if (panel) panel.classList.add('active');
        });
    });

    // ══════════════════════════ TEXT INPUT ══
    const textarea = document.getElementById('textInput');
    const charCount = document.getElementById('charCount');
    const wordCount = document.getElementById('wordCount');

    if (textarea) {
        textarea.addEventListener('input', updateCounts);
        updateCounts();
    }

    function updateCounts() {
        if (!textarea) return;
        const text = textarea.value;
        const words = text.trim().split(/\s+/).filter(w => w.length > 0);
        if (charCount) charCount.textContent = text.length + ' characters';
        if (wordCount) wordCount.textContent = words.length + ' words';
    }

    // ══════════════════════════ TEXT ACTIONS ══
    window.clearText = function () {
        if (textarea) { textarea.value = ''; updateCounts(); textarea.focus(); }
    };

    window.pasteFromClipboard = async function () {
        try {
            const text = await navigator.clipboard.readText();
            if (textarea) { textarea.value = text; updateCounts(); }
        } catch (e) {
            alert('Clipboard paste failed. Please paste manually (Ctrl+V).');
        }
    };

    window.insertExample = function (card) {
        const text = card.querySelector('p').innerText.replace(/['"]/g, '').trim();
        if (textarea) {
            textarea.value = text;
            updateCounts();
            // Activate text tab
            document.getElementById('tab-text')?.click();
            textarea.focus();
        }
    };

    // Form validation
    const textForm = document.getElementById('textScanForm');
    if (textForm) {
        textForm.addEventListener('submit', function (e) {
            const text = textarea?.value.trim();
            if (!text || text.length < 10) {
                e.preventDefault();
                alert('Please enter at least 10 characters to analyze.');
                return;
            }
            const btn = document.getElementById('textSubmitBtn');
            if (btn) {
                btn.innerHTML = '<span class="material-icons-round rotating">autorenew</span> Analyzing...';
                btn.disabled = true;
            }
        });
    }

    // ══════════════════════════ IMAGE UPLOAD ══
    const imageInput = document.getElementById('imageInput');
    const uploadZone = document.getElementById('uploadZone');
    const uploadPH = document.getElementById('uploadPlaceholder');
    const uploadPreview = document.getElementById('uploadPreview');
    const previewImg = document.getElementById('previewImg');
    const fileNameEl = document.getElementById('fileName');
    const fileSizeEl = document.getElementById('fileSize');
    const imageSubmitBtn = document.getElementById('imageSubmitBtn');

    function formatFileSize(bytes) {
        if (bytes < 1024) return bytes + ' B';
        if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
        return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
    }

    function handleImageFile(file) {
        if (!file || !file.type.startsWith('image/')) {
            alert('Please select a valid image file (JPG, PNG, BMP, GIF, WebP).');
            return;
        }
        const reader = new FileReader();
        reader.onload = function (e) {
            if (previewImg) previewImg.src = e.target.result;
            if (fileNameEl) fileNameEl.textContent = file.name;
            if (fileSizeEl) fileSizeEl.textContent = formatFileSize(file.size);
            if (uploadPH) uploadPH.style.display = 'none';
            if (uploadPreview) uploadPreview.style.display = 'block';
            if (imageSubmitBtn) imageSubmitBtn.disabled = false;
        };
        reader.readAsDataURL(file);
    }

    if (imageInput) {
        imageInput.addEventListener('change', function () {
            if (this.files[0]) handleImageFile(this.files[0]);
        });
    }

    // Drag-drop
    if (uploadZone) {
        uploadZone.addEventListener('click', function (e) {
            if (!e.target.closest('.btn-change-file') && !e.target.closest('.btn-browse')) {
                if (uploadPH && uploadPH.style.display !== 'none') {
                    imageInput?.click();
                }
            }
        });

        uploadZone.addEventListener('dragover', (e) => {
            e.preventDefault();
            uploadZone.classList.add('drag-over');
        });
        uploadZone.addEventListener('dragleave', () => {
            uploadZone.classList.remove('drag-over');
        });
        uploadZone.addEventListener('drop', (e) => {
            e.preventDefault();
            uploadZone.classList.remove('drag-over');
            const file = e.dataTransfer.files[0];
            if (file) {
                // Manually set the file input
                const dt = new DataTransfer();
                dt.items.add(file);
                if (imageInput) imageInput.files = dt.files;
                handleImageFile(file);
            }
        });
    }

    window.clearImage = function () {
        if (imageInput) imageInput.value = '';
        if (uploadPH) uploadPH.style.display = 'block';
        if (uploadPreview) uploadPreview.style.display = 'none';
        if (imageSubmitBtn) imageSubmitBtn.disabled = true;
    };

    // Image form
    const imageForm = document.getElementById('imageScanForm');
    if (imageForm) {
        imageForm.addEventListener('submit', function () {
            if (imageSubmitBtn) {
                imageSubmitBtn.innerHTML = '<span class="material-icons-round rotating">autorenew</span> Processing OCR...';
                imageSubmitBtn.disabled = true;
            }
        });
    }

    // ══════════════════════════ CAMERA ══
    let stream = null;
    let captured = null;

    window.startCamera = async function () {
        try {
            stream = await navigator.mediaDevices.getUserMedia({
                video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'environment' }
            });

            const feed = document.getElementById('cameraFeed');
            if (feed) {
                feed.srcObject = stream;
                document.getElementById('cameraStatus').textContent = '📷 Camera active — align text and capture';
            }

            setVisible('btnStartCamera', false);
            setVisible('btnCapture', true);
            setVisible('btnStopCamera', true);

        } catch (err) {
            const msg = err.name === 'NotAllowedError'
                ? 'Camera access denied. Please allow camera permissions.'
                : 'Cannot access camera: ' + err.message;
            document.getElementById('cameraStatus').textContent = '⚠️ ' + msg;
        }
    };

    window.capturePhoto = function () {
        const feed = document.getElementById('cameraFeed');
        const canvas = document.getElementById('captureCanvas');
        if (!feed || !canvas) return;

        canvas.width = feed.videoWidth;
        canvas.height = feed.videoHeight;
        canvas.getContext('2d').drawImage(feed, 0, 0);

        captured = canvas.toDataURL('image/png');

        const capturedImg = document.getElementById('capturedImg');
        if (capturedImg) capturedImg.src = captured;

        document.getElementById('capturePreview').style.display = 'block';
        document.getElementById('cameraStatus').textContent = '✅ Image captured — click Analyze to process';

        setVisible('btnCapture', false);
        setVisible('btnRetake', true);
        setVisible('btnAnalyzeCamera', true);
    };

    window.retakePhoto = function () {
        captured = null;
        document.getElementById('capturePreview').style.display = 'none';
        document.getElementById('cameraStatus').textContent = '📷 Camera active — align text and capture';
        setVisible('btnCapture', true);
        setVisible('btnRetake', false);
        setVisible('btnAnalyzeCamera', false);
    };

    window.stopCamera = function () {
        if (stream) {
            stream.getTracks().forEach(t => t.stop());
            stream = null;
        }
        const feed = document.getElementById('cameraFeed');
        if (feed) feed.srcObject = null;

        setVisible('btnStartCamera', true);
        setVisible('btnCapture', false);
        setVisible('btnRetake', false);
        setVisible('btnAnalyzeCamera', false);
        setVisible('btnStopCamera', false);
        document.getElementById('cameraStatus').textContent = '';
    };

    window.analyzeCamera = async function () {
        if (!captured) return;

        const btn = document.getElementById('btnAnalyzeCamera');
        if (btn) {
            btn.innerHTML = '<span class="material-icons-round rotating">autorenew</span> Analyzing...';
            btn.disabled = true;
        }
        document.getElementById('cameraStatus').textContent = '⏳ Running OCR and AI analysis...';

        try {
            const csrfToken = document.cookie.match(/csrftoken=([^;]+)/)?.[1] || '';
            const response = await fetch('/scan/camera/', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json', 'X-CSRFToken': csrfToken },
                body: JSON.stringify({ image_data: captured })
            });

            const data = await response.json();
            if (data.success) {
                window.location.href = '/result/' + data.scan_id + '/';
            } else {
                throw new Error(data.error || 'Unknown error');
            }
        } catch (e) {
            document.getElementById('cameraStatus').textContent = '❌ Error: ' + e.message;
            if (btn) {
                btn.innerHTML = '<span class="material-icons-round">psychology</span> Analyze';
                btn.disabled = false;
            }
        }
    };

    function setVisible(id, visible) {
        const el = document.getElementById(id);
        if (el) el.style.display = visible ? '' : 'none';
    }
});

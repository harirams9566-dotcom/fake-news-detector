/* ════════════════════════════════════════
   FakeShield AI – Main JavaScript
════════════════════════════════════════ */

document.addEventListener('DOMContentLoaded', function () {

    // ── Theme Toggle ──────────────────────────
    const themeToggle = document.getElementById('themeToggle');
    const themeIcon = document.getElementById('themeIcon');
    const themeLabel = document.getElementById('themeLabel');
    const html = document.documentElement;

    const savedTheme = localStorage.getItem('fakeshield-theme') || 'dark';
    html.setAttribute('data-theme', savedTheme);
    updateThemeUI(savedTheme);

    if (themeToggle) {
        themeToggle.addEventListener('click', () => {
            const current = html.getAttribute('data-theme');
            const next = current === 'dark' ? 'light' : 'dark';
            html.setAttribute('data-theme', next);
            localStorage.setItem('fakeshield-theme', next);
            updateThemeUI(next);
        });
    }

    function updateThemeUI(theme) {
        if (!themeIcon || !themeLabel) return;
        if (theme === 'dark') {
            themeIcon.textContent = 'light_mode';
            themeLabel.textContent = 'Light Mode';
        } else {
            themeIcon.textContent = 'dark_mode';
            themeLabel.textContent = 'Dark Mode';
        }
    }

    // ── Sidebar Toggle (mobile) ───────────────
    const sidebarToggle = document.getElementById('sidebarToggle');
    const sidebar = document.getElementById('sidebar');

    if (sidebarToggle && sidebar) {
        sidebarToggle.addEventListener('click', () => {
            sidebar.classList.toggle('open');
        });

        // Close when clicking outside
        document.addEventListener('click', (e) => {
            if (window.innerWidth < 992) {
                if (!sidebar.contains(e.target) && !sidebarToggle.contains(e.target)) {
                    sidebar.classList.remove('open');
                }
            }
        });
    }

    // ── Auto-dismiss alerts ───────────────────
    const alerts = document.querySelectorAll('.alert');
    alerts.forEach(alert => {
        setTimeout(() => {
            alert.style.transition = 'opacity 0.5s ease, transform 0.5s ease';
            alert.style.opacity = '0';
            alert.style.transform = 'translateY(-10px)';
            setTimeout(() => alert.remove(), 500);
        }, 5000);
    });

    // ── Animated numbers ─────────────────────
    const nums = document.querySelectorAll('.stat-card-value');
    nums.forEach(num => {
        const target = parseInt(num.textContent, 10);
        if (!isNaN(target) && target > 0) {
            let current = 0;
            const step = Math.ceil(target / 30);
            const timer = setInterval(() => {
                current += step;
                if (current >= target) { current = target; clearInterval(timer); }
                num.textContent = current;
            }, 40);
        }
    });

    // ── Confidence bar animation ──────────────
    const fills = document.querySelectorAll('.confidence-fill, .cfill');
    fills.forEach(fill => {
        const target = fill.style.width;
        fill.style.width = '0';
        setTimeout(() => { fill.style.width = target; }, 100);
    });

});

"""
seed_data.py  —  Populate FakeShield AI with realistic demo scan records.
Run: py seed_data.py
"""

import os
import sys
import django

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'fakenews.settings')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
django.setup()

from django.contrib.auth.models import User
from detection.models import NewsScan, UserProfile
from detection import ml_engine
from django.utils import timezone
from datetime import timedelta
import random

FAKE_ARTICLES = [
    "SHOCKING: Government hiding alien contact since 1947 SHARE BEFORE DELETED!!!",
    "BREAKING: Doctors HATE this one weird trick that cures cancer overnight guaranteed!",
    "URGENT: Bill Gates putting 5G microchips in COVID vaccines EXPOSED by insider!",
    "Wake up sheeple! The deep state is controlling everything we eat drink and breathe!",
    "Secret cure for diabetes that big pharma doesn't want you to know about ever!",
    "EXCLUSIVE: Famous celebrity caught in underground satanic rituals on tape!",
    "Scientists confirm miracle herb cures ALL diseases in 3 days 100% guaranteed!",
    "You won't believe what mainstream media is hiding about 5G tower radiation truth!",
    "LEAKED: Government plans to put fluoride in water to dumb down the population!",
    "Illuminati symbols found in new iPhone design proving NWO conspiracy is real!",
    "BANNED: Truth about vaccines that doctors will never admit exposed online now!",
    "Crisis actors caught on camera at FAKE shooting event – proof inside this video!",
    "The moon landing was FAKED! New evidence from NASA whistleblower 100% confirmed!",
    "SHARE THIS: Dangerous chemical found in popular food brand causes autism link!",
]

REAL_ARTICLES = [
    "According to Reuters, the Federal Reserve raised interest rates by 0.25% on Wednesday, citing persistent inflation data released by the Labor Department.",
    "Scientists at MIT published peer-reviewed research showing new lithium-air battery technology could double smartphone battery lifespan by 2027.",
    "The World Health Organization released updated guidelines on mRNA vaccine administration, recommending booster doses for immunocompromised adults.",
    "Government spokesperson confirmed the new infrastructure bill, totalling 1.2 trillion dollars, passed in parliament with 234 votes in favour.",
    "A peer-reviewed study in Nature Medicine found regular aerobic exercise reduces cardiovascular disease risk by 35% in adults over age 50.",
    "The unemployment rate fell to 3.8% according to official Labor Department statistics released this morning, beating analyst expectations.",
    "NASA confirmed the successful launch of the Artemis III mission aboard the Space Launch System rocket destined for the lunar south pole.",
    "The central bank governor announced new monetary policy measures at the annual economic conference, keeping rates steady for Q2 2024.",
    "University study involving 50,000 participants over 10 years found Mediterranean diet significantly reduces dementia risk by 23%.",
    "The trade agreement between the European Union and India was ratified after months of complex diplomatic negotiations in Brussels.",
    "According to the Environmental Protection Agency report, major cities showed measurable improvement in air quality index scores.",
    "A new analysis by the International Energy Agency shows global renewable energy capacity grew by 40% in the past year alone.",
    "The Supreme Court ruled 6-3 in favour of expanded voter access in key swing states ahead of midterm elections next November.",
    "Quarterly GDP growth figures released by the Commerce Department show the economy expanded at a rate of 2.4% in Q3.",
]

def run():
    print("🌱 Seeding FakeShield AI demo data...\n")

    # Create demo users
    users_data = [
        ('demo', 'demo@fakeshield.ai', 'Demo@123'),
        ('journalist1', 'press@fakeshield.ai', 'Press@123'),
    ]

    created_users = []
    for username, email, pwd in users_data:
        user, created = User.objects.get_or_create(username=username)
        if created:
            user.email = email
            user.set_password(pwd)
            user.save()
            UserProfile.objects.get_or_create(user=user)
            print(f"  ✅ Created user: {username} / {pwd}")
        else:
            print(f"  ℹ️  User already exists: {username}")
        created_users.append(user)

    # Also add admin
    admin = User.objects.filter(username='admin').first()
    if admin:
        created_users.append(admin)

    # Seed scans spread over last 14 days
    scan_count = 0
    days_range = 14

    for user in created_users:
        articles = FAKE_ARTICLES + REAL_ARTICLES
        random.shuffle(articles)
        
        for i, text in enumerate(articles[:12]):
            result = ml_engine.process_scan(text=text)
            days_ago = random.randint(0, days_range)
            hours_ago = random.randint(0, 23)

            scan = NewsScan(
                user=user,
                input_text=text,
                extracted_text=text,
                detected_language=result['detected_language'],
                classification_result=result['classification_result'],
                confidence_score=result['confidence_score'],
                scan_source=random.choice(['text', 'text', 'text', 'image']),
                processing_time=result['processing_time'],
            )
            scan.save()

            # Backdate
            scan.date_time = timezone.now() - timedelta(days=days_ago, hours=hours_ago)
            scan.save(update_fields=['date_time'])
            scan_count += 1

        profile, _ = UserProfile.objects.get_or_create(user=user)
        profile.update_stats()

    print(f"\n✅ Seeded {scan_count} scan records across {len(created_users)} users.")
    print("\n📋 Login Credentials:")
    print("  Admin     →  username: admin      | password: admin@123")
    print("  Demo User →  username: demo       | password: Demo@123")
    print("  Press     →  username: journalist1 | password: Press@123")
    print("\n🌐 Visit: http://127.0.0.1:8000/")

if __name__ == '__main__':
    run()

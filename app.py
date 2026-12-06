import os
import asyncio
import logging
import re
import io
import json
import time
import html
from collections import defaultdict, deque
from datetime import datetime, timedelta
from dotenv import load_dotenv
from aiohttp import web
from aiogram import Bot, Dispatcher, types, F
from aiogram.filters import Command, ChatMemberUpdatedFilter, IS_NOT_MEMBER, IS_MEMBER
from aiogram.types import ChatMemberUpdated, ChatPermissions
from aiogram.enums import ChatMemberStatus
import google.generativeai as genai
from PIL import Image

# .env faylından dəyişənləri yükləyirik
load_dotenv()

# ================= AYARLAR =================
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not TELEGRAM_BOT_TOKEN or not GEMINI_API_KEY:
    raise ValueError("XƏTA: TELEGRAM_BOT_TOKEN və ya GEMINI_API_KEY təyin edilməyib!")

_welcome_id_raw = os.getenv("WELCOME_THREAD_ID", "").strip()
WELCOME_THREAD_ID: int | None = int(_welcome_id_raw) if _welcome_id_raw.isdigit() else None
# ===========================================

logging.basicConfig(level=logging.INFO)

genai.configure(api_key=GEMINI_API_KEY)
ai_model = genai.GenerativeModel('gemini-3.5-flash-lite')

bot = Bot(token=TELEGRAM_BOT_TOKEN)
dp = Dispatcher()

# Yaddaş (Cache) strukturları
USERNAME_CACHE: dict[str, int] = {}
ADMIN_CACHE: dict[int, tuple[float, set[int]]] = {}
TOPIC_MESSAGES: dict[tuple[int, int | None], deque[int]] = defaultdict(lambda: deque(maxlen=2000))
RECENTLY_WELCOMED: dict[tuple[int, int], float] = {}

# Aktiv Python Quiz və Yarışma (Leaderboard) strukturları
ACTIVE_QUIZZES: dict[tuple[int, int], dict] = {}
LATEST_TOPIC_QUIZ: dict[tuple[int, int | None], tuple[int, int]] = {}
QUIZ_COUNTERS: dict[tuple[int, int | None], int] = defaultdict(int)
PAST_QUIZ_TOPICS: deque[str] = deque(maxlen=25)

# Yarışma xal cədvəli: (chat_id, thread_id) -> {user_id: {"name": str, "points": int, "solved_count": int, "total_time": float}}
LEADERBOARD: dict[tuple[int, int | None], dict[int, dict]] = defaultdict(dict)

# Linkləri tapan Regex
LINK_REGEX = re.compile(
    r'(https?://\S+|www\.\S+|t\.me/\S+|@\w+|'
    r'\b[a-zA-Z0-9-]+\.(com|net|org|ru|az|io|xyz|top|site|club|online|me|info)\b)',
    re.IGNORECASE
)

def cache_user(user: types.User | None):
    if user and user.username:
        USERNAME_CACHE[user.username.lower()] = user.id

def track_message(message: types.Message):
    if message.chat.type in {"group", "supergroup"}:
        if message.forum_topic_created:
            return
        thread_id = message.message_thread_id if message.is_topic_message else None
        key = (message.chat.id, thread_id)
        if message.message_id not in TOPIC_MESSAGES[key]:
            TOPIC_MESSAGES[key].append(message.message_id)

@dp.message.outer_middleware()
async def global_message_tracker(handler, event: types.Message, data: dict):
    track_message(event)
    cache_user(event.from_user)
    return await handler(event, data)

def sanitize_telegram_html(text: str) -> str:
    """Telegram-ın dəstəkləmədiyi <br>, <p> və yanlış HTML teqlərini təmizləyir."""
    if not text:
        return ""
    text = re.sub(r'<br\s*/?>', '\n', text, flags=re.IGNORECASE)
    text = re.sub(r'</p\s*>', '\n', text, flags=re.IGNORECASE)
    text = re.sub(r'<p\s*>', '', text, flags=re.IGNORECASE)

    def escape_code_content(match):
        inner = match.group(1)
        return f"<code>{html.escape(inner)}</code>"

    text = re.sub(r'<code>(.*?)</code>', escape_code_content, text, flags=re.DOTALL | re.IGNORECASE)
    return text.strip()

def has_link(message: types.Message) -> bool:
    text = message.text or message.caption or ""
    if LINK_REGEX.search(text):
        return True
    entities = (message.entities or []) + (message.caption_entities or [])
    for entity in entities:
        if entity.type in ["url", "text_link", "mention"]:
            return True
    return False

def get_real_reply(message: types.Message) -> types.Message | None:
    reply = message.reply_to_message
    if not reply:
        return None
    if reply.forum_topic_created or reply.forum_topic_edited or reply.forum_topic_closed or reply.forum_topic_reopened:
        return None
    if message.is_topic_message and reply.message_id == message.message_thread_id:
        return None
    return reply

async def get_admin_ids(chat_id: int) -> set[int]:
    now = time.monotonic()
    cached = ADMIN_CACHE.get(chat_id)
    if cached and cached[0] > now:
        return cached[1]
    try:
        admins = await bot.get_chat_administrators(chat_id)
        admin_ids = {admin.user.id for admin in admins}
        ADMIN_CACHE[chat_id] = (now + 300, admin_ids)
        return admin_ids
    except Exception:
        return set()

async def is_message_from_admin(message: types.Message) -> bool:
    if message.sender_chat and message.sender_chat.id == message.chat.id:
        return True
    if not message.from_user:
        return False
    if message.from_user.id == 1087968824:
        return True
    return await is_user_admin(message.chat.id, message.from_user.id)

async def is_user_admin(chat_id: int, user_id: int) -> bool:
    admin_ids = await get_admin_ids(chat_id)
    if user_id in admin_ids:
        return True
    try:
        member = await bot.get_chat_member(chat_id, user_id)
        status_str = str(member.status).lower()
        is_adm = member.status in (ChatMemberStatus.ADMINISTRATOR, ChatMemberStatus.CREATOR) or "administrator" in status_str or "creator" in status_str
        if is_adm:
            ADMIN_CACHE.pop(chat_id, None)
        return is_adm
    except Exception:
        return False

async def resolve_target_user(message: types.Message, arg: str | None) -> tuple[int | None, str]:
    if not arg:
        return None, ""

    if arg.lstrip("-").isdigit():
        uid = int(arg)
        try:
            member = await bot.get_chat_member(message.chat.id, uid)
            cache_user(member.user)
            return uid, member.user.full_name
        except Exception:
            return uid, f"ID: {uid}"

    if arg.startswith("@"):
        uname = arg[1:].lower()
        if message.entities:
            for ent in message.entities:
                if ent.type == "text_mention" and ent.user:
                    cache_user(ent.user)
                    return ent.user.id, ent.user.full_name
        if uname in USERNAME_CACHE:
            uid = USERNAME_CACHE[uname]
            try:
                member = await bot.get_chat_member(message.chat.id, uid)
                return uid, member.user.full_name
            except Exception:
                return uid, arg
        try:
            chat_obj = await bot.get_chat(arg)
            USERNAME_CACHE[uname] = chat_obj.id
            return chat_obj.id, chat_obj.full_name or arg
        except Exception:
            return None, arg

    return None, ""

async def send_log_message(chat_id: int, action: str, target_info: str, admin_name: str, reason: str = "", thread_id: int | None = None):
    log_text = (
        f"📋 <b>CODEQRAFİ GUARD LOG</b>\n"
        f"━━━━━━━━━━━━━━━\n"
        f"⚡ <b>Əməliyyat:</b> {action}\n"
        f"👤 <b>Hədəf:</b> {target_info}\n"
        f"👮‍♂️ <b>İcra etdi:</b> {admin_name}"
    )
    if reason:
        log_text += f"\n📌 <b>Səbəb:</b> {reason}"

    sent = await bot.send_message(chat_id=chat_id, text=log_text, parse_mode="HTML", message_thread_id=thread_id)
    track_message(sent)

async def send_welcome_and_auto_delete(chat_id: int, user: types.User, fallback_thread_id: int | None = None):
    now = time.monotonic()
    key = (chat_id, user.id)
    if RECENTLY_WELCOMED.get(key, 0) > now:
        return
    RECENTLY_WELCOMED[key] = now + 20

    target_thread = WELCOME_THREAD_ID if WELCOME_THREAD_ID is not None else fallback_thread_id
    safe_name = html.escape(user.full_name or "İstifadəçi")
    user_mention = f'<a href="tg://user?id={user.id}">{safe_name}</a>'
    welcome_text = (
        f"👋 <b>Codeqrafi</b> qrupuna xoş gəldin, {user_mention}!\n\n"
        f"🐍 Burada birlikdə Python və proqramlaşdırma öyrənirik.\n"
        f"🛡 <i>Qeyd: Reklam və icazəsiz link paylaşımı avtomatik bloklanır.</i>"
    )

    try:
        sent = await bot.send_message(
            chat_id=chat_id,
            text=welcome_text,
            parse_mode="HTML",
            message_thread_id=target_thread
        )
        await asyncio.sleep(15)
        await sent.delete()
    except Exception as e:
        logging.error(f"Xoşgəldin mesajı xətası: {e}")

# ================= PYTHON QUIZ & YARIŞMA (LEADERBOARD) SİSTEMİ =================

def format_leaderboard_text(topic_key: tuple[int, int | None], title: str = "🏆 CANLI YARIŞMA CƏDVƏLİ") -> str:
    board = LEADERBOARD.get(topic_key, {})
    if not board:
        return f"<b>{title}</b>\n━━━━━━━━━━━━━━━\n<i>Hələ heç kim xal qazanmayıb. İlk sualı doğru yaz və 1-ci ol!</i>"

    sorted_players = sorted(
        board.values(),
        key=lambda x: (-x["points"], x["total_time"])
    )

    medals = ["🥇", "🥈", "🥉"]
    lines = [f"<b>{title}</b>", "━━━━━━━━━━━━━━━"]
    for idx, player in enumerate(sorted_players[:10]):
        rank_icon = medals[idx] if idx < 3 else f"<b>{idx + 1}.</b>"
        safe_name = html.escape(player["name"])
        pts = player["points"]
        cnt = player["solved_count"]
        avg_sec = round(player["total_time"] / max(1, cnt), 1)
        lines.append(f"{rank_icon} <b>{safe_name}</b> — <code>{pts} xal</code> ({cnt} sual | orta {avg_sec} san)")

    return "\n".join(lines)

async def cleanup_previous_quiz(chat_id: int, thread_id: int | None) -> bool:
    """Yeni quizə keçərkən və ya /quiz-stop yazıldıqda əvvəlki quizin pinini açır və mesajlarını silir."""
    topic_key = (chat_id, thread_id)
    prev_quiz_key = LATEST_TOPIC_QUIZ.pop(topic_key, None)
    if not prev_quiz_key:
        return False

    prev_quiz_id = prev_quiz_key[1]
    prev_data = ACTIVE_QUIZZES.pop(prev_quiz_key, None)

    try:
        await bot.unpin_chat_message(chat_id=chat_id, message_id=prev_quiz_id)
    except Exception:
        pass

    ids_to_delete = [prev_quiz_id]
    if prev_data and prev_data.get("related_msg_ids"):
        ids_to_delete.extend(prev_data["related_msg_ids"])

    unique_ids = list(dict.fromkeys(ids_to_delete))
    try:
        await bot.delete_messages(chat_id=chat_id, message_ids=unique_ids)
    except Exception:
        for mid in unique_ids:
            try:
                await bot.delete_message(chat_id=chat_id, message_id=mid)
            except Exception:
                continue

    deleted_set = set(unique_ids)
    TOPIC_MESSAGES[topic_key] = deque(
        [mid for mid in TOPIC_MESSAGES[topic_key] if mid not in deleted_set],
        maxlen=2000
    )
    return True

async def generate_vanilla_python_quiz() -> dict | None:
    """Yeni başlayanlar (Vanilla Python) üçün asan və aydın praktiki kod tapşırığı yaradır."""
    avoid_list = ", ".join(PAST_QUIZ_TOPICS) if PAST_QUIZ_TOPICS else "yoxdur"
    prompt = f"""
    Sən "Codeqrafi" proqramlaşdırma icmasının Python müəllimisən.
    Yeni başlayan tələbələr üçün TAM VANILLA PYTHON (heç bir xarici kitabxana olmadan, təmiz əsas Python) səviyyəsində ASAN bir kodlaşdırma tapşırığı hazırla.

    Mövzu seçimləri: dəyişənlər, riyazi əməllər, string metodları, input/print, if-elif-else şərtləri, for/while dövrləri, list (siyahı), sadə funksiyalar (def).
    Əvvəl verilmiş bu mövzuları təkrarlama: [{avoid_list}]

    Qaydalar:
1. Tapşırıq tam Azərbaycan dilində, aydın və qısa olsun (3-5 cümlə).
2. Tələbə bu tapşırığı 3-10 sətirlik sadə Python kodu yazaraq həll edə bilsin.
3. Tapşırığın sonunda kiçik bir nümunə giriş/çıxış (Example) göstər.
4. Hazır cavab kodunu sualın içində YAZMA.

    Cavabı dəqiq bu 3 etiketlə qaytar (JSON yazma):
    MOVZU: qısa mövzu adı
    BASLIQ: tapşırığın maraqlı başlığı
    SERT:
    tapşırığın tam şərti və nümunəsi
    """
    for attempt in range(2):
        try:
            response = await asyncio.to_thread(ai_model.generate_content, prompt)
            raw = response.text.strip()

            topic_match = re.search(r"MOVZU:\s*(.+)", raw)
            title_match = re.search(r"BASLIQ:\s*(.+)", raw)
            task_match = re.search(r"SERT:\s*(.+)", raw, re.DOTALL)

            if title_match and task_match:
                topic = topic_match.group(1).strip() if topic_match else "Vanilla Python"
                title = title_match.group(1).strip()
                task = task_match.group(1).strip()
                PAST_QUIZ_TOPICS.append(topic)
                return {"topic": topic, "title": title, "task": task}
        except Exception as e:
            logging.error(f"Quiz yaratma xətası (cəhd {attempt + 1}): {e}")
            await asyncio.sleep(1)
    return None

async def post_new_quiz_to_chat(chat_id: int, thread_id: int | None, is_continuation: bool = False):
    """Əvvəlki quizi silir, yeni Vanilla Python sualı yaradıb həmin bölməyə göndərir, pinləyir və vaxt ölçməyə başlayır."""
    await cleanup_previous_quiz(chat_id, thread_id)

    loading_text = "⏭ <i>Növbəti yarışma sualı hazırlanır...</i>" if is_continuation else "🧠 <i>Yarışma üçün Vanilla Python sualı hazırlanır...</i>"
    loading_msg = await bot.send_message(
        chat_id=chat_id,
        text=loading_text,
        parse_mode="HTML",
        message_thread_id=thread_id
    )

    quiz_data = await generate_vanilla_python_quiz()
    try:
        await loading_msg.delete()
    except Exception:
        pass

    if not quiz_data:
        err = await bot.send_message(
            chat_id=chat_id,
            text="❌ Tapşırıq yaradılarkən xəta baş verdi. Yenidən <code>/quiz</code> yazın.",
            parse_mode="HTML",
            message_thread_id=thread_id
        )
        await asyncio.sleep(5)
        try:
            await err.delete()
        except Exception:
            pass
        return

    topic_key = (chat_id, thread_id)
    QUIZ_COUNTERS[topic_key] += 1
    quiz_num = QUIZ_COUNTERS[topic_key]

    title = html.escape(quiz_data.get("title", "Python Tapşırığı"))
    topic = html.escape(quiz_data.get("topic", "Vanilla Python"))
    task = html.escape(quiz_data.get("task", ""))

    quiz_text = (
        f"🐍 <b>CODEQRAFİ PYTHON YARIŞMASI — SUAL #{quiz_num}</b>\n"
        f"📚 <b>Mövzu:</b> {topic} (Başlanğıc səviyyə)\n"
        f"━━━━━━━━━━━━━━━\n"
        f"📌 <b>{title}</b>\n\n"
        f"{task}\n\n"
        f"⏱ <b>Xal sistemi:</b> 🥇 1-ci: +10 | 🥈 2-ci: +7 | 🥉 3-cü: +5 | Digər: +3\n"
        f"💡 <i>Bu mesaja <b>Reply</b> edib Python kodunuzu ən tez və doğru yazın!</i>"
    )

    sent_quiz = await bot.send_message(
        chat_id=chat_id,
        text=quiz_text,
        parse_mode="HTML",
        message_thread_id=thread_id
    )
    track_message(sent_quiz)

    try:
        await bot.pin_chat_message(
            chat_id=chat_id,
            message_id=sent_quiz.message_id,
            disable_notification=True
        )
        for offset in (1, 2):
            try:
                await bot.delete_message(chat_id=chat_id, message_id=sent_quiz.message_id + offset)
            except Exception:
                pass
    except Exception as e:
        logging.warning(f"Pinləmə xətası: {e}")

    quiz_key = (chat_id, sent_quiz.message_id)
    ACTIVE_QUIZZES[quiz_key] = {
        "topic": quiz_data.get("topic", ""),
        "question": f"{quiz_data.get('title', '')}\n{quiz_data.get('task', '')}",
        "started_at": time.monotonic(),
        "solvers": [],
        "related_msg_ids": []
    }
    LATEST_TOPIC_QUIZ[topic_key] = quiz_key

async def evaluate_student_python_code(question_text: str, student_code: str) -> dict:
    """Tələbənin yazdığı Python kodunu analiz edir."""
    prompt = f"""
    Sən "Codeqrafi" icmasının mehriban və dəqiq Python mentorussan.
    Aşağıdakı tapşırığa tələbənin yazdığı cavabı (kodu) yoxla.

    TAPŞIRIQ:
    {question_text}

    TƏLƏBƏNİN CAVABI:
    {student_code}

    Analiz qaydaları:
1. Kodun sintaksisini, məntiqini və tapşırığın şərtini ödəyib-ödəmədiyini yoxla (Vanilla Python 3 standartlarına uyğun).
2. Əgər cavab DÜZDÜRSƏ: tələbəni təbrik et və kodun niyə düzgün işlədiyini 1-2 cümlə ilə izah et.
3. Əgər cavab SƏHVDİRSƏ və ya natamamdırsa:
  - Dəqiq HARADA səhv etdiyini sadə dildə göstər.
  - Birbaşa hazır tam cavabı vermə, düzəltməsi üçün ipucu (hint) ver ki, özü düzəldib yenidən atsın.
4. Cavabın tam Azərbaycan dilində olsun.
5. Yeni sətir üçün YALNIZ adi enter istifadə et. QƏTİYYƏN <br>, <p>, <ul>, <li> teqləri YAZMA! Yalnız <b>, <i>, <code> istifadə et.

    Cavabı dəqiq bu formatda qaytar (JSON yazma):
    STATUS: DUZ və ya SEHV
    IZAH:
    buraya analiz və izah mətnini yaz
    """
    for attempt in range(2):
        try:
            response = await asyncio.to_thread(ai_model.generate_content, prompt)
            raw = response.text.strip()

            status_match = re.search(r"STATUS:\s*(DUZ|DÜZ|SEHV|SƏHV)", raw, re.IGNORECASE)
            izah_match = re.search(r"IZAH:\s*(.+)", raw, re.DOTALL | re.IGNORECASE)

            if status_match and izah_match:
                status_val = status_match.group(1).upper()
                is_correct = status_val in ("DUZ", "DÜZ")
                feedback = sanitize_telegram_html(izah_match.group(1))
                return {"is_correct": is_correct, "feedback": feedback}

            clean_fallback = sanitize_telegram_html(raw)
            if clean_fallback:
                is_correct = any(w in clean_fallback.lower()[:60] for w in ("təbrik", "düzdür", "düzgündür", "əla"))
                return {"is_correct": is_correct, "feedback": clean_fallback}

        except Exception as e:
            logging.error(f"Kod analiz xətası (cəhd {attempt + 1}): {e}")
            await asyncio.sleep(1)

    return {
        "is_correct": False,
        "feedback": "⚠️ AI serverində müvəqqəti sıxlıq var. Zəhmət olmasa cavabınızı bir neçə saniyə sonra yenidən göndərin."
    }

# ================= AI GUARD (YALNIZ PROFİL ŞƏKLİ VƏ LİNK/SPAM) =================

async def analyze_profile_photo_with_ai(photo_bytes: bytes | None) -> tuple[bool, str]:
    """İstifadəçinin yalnız profil şəklini analiz edir (+18, çılpaq, erotik, qumar/reklam baneri)."""
    if not photo_bytes:
        return False, ""

    prompt = """
    Sən Telegram qrupu üçün təhlükəsizlik moderatorusan. Yeni qoşulan istifadəçinin YALNIZ bu profil şəklini analiz et.

    Bloklanma səbəbləri (yalnız şəkildə bunlar varsa is_spam: true et):
    1. Profil şəkli +18, çılpaq, erotik, pornoqrafik və ya açıq-saçıq cinsi məzmunludursa.
    2. Şəklin üzərində qumar, kazino, kripto dələduzluğu, eskort və ya reklam linki/yazısı varsa.

    Normal insan fotoları, təbiət, anime, maşın, heyvan, logo və ya adi şəkilləri QƏTİYYƏN bloklama (is_spam: false).
    Cavabı YALNIZ bu JSON formatında qaytar:
    {"is_spam": true və ya false, "reason": "qısa səbəb (Azərbaycan dilində)"}
    """
    try:
        img = Image.open(io.BytesIO(photo_bytes))
        response = await asyncio.to_thread(ai_model.generate_content, [prompt, img])
        raw_text = response.text.strip().replace("```json", "").replace("```", "").strip()
        result = json.loads(raw_text)
        return result.get("is_spam", False), result.get("reason", "Uyğunsuz profil şəkli (+18 / Spam)")
    except Exception as e:
        logging.error(f"Profil şəkli AI analiz xətası: {e}")
        return False, ""

async def analyze_message_with_ai(text: str) -> tuple[bool, str]:
    prompt = f"""
    Sən "Codeqrafi" proqramlaşdırma qrupunun moderatorusan. Bu mesajın spam, reklam, kazino/mərc, kripto dələduzluğu, +18/eskort və ya zərərli link olub-olmadığını yoxla:
    
    Mesaj: "{text}"
    
    Python kodu, proqramlaşdırma sualı, texniki müzakirə və ya adi söhbətdirsə QƏTİYYƏN bloklama (is_spam: false).
    Reklam, kanal/qrup dəvəti, pul qazanmaq vədləri, kazino, +18 və ya fırıldaqçılıqdırsa blokla (is_spam: true).
    
    Cavabı YALNIZ bu JSON formatında qaytar:
    {{"is_spam": true və ya false, "reason": "qısa səbəb (Azərbaycan dilində)"}}
    """
    try:
        response = await asyncio.to_thread(ai_model.generate_content, prompt)
        raw_text = response.text.strip().replace("```json", "").replace("```", "").strip()
        result = json.loads(raw_text)
        return result.get("is_spam", False), result.get("reason", "Spam/Reklam mesajı")
    except Exception:
        return False, ""

async def auto_ban_user(chat_id: int, user: types.User, reason: str, target_message: types.Message | None = None):
    try:
        thread_id = WELCOME_THREAD_ID if WELCOME_THREAD_ID is not None else (target_message.message_thread_id if (target_message and target_message.is_topic_message) else None)
        if target_message:
            try:
                await target_message.delete()
            except Exception:
                pass

        await bot.ban_chat_member(chat_id=chat_id, user_id=user.id)
        target_info = f"{user.full_name} (<code>{user.id}</code>)"
        await send_log_message(chat_id, "Avtomatik Ban 🚫", target_info, "Codeqrafi Guard AI 🤖", reason, thread_id)
    except Exception as e:
        logging.error(f"Avtomatik ban xətası: {e}")

# ================= HELP, QUIZ, YARIŞMA VƏ ADMIN ƏMRLƏRİ =================

@dp.message(Command("help"))
async def cmd_help(message: types.Message):
    """Botun bütün komandalarını və istifadə qaydalarını göstərir."""
    help_text = (
        "🤖 <b>CODEQRAFİ GUARD & PYTHON BOT KOMANDALARI</b>\n"
        "━━━━━━━━━━━━━━━━━━━━\n\n"
        "🐍 <b>Python Yarışma (Quiz):</b>\n"
        "• <code>/quiz</code> — Yeni Python sualı yaradır və pinləyir <i>(Admin)</i>\n"
        "• <code>/quiz-continue</code> — Növbəti suala keçir və köhnəni silir <i>(Admin)</i>\n"
        "• <code>/quiz-stop</code> — Yarışmanı bitirir və qalibləri elan edir <i>(Admin)</i>\n"
        "• <code>/lider</code> və ya <code>/top</code> — Canlı yarışma xal cədvəlini göstərir\n\n"
        "🛡 <b>Moderasiya (Admin):</b>\n"
        "• <code>/ban</code> — İstifadəçini qrupdan bloklayır <i>(Reply və ya ID/@username)</i>\n"
        "• <code>/unban</code> — İstifadəçinin blokunu açır <i>(Reply və ya ID/@username)</i>\n"
        "• <code>/mute [dəq]</code> — İstifadəçini susdurur <i>(Məs: /mute 10)</i>\n"
        "• <code>/unmute</code> — Susdurulmuş istifadəçinin səsini açır\n"
        "• <code>/sil [say]</code> — Mesajları silir <i>(Məs: /sil 50 və ya Reply + /sil)</i>\n"
        "• <code>/setwelcome</code> — Xoşgəldin mesajlarının düşəcəyi bölməni seçir\n\n"
        "ℹ️ <b>Ümumi:</b>\n"
        "• <code>/id</code> — Öz ID-nizi və ya Reply etdiyiniz şəxsin ID-sini göstərir\n"
        "• <code>/help</code> — Bu məlumat menyusunu açır"
    )
    sent = await message.reply(help_text, parse_mode="HTML")
    track_message(sent)

@dp.message(Command("quiz"), F.chat.type.in_({"group", "supergroup"}))
async def cmd_quiz(message: types.Message):
    """Adminlər üçün yeni yarışma sualı yaradır və pinləyir."""
    if not await is_message_from_admin(message):
        return

    thread_id = message.message_thread_id if message.is_topic_message else None
    try:
        await message.delete()
    except Exception:
        pass

    await post_new_quiz_to_chat(message.chat.id, thread_id, is_continuation=False)

@dp.message(F.chat.type.in_({"group", "supergroup"}), F.text.regexp(r"^/quiz[-_]continue(?:@\w+)?(?:\s|$)"))
async def cmd_quiz_continue(message: types.Message):
    """Yalnız adminlər üçün: Əvvəlki sual düz həll edilibsə, köhnə quizi silib növbətini başladır və pinləyir."""
    if not await is_message_from_admin(message):
        return

    thread_id = message.message_thread_id if message.is_topic_message else None
    topic_key = (message.chat.id, thread_id)
    real_reply = get_real_reply(message)

    try:
        await message.delete()
    except Exception:
        pass

    target_quiz_key = None
    if real_reply and (message.chat.id, real_reply.message_id) in ACTIVE_QUIZZES:
        target_quiz_key = (message.chat.id, real_reply.message_id)
    elif topic_key in LATEST_TOPIC_QUIZ:
        target_quiz_key = LATEST_TOPIC_QUIZ[topic_key]

    if not target_quiz_key or target_quiz_key not in ACTIVE_QUIZZES:
        warn = await bot.send_message(
            chat_id=message.chat.id,
            text="⚠️ Bu bölmədə aktiv quiz tapılmadı. İlk sualı başlatmaq üçün <code>/quiz</code> yazın.",
            parse_mode="HTML",
            message_thread_id=thread_id
        )
        await asyncio.sleep(5)
        try:
            await warn.delete()
        except Exception:
            pass
        return

    quiz_state = ACTIVE_QUIZZES[target_quiz_key]
    if not quiz_state.get("solvers"):
        warn = await bot.send_message(
            chat_id=message.chat.id,
            text="⚠️ Hazırkı suala hələ düzgün cavab verilməyib! Yenə də yeni suala keçmək istəyirsinizsə <code>/quiz</code> yazın.",
            parse_mode="HTML",
            message_thread_id=thread_id
        )
        await asyncio.sleep(5)
        try:
            await warn.delete()
        except Exception:
            pass
        return

    await post_new_quiz_to_chat(message.chat.id, thread_id, is_continuation=True)

@dp.message(Command(commands=["lider", "top"]), F.chat.type.in_({"group", "supergroup"}))
async def cmd_leaderboard(message: types.Message):
    """Canlı yarışma xal cədvəlini göstərir."""
    thread_id = message.message_thread_id if message.is_topic_message else None
    topic_key = (message.chat.id, thread_id)
    board_text = format_leaderboard_text(topic_key, "🏆 CANLI YARIŞMA CƏDVƏLİ")
    sent = await message.reply(board_text, parse_mode="HTML")
    track_message(sent)

@dp.message(F.chat.type.in_({"group", "supergroup"}), F.text.regexp(r"^/quiz[-_]stop(?:@\w+)?(?:\s|$)"))
async def cmd_quiz_stop(message: types.Message):
    """Yalnız adminlər üçün: Yarışmanı dayandırır, pinləri açır, qalibləri (Podium) elan edir və xalları sıfırlayır."""
    if not await is_message_from_admin(message):
        return

    thread_id = message.message_thread_id if message.is_topic_message else None
    topic_key = (message.chat.id, thread_id)
    admin_name = message.sender_chat.title if message.sender_chat else message.from_user.full_name

    try:
        await message.delete()
    except Exception:
        pass

    was_active = await cleanup_previous_quiz(message.chat.id, thread_id)
    total_asked = QUIZ_COUNTERS.pop(topic_key, 0)
    board_snapshot = LEADERBOARD.pop(topic_key, {})

    if not was_active and total_asked == 0 and not board_snapshot:
        warn = await bot.send_message(
            chat_id=message.chat.id,
            text="ℹ️ Hazırda bu bölmədə aktiv yarışma yoxdur.",
            parse_mode="HTML",
            message_thread_id=thread_id
        )
        await asyncio.sleep(4)
        try:
            await warn.delete()
        except Exception:
            pass
        return

    if board_snapshot:
        sorted_winners = sorted(
            board_snapshot.values(),
            key=lambda x: (-x["points"], x["total_time"])
        )
        medals = ["🥇 1-ci yer:", "🥈 2-ci yer:", "🥉 3-cü yer:"]
        podium_lines = ["\n🏆 <b>GÜNÜN QALİBLƏRİ:</b>"]
        for idx, p in enumerate(sorted_winners[:5]):
            prefix = medals[idx] if idx < 3 else f"<b>{idx + 1}-ci yer:</b>"
            safe_name = html.escape(p["name"])
            avg_sec = round(p["total_time"] / max(1, p["solved_count"]), 1)
            podium_lines.append(f"{prefix} <b>{safe_name}</b> — <code>{p['points']} xal</code> ({p['solved_count']} sual, orta {avg_sec} san)")
        podium_block = "\n".join(podium_lines)
    else:
        podium_block = "\n<i>Bu sessiyada heç kim düzgün cavab göndərmədi.</i>"

    stop_text = (
        f"🏁 <b>CODING TIME YARIŞMASI BİTDİ!</b>\n"
        f"━━━━━━━━━━━━━━━\n"
        f"🐍 Cəmi <b>{total_asked}</b> sual verildi.\n"
        f"{podium_block}\n\n"
        f"👏 İştirak edən hər kəsə təşəkkürlər!\n"
        f"👮‍♂️ <b>Yekunlaşdırdı:</b> {html.escape(admin_name)}"
    )
    sent_stop = await bot.send_message(
        chat_id=message.chat.id,
        text=stop_text,
        parse_mode="HTML",
        message_thread_id=thread_id
    )
    track_message(sent_stop)

@dp.message(Command("setwelcome"), F.chat.type.in_({"group", "supergroup"}))
async def cmd_set_welcome(message: types.Message):
    global WELCOME_THREAD_ID
    if not await is_message_from_admin(message):
        return

    WELCOME_THREAD_ID = message.message_thread_id if message.is_topic_message else None
    try:
        await message.delete()
    except Exception:
        pass

    sent = await bot.send_message(
        chat_id=message.chat.id,
        text=f"✅ Xoşgəldin mesajları artıq bu bölməyə göndəriləcək (Topic ID: <code>{WELCOME_THREAD_ID}</code>).",
        parse_mode="HTML",
        message_thread_id=WELCOME_THREAD_ID
    )
    await asyncio.sleep(5)
    try:
        await sent.delete()
    except Exception:
        pass

@dp.message(Command("sil"), F.chat.type.in_({"group", "supergroup"}))
async def cmd_delete_messages(message: types.Message):
    if not await is_message_from_admin(message):
        return

    real_reply = get_real_reply(message)
    parts = message.text.split()
    admin_name = message.sender_chat.title if message.sender_chat else message.from_user.full_name
    thread_id = message.message_thread_id if message.is_topic_message else None
    topic_key = (message.chat.id, thread_id)
    current_msg_id = message.message_id

    try:
        await message.delete()
    except Exception:
        pass

    candidate_ids = []

    if real_reply:
        start_id = real_reply.message_id
        candidate_ids = list(range(current_msg_id - 1, start_id - 1, -1))
        target_limit = len(candidate_ids)
    elif len(parts) > 1 and parts[1].isdigit():
        target_limit = min(int(parts[1]), 1000)
        if target_limit < 1:
            return

        stored = [mid for mid in reversed(TOPIC_MESSAGES[topic_key]) if mid < current_msg_id]
        candidate_ids.extend(stored)

        last_id = stored[-1] if stored else current_msg_id
        for mid in range(last_id - 1, max(1, last_id - 1500) - 1, -1):
            if mid != thread_id and mid not in candidate_ids:
                candidate_ids.append(mid)
    else:
        sent = await bot.send_message(
            chat_id=message.chat.id,
            text="⚠️ Ya <code>/sil 100</code> yazın, ya da silinməyə başlayacaq mesaja <b>Reply</b> edib <code>/sil</code> yazın.",
            parse_mode="HTML",
            message_thread_id=thread_id
        )
        await asyncio.sleep(4)
        try:
            await sent.delete()
        except Exception:
            pass
        return

    deleted_total = 0
    deleted_ids_set = {current_msg_id}

    for i in range(0, len(candidate_ids), 100):
        if deleted_total >= target_limit:
            break
        batch = [mid for mid in candidate_ids[i:i + 100] if mid != thread_id][:target_limit - deleted_total]
        if not batch:
            continue

        try:
            await bot.delete_messages(chat_id=message.chat.id, message_ids=batch)
            deleted_total += len(batch)
            deleted_ids_set.update(batch)
        except Exception:
            for mid in batch:
                if deleted_total >= target_limit:
                    break
                try:
                    await bot.delete_message(chat_id=message.chat.id, message_id=mid)
                    deleted_total += 1
                    deleted_ids_set.add(mid)
                except Exception:
                    continue

    TOPIC_MESSAGES[topic_key] = deque(
        [mid for mid in TOPIC_MESSAGES[topic_key] if mid not in deleted_ids_set],
        maxlen=2000
    )

    log_text = (
        f"📋 <b>CODEQRAFİ GUARD LOG</b>\n"
        f"━━━━━━━━━━━━━━━\n"
        f"⚡ <b>Əməliyyat:</b> Bölmə Təmizləndi 🧹\n"
        f"👤 <b>Nəticə:</b> {deleted_total} mesaj/stiker silindi\n"
        f"👮‍♂️ <b>İcra etdi:</b> {admin_name}"
    )
    sent_log = await bot.send_message(
        chat_id=message.chat.id,
        text=log_text,
        parse_mode="HTML",
        message_thread_id=thread_id
    )
    await asyncio.sleep(4)
    try:
        await sent_log.delete()
    except Exception:
        pass

@dp.message(Command("id"))
async def cmd_id(message: types.Message):
    real_reply = get_real_reply(message)

    if real_reply:
        if real_reply.sender_chat:
            sc = real_reply.sender_chat
            sent = await message.reply(
                f"📢 <b>Kanal / Qrup Məlumatı:</b>\n"
                f"• Ad: {sc.title}\n"
                f"• ID: <code>{sc.id}</code>",
                parse_mode="HTML"
            )
            track_message(sent)
            return

        target = real_reply.from_user
        username_str = f"@{target.username}" if target.username else "Yoxdur"
        sent = await message.reply(
            f"👤 <b>İstifadəçi Məlumatı:</b>\n"
            f"• Ad: {target.full_name}\n"
            f"• Username: {username_str}\n"
            f"• ID: <code>{target.id}</code>\n"
            f"• Qrup ID: <code>{message.chat.id}</code>",
            parse_mode="HTML"
        )
        track_message(sent)
    else:
        user = message.from_user
        username_str = f"@{user.username}" if user and user.username else "Yoxdur"
        user_id = user.id if user else "Bilinmir"
        sent = await message.reply(
            f"🆔 <b>Sizin Məlumatlarınız:</b>\n"
            f"• ID: <code>{user_id}</code>\n"
            f"• Username: {username_str}\n"
            f"• Qrup ID: <code>{message.chat.id}</code>",
            parse_mode="HTML"
        )
        track_message(sent)

@dp.message(Command("ban"), F.chat.type.in_({"group", "supergroup"}))
async def cmd_ban(message: types.Message):
    if not await is_message_from_admin(message):
        return

    real_reply = get_real_reply(message)
    parts = message.text.split()
    admin_name = message.sender_chat.title if message.sender_chat else message.from_user.full_name
    thread_id = message.message_thread_id if message.is_topic_message else None

    if real_reply:
        reason = " ".join(parts[1:]) if len(parts) > 1 else "Admin qərarı ilə"
        if real_reply.sender_chat:
            sc = real_reply.sender_chat
            try:
                await bot.ban_chat_sender_chat(chat_id=message.chat.id, sender_chat_id=sc.id)
                await real_reply.delete()
                await message.delete()
                await send_log_message(message.chat.id, "Kanal Ban Edildi 🚫", f"{sc.title} (<code>{sc.id}</code>)", admin_name, reason, thread_id)
            except Exception as e:
                sent = await message.reply(f"❌ Kanalı ban etmək alınmadı: {e}")
                track_message(sent)
            return

        target = real_reply.from_user
        if await is_user_admin(message.chat.id, target.id):
            sent = await message.reply("❌ Adminləri ban etmək olmaz!")
            track_message(sent)
            return

        try:
            await bot.ban_chat_member(chat_id=message.chat.id, user_id=target.id)
            await real_reply.delete()
            await message.delete()
            await send_log_message(message.chat.id, "Ban Edildi 🚫", f"{target.full_name} (<code>{target.id}</code>)", admin_name, reason, thread_id)
        except Exception as e:
            sent = await message.reply(f"❌ Ban etmək alınmadı: {e}")
            track_message(sent)
        return

    if len(parts) > 1:
        target_id, target_name = await resolve_target_user(message, parts[1])
        if not target_id:
            sent = await message.reply("❌ İstifadəçi tapılmadı. Onun mesajına <b>Reply</b> edin və ya ID-sini yazın.", parse_mode="HTML")
            track_message(sent)
            return
        if await is_user_admin(message.chat.id, target_id):
            sent = await message.reply("❌ Adminləri ban etmək olmaz!")
            track_message(sent)
            return
        reason = " ".join(parts[2:]) if len(parts) > 2 else "Admin qərarı ilə"
        try:
            await bot.ban_chat_member(chat_id=message.chat.id, user_id=target_id)
            await message.delete()
            await send_log_message(message.chat.id, "Ban Edildi 🚫", f"{target_name} (<code>{target_id}</code>)", admin_name, reason, thread_id)
        except Exception as e:
            sent = await message.reply(f"❌ Ban etmək alınmadı: {e}")
            track_message(sent)
    else:
        sent = await message.reply("⚠️ İstifadəçini ban etmək üçün mesajına <b>Reply</b> edib <code>/ban</code> yazın və ya <code>/ban ID</code> istifadə edin.", parse_mode="HTML")
        track_message(sent)

@dp.message(Command("unban"), F.chat.type.in_({"group", "supergroup"}))
async def cmd_unban(message: types.Message):
    if not await is_message_from_admin(message):
        return

    real_reply = get_real_reply(message)
    parts = message.text.split()
    target_id = None
    target_info = ""
    thread_id = message.message_thread_id if message.is_topic_message else None

    if real_reply and real_reply.from_user:
        target = real_reply.from_user
        target_id = target.id
        target_info = f"{target.full_name} (<code>{target.id}</code>)"
    elif len(parts) > 1:
        target_id, target_name = await resolve_target_user(message, parts[1])
        if target_id:
            target_info = f"{target_name} (<code>{target_id}</code>)"

    if not target_id:
        sent = await message.reply("⚠️ Banı açmaq üçün mesajına <b>Reply</b> edin və ya <code>/unban ID</code> yazın.", parse_mode="HTML")
        track_message(sent)
        return

    admin_name = message.sender_chat.title if message.sender_chat else message.from_user.full_name

    try:
        await bot.unban_chat_member(chat_id=message.chat.id, user_id=target_id, only_if_banned=True)
        await message.delete()
        await send_log_message(message.chat.id, "Ban Qaldırıldı ✅", target_info, admin_name, thread_id=thread_id)
    except Exception as e:
        sent = await message.reply(f"❌ Unban etmək alınmadı: {e}")
        track_message(sent)

@dp.message(Command("mute"), F.chat.type.in_({"group", "supergroup"}))
async def cmd_mute(message: types.Message):
    if not await is_message_from_admin(message):
        return

    real_reply = get_real_reply(message)
    parts = message.text.split()
    target_id = None
    target_name = ""
    minutes = None
    thread_id = message.message_thread_id if message.is_topic_message else None

    if real_reply:
        if real_reply.sender_chat:
            sent = await message.reply("❌ Kanal adından yazanları susdurmaq olmur, yalnız <code>/ban</code> edə bilərsiniz.", parse_mode="HTML")
            track_message(sent)
            return
        target = real_reply.from_user
        target_id = target.id
        target_name = target.full_name
        if len(parts) > 1 and parts[1].isdigit():
            minutes = int(parts[1])

    elif len(parts) > 1:
        target_id, target_name = await resolve_target_user(message, parts[1])
        if not target_id:
            sent = await message.reply("⚠️ İstifadəçi tapılmadı. Ən dəqiq üsul: istifadəçinin mesajına <b>Reply</b> edib <code>/mute 1</code> və ya <code>/mute ID 1</code> yazın.", parse_mode="HTML")
            track_message(sent)
            return
        if len(parts) > 2 and parts[2].isdigit():
            minutes = int(parts[2])

    if not target_id:
        sent = await message.reply("⚠️ Susdurmaq üçün mesajına <b>Reply</b> edib <code>/mute 1</code> və ya <code>/mute ID 1</code> yazın.", parse_mode="HTML")
        track_message(sent)
        return

    if await is_user_admin(message.chat.id, target_id):
        sent = await message.reply(f"❌ Adminləri susdurmaq olmaz! (Yoxlanılan ID: <code>{target_id}</code>)", parse_mode="HTML")
        track_message(sent)
        return

    until_date = None
    duration_text = "Müddətsiz"
    if minutes:
        until_date = datetime.now() + timedelta(minutes=minutes)
        duration_text = f"{minutes} dəqiqə"

    permissions = ChatPermissions(
        can_send_messages=False,
        can_send_audios=False,
        can_send_documents=False,
        can_send_photos=False,
        can_send_videos=False,
        can_send_other_messages=False
    )

    admin_name = message.sender_chat.title if message.sender_chat else message.from_user.full_name

    try:
        await bot.restrict_chat_member(
            chat_id=message.chat.id,
            user_id=target_id,
            permissions=permissions,
            until_date=until_date
        )
        try:
            await message.delete()
        except Exception:
            pass
        target_info = f"{target_name} (<code>{target_id}</code>)"
        await send_log_message(message.chat.id, f"Susduruldu (Mute - {duration_text}) 🔇", target_info, admin_name, thread_id=thread_id)
    except Exception as e:
        sent = await message.reply(f"❌ Mute etmək alınmadı (Botun 'Restrict members' icazəsini yoxlayın): {e}")
        track_message(sent)

@dp.message(Command("unmute"), F.chat.type.in_({"group", "supergroup"}))
async def cmd_unmute(message: types.Message):
    if not await is_message_from_admin(message):
        return

    real_reply = get_real_reply(message)
    parts = message.text.split()
    target_id = None
    target_name = ""
    thread_id = message.message_thread_id if message.is_topic_message else None

    if real_reply and real_reply.from_user:
        target = real_reply.from_user
        target_id = target.id
        target_name = target.full_name
    elif len(parts) > 1:
        target_id, target_name = await resolve_target_user(message, parts[1])

    if not target_id:
        sent = await message.reply("⚠️ Səsi açmaq üçün mesajına <b>Reply</b> edib <code>/unmute</code> yazın və ya <code>/unmute ID</code> istifadə edin.", parse_mode="HTML")
        track_message(sent)
        return

    permissions = ChatPermissions(
        can_send_messages=True,
        can_send_audios=True,
        can_send_documents=True,
        can_send_photos=True,
        can_send_videos=True,
        can_send_other_messages=True,
        can_add_web_page_previews=True
    )

    admin_name = message.sender_chat.title if message.sender_chat else message.from_user.full_name

    try:
        await bot.restrict_chat_member(chat_id=message.chat.id, user_id=target_id, permissions=permissions)
        try:
            await message.delete()
        except Exception:
            pass
        target_info = f"{target_name} (<code>{target_id}</code>)"
        await send_log_message(message.chat.id, "Səs Açıldı (Unmute) 🔊", target_info, admin_name, thread_id=thread_id)
    except Exception as e:
        sent = await message.reply(f"❌ Unmute etmək alınmadı: {e}")
        track_message(sent)

# ================= AVTOMATİK AI (PROFİL ŞƏKLİ), LINK MÜDAFİƏSİ, QUIZ CAVABI VƏ XOŞGƏLDİN =================

async def process_new_member(chat_id: int, user: types.User, join_message: types.Message | None = None):
    cache_user(user)
    if user.is_bot:
        return

    fallback_thread = join_message.message_thread_id if (join_message and join_message.is_topic_message) else None

    if await is_user_admin(chat_id, user.id):
        await send_welcome_and_auto_delete(chat_id, user, fallback_thread)
        return

    # Yalnız istifadəçinin profil şəklini yükləyib AI ilə yoxlayırıq (ad və bio yoxlanılmır)
    photo_bytes = None
    try:
        photos = await bot.get_user_profile_photos(user.id, limit=1)
        if photos.total_count > 0:
            file_id = photos.photos[0][-1].file_id
            file_info = await bot.get_file(file_id)
            downloaded = await bot.download_file(file_info.file_path)
            photo_bytes = downloaded.read()
    except Exception:
        pass

    is_spam, ai_reason = await analyze_profile_photo_with_ai(photo_bytes)
    if is_spam:
        await auto_ban_user(chat_id, user, ai_reason, join_message)
    else:
        await send_welcome_and_auto_delete(chat_id, user, fallback_thread)

@dp.chat_member(ChatMemberUpdatedFilter(IS_NOT_MEMBER >> IS_MEMBER))
async def on_user_join(event: ChatMemberUpdated):
    asyncio.create_task(process_new_member(event.chat.id, event.new_chat_member.user))

@dp.message(F.new_chat_members)
async def on_new_chat_members_msg(message: types.Message):
    for user in message.new_chat_members:
        asyncio.create_task(process_new_member(message.chat.id, user, join_message=message))

@dp.message(F.chat.type.in_({"group", "supergroup"}))
async def handle_group_messages(message: types.Message):
    text = message.text or message.caption or ""
    real_reply = get_real_reply(message)

    # 1. ƏGƏR BU MESAJ AKTİV PYTHON QUIZ SUALINA CAVABDIRSA
    if real_reply and real_reply.from_user and real_reply.from_user.id == bot.id:
        quiz_key = (message.chat.id, real_reply.message_id)
        quiz_info = ACTIVE_QUIZZES.get(quiz_key)

        if not quiz_info and real_reply.text and "CODEQRAFİ PYTHON" in real_reply.text:
            quiz_info = {
                "question": real_reply.text,
                "started_at": time.monotonic() - 10.0,
                "solvers": [],
                "related_msg_ids": []
            }
            ACTIVE_QUIZZES[quiz_key] = quiz_info

        if quiz_info and text.strip():
            if not await is_message_from_admin(message):
                if has_link(message):
                    await auto_ban_user(message.chat.id, message.from_user, "İcazəsiz link / reklam paylaşımı", message)
                    return

            submitted_at = time.monotonic()
            elapsed_seconds = max(0.5, round(submitted_at - quiz_info["started_at"], 1))

            quiz_info.setdefault("related_msg_ids", []).append(message.message_id)

            checking_msg = await message.reply("🔍 <i>AI kodunuzu yoxlayır...</i>", parse_mode="HTML")
            result = await evaluate_student_python_code(quiz_info["question"], text)
            try:
                await checking_msg.delete()
            except Exception:
                pass

            is_correct = result.get("is_correct", False)
            feedback = result.get("feedback", "")

            thread_id = message.message_thread_id if message.is_topic_message else None
            topic_key = (message.chat.id, thread_id)

            if is_correct:
                solver_id = message.sender_chat.id if message.sender_chat else message.from_user.id
                solver_name = message.sender_chat.title if message.sender_chat else message.from_user.full_name
                solvers = quiz_info.setdefault("solvers", [])

                already_solved = next((s for s in solvers if s["user_id"] == solver_id), None)
                if already_solved:
                    rank_pos = solvers.index(already_solved) + 1
                    rank_badge = f"ℹ️ Bu sualı artıq <b>{rank_pos}-ci</b> olaraq həll etmisiniz."
                else:
                    rank_pos = len(solvers) + 1
                    if rank_pos == 1:
                        earned_points = 10
                        rank_badge = f"🥇 <b>1-Cİ YER!</b> ({elapsed_seconds} san | <b>+{earned_points} xal</b>)"
                    elif rank_pos == 2:
                        earned_points = 7
                        rank_badge = f"🥈 <b>2-Cİ YER!</b> ({elapsed_seconds} san | <b>+{earned_points} xal</b>)"
                    elif rank_pos == 3:
                        earned_points = 5
                        rank_badge = f"🥉 <b>3-CÜ YER!</b> ({elapsed_seconds} san | <b>+{earned_points} xal</b>)"
                    else:
                        earned_points = 3
                        rank_badge = f"🏅 <b>{rank_pos}-Cİ YER!</b> ({elapsed_seconds} san | <b>+{earned_points} xal</b>)"

                    solvers.append({
                        "user_id": solver_id,
                        "name": solver_name,
                        "elapsed": elapsed_seconds,
                        "points": earned_points
                    })

                    player_entry = LEADERBOARD[topic_key].setdefault(
                        solver_id,
                        {"name": solver_name, "points": 0, "solved_count": 0, "total_time": 0.0}
                    )
                    player_entry["name"] = solver_name
                    player_entry["points"] += earned_points
                    player_entry["solved_count"] += 1
                    player_entry["total_time"] += elapsed_seconds

                total_user_pts = LEADERBOARD[topic_key].get(solver_id, {}).get("points", 0)
                status_header = f"✅ <b>CAVAB DÜZDÜR!</b>\n{rank_badge} • Ümumi: <code>{total_user_pts} xal</code>"
                footer_note = "\n\n📊 <i>Cədvəl: <code>/lider</code> | Növbəti sual: <code>/quiz-continue</code></i>"
            else:
                status_header = "❌ <b>SƏHV VAR — DÜZƏLİŞ LAZIMDIR</b>"
                footer_note = ""

            full_reply = (
                f"{status_header}\n"
                f"━━━━━━━━━━━━━━━\n"
                f"{feedback}{footer_note}"
            )
            try:
                reply_msg = await message.reply(full_reply, parse_mode="HTML")
            except Exception:
                plain_text = re.sub(r'<[^>]+>', '', full_reply)
                reply_msg = await message.reply(plain_text)

            track_message(reply_msg)
            quiz_info["related_msg_ids"].append(reply_msg.message_id)
            return

    # 2. STANDART GUARD (YALNIZ LİNK VƏ REKLAM YOXLANIŞI)
    if await is_message_from_admin(message):
        return
    if not message.from_user or message.from_user.is_bot:
        return

    if has_link(message):
        await auto_ban_user(message.chat.id, message.from_user, "İcazəsiz link / reklam paylaşımı", message)
        return

    if message.forward_from_chat:
        await auto_ban_user(message.chat.id, message.from_user, "Başqa kanaldan yönləndirilmiş reklam", message)
        return

    if len(text) > 40:
        is_spam, ai_reason = await analyze_message_with_ai(text)
        if is_spam:
            await auto_ban_user(message.chat.id, message.from_user, ai_reason, message)

# ================= UPTIMEROBOT ÜÇÜN WEB SERVER =================

async def health_check(request):
    return web.Response(text="Codeqrafi Guard Bot 7/24 aktivdir!")

async def start_dummy_server():
    app = web.Application()
    app.router.add_get("/", health_check)
    runner = web.AppRunner(app)
    await runner.setup()
    port = int(os.environ.get("PORT", 8080))
    site = web.TCPSite(runner, "0.0.0.0", port)
    await site.start()
    logging.info(f"🌐 Health-check server {port} portunda işə düşdü.")

async def main():
    print("🛡 Codeqrafi Guard & Python Yarışma Botu aktivdir...")
    await start_dummy_server()
    await bot.delete_webhook(drop_pending_updates=True)
    await dp.start_polling(bot, allowed_updates=["message", "chat_member"])

if __name__ == "__main__":
    asyncio.run(main())

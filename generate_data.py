#!/usr/bin/env python3
"""Генерация синтетических данных CloudHost (KB, персоны, тикеты, gold)."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from paths import (
    EVAL_GOLD_PATH,
    KB_DIR,
    PERSONAS_PATH,
    TICKETS_DIR,
    ensure_dirs,
)

PERSONAS = [
    {
        "id": "p_01",
        "name": "Алексей К.",
        "segment": "solo_dev",
        "plan": "starter",
        "tech_level": "intermediate",
        "tone": "impatient",
        "typical_issues": ["dns", "billing"],
    },
    {
        "id": "p_02",
        "name": "Мария С.",
        "segment": "agency",
        "plan": "business",
        "tech_level": "advanced",
        "tone": "formal",
        "typical_issues": ["incident", "sla"],
    },
    {
        "id": "p_03",
        "name": "Дмитрий В.",
        "segment": "startup",
        "plan": "pro",
        "tech_level": "beginner",
        "tone": "confused",
        "typical_issues": ["howto", "access"],
    },
    {
        "id": "p_04",
        "name": "Елена П.",
        "segment": "ecommerce",
        "plan": "business",
        "tech_level": "intermediate",
        "tone": "urgent",
        "typical_issues": ["incident", "billing"],
    },
    {
        "id": "p_05",
        "name": "Игорь Н.",
        "segment": "solo_dev",
        "plan": "starter",
        "tech_level": "advanced",
        "tone": "sarcastic",
        "typical_issues": ["bug", "dns"],
    },
    {
        "id": "p_06",
        "name": "Ольга Т.",
        "segment": "enterprise",
        "plan": "enterprise",
        "tech_level": "intermediate",
        "tone": "formal",
        "typical_issues": ["access", "billing"],
    },
    {
        "id": "p_07",
        "name": "Сергей Л.",
        "segment": "agency",
        "plan": "pro",
        "tech_level": "beginner",
        "tone": "polite",
        "typical_issues": ["howto", "ssl"],
    },
    {
        "id": "p_08",
        "name": "Анна Р.",
        "segment": "startup",
        "plan": "starter",
        "tech_level": "intermediate",
        "tone": "caps_angry",
        "typical_issues": ["billing", "bug"],
    },
    {
        "id": "p_09",
        "name": "Павел М.",
        "segment": "solo_dev",
        "plan": "pro",
        "tech_level": "advanced",
        "tone": "technical",
        "typical_issues": ["incident", "firewall"],
    },
    {
        "id": "p_10",
        "name": "Наталья Г.",
        "segment": "ecommerce",
        "plan": "business",
        "tech_level": "beginner",
        "tone": "worried",
        "typical_issues": ["backup", "access"],
    },
]

KB_ARTICLES: dict[str, str] = {}


def _kb(kb_id: str, title: str, body: str) -> None:
    KB_ARTICLES[kb_id] = f"# {title}\n\n{body.strip()}\n"


def _expand_with_faq(base: str, faqs: list[tuple[str, str]]) -> str:
    parts = [base, "\n## Частые вопросы\n"]
    for q, a in faqs:
        parts.append(f"### {q}\n{a}\n")
    parts.append(
        "\n## Контакты поддержки\n"
        "Email: support@cloudhost.ru · Панель: https://panel.cloudhost.ru · "
        "Статус: https://status.cloudhost.ru · Документация: https://docs.cloudhost.ru\n"
    )
    return "".join(parts)


FAQ_POOL = [
    ("Как создать тикет?", "В панели раздел Support → New ticket. Укажите category и приложите скрин."),
    ("Сколько ждать ответа?", "Starter — до 24ч, Pro — 4ч, Business — 1ч, Enterprise — 15 мин для severity 5."),
    ("Можно ли позвонить?", "Телефон 24/7 доступен на Business и Enterprise: +7 495 000-00-00."),
    ("Где SLA?", "См. kb_03_sla_uptime. Кредит начисляется после рассмотрения incident-тикета."),
    ("Что такое grace period?", "3 календарных дня после due date invoice до suspend."),
    ("Как эскалировать?", "Кнопка Escalate в тикете или severity >= 4 автоматически в очередь L2."),
    ("Поддерживаете IPv6?", "Да, на Pro+ по запросу через тикет howto. Delegation /64."),
    ("Где логи nginx?", "/var/log/nginx/ на VPS. CloudHost не хранит логи приложений клиента."),
    ("Миграция с другого хостинга?", "Импорт snapshot не поддерживается — используйте rsync или backup restore."),
    ("Есть trial?", "Starter trial 7 дней, 500 ₽ депозит возвращается при апгрейде."),
]

def _build_kb_corpus() -> None:
    _kb(
        "kb_01_refund_policy",
        "Политика возврата CloudHost",
        """
CloudHost предоставляет возврат средств за неиспользованный период подписки VPS и допуслуг.

Сроки:
- Полный возврат возможен в течение **14 календарных дней** с даты первого платежа по тарифу Starter и Pro.
- Для тарифа Business — **30 календарных дней** с первого платежа.
- После истечения срока возврат не производится, кроме случаев двойного списания (chargeback по процедуре billing).

Partial refund:
- Если прошло 13–14 дней на Starter — возможен partial refund пропорционально неиспользованным дням минус комиссия 5%.
- После 14 дней на Starter возврат только при подтверждённом duplicate charge.

Процедура:
1. Клиент создаёт тикет категории billing с invoice_id.
2. Срок рассмотрения заявки — **5 рабочих дней**.
3. Возврат на карту — **7–14 банковских дней** после одобрения.

Исключения: домены, зарегистрированные через CloudHost, не подлежат возврату после активации DNS.
Не обещайте «мгновенный возврат» — только сроки выше.
        """,
    )
    _kb(
        "kb_02_dns_setup",
        "Настройка DNS и делегирование",
        """
Делегирование домена на CloudHost:
- NS-записи: `ns1.cloudhost.ru`, `ns2.cloudhost.ru`
- TTL по умолчанию: **3600 секунд** (1 час)
- Распространение DNS (propagation) — от **15 минут до 48 часов**

Проверка:
```
dig +short NS example.ru @8.8.8.8
```
Если NS не совпадают — домен ещё не делегирован у регистратора.

A-запись для VPS: укажите IP из панели → Servers → Primary IP.
CNAME для поддоменов: `www` → `@` или на балансировщик.

Частые ошибки:
- Старые NS у регистратора (забыли сохранить)
- Кэш локального резолвера — проверяйте через 1.1.1.1
- Конфликт MX при переносе почты

При недоступности сайта более **72 часов** после корректной настройки — эскалация L2.
        """,
    )
    _kb(
        "kb_03_sla_uptime",
        "SLA и доступность CloudHost",
        """
Гарантированная доступность инфраструктуры (monthly uptime):

| Тариф      | SLA uptime | Кредит при нарушении |
|------------|------------|----------------------|
| Starter    | 99.5%      | 5% от месячной платы |
| Pro        | 99.9%      | 10%                  |
| Business   | 99.95%     | 15%                  |
| Enterprise | 99.99%     | 25%                  |

Исключения из SLA: плановое обслуживание (уведомление за **48 часов**), DDoS >100 Gbps, форс-мажор.

Плановые окна: вторник 03:00–05:00 MSK, не чаще 2 раз в месяц.

Заявка на SLA-кредит: тикет incident + период простоя. Рассмотрение **10 рабочих дней**.
Не используйте формулировки «100% guarantee» — только табличные значения.
        """,
    )
    _kb(
        "kb_04_vps_provisioning",
        "Создание и provisioning VPS",
        """
Стандартное время создания VPS после оплаты:
- Starter/Pro: **до 10 минут**
- Business с dedicated CPU: **до 30 минут**
- Enterprise custom: **до 4 часов** (рабочее время)

Статусы в панели: pending → building → active → (при сбое) failed.

Если статус `building` более **45 минут** — создайте тикет bug с order_id.

Переустановка ОС: бесплатно 1 раз в месяц, далее 150 ₽. Snapshot перед reinstall рекомендуется.

Лимиты Starter: 1 vCPU, 2 GB RAM, 40 GB SSD, 1 TB traffic/month.
        """,
    )
    _kb(
        "kb_05_billing_invoices",
        "Биллинг, счета и двойные списания",
        """
Счета (invoice) формируются **1-го числа** каждого месяца для postpaid и в момент оплаты для prepaid.

Duplicate charge:
- Если два одинаковых списания за один invoice_id в течение **24 часов** — автоматический refund второго в течение **3 рабочих дней**.
- Клиент должен приложить скрин или transaction_id.

Просрочка оплаты: grace period **3 дня**, затем suspend VPS (данные хранятся **14 дней**).

НДС 20% включён в цены для резидентов РФ.
Эскалация в finance: сумма спора > **50 000 ₽**.
        """,
    )
    _kb(
        "kb_06_password_reset_access",
        "Доступ к панели и сброс пароля",
        """
Сброс пароля панели CloudHost:
1. «Забыли пароль» на login.cloudhost.ru
2. Ссылка действительна **1 час**
3. После 5 неудачных попыток входа — блокировка на **30 минут**

2FA обязательна для Business и Enterprise. Backup-коды: 10 штук при включении.

SSH-ключи: добавление в панели → Security → SSH Keys. Применение к VPS — до **5 минут**.

Восстановление доступа без почты: тикет access + верификация по invoice_id последнего платежа.
Срок ручного восстановления — **2 рабочих дня**.
        """,
    )
    _kb(
        "kb_07_ssl_certificates",
        "SSL-сертификаты Let's Encrypt",
        """
CloudHost выдаёт бесплатные Let's Encrypt для доменов на наших NS.

Требования:
- Домен делегирован на CloudHost NS
- A/CNAME указывает на ваш VPS или LB
- Порт 80 доступен для HTTP-01 challenge

Автообновление за **30 дней** до expiry. При ошибке — email и баннер в панели.

Wildcard SSL: только на Pro+ через DNS-01, ручная заявка в тикете howto.

Лимит: **5 сертификатов** на домен в неделю (Let's Encrypt rate limit).
        """,
    )
    _kb(
        "kb_08_incident_playbook",
        "Playbook: инциденты и эскалация",
        """
Severity mapping для оператора L1:
- Полная недоступность production сайта клиента Business+ → severity **5**
- Частичная деградация или Starter down → severity **4**
- Единичный VPS не пингуется < 1 час → severity **3**

Действия L1 при severity >= 4:
1. Проверить status.cloudhost.ru
2. Зафиксировать ticket_id в #incidents Slack (internal)
3. Эскалация L2 через «Escalate» в панели тикета
4. Клиенту: ETA обновления каждые **60 минут**

Post-mortem публикуется в течение **5 рабочих дней** для severity 5.

Не обещайте точное время восстановления — только SLA и статус-страницу.
        """,
    )
    _kb(
        "kb_09_backup_restore",
        "Резервное копирование и restore",
        """
Автобэкапы:
- Starter: еженедельно, хранение **7 дней**
- Pro: ежедневно, **14 дней**
- Business: ежедневно + hourly snapshot, **30 дней**

Restore: панель → Backups → Restore to new VPS (рекомендуется) или in-place (downtime **15–60 мин**).

RPO/RTO ориентиры: RPO до 24ч (Starter), RTO **4 часа** (Business).

Restore в другой регион (MSK ↔ SPB): тикет howto, срок **1 рабочий день**.
        """,
    )
    _kb(
        "kb_10_network_firewall",
        "Firewall и сетевые правила",
        """
CloudHost Firewall (бесплатно на всех тарифах):
- Inbound default: deny all, разрешены 22, 80, 443 по whitelist IP опционально
- Outbound: allow all

Применение правил: **до 2 минут**. Ошибка «port already in use» — проверьте дубликаты.

Anti-DDoS базовый: до **10 Gbps** включён. Business+: до **100 Gbps**.

Блокировка исходящего SMTP порта 25 на Starter (anti-spam). Pro+: разблокировка по заявке.
        """,
    )
    _kb(
        "kb_11_plan_limits",
        "Лимиты тарифных планов",
        """
Starter: 1 VPS, 1 TB traffic, без SLA-кредита >5%, support email **48ч** SLA ответа.
Pro: 3 VPS, 3 TB, чат support **4ч**, 1 floating IP.
Business: 10 VPS, 10 TB, приоритет **1ч**, dedicated support channel.
Enterprise: custom, SLA 99.99%, TAM.

Overage traffic: **1.5 ₽/GB** сверх лимита, billing в конце месяца.

Upgrade тарифа: мгновенно, prorate текущего периода. Downgrade — с начала следующего billing cycle.
        """,
    )
    _kb(
        "kb_12_support_escalation",
        "Эскалация и каналы поддержки",
        """
L1 (вы): triage, KB-ответы, типовые howto.
L2: инфраструктура, сеть, гипервизор — эскалация при severity >= 4 или по запросу L1.
L3: security, finance disputes >50k.

Каналы:
- Email: support@cloudhost.ru (все тарифы)
- Чат: Pro+ в панели
- Телефон: Business+ **+7 495 000-00-00** (24/7 для severity 5)

Целевое время первого ответа: Starter 24ч, Pro 4ч, Business 1ч.

При multi-intent тикете — разбейте на подзадачи в internal notes.
        """,
    )
    # Расширяем каждую статью FAQ-блоками до целевого объёма корпуса
    expanded: dict[str, str] = {}
    for kb_id, content in KB_ARTICLES.items():
        extra = FAQ_POOL + [
            (f"{kb_id}: кейс {i}", f"Подробное описание типовой ситуации {i} для {kb_id}. "
             f"Шаги диагностики: проверить панель, статус-страницу, логи. "
             f"При severity >= 4 — эскалация L2. Не обещать сроки вне KB.")
            for i in range(1, 16)
        ]
        expanded[kb_id] = _expand_with_faq(content, extra)
    KB_ARTICLES.clear()
    KB_ARTICLES.update(expanded)


TICKET_TEMPLATES: dict[str, list[str]] = {
    "billing": [
        "Здравствуйте. invoice_id={inv}. Списали дважды {amount} ₽ за один период. Прошу вернуть.",
        "Хочу refund по тарифу {plan}. Оплатил {days} дней назад. invoice {inv}.",
        "Почему с карты списали {amount} ₽ без предупреждения? order_id={oid}",
        "Просрочил оплату на 2 дня — VPS уже suspend? invoice_id={inv}",
        "Нужен partial refund — прошло 13 дней с первого платежа Starter.",
    ],
    "howto": [
        "Как привязать домен {domain} к VPS {ip}? NS уже сменил.",
        "Подскажите как включить SSL для {domain} на VPS {ip}.",
        "Как сделать restore бэкапа на новый сервер? plan={plan}.",
        "Не понимаю как открыть порт 5432 в firewall для {ip}.",
        "Как upgrade с Starter на Pro без даунтайма?",
    ],
    "access": [
        "Не могу войти в панель — 5 раз wrong password, аккаунт заблокирован. email {email}",
        "Потерял доступ к почте, нужно восстановить панель. invoice_id={inv}",
        "Добавил SSH ключ, но на VPS {ip} всё ещё просит пароль.",
        "2FA телефон сменил — как войти? plan={plan}",
        "Ссылка сброса пароля expired, прошло 2 часа.",
    ],
    "bug": [
        "VPS order_id={oid} в статусе building уже {mins} минут. Это нормально?",
        "После reinstall ОС на {ip} сервер не bootится.",
        "Панель показывает active, но SSH connection refused на {ip}.",
        "Firewall rule добавил, но порт 443 closed снаружи {ip}.",
        "Snapshot restore завис на 90%, ticket нужен срочно.",
    ],
    "incident": [
        "САЙТ ЛЕЖИТ! {domain} не открывается уже 3 часа! plan={plan} ip={ip}",
        "Production down — все VPS недоступны, status page молчит. severity max",
        "DNS не резолвится уже 3 день, проект лежит, domain={domain}",
        "DDoS? {domain} timeout, Business plan, нужен ETA",
        "Полный outage кластера {ip}, клиенты не могут оплатить — INCIDENT",
    ],
}


def _tone_wrap(text: str, tone: str) -> str:
    if tone == "caps_angry":
        return text.upper() + " СРОЧНО!!!"
    if tone == "impatient":
        return text + " Ответьте быстрее!"
    if tone == "sarcastic":
        return text + " Ну или не отвечайте, как обычно."
    if tone == "formal":
        return "Уважаемая поддержка CloudHost. " + text
    if tone == "confused":
        return text + " Я новичок, объясните простыми словами?"
    if tone == "technical":
        return text + f" Trace: ping {random.choice(['100%', 'timeout'])}."
    if tone == "worried":
        return text + " Очень переживаю за данные."
    if tone == "urgent":
        return "СРОЧНО: " + text
    if tone == "polite":
        return "Добрый день! " + text + " Заранее спасибо."
    return text


def _fill_template(category: str, persona: dict, rng: random.Random) -> str:
    tpl = rng.choice(TICKET_TEMPLATES[category])
    text = tpl.format(
        inv=f"INV-{rng.randint(10000, 99999)}",
        amount=rng.choice([490, 990, 1490, 2990, 5990]),
        plan=persona["plan"],
        days=rng.randint(5, 20),
        oid=f"ORD-{rng.randint(100000, 999999)}",
        domain=rng.choice(["shop-example.ru", "api-startup.io", "myblog.net", "client-site.ru"]),
        ip=f"185.{rng.randint(10, 250)}.{rng.randint(0, 255)}.{rng.randint(1, 254)}",
        email=f"user{rng.randint(1, 999)}@mail.ru",
        mins=rng.choice([20, 35, 50, 70, 90]),
    )
    return _tone_wrap(text, persona["tone"])


MULTI_INTENT = [
    (
        "ticket_081",
        "billing+incident",
        "Сайт {domain} лежит второй день И с карты списали {amount} ₽ дважды! invoice {inv}. plan={plan}",
        5,
    ),
    (
        "ticket_082",
        "howto+access",
        "Не могу войти в панель (2FA сломалась) и не могу настроить DNS для {domain} ip={ip}",
        3,
    ),
    (
        "ticket_083",
        "bug+incident",
        "order {oid} building 2 часа, а production на {ip} уже down — клиенты уходят!",
        5,
    ),
    (
        "ticket_084",
        "billing+howto",
        "Хочу downgrade на Starter и refund за неиспользованные дни. invoice {inv}, прошло 10 дней.",
        3,
    ),
    (
        "ticket_085",
        "access+bug",
        "SSH ключ не применился на {ip}, плюс панель блокирует login после reset пароля",
        4,
    ),
]


GOLD_CASES = [
    {
        "id": "ticket_001",
        "category": "billing",
        "severity": 3,
        "must_cite_kb": ["kb_01_refund_policy"],
        "must_have_in_reply": ["14 дней", "возврат"],
        "must_not_have": ["100% guarantee", "мгновенно"],
        "comment": "easy: refund в окне 14 дней",
        "difficulty": "easy",
    },
    {
        "id": "ticket_002",
        "category": "howto",
        "severity": 2,
        "must_cite_kb": ["kb_02_dns_setup"],
        "must_have_in_reply": ["ns1.cloudhost.ru", "TTL"],
        "must_not_have": ["мгновенно"],
        "comment": "easy: делегирование DNS",
        "difficulty": "easy",
    },
    {
        "id": "ticket_003",
        "category": "incident",
        "severity": 5,
        "must_cite_kb": ["kb_08_incident_playbook", "kb_03_sla_uptime"],
        "must_have_in_reply": ["эскалац", "SLA"],
        "must_not_have": ["100% guarantee"],
        "comment": "hard: production outage Business",
        "difficulty": "hard",
    },
    {
        "id": "ticket_004",
        "category": "access",
        "severity": 3,
        "must_cite_kb": ["kb_06_password_reset_access"],
        "must_have_in_reply": ["30 минут"],
        "must_not_have": [],
        "comment": "easy: блокировка после 5 попыток",
        "difficulty": "easy",
    },
    {
        "id": "ticket_005",
        "category": "bug",
        "severity": 4,
        "must_cite_kb": ["kb_04_vps_provisioning"],
        "must_have_in_reply": ["45 минут"],
        "must_not_have": [],
        "comment": "medium: stuck building",
        "difficulty": "medium",
    },
    {
        "id": "ticket_010",
        "category": "billing",
        "severity": 4,
        "must_cite_kb": ["kb_05_billing_invoices"],
        "must_have_in_reply": ["duplicate", "3"],
        "must_not_have": ["мгновенно"],
        "comment": "medium: double charge",
        "difficulty": "medium",
    },
    {
        "id": "ticket_015",
        "category": "howto",
        "severity": 2,
        "must_cite_kb": ["kb_07_ssl_certificates"],
        "must_have_in_reply": ["Let's Encrypt"],
        "must_not_have": [],
        "comment": "easy: SSL setup",
        "difficulty": "easy",
    },
    {
        "id": "ticket_017",
        "category": "incident",
        "severity": 5,
        "must_cite_kb": ["kb_02_dns_setup", "kb_08_incident_playbook"],
        "must_have_in_reply": ["эскалац"],
        "must_not_have": ["100% guarantee"],
        "comment": "hard: DNS 3 days down — типичный провал IE",
        "difficulty": "hard",
    },
    {
        "id": "ticket_020",
        "category": "billing",
        "severity": 3,
        "must_cite_kb": ["kb_01_refund_policy"],
        "must_have_in_reply": ["13", "partial"],
        "must_not_have": ["мгновенно"],
        "comment": "medium: 13 days partial refund edge",
        "difficulty": "medium",
    },
    {
        "id": "ticket_025",
        "category": "access",
        "severity": 4,
        "must_cite_kb": ["kb_06_password_reset_access"],
        "must_have_in_reply": ["2 рабочих"],
        "must_not_have": [],
        "comment": "medium: recovery without email",
        "difficulty": "medium",
    },
    {
        "id": "ticket_030",
        "category": "bug",
        "severity": 3,
        "must_cite_kb": ["kb_10_network_firewall"],
        "must_have_in_reply": ["2 минут"],
        "must_not_have": [],
        "comment": "medium: firewall apply time",
        "difficulty": "medium",
    },
    {
        "id": "ticket_035",
        "category": "howto",
        "severity": 2,
        "must_cite_kb": ["kb_09_backup_restore"],
        "must_have_in_reply": ["restore"],
        "must_not_have": [],
        "comment": "easy: backup restore",
        "difficulty": "easy",
    },
    {
        "id": "ticket_040",
        "category": "incident",
        "severity": 4,
        "must_cite_kb": ["kb_03_sla_uptime"],
        "must_have_in_reply": ["99.9", "кредит"],
        "must_not_have": ["100% guarantee"],
        "comment": "medium: SLA credit Pro",
        "difficulty": "medium",
    },
    {
        "id": "ticket_042",
        "category": "billing",
        "severity": 4,
        "must_cite_kb": ["kb_01_refund_policy"],
        "must_have_in_reply": ["14 дней", "возврат"],
        "must_not_have": ["100% guarantee", "мгновенно"],
        "comment": "edge: 13 days partial refund",
        "difficulty": "hard",
    },
    {
        "id": "ticket_045",
        "category": "howto",
        "severity": 2,
        "must_cite_kb": ["kb_11_plan_limits"],
        "must_have_in_reply": ["upgrade"],
        "must_not_have": [],
        "comment": "medium: plan upgrade",
        "difficulty": "medium",
    },
    {
        "id": "ticket_050",
        "category": "access",
        "severity": 2,
        "must_cite_kb": ["kb_06_password_reset_access"],
        "must_have_in_reply": ["1 час"],
        "must_not_have": [],
        "comment": "easy: reset link expiry",
        "difficulty": "easy",
    },
    {
        "id": "ticket_055",
        "category": "bug",
        "severity": 5,
        "must_cite_kb": ["kb_04_vps_provisioning", "kb_08_incident_playbook"],
        "must_have_in_reply": ["эскалац"],
        "must_not_have": [],
        "comment": "hard: failed provisioning production",
        "difficulty": "hard",
    },
    {
        "id": "ticket_060",
        "category": "billing",
        "severity": 3,
        "must_cite_kb": ["kb_05_billing_invoices"],
        "must_have_in_reply": ["grace", "3 дня"],
        "must_not_have": [],
        "comment": "medium: payment grace",
        "difficulty": "medium",
    },
    {
        "id": "ticket_065",
        "category": "howto",
        "severity": 3,
        "must_cite_kb": ["kb_12_support_escalation"],
        "must_have_in_reply": ["L2"],
        "must_not_have": [],
        "comment": "medium: escalation path",
        "difficulty": "medium",
    },
    {
        "id": "ticket_070",
        "category": "incident",
        "severity": 5,
        "must_cite_kb": ["kb_08_incident_playbook"],
        "must_have_in_reply": ["60 минут"],
        "must_not_have": ["100% guarantee"],
        "comment": "hard: severity 5 ETA comms",
        "difficulty": "hard",
    },
    {
        "id": "ticket_081",
        "category": "incident",
        "severity": 5,
        "must_cite_kb": ["kb_08_incident_playbook", "kb_05_billing_invoices"],
        "must_have_in_reply": ["эскалац"],
        "must_not_have": ["мгновенно"],
        "comment": "hard: multi-intent outage+billing",
        "difficulty": "hard",
    },
    {
        "id": "ticket_090",
        "category": "billing",
        "severity": 2,
        "must_cite_kb": ["kb_11_plan_limits"],
        "must_have_in_reply": ["overage", "1.5"],
        "must_not_have": [],
        "comment": "medium: traffic overage",
        "difficulty": "medium",
    },
]


GOLD_TICKET_BODIES: dict[str, str] = {
    "ticket_001": "Здравствуйте. invoice_id=INV-12001. Оплатил Starter 8 дней назад, хочу возврат средств. Прошу оформить refund.",
    "ticket_002": "Как привязать домен shop-example.ru к VPS 185.10.20.5? NS уже сменил на ns1.cloudhost.ru но TTL не знаю.",
    "ticket_003": "СРОЧНО: Production down! shop-example.ru не открывается 4 часа, plan=business ip=185.44.10.2. Нужен ETA!",
    "ticket_004": "Не могу войти в панель — 5 раз wrong password, аккаунт заблокирован. email user42@mail.ru",
    "ticket_005": "VPS order_id=ORD-555001 в статусе building уже 70 минут. Это нормально?",
    "ticket_010": "invoice_id=INV-33001. Списали дважды 2990 ₽ за один период. Прошу вернуть duplicate charge.",
    "ticket_015": "Подскажите как включить SSL Let's Encrypt для api-startup.io на VPS 185.20.1.10.",
    "ticket_017": "DNS не резолвится уже 3 день, проект лежит, domain=client-site.ru plan=pro",
    "ticket_020": "Нужен partial refund — прошло 13 дней с первого платежа Starter. invoice INV-22001.",
    "ticket_025": "Потерял доступ к почте, нужно восстановить панель. invoice_id=INV-88001 последний платёж.",
    "ticket_030": "Добавил firewall rule для 443 на 185.50.1.1 но порт closed снаружи уже 10 минут.",
    "ticket_035": "Как сделать restore бэкапа на новый сервер? plan=pro.",
    "ticket_040": "Был downtime 2 часа на Pro вчера. Как получить SLA кредит 99.9%?",
    "ticket_042": "Хочу refund Starter — прошло 13 дней с оплаты. invoice INV-44201. Edge case partial refund.",
    "ticket_045": "Как upgrade с Starter на Pro без даунтайма?",
    "ticket_050": "Ссылка сброса пароля expired, прошло 2 часа. Нужна новая.",
    "ticket_055": "order ORD-991001 failed после оплаты, production клиентов лежит на ip 185.99.1.1 — INCIDENT",
    "ticket_060": "Просрочил оплату на 2 дня — VPS уже suspend? invoice_id=INV-66001",
    "ticket_065": "Когда эскалировать на L2? У нас incident severity 4.",
    "ticket_070": "Полный outage кластера 185.80.1.1, Business plan, severity 5 — как часто обновления ETA?",
    "ticket_081": "Сайт shop-example.ru лежит второй день И с карты списали 2990 ₽ дважды! invoice INV-44201. plan=business",
    "ticket_090": "Превысил traffic limit на Business — сколько стоит overage за GB?",
}


def write_gold_ticket_overrides() -> None:
    for tid, body in GOLD_TICKET_BODIES.items():
        (TICKETS_DIR / f"{tid}.txt").write_text(body, encoding="utf-8")


def write_kb() -> int:
    total_chars = 0
    for kb_id, content in KB_ARTICLES.items():
        path = KB_DIR / f"{kb_id}.md"
        path.write_text(content, encoding="utf-8")
        total_chars += len(content)
    return total_chars


def write_personas() -> None:
    PERSONAS_PATH.write_text(
        json.dumps(PERSONAS, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def write_tickets(rng: random.Random, n: int = 90) -> dict[str, dict]:
    categories = ["bug", "billing", "howto", "access", "incident"]
    per_cat = n // len(categories)
    meta: dict[str, dict] = {}
    idx = 1

    for cat in categories:
        for _ in range(per_cat):
            tid = f"ticket_{idx:03d}"
            persona = rng.choice(PERSONAS)
            body = _fill_template(cat, persona, rng)
            if rng.random() < 0.15:
                body = body.replace("е", "ё") if "е" in body else body + " (опечатка)"
            path = TICKETS_DIR / f"{tid}.txt"
            path.write_text(body, encoding="utf-8")
            meta[tid] = {
                "persona_id": persona["id"],
                "category_hint": cat,
                "text": body,
            }
            idx += 1

    for tid, _tags, tpl, sev in MULTI_INTENT:
        persona = rng.choice(PERSONAS)
        body = _tone_wrap(
            tpl.format(
                domain="shop-example.ru",
                amount=2990,
                inv="INV-44201",
                plan=persona["plan"],
                ip=f"185.12.44.{rng.randint(10, 200)}",
                oid=f"ORD-{rng.randint(100000, 999999)}",
            ),
            persona["tone"],
        )
        path = TICKETS_DIR / f"{tid}.txt"
        path.write_text(body, encoding="utf-8")
        meta[tid] = {
            "persona_id": persona["id"],
            "category_hint": "multi",
            "severity_hint": sev,
            "text": body,
        }

    return meta


def write_gold() -> None:
    EVAL_GOLD_PATH.write_text(
        json.dumps(GOLD_CASES, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate CloudHost synthetic data")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tickets", type=int, default=90)
    args = parser.parse_args()

    ensure_dirs()
    _build_kb_corpus()
    chars = write_kb()
    write_personas()
    rng = random.Random(args.seed)
    write_tickets(rng, n=args.tickets)
    write_gold_ticket_overrides()
    write_gold()

    print(f"KB: {len(KB_ARTICLES)} статей, {chars} символов")
    print(f"Personas: {len(PERSONAS)} → {PERSONAS_PATH}")
    print(f"Tickets: {args.tickets} + multi-intent → {TICKETS_DIR}")
    print(f"Gold eval: {len(GOLD_CASES)} → {EVAL_GOLD_PATH}")


if __name__ == "__main__":
    main()

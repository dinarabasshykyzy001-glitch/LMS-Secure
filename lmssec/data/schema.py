"""Единая схема журнала событий LMS.

Все три датасета (OULAD, EdNet, ASSISTments) и синтетический генератор
приводятся к одной таблице событий, с которой работает модуль UEBA.
"""

COLUMNS = [
    "user_id",       # идентификатор пользователя (сущность UEBA)
    "ts",            # время события (datetime64)
    "source",        # oulad | ednet | assist | synthetic-*
    "session_id",    # идентификатор сессии
    "action",        # login, login_fail, view_content, download, quiz_answer,
                     # forum_post, grade_view, grade_edit, logout
    "resource",      # идентификатор ресурса (id_site, question_id, problem_id)
    "ip",            # IP-адрес
    "device",        # отпечаток устройства/браузера
    "success",       # 1 — успешно, 0 — неуспешно (для входа)
    "sum_click",     # число кликов (OULAD)
    "response_ms",   # время ответа на задание, мс (EdNet / ASSISTments)
    "correct",       # правильность ответа (0/1), NaN если не задание
    "label",         # 0 — норма, 1 — атака (только для оценки, моделям не подаётся)
    "attack_type",   # тип атаки или "none"
]

ACTIONS = [
    "login", "login_fail", "view_content", "download", "quiz_answer",
    "forum_post", "grade_view", "grade_edit", "logout",
]

ATTACK_TYPES = {
    "account_takeover": "Захват учётной записи (вход с нового устройства/страны, массовое скачивание)",
    "credential_stuffing": "Подбор паролей / credential stuffing с одного IP по многим аккаунтам",
    "credential_sharing": "Передача учётной записи: одновременные сессии из разных мест",
    "bot_scraping": "Автоматизированное копирование учебных материалов (бот)",
    "exam_cheating": "Списывание / утечка ответов: аномально быстрые и верные ответы",
    "privilege_abuse": "Злоупотребление правами: изменение оценок студентом",
}

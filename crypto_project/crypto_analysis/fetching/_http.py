"""
Общий HTTP-слой REST-коллекторов.

Все коллекторы ходят в публичные API по одной схеме: сессия с retry на 5xx,
GET с ретраями, отдельная ветка на 429 и мягкая деградация (``None`` вместо
исключения). Раньше эта обвязка была скопирована в семь модулей с
расходящимися константами: где-то 429 ждал 60 секунд, где-то 10, где-то
ретраев не было вовсе — и расхождения в обработке лимитов давали
необъяснимые дыры в собранной истории.

Особые статусы конкретного API описываются через ``status_handlers``:
обработчик либо возвращает значение (оно и вернётся вызывающему), либо
сентинел :data:`RETRY` — тогда запрос повторяется.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any

import requests
from requests.adapters import HTTPAdapter

try:
    from urllib3.util.retry import Retry
except ImportError:  # pragma: no cover — urllib3 приходит вместе с requests
    Retry = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT_SEC = 30
DEFAULT_MAX_RETRIES = 3
DEFAULT_RATE_LIMIT_BACKOFF_SEC = 30
NETWORK_RETRY_PAUSE_SEC = 5
SESSION_RETRY_TOTAL = 4
SESSION_BACKOFF_FACTOR = 2.0
SESSION_POOL_SIZE = 4
RETRY_STATUS_FORCELIST = (500, 502, 503, 504)

DEFAULT_HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; CryptoAnalysis/1.0)",
    "Accept": "application/json",
    # Часть free-tier API рвёт keep-alive соединения на середине ответа.
    "Connection": "close",
}

#: Сентинел для ``status_handlers``: «обработчик уже подождал, повтори запрос».
RETRY = object()


def build_session(
    total_retries: int = SESSION_RETRY_TOTAL,
    backoff_factor: float = SESSION_BACKOFF_FACTOR,
    headers: dict[str, str] | None = None,
) -> requests.Session:
    """Сессия с transport-level retry на 5xx и общими заголовками."""
    session = requests.Session()
    if Retry is not None:
        retry = Retry(
            total=total_retries,
            backoff_factor=backoff_factor,
            status_forcelist=list(RETRY_STATUS_FORCELIST),
            allowed_methods=frozenset(["GET"]),
            raise_on_status=False,
        )
        adapter = HTTPAdapter(
            max_retries=retry,
            pool_connections=SESSION_POOL_SIZE,
            pool_maxsize=SESSION_POOL_SIZE,
        )
        session.mount("https://", adapter)
        session.mount("http://", adapter)
    session.headers.update(headers if headers is not None else DEFAULT_HEADERS)
    return session


def get_json(
    url: str,
    *,
    session: requests.Session | None = None,
    params: dict | None = None,
    headers: dict[str, str] | None = None,
    timeout: int = DEFAULT_TIMEOUT_SEC,
    max_retries: int = DEFAULT_MAX_RETRIES,
    rate_limit_backoff: int = DEFAULT_RATE_LIMIT_BACKOFF_SEC,
    label: str = "HTTP",
    log: logging.Logger | None = None,
    status_handlers: dict[int, Callable[[requests.Response], Any]] | None = None,
) -> Any | None:
    """
    GET с разбором JSON и мягкой деградацией.

    Возвращает разобранный ответ, либо ``None``, если все попытки исчерпаны
    или ответ признан безнадёжным. На 429 ждёт ``rate_limit_backoff × номер
    попытки`` и повторяет; сетевые ошибки повторяются с паузой; неожиданное
    исключение логируется полностью и прекращает попытки.

    ``log`` — логгер коллектора: у каждого свой файл в settings.LOGGING,
    поэтому общий слой пишет туда же, где остальные сообщения коллектора.
    """
    log = log or logger
    getter = session.get if session is not None else requests.get

    for attempt in range(1, max_retries + 1):
        try:
            resp = getter(url, params=params, timeout=timeout, headers=headers)

            handler = (status_handlers or {}).get(resp.status_code)
            if handler is not None:
                result = handler(resp)
                if result is RETRY:
                    continue
                return result

            if resp.status_code == 429:
                backoff = rate_limit_backoff * attempt
                log.warning(
                    "%s: 429 на %s (попытка %d/%d), пауза %d с",
                    label,
                    url,
                    attempt,
                    max_retries,
                    backoff,
                )
                time.sleep(backoff)
                continue

            resp.raise_for_status()
            return resp.json()
        except requests.exceptions.RequestException as exc:
            log.warning(
                "%s: GET %s не удался (попытка %d/%d): %s",
                label,
                url,
                attempt,
                max_retries,
                exc,
            )
            time.sleep(NETWORK_RETRY_PAUSE_SEC * attempt)
        except Exception:
            log.exception("%s: неожиданная ошибка GET %s", label, url)
            return None

    log.error("%s: GET %s — все %d попыток исчерпаны", label, url, max_retries)
    return None


def get_text(
    url: str,
    *,
    session: requests.Session | None = None,
    params: dict | None = None,
    headers: dict[str, str] | None = None,
    timeout: int = DEFAULT_TIMEOUT_SEC,
    label: str = "HTTP",
    log: logging.Logger | None = None,
) -> str | None:
    """GET без разбора JSON (HTML/CSV-источники). Без ретраев — как раньше."""
    log = log or logger
    getter = session.get if session is not None else requests.get
    try:
        resp = getter(url, params=params, timeout=timeout, headers=headers)
        resp.raise_for_status()
        return resp.text
    except Exception as exc:
        log.warning("%s: GET %s не удался: %s", label, url, exc)
        return None

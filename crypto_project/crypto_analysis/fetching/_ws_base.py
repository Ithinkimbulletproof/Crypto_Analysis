"""
Общий каркас долгоживущих WebSocket-коллекторов.

Все WS-коллекторы (ликвидации Bybit и Binance, сделки, стакан) устроены
одинаково: подписка на публичный поток, разбор сообщений в память, отдельный
поток периодического сохранения в БД и переподключение с экспоненциальным
backoff. Здесь собрана общая часть, наследники описывают только адрес потока,
подписку, разбор сообщения и запись накопленного в БД.

Поверх каркаса живёт :class:`BufferedWSCollector` — надстройка для потоков,
которые копят разобранные строки в памяти и пишут их пачкой (ликвидации Bybit
и Binance). Буфер, порог пачки, запись под локом и финальный сброс были
скопированы в обоих коллекторах слово в слово.

Важная деталь реализации: переподключение выполняется в цикле внутри
``start()``, а НЕ из коллбэка ``on_close``. Вызов ``run_forever()`` из
``on_close`` открывал бы новый цикл вложенно в кадр предыдущего — стек не
разматывается, и после нескольких десятков разрывов процесс падает с
RecursionError, теряя real-time данные, которые нельзя добрать задним числом.
"""

import json
import logging
import threading
import time

import websocket

from crypto_analysis.fetching._db import bulk_save_with_fallback

BYBIT_WS_PUBLIC = "wss://stream.bybit.com/v5/public/linear"

RECONNECT_DELAY_INITIAL = 5
RECONNECT_DELAY_MAX = 120
PING_INTERVAL_SEC = 20
PING_TIMEOUT_SEC = 10


class BaseWSCollector:
    """
    Базовый класс WS-коллектора с авто-реконнектом и фоновым flush'ем.

    Наследник обязан задать ``ws_url`` и реализовать ``handle_message``;
    остальные хуки опциональны.
    """

    ws_url: str = ""
    #: логгер конкретного коллектора (у каждого свой файл в settings.LOGGING)
    log: logging.Logger = logging.getLogger("ws_collector")
    #: человекочитаемое имя для логов
    name: str = "WSCollector"

    def __init__(self, flush_interval_sec: float):
        self.flush_interval_sec = flush_interval_sec
        self._lock = threading.Lock()
        self._running = False
        self._ws: websocket.WebSocketApp | None = None
        self._worker_thread: threading.Thread | None = None
        self._reconnect_delay = RECONNECT_DELAY_INITIAL

    # ------------------------------------------------------- хуки наследника
    def subscribe_payload(self) -> dict | None:
        """Сообщение подписки; None — поток не требует подписки (Binance)."""
        return None

    def on_connected(self) -> None:
        """Вызывается после успешного открытия сокета (по умолчанию — лог)."""
        self.log.info("%s: WS подключён.", self.name)

    def handle_message(self, msg: dict) -> None:
        """Разбор одного распарсенного сообщения потока."""
        raise NotImplementedError

    def flush(self, final: bool = False) -> None:
        """
        Сохранить накопленное в БД.

        Вызывается из фонового потока по таймеру и один раз из ``stop()``
        с ``final=True`` (там наследник дописывает ещё не закрытые агрегаты).
        """

    def log_stats(self) -> None:
        """Итоговый лог при остановке."""
        self.log.info("%s остановлен.", self.name)

    # ------------------------------------------------------------ коллбэки ws
    def _on_open(self, ws):
        self._reconnect_delay = RECONNECT_DELAY_INITIAL
        payload = self.subscribe_payload()
        if payload is not None:
            ws.send(json.dumps(payload))
        self.on_connected()

    def _on_message(self, ws, raw_msg):
        try:
            msg = json.loads(raw_msg)
        except json.JSONDecodeError:
            return
        self.handle_message(msg)

    def _on_error(self, ws, error):
        self.log.warning("%s: ошибка WS: %s", self.name, error)

    def _on_close(self, ws, close_status_code, close_msg):
        # Переподключение делает цикл в start(): здесь только фиксируем факт.
        self.log.info("%s: WS закрыт (code=%s).", self.name, close_status_code)

    # --------------------------------------------------------------- runtime
    def _connect(self) -> None:
        self._ws = websocket.WebSocketApp(
            self.ws_url,
            on_open=self._on_open,
            on_message=self._on_message,
            on_error=self._on_error,
            on_close=self._on_close,
        )
        self._ws.run_forever(ping_interval=PING_INTERVAL_SEC, ping_timeout=PING_TIMEOUT_SEC)

    def _worker_loop(self) -> None:
        while self._running:
            time.sleep(self.flush_interval_sec)
            if not self._running:
                break
            try:
                self.flush()
            except Exception:
                self.log.exception("%s: ошибка периодического flush", self.name)

    def start(self) -> None:
        """Блокирующий запуск: фоновый flush + цикл подключений с backoff."""
        self._running = True
        self._worker_thread = threading.Thread(
            target=self._worker_loop, daemon=True, name=f"{self.name}-flush"
        )
        self._worker_thread.start()

        while self._running:
            try:
                self._connect()
            except Exception:
                self.log.exception("%s: run_forever упал", self.name)
            if not self._running:
                break
            self.log.info("%s: переподключение через %d с…", self.name, int(self._reconnect_delay))
            time.sleep(self._reconnect_delay)
            self._reconnect_delay = min(self._reconnect_delay * 2, RECONNECT_DELAY_MAX)

    def stop(self) -> None:
        """Остановить приём, дописать остатки в БД и залогировать статистику."""
        self._running = False
        if self._ws:
            try:
                self._ws.close()
            except Exception:
                self.log.debug("%s: закрытие сокета упало", self.name, exc_info=True)
        try:
            self.flush(final=True)
        except Exception:
            self.log.exception("%s: финальный flush упал", self.name)
        self.log_stats()


class BufferedWSCollector(BaseWSCollector):
    """
    WS-коллектор, копящий разобранные строки и пишущий их пачкой.

    Наследник разбирает сообщение и складывает готовый словарь полей модели
    через :meth:`buffer_row` (под ``self._lock``); всё остальное — порог
    пачки, запись, финальный сброс из ``stop()`` — здесь.

    Запись идёт через общий :func:`_db.bulk_save_with_fallback` с построчным
    fallback'ом: real-time ликвидации нельзя перезапросить, поэтому упавшая
    пачка не должна уносить с собой все строки разом.
    """

    #: метка пачки в логах и в сообщениях о потерях
    batch_label: str = ""

    def __init__(self, flush_interval_sec: float, batch_size: int):
        super().__init__(flush_interval_sec=flush_interval_sec)
        self.batch_size = batch_size
        self._buffer: list[dict] = []

    # ------------------------------------------------------- хуки наследника
    def get_model(self):
        """Django-модель, в которую пишется буфер (ленивый импорт в наследнике)."""
        raise NotImplementedError

    def on_flushed(self, saved: int, total: int) -> None:
        """Вызывается после записи пачки: статистика и лог наследника."""

    # ------------------------------------------------------------ буферизация
    def buffer_row(self, row: dict) -> None:
        """Добавить строку в буфер; вызывать под ``self._lock``."""
        self._buffer.append(row)

    def flush_if_full(self) -> None:
        """Сбросить буфер, если он дорос до ``batch_size``; вызывать под ``_lock``.

        Отдельно от :meth:`buffer_row` намеренно: Bybit присылает пачку
        ликвидаций одним сообщением и проверяет порог один раз на сообщение,
        Binance — по одной строке; момент проверки у коллекторов остаётся
        свой, а вся запись — общая.
        """
        if len(self._buffer) >= self.batch_size:
            self._flush_locked()

    def _flush_locked(self) -> None:
        """Пакетная вставка в Django ORM (вызывается под ``_lock``)."""
        if not self._buffer:
            return
        model = self.get_model()
        objs = [model(**row) for row in self._buffer]
        self._buffer.clear()
        saved = bulk_save_with_fallback(
            model,
            objs,
            log=self.log,
            label=self.batch_label or model.__name__,
            ignore_conflicts=False,
            per_object_fallback=True,
        )
        self.on_flushed(saved, len(objs))

    def flush(self, final: bool = False) -> None:
        with self._lock:
            self._flush_locked()

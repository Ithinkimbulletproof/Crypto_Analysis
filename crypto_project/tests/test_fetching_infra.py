"""
Общие слои коллекторов: `_ws_base`, `_http`, `_db`, `collector_runtime`.

До выделения этих модулей каждый коллектор нёс собственную копию обвязки,
и копии разошлись в опасных местах:

* **Реконнект WS** вызывался ИЗ коллбэка ``on_close`` — то есть новый
  ``run_forever`` открывался вложенно в кадр предыдущего. Стек не
  разматывался, и после нескольких десятков разрывов процесс падал с
  RecursionError, теряя real-time данные, которые нельзя добрать задним
  числом. Теперь реконнект — цикл внутри ``start()``.
* **429** обрабатывался по-разному: где-то пауза 60 с, где-то 10 с, где-то
  ретраев не было вовсе — отсюда необъяснимые дыры в истории.
* **Потери при записи** глушились голым ``except: pass``: систематическая
  ошибка выглядела как «сохранили 0 из 500» и никуда не попадала.
* **Цикл коллектора** был скопирован четырнадцать раз, и одна копия спала
  ПЕРЕД первой работой.
"""

from __future__ import annotations

import logging
import sys

import pytest

from crypto_analysis.fetching import _db, _http, _ws_base, collector_runtime

# ════════════════════════════════════════════════════════════════
# BaseWSCollector
# ════════════════════════════════════════════════════════════════


class _Collector(_ws_base.BaseWSCollector):
    ws_url = "wss://example.invalid/stream"
    name = "TestWS"
    log = logging.getLogger("test_ws")

    def __init__(self, stop_after: int = 3):
        super().__init__(flush_interval_sec=3600)
        self.stop_after = stop_after
        self.connect_calls = 0
        self.max_depth = 0
        self.flush_calls: list[bool] = []
        self.stats_calls = 0

    def _connect(self) -> None:  # без сети
        self.connect_calls += 1
        depth = len(_stack())
        self.max_depth = max(self.max_depth, depth)
        if self.connect_calls >= self.stop_after:
            self._running = False

    def handle_message(self, msg):  # pragma: no cover — не используется здесь
        pass

    def flush(self, final: bool = False) -> None:
        self.flush_calls.append(final)

    def log_stats(self) -> None:
        self.stats_calls += 1


def _stack():
    frames = []
    f = sys._getframe()
    while f is not None:
        frames.append(f)
        f = f.f_back
    return frames


@pytest.fixture
def no_sleep(monkeypatch):
    slept: list[float] = []
    monkeypatch.setattr(_ws_base.time, "sleep", lambda s: slept.append(s))
    return slept


class TestReconnectIsIterativeNotRecursive:
    def test_stack_does_not_grow_across_reconnects(self, no_sleep, monkeypatch):
        """Тридцать реконнектов при лимите рекурсии 200 — без RecursionError."""
        monkeypatch.setattr(_ws_base.threading, "Thread", lambda *a, **kw: _DummyThread())
        collector = _Collector(stop_after=30)

        old_limit = sys.getrecursionlimit()
        sys.setrecursionlimit(200)
        try:
            collector.start()
        finally:
            sys.setrecursionlimit(old_limit)

        assert collector.connect_calls == 30
        assert collector.max_depth < 60, (
            f"глубина стека выросла до {collector.max_depth} — реконнект снова "
            "вызывается из on_close вложенно в предыдущий run_forever"
        )

    def test_backoff_doubles_up_to_max(self, no_sleep, monkeypatch):
        monkeypatch.setattr(_ws_base.threading, "Thread", lambda *a, **kw: _DummyThread())
        collector = _Collector(stop_after=12)
        collector.start()

        assert no_sleep[0] == _ws_base.RECONNECT_DELAY_INITIAL
        assert no_sleep[1] == _ws_base.RECONNECT_DELAY_INITIAL * 2
        assert max(no_sleep) <= _ws_base.RECONNECT_DELAY_MAX
        assert no_sleep[-1] == _ws_base.RECONNECT_DELAY_MAX

    def test_on_close_only_logs(self):
        """Коллбэк закрытия НЕ инициирует подключение."""
        collector = _Collector()
        collector._on_close(None, 1006, "abnormal")
        assert collector.connect_calls == 0

    def test_on_open_resets_backoff(self):
        collector = _Collector()
        collector._reconnect_delay = _ws_base.RECONNECT_DELAY_MAX
        collector._on_open(_DummyWs())
        assert collector._reconnect_delay == _ws_base.RECONNECT_DELAY_INITIAL


class _DummyThread:
    def start(self):
        pass

    def join(self, timeout=None):
        pass

    def is_alive(self):
        return False


class _DummyWs:
    def __init__(self, raise_on_close: Exception | None = None):
        self.sent: list[str] = []
        self.closed = False
        self.raise_on_close = raise_on_close

    def send(self, payload):
        self.sent.append(payload)

    def close(self):
        if self.raise_on_close:
            raise self.raise_on_close
        self.closed = True


class TestStop:
    def test_final_flush_called_once_and_stats_logged(self):
        collector = _Collector()
        collector._ws = _DummyWs()
        collector.stop()

        assert collector.flush_calls == [True]
        assert collector.stats_calls == 1
        assert collector._running is False

    def test_works_without_socket(self):
        collector = _Collector()
        collector._ws = None
        collector.stop()
        assert collector.flush_calls == [True]
        assert collector.stats_calls == 1

    def test_flush_exception_does_not_propagate(self):
        class _Boom(_Collector):
            def flush(self, final: bool = False) -> None:
                raise RuntimeError("БД недоступна")

        collector = _Boom()
        collector._ws = _DummyWs()
        collector.stop()  # не должно бросать
        assert collector.stats_calls == 1

    def test_socket_close_exception_does_not_stop_flush(self):
        collector = _Collector()
        collector._ws = _DummyWs(raise_on_close=OSError("socket already gone"))
        collector.stop()
        assert collector.flush_calls == [True]


class TestSubscription:
    def test_payload_is_sent_when_defined(self):
        class _WithSub(_Collector):
            def subscribe_payload(self):
                return {"op": "subscribe", "args": ["x"]}

        ws = _DummyWs()
        _WithSub()._on_open(ws)
        assert ws.sent and "subscribe" in ws.sent[0]

    def test_no_payload_means_no_send(self):
        ws = _DummyWs()
        _Collector()._on_open(ws)
        assert ws.sent == []

    def test_malformed_json_is_ignored(self):
        handled = []

        class _Recorder(_Collector):
            def handle_message(self, msg):
                handled.append(msg)

        c = _Recorder()
        c._on_message(None, "не json")
        assert handled == []
        c._on_message(None, '{"a": 1}')
        assert handled == [{"a": 1}]


# ════════════════════════════════════════════════════════════════
# _http.get_json
# ════════════════════════════════════════════════════════════════


class _Resp:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload if payload is not None else {}
        self.text = text

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests

            raise requests.exceptions.HTTPError(f"status {self.status_code}")


@pytest.fixture
def http_env(monkeypatch):
    """Подменяет requests.get и time.sleep; возвращает журналы вызовов."""
    calls = {"get": 0, "sleeps": []}
    monkeypatch.setattr(_http.time, "sleep", lambda s: calls["sleeps"].append(s))
    return calls


class TestGetJson:
    def test_success_returns_payload(self, http_env, monkeypatch):
        monkeypatch.setattr(_http.requests, "get", lambda *a, **kw: _Resp(200, {"ok": True}))
        assert _http.get_json("https://x.invalid") == {"ok": True}
        assert http_env["sleeps"] == []

    def test_429_sleeps_and_retries(self, http_env, monkeypatch):
        responses = [_Resp(429), _Resp(429), _Resp(200, {"ok": 1})]

        def fake_get(*a, **kw):
            http_env["get"] += 1
            return responses.pop(0)

        monkeypatch.setattr(_http.requests, "get", fake_get)

        got = _http.get_json("https://x.invalid", rate_limit_backoff=7, max_retries=3)
        assert got == {"ok": 1}
        assert http_env["get"] == 3
        assert http_env["sleeps"] == [7 * 1, 7 * 2], (
            "backoff обязан расти с номером попытки: rate_limit_backoff × attempt"
        )

    def test_network_error_is_retried_then_none(self, http_env, monkeypatch, caplog):
        import requests

        def boom(*a, **kw):
            http_env["get"] += 1
            raise requests.exceptions.ConnectionError("reset")

        monkeypatch.setattr(_http.requests, "get", boom)

        with caplog.at_level(logging.ERROR):
            got = _http.get_json("https://x.invalid", max_retries=3)

        assert got is None
        assert http_env["get"] == 3
        assert any("исчерпаны" in r.message for r in caplog.records)

    def test_status_handler_sentinel_retries(self, http_env, monkeypatch):
        """GitHub 202: «статистика считается», подожди и спроси снова."""
        responses = [_Resp(202), _Resp(200, {"weeks": []})]
        monkeypatch.setattr(_http.requests, "get", lambda *a, **kw: responses.pop(0))

        seen = []

        def on_202(resp):
            seen.append(resp.status_code)
            return _http.RETRY

        got = _http.get_json(
            "https://x.invalid",
            max_retries=3,
            status_handlers={202: on_202},
        )
        assert got == {"weeks": []}
        assert seen == [202]

    def test_status_handler_plain_value_returns_immediately(self, http_env, monkeypatch):
        """CoinMetrics 403 → {'_forbidden': True} без ретраев."""
        calls = {"n": 0}

        def fake_get(*a, **kw):
            calls["n"] += 1
            return _Resp(403)

        monkeypatch.setattr(_http.requests, "get", fake_get)

        got = _http.get_json(
            "https://x.invalid",
            max_retries=3,
            status_handlers={403: lambda resp: {"_forbidden": True}},
        )
        assert got == {"_forbidden": True}
        assert calls["n"] == 1

    def test_status_handler_none_is_returned(self, http_env, monkeypatch):
        monkeypatch.setattr(_http.requests, "get", lambda *a, **kw: _Resp(404))
        got = _http.get_json(
            "https://x.invalid",
            status_handlers={404: lambda resp: None},
        )
        assert got is None

    def test_uses_session_when_given(self, http_env):
        class _Session:
            def __init__(self):
                self.calls = 0

            def get(self, *a, **kw):
                self.calls += 1
                return _Resp(200, {"via": "session"})

        session = _Session()
        assert _http.get_json("https://x.invalid", session=session) == {"via": "session"}
        assert session.calls == 1

    def test_single_backoff_policy(self):
        """Константы политики — одни на всех коллекторов."""
        assert _http.DEFAULT_RATE_LIMIT_BACKOFF_SEC > 0
        assert _http.DEFAULT_MAX_RETRIES >= 2


class TestGetText:
    def test_returns_text(self, monkeypatch):
        monkeypatch.setattr(_http.requests, "get", lambda *a, **kw: _Resp(200, text="<html/>"))
        assert _http.get_text("https://x.invalid") == "<html/>"

    def test_failure_returns_none(self, monkeypatch):
        def boom(*a, **kw):
            raise OSError("dns")

        monkeypatch.setattr(_http.requests, "get", boom)
        assert _http.get_text("https://x.invalid") is None


# ════════════════════════════════════════════════════════════════
# collector_runtime
# ════════════════════════════════════════════════════════════════


class _LoopDone(BaseException):
    """Прерывает бесконечный цикл коллектора в тесте.

    Наследуется от BaseException намеренно: `run_collector_loop` ловит
    `Exception`, чтобы падение шага не останавливало сбор данных, — обычное
    исключение он бы проглотил, и тест завис бы.
    """


class TestRunCollectorLoop:
    def test_warmup_runs_once_and_step_repeats(self, monkeypatch):
        warmups = {"n": 0}
        steps = {"n": 0}

        def warmup():
            warmups["n"] += 1

        def step():
            steps["n"] += 1
            if steps["n"] >= 4:
                raise _LoopDone

        monkeypatch.setattr(collector_runtime, "sleep_with_jitter", lambda *a, **kw: None)

        with pytest.raises(_LoopDone):
            collector_runtime.run_collector_loop(step, interval_sec=1.0, name="test", warmup=warmup)

        assert warmups["n"] == 1
        assert steps["n"] == 4

    def test_step_exception_does_not_stop_loop(self, monkeypatch):
        steps = {"n": 0}

        def step():
            steps["n"] += 1
            if steps["n"] < 3:
                raise RuntimeError("внешний API отвалился")
            if steps["n"] >= 5:
                raise _LoopDone

        monkeypatch.setattr(collector_runtime, "sleep_with_jitter", lambda *a, **kw: None)
        with pytest.raises(_LoopDone):
            collector_runtime.run_collector_loop(step, interval_sec=1.0, name="test")

        assert steps["n"] == 5, "исключение шага остановило цикл коллектора"

    def test_warmup_failure_does_not_stop_loop(self, monkeypatch):
        steps = {"n": 0}

        def warmup():
            raise RuntimeError("backfill упал")

        def step():
            steps["n"] += 1
            raise _LoopDone

        monkeypatch.setattr(collector_runtime, "sleep_with_jitter", lambda *a, **kw: None)
        with pytest.raises(_LoopDone):
            collector_runtime.run_collector_loop(step, interval_sec=1.0, name="test", warmup=warmup)
        assert steps["n"] == 1

    def test_first_step_runs_before_first_sleep(self, monkeypatch):
        """Одна из четырнадцати копий цикла спала ПЕРЕД первой работой."""
        order = []
        monkeypatch.setattr(
            collector_runtime, "sleep_with_jitter", lambda *a, **kw: order.append("sleep")
        )

        def step():
            order.append("step")
            if order.count("step") >= 2:
                raise _LoopDone

        with pytest.raises(_LoopDone):
            collector_runtime.run_collector_loop(step, interval_sec=1.0, name="test")

        assert order[0] == "step"


class TestSleepWithJitter:
    def test_jitter_within_ten_percent(self, monkeypatch):
        slept = []
        monkeypatch.setattr(collector_runtime.time, "sleep", lambda s: slept.append(s))

        for _ in range(200):
            collector_runtime.sleep_with_jitter(100.0)

        assert min(slept) >= 100.0 * (1 - collector_runtime.DEFAULT_JITTER) - 1e-9
        assert max(slept) <= 100.0 * (1 + collector_runtime.DEFAULT_JITTER) + 1e-9
        assert len(set(slept)) > 1, "джиттера нет — коллекторы останутся синхронными"

    def test_zero_jitter_is_exact(self, monkeypatch):
        slept = []
        monkeypatch.setattr(collector_runtime.time, "sleep", lambda s: slept.append(s))
        collector_runtime.sleep_with_jitter(42.0, jitter=0.0)
        assert slept == [42.0]

    def test_never_sleeps_negative(self, monkeypatch):
        slept = []
        monkeypatch.setattr(collector_runtime.time, "sleep", lambda s: slept.append(s))
        collector_runtime.sleep_with_jitter(-5.0, jitter=0.0)
        assert slept == [0.0]


# ════════════════════════════════════════════════════════════════
# _db.bulk_save_with_fallback
# ════════════════════════════════════════════════════════════════


class _Obj:
    def __init__(self, ok=True):
        self.ok = ok
        self.saved = False

    def save(self):
        if not self.ok:
            raise ValueError("плохая строка")
        self.saved = True


class _Manager:
    def __init__(self, fail: bool):
        self.fail = fail
        self.calls = 0

    def bulk_create(self, objs, ignore_conflicts=True, batch_size=None):
        self.calls += 1
        if self.fail:
            raise RuntimeError("deadlock")
        return objs


class _Model:
    __name__ = "FakeModel"

    def __init__(self, fail: bool):
        self.objects = _Manager(fail)


@pytest.fixture(autouse=True)
def _no_db_connections(monkeypatch):
    import django.db

    monkeypatch.setattr(django.db, "close_old_connections", lambda: None)


class TestBulkSaveWithFallback:
    def test_empty_list_is_noop(self):
        model = _Model(fail=False)
        assert _db.bulk_save_with_fallback(model, []) == 0
        assert model.objects.calls == 0

    def test_happy_path(self):
        model = _Model(fail=False)
        objs = [_Obj() for _ in range(5)]
        assert _db.bulk_save_with_fallback(model, objs) == 5

    def test_failure_without_fallback_reports_loss(self, caplog):
        model = _Model(fail=True)
        objs = [_Obj() for _ in range(5)]
        with caplog.at_level(logging.WARNING):
            saved = _db.bulk_save_with_fallback(model, objs, per_object_fallback=False)
        assert saved == 0
        assert any("потеряно" in r.message for r in caplog.records)

    def test_fallback_saves_row_by_row(self, caplog):
        model = _Model(fail=True)
        objs = [_Obj(ok=True), _Obj(ok=False), _Obj(ok=True)]
        with caplog.at_level(logging.WARNING):
            saved = _db.bulk_save_with_fallback(model, objs, per_object_fallback=True)

        assert saved == 2
        assert [o.saved for o in objs] == [True, False, True]
        assert any("потеряно" in r.message for r in caplog.records), (
            "потери снова глушатся: раньше здесь стоял голый except: pass"
        )

    def test_fallback_full_success_is_not_reported_as_loss(self, caplog):
        model = _Model(fail=True)
        objs = [_Obj(), _Obj()]
        with caplog.at_level(logging.WARNING):
            saved = _db.bulk_save_with_fallback(model, objs, per_object_fallback=True)
        assert saved == 2
        assert not any("потеряно" in r.message for r in caplog.records)

    def test_single_batch_size(self):
        assert _db.DEFAULT_BATCH_SIZE == 2000

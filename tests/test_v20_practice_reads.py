"""V2.0.21 and V2.0.22: three more reads from the practice host, the log of quoted spreads, and the probe of the position book's history.

No network: every reply is made up by a fake transport. Nothing here reads `.env`, the data snapshot or the project's research folders.
"""

from __future__ import annotations

import importlib.util
import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from atlas.atlas_core.splits import LeakageError
from atlas.data.oanda import PRACTICE_HOST, AuthFailure, HttpResponse, NotFound, OandaClient, OandaError, ORDER_PATH_MARKERS, probe_earliest_book

ROOT = Path(__file__).resolve().parents[1]
UTC = timezone.utc
ACCOUNT = "101-004-7654321-001"


def _dt(*parts) -> datetime:
    return datetime(*parts, tzinfo=UTC)


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Fake:
    """A transport that answers from a function and remembers what it was asked."""

    def __init__(self, answer):
        self.answer = answer
        self.calls = []

    def send(self, method, url, headers, params, timeout):
        self.calls.append((method, url, dict(params)))
        status, body = self.answer(url, params)
        return HttpResponse(status, json.dumps(body).encode(), {})


def _client(answer, host: str = PRACTICE_HOST):
    fake = Fake(answer)
    return OandaClient("secret-token", host, transport=fake, sleep=lambda _s: None, rng=random.Random(0), max_attempts=2), fake


def _quote(bid: float, ask: float, tradeable: bool = True, when: str = "2026-12-10T07:00:01.250000000Z") -> dict:
    return {"prices": [{"instrument": "EUR_USD", "time": when, "tradeable": tradeable,
                        "bids": [{"price": f"{bid:.5f}", "liquidity": 1000000}, {"price": f"{bid - 0.00002:.5f}", "liquidity": 5000000}],
                        "asks": [{"price": f"{ask:.5f}", "liquidity": 1000000}, {"price": f"{ask + 0.00002:.5f}", "liquidity": 5000000}]}]}


# ----- the client ----------------------------------------------------------------


def test_the_three_reads_are_gets_to_the_practice_host_and_nothing_else():
    def answer(url, params):
        if url.endswith("/v3/accounts"):
            return 200, {"accounts": [{"id": ACCOUNT, "tags": []}]}
        if url.endswith(f"/v3/accounts/{ACCOUNT}/pricing"):
            return 200, _quote(1.05321, 1.05335)
        if url.endswith("/v3/instruments/EUR_USD/positionBook"):
            return (200, {"positionBook": {"instrument": "EUR_USD", "time": params["time"], "buckets": []}}) if params["time"] >= "2016-03-07" else (404, {"errorMessage": "no snapshot"})
        return 500, {}

    client, fake = _client(answer)
    assert client.get_accounts() == [ACCOUNT]
    assert client.get_pricing(ACCOUNT, ["EUR_USD"])["prices"][0]["instrument"] == "EUR_USD"
    assert client.get_position_book("EUR_USD", _dt(2017, 6, 1, 12))["positionBook"]["time"] == "2017-06-01T12:00:00Z"
    # A time OANDA has no snapshot for is an answer, not an error.
    assert client.get_position_book("EUR_USD", _dt(2011, 6, 1, 12)) is None
    assert [(method, url.replace(PRACTICE_HOST, ""), params) for method, url, params in fake.calls] == [
        ("GET", "/v3/accounts", {}), ("GET", f"/v3/accounts/{ACCOUNT}/pricing", {"instruments": "EUR_USD"}),
        ("GET", "/v3/instruments/EUR_USD/positionBook", {"time": "2017-06-01T12:00:00Z"}), ("GET", "/v3/instruments/EUR_USD/positionBook", {"time": "2011-06-01T12:00:00Z"})]
    assert not any(marker in url for _, url, _ in fake.calls for marker in ORDER_PATH_MARKERS)
    # A 404 is its own error, and still one of the client's.
    with pytest.raises(NotFound):
        client._request("GET", "/v3/instruments/EUR_USD/positionBook", {"time": "2010-01-06T12:00:00Z"})
    assert issubclass(NotFound, OandaError)

    before = len(fake.calls)
    # Nothing from 2024 on, and never "the latest": a position book is research data, and research reads nothing from those years.
    for when in (_dt(2024, 1, 1), _dt(2026, 12, 9, 12), datetime(2017, 6, 1, 12)):
        with pytest.raises(LeakageError):
            client.get_position_book("EUR_USD", when)
    with pytest.raises(OandaError):
        client.get_position_book("EUR_USD", None)
    with pytest.raises(OandaError):
        client.get_pricing("", ["EUR_USD"])
    # An order, trade or position path is refused before any request, as it always was.
    for path in (f"/v3/accounts/{ACCOUNT}/orders", f"/v3/accounts/{ACCOUNT}/positions", f"/v3/accounts/{ACCOUNT}/trades"):
        with pytest.raises(OandaError):
            client._request("GET", path)
    assert len(fake.calls) == before

    # Any other host is refused before a request is sent: a live trading host is never asked for these.
    for host in ("https://api-fxtrade.oanda.com", "https://example.com"):
        other, sent = _client(answer, host)
        for read in (other.get_accounts, lambda: other.get_pricing(ACCOUNT, ["EUR_USD"]), lambda: other.get_position_book("EUR_USD", _dt(2017, 6, 1, 12))):
            with pytest.raises(OandaError, match="practice host only"):
                read()
        assert sent.calls == []

    def refused(url, params):
        return 401, {}

    locked, _ = _client(refused)
    with pytest.raises(AuthFailure):
        locked.get_accounts()


# ----- the position book: how far back -------------------------------------------


def _history(start: datetime, holes=()):
    """A practice host whose position book begins at `start`, with no snapshot at weekends or on the days in `holes`."""
    def answer(url, params):
        assert url.endswith("/v3/instruments/EUR_USD/positionBook")
        when = datetime.strptime(params["time"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)
        if when >= start and when.weekday() < 5 and when.date() not in holes:
            return 200, {"positionBook": {"instrument": "EUR_USD", "time": params["time"], "price": "1.10000", "bucketWidth": "0.0005",
                                          "buckets": [{"price": "1.1000", "longCountPercent": "0.6", "shortCountPercent": "0.4"}]}}
        return 404, {"errorMessage": "The snapshot does not exist at the given time"}
    return answer


def test_the_probe_finds_the_first_day_of_the_history_and_asks_for_nothing_after_2023():
    floor, ceiling = _dt(2005, 1, 1), _dt(2023, 12, 29, 23, 59, 59)
    # The history begins on Monday 7 March 2016. Every Wednesday of 2018 and of 2020 is a day without a snapshot, as a holiday is.
    wednesdays = {_dt(year, 1, 1).date() + timedelta(days=offset) for year in (2018, 2020) for offset in range(366) if (_dt(year, 1, 1) + timedelta(days=offset)).weekday() == 2}
    client, fake = _client(_history(_dt(2016, 3, 7), holes=wednesdays))
    found = probe_earliest_book(client, "EUR_USD", floor, ceiling)
    assert found["earliest"] == _dt(2016, 3, 7, 12) and found["at_floor"] is False
    assert found["later"] == {year: True for year in range(2017, 2024)}
    asked = [moment for moment, _ in found["asked"]]
    assert len(asked) == len(set(asked)) == len(fake.calls) < 80 and min(asked) >= floor and max(asked) <= ceiling
    assert all(method == "GET" and url == f"{PRACTICE_HOST}/v3/instruments/EUR_USD/positionBook" and params["time"] < "2024" for method, url, params in fake.calls)
    # Only yes or no comes back: nothing a snapshot holds.
    assert all(isinstance(value, bool) for _, value in found["asked"]) and set(found) == {"earliest", "at_floor", "asked", "later"}

    # A history that already exists at the floor is reported as reaching it; one that never begins as nothing found.
    always, _ = _client(_history(_dt(2000, 1, 1)))
    reaching = probe_earliest_book(always, "EUR_USD", floor, ceiling)
    assert reaching["at_floor"] is True and reaching["earliest"] == _dt(2005, 1, 4, 12)
    never, sent = _client(_history(_dt(2030, 1, 1)))
    nothing = probe_earliest_book(never, "EUR_USD", floor, ceiling)
    assert nothing == {"earliest": None, "at_floor": False, "asked": nothing["asked"], "later": {}} and len(sent.calls) == 3
    # The ceiling may not lie after the research years.
    with pytest.raises(LeakageError):
        probe_earliest_book(always, "EUR_USD", floor, _dt(2024, 1, 3))

    # What is written down: times, yes or no, and the gate. The first period of the screen begins in January 2011.
    probe = _script("probe_position_book")
    body = probe.record(found, "EUR_USD", floor, ceiling, probe.GATE)
    assert body["gate_passed"] is False and body["earliest_snapshot_found"] == "2016-03-07T12:00:00+00:00" and "item ends here" in body["reading"]
    assert all(set(item) == {"time", "found"} for item in body["requests"]) and "bucket" not in json.dumps(body).lower() and "percent" not in json.dumps(body).lower()
    assert probe.record(reaching, "EUR_USD", floor, ceiling, probe.GATE)["gate_passed"] is True
    assert probe.record(nothing, "EUR_USD", floor, ceiling, probe.GATE)["gate_passed"] is False
    assert probe.GATE == _dt(2011, 1, 7, 23, 59, 59) and probe.FLOOR == floor


# ----- the log of quoted spreads -------------------------------------------------


class Clock:
    """A clock that only moves when something sleeps on it."""

    def __init__(self, start: datetime):
        self.at = start
        self.slept = []

    def now(self) -> datetime:
        return self.at

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.at += timedelta(seconds=seconds)


def test_a_line_of_the_log_is_a_spread_and_a_time_and_never_a_price():
    log = _script("log_quote_spreads")
    assert log.next_close(_dt(2026, 12, 10, 6, 59, 59)) == _dt(2026, 12, 10, 7) and log.next_close(_dt(2026, 12, 10, 7)) == _dt(2026, 12, 10, 8)
    assert log.next_close(_dt(2026, 12, 31, 23, 30)) == _dt(2027, 1, 1)
    close, asked = _dt(2026, 12, 10, 7), _dt(2026, 12, 10, 7, 0, 2)
    line = log.spread_record(_quote(1.05321, 1.05335), "EUR_USD", close, asked)
    assert line == {"hour_close_utc": "2026-12-10T07:00:00+00:00", "asked_utc": "2026-12-10T07:00:02+00:00", "instrument": "EUR_USD",
                    "quote_time": "2026-12-10T07:00:01.250000000Z", "tradeable": True, "spread_pips": 1.4}
    # The best bid and the best ask, wherever they stand in the reply; and nothing of either is kept.
    shuffled = _quote(1.05321, 1.05335)
    shuffled["prices"][0]["bids"].reverse()
    shuffled["prices"][0]["asks"].reverse()
    assert log.spread_record(shuffled, "EUR_USD", close, asked) == line
    assert "1.05" not in json.dumps(line) and not any(name in line for name in ("bid", "ask", "price", "bids", "asks", "account"))
    assert log.spread_record(_quote(1.05321, 1.05335, tradeable=False), "EUR_USD", close, asked)["tradeable"] is False
    for broken in ({}, {"prices": []}, {"prices": [{"instrument": "GBP_USD", "bids": [{"price": "1.2"}], "asks": [{"price": "1.3"}]}]},
                   {"prices": [{"instrument": "EUR_USD", "bids": [], "asks": []}]}, {"prices": [{"instrument": "EUR_USD", "bids": [{"price": "x"}], "asks": [{"price": "1.1"}]}]}):
        assert log.spread_record(broken, "EUR_USD", close, asked) == {"hour_close_utc": "2026-12-10T07:00:00+00:00", "asked_utc": "2026-12-10T07:00:02+00:00", "instrument": "EUR_USD",
                                                                      "error": "the reply held no bid and ask"}

    # The account is the one named, or the only one the token reads; more than one has to be named.
    one, sent = _client(lambda url, params: (200, {"accounts": [{"id": ACCOUNT}]}))
    assert log.account_of(one) == ACCOUNT and log.account_of(one, "named") == "named" and len(sent.calls) == 1
    two, _ = _client(lambda url, params: (200, {"accounts": [{"id": ACCOUNT}, {"id": "101-004-7654321-002"}]}))
    with pytest.raises(OandaError, match="name one"):
        log.account_of(two)
    # Written before a quote was logged: what is compared and where the lines are.
    assert log.WINDOW_HOURS == tuple(range(6, 21)) and (log.STANDS_WITHIN_PIPS, log.DECISION_AT_PIPS, log.WEEKS, log.DELAY_SECONDS) == (0.2, 1.0, 4, 2.0)


def test_the_logger_asks_once_an_hour_survives_an_error_and_stops_by_itself(tmp_path):
    log = _script("log_quote_spreads")
    state = {"calls": 0}

    def answer(url, params):
        assert url == f"{PRACTICE_HOST}/v3/accounts/{ACCOUNT}/pricing" and params == {"instruments": "EUR_USD"}
        state["calls"] += 1
        if state["calls"] in (2, 3):                      # the second hour: the host is down, twice, which is all this client tries
            return 503, {}
        return 200, _quote(1.05321, 1.05321 + 0.0001 * (1.0 + 0.1 * state["calls"]))

    client, fake = _client(answer)
    clock = Clock(_dt(2026, 12, 10, 6, 59, 50))
    said = []
    out = tmp_path / "quotes"
    done = log.run(client, ACCOUNT, out, now=clock.now, sleep=clock.sleep, say=said.append, max_lines=3)
    assert done == {"stopped": "max_lines", "written": 3}
    lines = log.read_log(out / log.LOG_NAME)
    assert [line["hour_close_utc"] for line in lines] == ["2026-12-10T07:00:00+00:00", "2026-12-10T08:00:00+00:00", "2026-12-10T09:00:00+00:00"]
    # Each was asked two seconds after its hour closed, never before it.
    assert [line["asked_utc"] for line in lines] == ["2026-12-10T07:00:02+00:00", "2026-12-10T08:00:02+00:00", "2026-12-10T09:00:02+00:00"]
    assert lines[0]["spread_pips"] == 1.1 and lines[2]["spread_pips"] == 1.4 and lines[1] == {"hour_close_utc": "2026-12-10T08:00:00+00:00", "asked_utc": "2026-12-10T08:00:02+00:00",
                                                                                              "instrument": "EUR_USD", "error": "OANDA request failed with status 503"}
    text = (out / log.LOG_NAME).read_text(encoding="utf-8")
    assert "1.05" not in text and ACCOUNT not in text and "secret-token" not in text and not any(ACCOUNT in line or "secret-token" in line for line in said)
    assert all(method == "GET" for method, _, _ in fake.calls) and max(clock.slept) <= 20.0          # it wakes often enough to see the stop file

    # The stop file ends it before it asks again; without it, it goes on from where it was and adds to the same file.
    (out / log.STOP_FILE).write_text("", encoding="utf-8")
    before = len(fake.calls)
    assert log.run(client, ACCOUNT, out, now=clock.now, sleep=clock.sleep, say=said.append, max_lines=3) == {"stopped": "stop_file", "written": 0} and len(fake.calls) == before
    (out / log.STOP_FILE).unlink()
    assert log.run(client, ACCOUNT, out, now=clock.now, sleep=clock.sleep, say=said.append, max_lines=1) == {"stopped": "max_lines", "written": 1}
    assert len(log.read_log(out / log.LOG_NAME)) == 4

    # Four weeks after the first line it is done. The close exactly four weeks on is the last one logged; then it writes the stop
    # file itself, so that nothing starts it again, and asks for nothing more.
    clock.at = _dt(2027, 1, 7, 6, 30)
    before = len(fake.calls)
    assert log.run(client, ACCOUNT, out, now=clock.now, sleep=clock.sleep, say=said.append) == {"stopped": "finished", "written": 1}
    assert log.read_log(out / log.LOG_NAME)[-1]["hour_close_utc"] == "2027-01-07T07:00:00+00:00" and len(fake.calls) == before + 1
    assert (out / log.STOP_FILE).exists() and "4 weeks logged" in (out / log.STOP_FILE).read_text(encoding="utf-8")
    assert log.run(client, ACCOUNT, out, now=clock.now, sleep=clock.sleep, say=said.append) == {"stopped": "stop_file", "written": 0} and len(fake.calls) == before + 1

    # A token the practice host refuses is not retried hour after hour.
    locked, _ = _client(lambda url, params: (401, {}))
    other = Clock(_dt(2026, 12, 10, 6, 59, 59))
    with pytest.raises(AuthFailure):
        log.run(locked, ACCOUNT, tmp_path / "locked", now=other.now, sleep=other.sleep, say=said.append, max_lines=1)
    assert not (tmp_path / "locked" / log.LOG_NAME).exists()


def _logged(path: Path, spread: float, days: int, start: datetime = None) -> None:
    """A log of `days` whole days from a Monday: one line an hour."""
    start = start or _dt(2026, 12, 14)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for hour in range(24 * days):
            close = start + timedelta(hours=hour)
            handle.write(json.dumps({"hour_close_utc": close.isoformat(), "asked_utc": (close + timedelta(seconds=2)).isoformat(), "instrument": "EUR_USD",
                                     "quote_time": "x", "tradeable": True, "spread_pips": spread}) + "\n")


def test_the_report_reads_the_log_against_the_candles_by_the_rule_written_beforehand(tmp_path):
    log = _script("log_quote_spreads")
    audit = tmp_path / "cost_audit_v20.json"
    audit.write_text(json.dumps({"spread": {"EUR_USD": {"by_utc_hour": {f"{hour:02d}": {"bars": 1000, "median": 1.4, "mean": 3.0 if hour >= 21 else 1.4, "p90": 1.8} for hour in range(24)}}}}), encoding="utf-8")
    readings = {}
    for name, spread in (("stands", 1.5), ("decision", 0.3), ("cheaper", 0.9), ("dearer", 1.9)):
        out = tmp_path / name
        _logged(out / log.LOG_NAME, spread, days=14)
        readings[name] = log.report(out, audit)
    stands = readings["stands"]
    # Fourteen days from a Monday: ten weekdays, fifteen closes each from 06:00 to 20:00. Weekend lines are not compared.
    assert stands["lines"] == 24 * 14 and stands["weekday_tradeable_quotes"] == 24 * 10 and stands["comparison"]["quotes"] == 15 * 10
    assert stands["comparison"]["logged_mean_pips"] == 1.5 and stands["comparison"]["candles_mean_pips_same_hours"] == 1.4 and stands["comparison"]["logged_less_candles_pips"] == 0.1
    assert "stands" in stands["comparison"]["reading"] and "cost decision for the owner" in readings["decision"]["comparison"]["reading"]
    assert "less than a pip" in readings["cheaper"]["comparison"]["reading"] and "Dearer" in readings["dearer"]["comparison"]["reading"]
    assert readings["decision"]["comparison"]["logged_less_candles_pips"] == -1.1 and readings["dearer"]["comparison"]["logged_less_candles_pips"] == 0.5
    assert stands["by_utc_hour"]["07"] == {"quotes": 10, "mean": 1.5, "median": 1.5, "candles_mean": 1.4, "candles_median": 1.4} and stands["by_utc_hour"]["22"]["candles_mean"] == 3.0
    assert stands["first_close_utc"] == "2026-12-14T00:00:00+00:00" and "only that account can show" in stands["note"]

    # A few days are too few to read. Errors and quotes that could not be traded on are counted and left out.
    few = tmp_path / "few"
    _logged(few / log.LOG_NAME, 0.3, days=3)
    with (few / log.LOG_NAME).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"hour_close_utc": "2026-12-17T07:00:00+00:00", "asked_utc": "x", "instrument": "EUR_USD", "error": "OANDA request failed with status 503"}) + "\n")
        handle.write(json.dumps({"hour_close_utc": "2026-12-17T08:00:00+00:00", "asked_utc": "x", "instrument": "EUR_USD", "quote_time": "x", "tradeable": False, "spread_pips": 9.0}) + "\n")
    short = log.report(few, audit)
    assert "Too few quotes" in short["comparison"]["reading"] and short["comparison"]["quotes"] == 45 and short["errors"] == 1 and short["not_tradeable"] == 1
    # No log and no audit: nothing to say, and no error.
    empty = log.report(tmp_path / "nothing", tmp_path / "no_audit.json")
    assert empty["lines"] == 0 and empty["comparison"]["quotes"] == 0 and "not found" in empty["candles"]

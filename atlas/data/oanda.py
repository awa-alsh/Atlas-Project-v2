"""Read-only OANDA v20 candle client.

The documented account-scoped route and the instrument route share query
parameters. This client calls GET /v3/instruments/{instrument}/candles, which
is the route named by the V1.1 specification and still present in the v20
OpenAPI. It has no order method. Count is never combined with both from and to.

Three more reads, each from the practice host and no other (spec V2.0.21 and
V2.0.22, owner approval of 9 December 2026): the ids of the accounts a token
can read, an account's current quote, and whether a position book snapshot
exists for a time in the research years. None of them sends anything but a
GET, and a path with an order, position or trade segment is still refused
before any request.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass
from urllib.parse import urlencode

from atlas.secrets import redact

PRACTICE_HOST = "https://api-fxpractice.oanda.com"
MAX_CANDLES = 5000
ORDER_PATH_MARKERS = ("/orders", "/positions", "/trades")


class OandaError(RuntimeError):
    pass


class AuthFailure(OandaError):
    pass


class PaginationStall(OandaError):
    pass


class NotFound(OandaError):
    """OANDA answered 404: what was asked for does not exist."""


@dataclass
class HttpResponse:
    status: int
    body: bytes
    headers: dict


class RequestsTransport:
    def __init__(self, session=None):
        import requests

        self.session = session or requests.Session()

    def send(self, method, url, headers, params, timeout):
        response = self.session.request(method, url, headers=headers, params=params, timeout=timeout)
        return HttpResponse(response.status_code, response.content, {k: v for k, v in response.headers.items()})


class OandaClient:
    def __init__(self, token: str, host: str = PRACTICE_HOST, transport=None, sleep=time.sleep, rng=None, max_attempts: int = 6):
        if not token or not str(token).strip():
            raise AuthFailure("OANDA token is missing")
        self._token = str(token).strip()
        self.host = host.rstrip("/")
        self.transport = transport or RequestsTransport()
        self.sleep = sleep
        self.rng = rng or random.Random(0)
        self.max_attempts = max_attempts

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self._token}", "Accept-Datetime-Format": "RFC3339"}

    def _request(self, method: str, path: str, params: dict | None = None) -> dict:
        if any(marker in path for marker in ORDER_PATH_MARKERS):
            raise OandaError("order, position and trade endpoints are not implemented")
        url = self.host + path
        delay = 0.5
        last_status = None
        for attempt in range(self.max_attempts):
            try:
                response = self.transport.send(method, url, self._headers(), params or {}, (5, 30))
            except (TimeoutError, ConnectionError, OSError):
                if attempt + 1 == self.max_attempts:
                    raise OandaError("OANDA request failed after retries") from None
                self.sleep(delay + self.rng.random() * 0.25)
                delay = min(60.0, delay * 2)
                continue
            last_status = response.status
            if response.status in (401, 403):
                raise AuthFailure(f"OANDA authentication failed with status {response.status}")
            if response.status == 429 or response.status >= 500:
                if attempt + 1 == self.max_attempts:
                    raise OandaError(f"OANDA request failed with status {response.status}")
                retry_after = _retry_after(response.headers)
                wait = max(delay, retry_after if retry_after is not None else delay)
                self.sleep(wait + self.rng.random() * 0.05)
                delay = min(60.0, delay * 2)
                continue
            if response.status == 404:
                raise NotFound("OANDA request failed with status 404")
            if response.status != 200:
                raise OandaError(f"OANDA request failed with status {response.status}")
            try:
                return json.loads(response.body.decode("utf-8"))
            except json.JSONDecodeError as exc:
                raise OandaError("OANDA returned a non-JSON body") from exc
        raise OandaError(f"OANDA request failed with status {last_status}")

    def _practice_only(self, what: str) -> None:
        """Refuse a read that the owner approved for the practice host alone. A live trading host is never contacted for it."""
        if self.host != PRACTICE_HOST:
            raise OandaError(f"{what} is read from the practice host only")

    def get_accounts(self) -> list:
        """Ids of the accounts this token can read on the practice host."""
        self._practice_only("the list of accounts")
        payload = self._request("GET", "/v3/accounts")
        return [str(item["id"]) for item in payload.get("accounts") or [] if item.get("id")]

    def get_pricing(self, account_id: str, instruments: list) -> dict:
        """The quotes an account on the practice host is shown now. A read: it places nothing and changes nothing."""
        self._practice_only("an account's quote")
        if not account_id:
            raise OandaError("account id is required for a quote")
        return self._request("GET", f"/v3/accounts/{account_id}/pricing", {"instruments": ",".join(instruments)})

    def get_position_book(self, instrument: str, when) -> dict | None:
        """OANDA's position book snapshot of `instrument` at `when`, or None when OANDA has none for that time.

        `when` is a time in the research years. A time from 2024 on, or no time at all (which would be the latest snapshot),
        is refused: nothing from those years may reach research.
        """
        from atlas.atlas_core.splits import assert_discovery_timestamp
        from atlas.atlas_core.timealign import ensure_utc

        self._practice_only("a position book")
        if when is None:
            raise OandaError("a position book is asked for a time in the research years, never for the latest snapshot")
        assert_discovery_timestamp(when)
        try:
            return self._request("GET", f"/v3/instruments/{instrument}/positionBook", {"time": ensure_utc(when).strftime("%Y-%m-%dT%H:%M:%SZ")})
        except NotFound:
            return None

    def get_candles(self, instrument: str, params: dict) -> dict:
        if params.get("count") and params.get("from") and params.get("to"):
            raise OandaError("count cannot be combined with both from and to")
        if params.get("count") and int(params["count"]) > MAX_CANDLES:
            raise OandaError("candle count exceeds the documented limit of 5000")
        safe = {k: v for k, v in params.items() if v is not None}
        return self._request("GET", f"/v3/instruments/{instrument}/candles", safe)

    def get_account_instruments(self, account_id: str, instruments: list[str]) -> dict:
        if not account_id:
            raise OandaError("account id is required for instrument metadata")
        joined = ",".join(instruments)
        return self._request("GET", f"/v3/accounts/{account_id}/instruments", {"instruments": joined})

    def redact(self, text: str) -> str:
        return redact(text, [self._token])


def _retry_after(headers: dict):
    if not headers:
        return None
    raw = None
    for key, value in headers.items():
        if str(key).lower() == "retry-after":
            raw = value
            break
    if raw is None:
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def iter_candle_pages(client: OandaClient, instrument: str, granularity: str, start, end, *, page_limit: int = MAX_CANDLES, daily_alignment: int = 17, alignment_timezone: str = "America/New_York", weekly_alignment: str = "Friday"):
    """Page with from+count. includeFirst is false after the first page.

    `to` is not sent together with count. Candles at or after `end` are dropped
    by the caller side of this generator. A page that does not advance the
    cursor raises PaginationStall instead of looping.
    """
    from atlas.atlas_core.timealign import ensure_utc, format_oanda_time, parse_oanda_time

    if page_limit < 1 or page_limit > MAX_CANDLES:
        raise OandaError("page_limit must be in 1..5000")
    cursor = ensure_utc(start)
    stop = ensure_utc(end)
    include_first = True
    while cursor < stop:
        params = {
            "price": "MBA",
            "granularity": granularity,
            "from": format_oanda_time(cursor),
            "count": page_limit,
            "smooth": "false",
            "includeFirst": "true" if include_first else "false",
            "dailyAlignment": daily_alignment,
            "alignmentTimezone": alignment_timezone,
            "weeklyAlignment": weekly_alignment,
        }
        payload = client.get_candles(instrument, params)
        candles = payload.get("candles") or []
        parsed = []
        for candle in candles:
            opened = parse_oanda_time(candle["time"])
            if opened >= stop:
                continue
            if opened < cursor or (opened == cursor and not include_first):
                continue
            parsed.append((opened, candle))
        if not parsed:
            # OANDA returns an empty list at the end of history. A non-empty
            # body that does not move the cursor is a stalled page.
            if not candles or all(parse_oanda_time(candle["time"]) >= stop for candle in candles):
                return
            raise PaginationStall(f"{instrument} {granularity} pagination did not advance")
        new_cursor = parsed[-1][0]
        if not include_first and new_cursor <= cursor:
            raise PaginationStall(f"{instrument} {granularity} pagination did not advance")
        yield {
            "instrument": instrument,
            "granularity": granularity,
            "request": {k: v for k, v in params.items()},
            "candles": [row[1] for row in parsed],
            "from": cursor,
            "last": new_cursor,
        }
        # A short page is not the end. includeFirst=false often returns
        # count-1 candles because the boundary candle was omitted.
        if new_cursor >= stop:
            return
        cursor = new_cursor
        include_first = False


def probe_earliest(client: OandaClient, instrument: str, granularity: str, floor, ceiling):
    """Binary-search the first non-empty candle. Does not invent a start date."""
    from atlas.atlas_core.timealign import ensure_utc, format_oanda_time, parse_oanda_time

    lo = ensure_utc(floor)
    hi = ensure_utc(ceiling)
    found = None
    for _ in range(24):
        if (hi - lo).total_seconds() <= 3600:
            break
        mid = lo + (hi - lo) / 2
        payload = client.get_candles(
            instrument,
            {
                "price": "MBA",
                "granularity": granularity,
                "from": format_oanda_time(mid),
                "count": 1,
                "smooth": "false",
                "includeFirst": "true",
                "dailyAlignment": 17,
                "alignmentTimezone": "America/New_York",
                "weeklyAlignment": "Friday",
            },
        )
        candles = payload.get("candles") or []
        if candles:
            found = parse_oanda_time(candles[0]["time"])
            hi = mid
        else:
            lo = mid
    return found


def probe_earliest_book(client: OandaClient, instrument: str, floor, ceiling) -> dict:
    """The first day from which OANDA serves a position book for `instrument`, between `floor` and `ceiling` (spec V2.0.22).

    Only whether a snapshot exists is read; nothing a snapshot holds is kept or returned. A week is asked for at noon UTC on
    its Wednesday, and on the Tuesday and the Thursday before it is called empty, so that a holiday is not taken for the start
    of the history. The search assumes that once snapshots begin they go on; `later` asks for one week in the middle of every
    year after the first, to show whether that held. `ceiling` may not lie after the research years.

    Returns {"earliest": the first day found or None, "at_floor": True when the floor's own week already has one,
             "asked": [(time, found), ...] in the order asked, "later": {year: found}}.
    """
    from datetime import timedelta

    from atlas.atlas_core.splits import assert_discovery_timestamp
    from atlas.atlas_core.timealign import ensure_utc

    floor, ceiling = ensure_utc(floor), ensure_utc(ceiling)
    assert_discovery_timestamp(ceiling)
    known: dict = {}
    asked: list = []

    def has(moment) -> bool:
        if moment not in known:
            known[moment] = client.get_position_book(instrument, moment) is not None
            asked.append((moment, known[moment]))
        return known[moment]

    def week_has(wednesday) -> bool:
        return any(has(wednesday + timedelta(days=offset)) for offset in (0, -1, 1) if floor <= wednesday + timedelta(days=offset) <= ceiling)

    first = floor.replace(hour=12, minute=0, second=0, microsecond=0)
    if first < floor:
        first += timedelta(days=1)
    while first.weekday() != 2:
        first += timedelta(days=1)
    weeks = []
    while first <= ceiling:
        weeks.append(first)
        first += timedelta(days=7)
    if not weeks:
        raise OandaError("there is no Wednesday noon between the floor and the ceiling")
    if not week_has(weeks[-1]):
        return {"earliest": None, "at_floor": False, "asked": asked, "later": {}}
    low, high = 0, len(weeks) - 1
    at_floor = week_has(weeks[0])
    if at_floor:
        high = 0
    else:
        # weeks[low] has no snapshot and weeks[high] has one.
        while high - low > 1:
            middle = (low + high) // 2
            if week_has(weeks[middle]):
                high = middle
            else:
                low = middle
    # The first weekday with a snapshot, from the day after the last empty week's Thursday to the Thursday of the first week that has one.
    day = weeks[0] - timedelta(days=1) if at_floor else weeks[low] + timedelta(days=2)
    earliest = None
    while day <= weeks[high] + timedelta(days=1):
        if day.weekday() < 5 and floor <= day <= ceiling and has(day):
            earliest = day
            break
        day += timedelta(days=1)
    later = {}
    for year in range((earliest or weeks[high]).year + 1, ceiling.year + 1):
        sample = ensure_utc(earliest or weeks[high]).replace(year=year, month=7, day=1, hour=12, minute=0, second=0, microsecond=0)
        while sample.weekday() != 2:
            sample += timedelta(days=1)
        if sample <= ceiling:
            later[year] = week_has(sample)
    return {"earliest": earliest, "at_floor": at_floor, "asked": asked, "later": later}

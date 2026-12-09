# OANDA API notes

Checked while implementing V1.1. This is not a live account test.

## What was verified from public sources

- Candle query parameters and the 5000-candle cap are documented on the v20 pricing endpoint and in `oanda/v20-python` `instrument.candles`.
- `price` accepts combinations of `M`, `B`, and `A`. Atlas sends `MBA`.
- `smooth` defaults to false. Atlas sends false.
- `includeFirst` defaults to true. Atlas sends false on every page after the first.
- `dailyAlignment` defaults to 17 and `alignmentTimezone` defaults to `America/New_York`. Weekly alignment defaults to Friday. Response times remain UTC.
- `count` must not be combined with both `from` and `to`.
- Granularities used by the spec (`M1`, `M5`, `M15`, `M30`, `H1`, `H4`, `D`, `W`) are in the published candlestick enum. `H4` and `D` are day-aligned; `W` uses the weekly alignment day. Atlas computes D/W/H4 closes in `America/New_York`, including the 23-hour spring-forward boundary. A unit test checks 8 March 2024 22:00 UTC closes at 9 March 2024 22:00 UTC, and 9 March 2024 22:00 UTC closes at 10 March 2024 21:00 UTC.

The HTML page `https://developer.oanda.com/rest-live-v20/instrument-ep/` returned 404. The account-scoped pricing page is the page OANDA currently highlights. Both routes are treated as the same candle query. Atlas uses `/v3/instruments/{instrument}/candles` because that is the route named in the spec and still present in the OpenAPI description.

## What was not verified

- This process environment had no `OANDA_API_TOKEN`. `atlas data probe` exits 2 and sends nothing.
- Earliest available timestamps for EUR_USD, GBP_USD, and EUR_GBP were not observed.
- Account `pipLocation`, margin rate, and financing tables were not observed. Pip size `0.0001` and margin 2% are provisional.
- No raw response has been compared with a stored partition from the practice host. `compare_sample` exists for that check and is not a substitute for it.

## Pagination behavior implemented

1. First request: `from=<start>`, `count<=5000`, `includeFirst=true`.
2. Later requests: `from=<last open>`, `includeFirst=false`. Candles at or before the cursor are dropped if the service repeats them.
3. A non-empty page that does not move past the cursor raises `PaginationStall`.
4. HTTP 401 and 403 stop immediately. HTTP 429 uses `Retry-After` when present. HTTP 5xx and timeouts back off with jitter, up to 6 attempts.

Order endpoints are not implemented.

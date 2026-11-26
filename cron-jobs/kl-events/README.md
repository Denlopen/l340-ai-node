# KL AI events digest

Daily Telegram digest of upcoming AI / ML / data-science events in Kuala Lumpur and Selangor,
run by [Hermes Agent](https://github.com/NousResearch/hermes-agent) cron on the L340 node
(GTX 1050 Mobile 3 GB, Qwen3.5-4B via llama.cpp).

## Why a script instead of an agent

The first version was an LLM cron job: the 4B model was given a 7-step plan (search → read pages →
write file → dedupe → reply). When pages came back bot-blocked it lost the plan, looped on
web searches until a 50-search guardrail stopped it, and saved nothing.

Small models are good at **one step on text you hand them**, bad at **long chains of tool decisions**.
So the work is split:

| Step | Done by |
|---|---|
| Search, fetch, parse, date math, location filter, dedupe | Python (deterministic) |
| "Is this event about AI/tech?" — one event per call | 4B model, only when the name alone is unclear |
| Pull fields from one page that has no structured data | 4B model (JSON-schema output), then Python checks the year and name really appear on the page |

Result: ~3–4 min per run instead of 30+, and no loops.

## How it works

1. **Search** — TinyFish search API, several queries (`include_domains` for Meetup, Eventbrite,
   Luma, Devpost, Facebook, Eventsize).
2. **Seed sources** — fixed Meetup groups and Eventbrite KL listing pages, so coverage doesn't
   depend on search ranking.
3. **Structured data first** — schema.org `Event` JSON-LD on Luma, Meetup and Eventbrite gives exact
   name, date with year, venue and price. Listing pages lack times, so kept events get their own
   page re-read.
4. **LLM fallback** — pages without JSON-LD are fetched via TinyFish and sent one at a time to the model.
5. **Filters** — starts today or later (within 120 days), venue in KL/Selangor (online only if
   Malaysian), no paid training-course listings, tech topic.
6. **Output** — stdout is the Telegram message (Hermes splits long messages). Empty stdout = no message.
   Sent event URLs go to `~/Documents/events/seen.txt` so they're never repeated.

## Install

```bash
cp kl-events.py ~/.hermes/scripts/
hermes cron create "0 7 * * *" --no-agent --script kl-events.py --deliver telegram --name kl-ai-events
hermes cron run <job_id>   # test once; don't wrap in a short `timeout` — it can kill delivery
```

Requirements:

- `TINYFISH_API_KEY` in `~/.hermes/.env` (search and fetch are free within daily limits)
- llama-server with an OpenAI-compatible API on `127.0.0.1:46150` (edit `LLM_URL` / `LLM_MODEL` at the top of the script)
- Python 3.11+, standard library only

## Usage

```bash
python3 kl-events.py --dry-run   # print the digest without touching seen.txt / day files
cat ~/Documents/events/last-run.log   # why each event was kept or dropped
```

Adapt it to another city or topic by editing `SEARCHES`, `SEED_MEETUP_GROUPS`, `SEED_LISTINGS`,
`KL_RE` and `STRONG_TOPIC_RE` at the top of the script.

#!/usr/bin/env python3
"""KL/Selangor AI & tech events digest (Hermes no-agent cron script).

Design: the script does all searching, fetching, parsing, date math and dedupe.
The local small LLM is used only for two narrow one-item jobs:
  1. "is this event about AI/data/tech?"  (yes/no, one event per call)
  2. pulling fields out of ONE page that has no schema.org Event data
     (the script then checks the year and name really appear on the page).

stdout = the Telegram message (empty stdout = no message that day).
Flags: --dry-run  (print digest, don't touch seen.txt / day file)
"""
import datetime as dt
import html
import json
import os
import re
import sys
import urllib.parse
import urllib.request

HOME = os.path.expanduser("~")
STATE_DIR = os.path.join(HOME, "Documents", "events")
SEEN_FILE = os.path.join(STATE_DIR, "seen.txt")
LOG_FILE = os.path.join(STATE_DIR, "last-run.log")
LLM_URL = "http://127.0.0.1:46150/v1/chat/completions"
LLM_MODEL = "qwen3.5-4b"
TZ = dt.timezone(dt.timedelta(hours=8))
NOW = dt.datetime.now(TZ)
TODAY = NOW.date()
HORIZON = TODAY + dt.timedelta(days=120)
DRY = "--dry-run" in sys.argv
Y = TODAY.year

MAX_LLM_PAGES = 8          # pages without structured data sent to the LLM
MAX_EVENTS_PER_GROUP = 4   # newest event links checked per Meetup group
MAX_MSG_CHARS = 8000       # ~2 Telegram messages (Hermes splits at 4096); rest waits a day

SEARCHES = [  # (query, include_domains or None)
    (f"AI machine learning data science event Kuala Lumpur {Y}", None),
    (f"AI hackathon Malaysia {Y} {Y + 1}", None),
    ("AI data science machine learning meetup Kuala Lumpur", "meetup.com"),
    ("AI tech event Kuala Lumpur", "eventsize.com"),
    (f"AI conference Kuala Lumpur {Y} {Y + 1}", "eventbrite.com"),
    (f"hackathon Kuala Lumpur Malaysia {Y} {Y + 1}", "devpost.com"),
    (f"AI developer meetup Kuala Lumpur {Y}", "facebook.com"),
    ("AI tech event Kuala Lumpur", "lu.ma"),
]
SEED_MEETUP_GROUPS = [
    "awsug-aiml-my",
    "datacouncil-ai-kuala-lumpur-data-engineering-science",
    "kuala-lumpur-databricks-user-group",
    "Deep-Learning-Malaysia",
]
SEED_LISTINGS = [
    "https://www.eventbrite.com/d/malaysia--kuala-lumpur/artificial-intelligence/",
    "https://www.eventbrite.com/d/malaysia--kuala-lumpur/data-science/",
    "https://www.eventbrite.com/d/malaysia--kuala-lumpur/machine-learning/",
]
SEED_PAGES = [  # single event pages / posts to always check (skipped once in seen.txt)
    "https://www.facebook.com/groups/developerkaki/posts/3058077877871438/",
    "https://hub.gaicc.org/events/ai-governance-conference",
]

KL_RE = re.compile(
    r"kuala lumpur|\bkl\b|selangor|petaling jaya|\bpj\b|shah alam|subang|cyberjaya|putrajaya|"
    r"puchong|klang|bangsar|cheras|ampang|kajang|bangi|serdang|sunway|damansara|mont kiara|"
    r"setia alam|bukit jalil|semenyih|rawang|sepang|seri kembangan|ttdi|kl sentral|eco city|"
    r"bukit bintang|cyberjaya|wilayah persekutuan", re.I)
STRONG_TOPIC_RE = re.compile(  # clearly tech -> keep without asking the LLM
    r"\bai\b|a\.i\.|artificial intelligence|machine learning|\bml\b|data science|deep learning|"
    r"\bllms?\b|genai|gen ai|generative ai|agentic|hackathon|buildathon|python|developer|\bdevs?\b|"
    r"coding|\bcode\b|coder|software|cyber ?security|robotic|humanoid|computer vision|\bnlp\b|"
    r"cloud|devops|kubernetes|data engineer|analytics|nvidia|\baws\b|openai|codex|gemini|"
    r"tech meetup|gdg|google developer|programming|open source|\bxr\b|\bvr\b|augmented reality|"
    r"virtual reality|automation|n8n|computer|computing|digital governance|\bhack\b|\brust\b|"
    r"javascript|typescript|golang|flutter|\bweb dev", re.I)
WEAK_TOPIC_RE = re.compile(  # maybe tech -> ask the LLM
    r"tech|digital|data|innovation|startup|automation|google|microsoft|computing|engineering|"
    r"science|iot|smart|virtual|blockchain|fintech|edtech", re.I)
COURSE_RE = re.compile(  # paid training / certification sales
    r"training|\bcourse\b|hrd[cf]|hrd corp claimable training|certified|certification|"
    r"self[- ]study|iso/iec|masterclass|bootcamp for corporates", re.I)
BLOCK_RE = re.compile(r"trading|forex|\bgold\b|crypto|property|real estate|vending|wellness|"
                      r"supermarket|dental|medic(al|ine) conference", re.I)
MY_RE = re.compile(r"malaysia|kuala lumpur|selangor|\bkl\b", re.I)
UA = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/130.0 Safari/537.36")

_log_lines = []


def log(*a):
    _log_lines.append(" ".join(str(x) for x in a))


def load_env():
    env = {}
    try:
        for line in open(os.path.join(HOME, ".hermes", ".env"), encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
    except OSError:
        pass
    return env


TF_KEY = load_env().get("TINYFISH_API_KEY") or os.environ.get("TINYFISH_API_KEY", "")


# ---------------------------------------------------------------- HTTP helpers
def http_get(url, timeout=25):
    try:
        req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Language": "en"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read(3_000_000).decode("utf-8", "ignore")
    except Exception as e:
        log("GET fail", url, type(e).__name__, e)
        return None


def tf_search(query, domains=None):
    if not TF_KEY:
        return []
    p = {"query": query, "location": "MY", "language": "en"}
    if domains:
        p["include_domains"] = domains
    try:
        req = urllib.request.Request("https://api.search.tinyfish.ai?" + urllib.parse.urlencode(p),
                                     headers={"X-API-Key": TF_KEY})
        with urllib.request.urlopen(req, timeout=40) as r:
            return json.load(r).get("results", [])
    except Exception as e:
        log("search fail", query, e)
        return []


def tf_fetch(urls):
    """Returns {url: markdown}. Max 10 per call."""
    out = {}
    if not TF_KEY:
        return out
    for i in range(0, len(urls), 10):
        batch = urls[i:i + 10]
        try:
            req = urllib.request.Request(
                "https://api.fetch.tinyfish.ai", data=json.dumps({"urls": batch}).encode(),
                headers={"X-API-Key": TF_KEY, "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=150) as r:
                data = json.load(r)
            for it in data.get("results", []):
                if it.get("text"):
                    out[it.get("url")] = it["text"]
            for err in data.get("errors", []) or []:
                log("fetch error", str(err)[:200])
        except Exception as e:
            log("fetch fail", batch, e)
    return out


def llm_json(prompt, schema, max_tokens=400):
    body = {
        "model": LLM_MODEL, "temperature": 0, "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": "out", "schema": schema}},
    }
    try:
        req = urllib.request.Request(LLM_URL, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.loads(json.load(r)["choices"][0]["message"]["content"])
    except Exception as e:
        log("LLM fail", type(e).__name__, e)
        return None


# ---------------------------------------------------------------- normalising
def canon(url):
    """Canonical key for dedupe: host+path, no www/query/trailing slash."""
    u = urllib.parse.urlsplit(url.strip())
    host = u.netloc.lower().removeprefix("www.")
    path = u.path.rstrip("/")
    if "eventbrite." in host:
        m = re.search(r"-(\d{9,})$", path)
        if m:
            return f"eventbrite/e/{m.group(1)}"
        host = "eventbrite.com"
    if host.endswith("meetup.com"):
        host = "meetup.com"
        path = path.lower()
    return host + path


def clean(s, n=None):
    s = html.unescape(re.sub(r"<[^>]+>", " ", str(s or "")))
    s = re.sub(r"[\*_#`>\[\]]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    if n and len(s) > n:
        cut = s[:n]
        dot = cut.rfind(". ")
        s = cut[:dot + 1] if dot > n * 0.5 else cut.rstrip() + "…"
    return s


def parse_dt(s):
    if not s:
        return None
    s = str(s).strip().replace("Z", "+00:00")
    if len(s) <= 10:  # date only -> mark with microsecond=1
        try:
            return dt.datetime.combine(dt.date.fromisoformat(s), dt.time(0, 0), TZ).replace(microsecond=1)
        except ValueError:
            return None
    try:
        d = dt.datetime.fromisoformat(s)
        return d if d.tzinfo else d.replace(tzinfo=TZ)
    except ValueError:
        pass
    try:
        return dt.datetime.combine(dt.date.fromisoformat(s[:10]), dt.time(0, 0), TZ).replace(microsecond=1)
    except ValueError:
        return None


def has_time(d):
    return d is not None and d.microsecond != 1  # microsecond=1 marks "date only"


# ---------------------------------------------------------------- JSON-LD
def jsonld_blocks(page):
    for b in re.findall(r'<script[^>]+application/ld\+json[^>]*>(.*?)</script>', page, re.S | re.I):
        try:
            yield json.loads(b.strip())
        except Exception:
            continue


def walk_events(obj):
    if isinstance(obj, list):
        for x in obj:
            yield from walk_events(x)
    elif isinstance(obj, dict):
        t = obj.get("@type")
        types = t if isinstance(t, list) else [t]
        if any(isinstance(x, str) and x.endswith("Event") for x in types) and obj.get("startDate"):
            yield obj
        for k in ("@graph", "itemListElement", "item", "subEvent"):
            if k in obj:
                yield from walk_events(obj[k])


def ld_location(ev):
    online = "online" in str(ev.get("eventAttendanceMode", "")).lower()
    locs = ev.get("location")
    locs = locs if isinstance(locs, list) else [locs]
    parts = []
    for loc in locs:
        if not isinstance(loc, dict):
            if isinstance(loc, str):
                parts.append(loc)
            continue
        if "Virtual" in str(loc.get("@type")):
            online = True
            continue
        addr = loc.get("address")
        a = []
        if isinstance(addr, dict):
            a = [addr.get(k) for k in ("streetAddress", "addressLocality", "addressRegion")]
        elif isinstance(addr, str):
            a = [addr]
        acc = []
        for x in [loc.get("name")] + a:
            x = clean(x)
            if not x or re.search(r"wilayah persekutuan|federal territory", x, re.I):
                continue
            if any(x.lower() in y.lower() for y in acc):
                continue
            acc.append(x)
        parts.append(", ".join(acc))
    venue = "; ".join(p for p in parts if p)
    return venue, online


def ld_price(ev):
    if ev.get("isAccessibleForFree") in (True, "true", "True"):
        return "Free"
    offers = ev.get("offers")
    offers = offers if isinstance(offers, list) else [offers]
    prices, cur = [], ""
    for o in offers:
        if not isinstance(o, dict):
            continue
        cur = o.get("priceCurrency") or cur
        for k in ("price", "lowPrice", "highPrice"):
            try:
                if o.get(k) not in (None, ""):
                    prices.append(float(o[k]))
            except (TypeError, ValueError):
                pass
    if not prices:
        return "not stated"
    lo, hi = min(prices), max(prices)
    if hi == 0:
        return "Free"
    fmt = lambda x: f"{x:.0f}" if x == int(x) else f"{x:.2f}"
    return f"{cur} {fmt(lo)}" + (f"–{fmt(hi)}" if hi != lo else "") if cur else fmt(lo)


def tidy_desc(d):
    d = clean(d, 160)
    if re.match(r"(malaysia standard time|\(?gmt|\d{1,2}[:.]\d{2}\s*[ap]m)", d, re.I):
        return ""
    return d


def ld_to_event(ev, page_url, source):
    start = parse_dt(ev.get("startDate"))
    if not start:
        return None
    venue, online = ld_location(ev)
    url = ev.get("url") if isinstance(ev.get("url"), str) and ev["url"].startswith("http") else page_url
    return {
        "name": clean(ev.get("name"), 120), "start": start, "end": parse_dt(ev.get("endDate")),
        "venue": venue or ("Online" if online else "not stated"), "online": online,
        "price": ld_price(ev), "deadline": "", "desc": tidy_desc(ev.get("description")),
        "url": url.split("?")[0], "source": source, "verified": "jsonld",
    }


# ---------------------------------------------------------------- LLM page extraction
EXTRACT_SCHEMA = {
    "type": "object",
    "properties": {
        "is_single_upcoming_event_page": {"type": "boolean"},
        "name": {"type": "string"},
        "start_date": {"type": "string", "description": "YYYY-MM-DD exactly as the page states, empty if no year shown"},
        "end_date": {"type": "string"},
        "time": {"type": "string"},
        "venue": {"type": "string"},
        "price": {"type": "string"},
        "registration_deadline": {"type": "string"},
        "one_line_description": {"type": "string"},
    },
    "required": ["is_single_upcoming_event_page", "name", "start_date", "end_date", "time",
                 "venue", "price", "registration_deadline", "one_line_description"],
}


def llm_extract(url, text):
    text = text[:6000]
    prompt = (
        f"Today is {TODAY.isoformat()}. Below is the text of ONE web page ({url}).\n"
        "If it describes a single specific event (meetup, talk, workshop, hackathon, conference), "
        "copy its details EXACTLY as written on the page. Use an empty string for anything the page "
        "does not state. start_date must be YYYY-MM-DD and only if the page shows the year; "
        "otherwise leave it empty. Never guess. If the page is a list of many events, a news "
        "article, a course sales page or not an event, set is_single_upcoming_event_page=false.\n\n"
        f"PAGE TEXT:\n{text}")
    r = llm_json(prompt, EXTRACT_SCHEMA, max_tokens=350)
    if not r or not r.get("is_single_upcoming_event_page"):
        return None
    start = parse_dt(r.get("start_date"))
    if not start:
        return None
    low = text.lower()
    # anti-hallucination checks: the year and a name word must really be on the page
    if str(start.year) not in text:
        log("reject (year not on page)", url, r.get("start_date"))
        return None
    words = [w for w in re.findall(r"[a-z0-9]{4,}", r.get("name", "").lower())]
    if words and not any(w in low for w in words):
        log("reject (name not on page)", url, r.get("name"))
        return None
    if r.get("time") and has_time(start) is False:
        tm = re.search(r"(\d{1,2})[:.](\d{2})\s*([ap]m)?", r["time"], re.I)
        if tm:
            h, m = int(tm.group(1)), int(tm.group(2))
            if tm.group(3) and tm.group(3).lower() == "pm" and h < 12:
                h += 12
            if h < 24 and m < 60:
                start = start.replace(hour=h, minute=m, microsecond=0)
    venue = clean(r.get("venue"), 100)
    return {
        "name": clean(r.get("name"), 120), "start": start, "end": parse_dt(r.get("end_date")),
        "venue": venue or "not stated", "online": "online" in venue.lower(),
        "price": clean(r.get("price"), 60) or "not stated",
        "deadline": clean(r.get("registration_deadline"), 60),
        "desc": clean(r.get("one_line_description"), 160), "url": url.split("?")[0],
        "source": "page", "verified": "llm",
    }


def llm_relevant(ev):
    r = llm_json(
        "Is technology (AI, data, software, computing, robotics, cybersecurity, digital products) a MAIN "
        "topic of this event? Answer true even if the tech is applied to another field such as "
        "business, medicine, law, finance, education or music. Answer false if technology is not "
        "a main topic (e.g. general business, wellness, arts, trading tips, property).\n"
        f"Event: {ev['name']}\nDescription: {ev['desc']}",
        {"type": "object", "properties": {"relevant": {"type": "boolean"}}, "required": ["relevant"]},
        max_tokens=20)
    if r is None:  # LLM down -> keyword fallback already passed
        return True
    return bool(r.get("relevant"))


def enrich(e):
    page = http_get(e["url"])
    if not page:
        return e
    for b in jsonld_blocks(page):
        for ev in walk_events(b):
            full = ld_to_event(ev, e["url"], "page")
            if full and full["start"].date() == e["start"].date():
                full["url"] = e["url"]
                return full
    return e


# ---------------------------------------------------------------- main pipeline
def main():
    os.makedirs(STATE_DIR, exist_ok=True)
    seen = set()
    if os.path.exists(SEEN_FILE):
        seen = {canon(l) for l in open(SEEN_FILE, encoding="utf-8") if l.strip()}
    log(f"run {NOW.isoformat()} seen={len(seen)} dry={DRY}")

    events = []
    meetup_groups = list(SEED_MEETUP_GROUPS)
    listing_urls = list(SEED_LISTINGS)
    page_urls = list(SEED_PAGES)

    # 1. search -> classify URLs
    for q, dom in SEARCHES:
        res = tf_search(q, dom)
        log(f"search [{dom or 'web'}] {q!r}: {len(res)}")
        for r in res:
            u = r.get("url") or ""
            if not u.startswith("http"):
                continue
            c = canon(u)
            m = re.match(r"meetup\.com/([\w-]+)(/events/(\d+))?", c)
            if m and m.group(1) not in ("topics", "find", "cities", "pro", "blog", "lp", "apps"):
                if m.group(3):
                    page_urls.append(u)
                elif m.group(1).lower() not in [g.lower() for g in meetup_groups]:
                    meetup_groups.append(m.group(1))
            elif c.startswith("eventbrite.com/d/"):
                listing_urls.append(u)
            else:
                page_urls.append(u)

    # 2. Meetup groups -> newest event links
    for g in meetup_groups[:10]:
        page = http_get(f"https://www.meetup.com/{g}/events/")
        if not page:
            continue
        ids = sorted({int(x) for x in re.findall(rf"meetup\.com/{re.escape(g)}/events/(\d+)", page, re.I)}, reverse=True)
        for i in ids[:MAX_EVENTS_PER_GROUP]:
            page_urls.append(f"https://www.meetup.com/{g}/events/{i}/")

    # 3. Listing pages -> embedded Event JSON-LD (no extra fetches)
    for lu in dict.fromkeys(listing_urls):
        page = http_get(lu)
        if not page:
            continue
        n = 0
        for b in jsonld_blocks(page):
            for ev in walk_events(b):
                e = ld_to_event(ev, lu, "listing")
                if e:
                    events.append(e); n += 1
        log("listing", lu, "events:", n)

    # 4. Single pages: JSON-LD first, LLM queue otherwise
    llm_queue, done = [], set()
    for u in page_urls:
        c = canon(u)
        if c in done or c in seen:
            continue
        done.add(c)
        page = None if "facebook.com" in c else http_get(u)
        found = False
        if page:
            for b in jsonld_blocks(page):
                for ev in walk_events(b):
                    e = ld_to_event(ev, u, "page")
                    if e:
                        events.append(e); found = True
        if not found:
            llm_queue.append(u)

    # 5. LLM extraction for pages without structured data (bounded)
    llm_queue = llm_queue[:MAX_LLM_PAGES]
    if llm_queue:
        texts = tf_fetch(llm_queue)
        log("llm queue", len(llm_queue), "fetched", len(texts))
        for u in llm_queue:
            t = texts.get(u)
            if not t or len(t) < 200:
                log("skip (no text)", u)
                continue
            e = llm_extract(u, t)
            log("llm extract", u, "->", e and e["name"])
            if e:
                events.append(e)

    # 6. Filter + dedupe
    kept, keys = [], set()
    for e in sorted(events, key=lambda x: x["start"]):
        c = canon(e["url"])
        key2 = re.sub(r"\W+", "", e["name"].lower())[:50]  # same name = same event (repeat sessions)
        if c in seen or c in keys or key2 in keys:
            continue
        if e["start"].date() < TODAY or e["start"].date() > HORIZON:
            continue  # already started (ongoing) or too far ahead
        text = f"{e['name']} {e['desc']}"
        if e["online"] and not KL_RE.search(e["venue"]):
            if not MY_RE.search(text):
                log("drop (online, not Malaysian)", e["name"]); continue
        elif not KL_RE.search(f"{e['venue']} {e['name']}"):
            log("drop (location)", e["name"], "|", e["venue"]); continue
        if COURSE_RE.search(e["name"]):
            log("drop (course)", e["name"]); continue
        if BLOCK_RE.search(e["name"]):
            log("drop (blocked word)", e["name"]); continue
        key3 = (e["start"].date(), key2[:15])
        if key3 in keys:
            continue
        if STRONG_TOPIC_RE.search(e["name"]):
            pass
        elif STRONG_TOPIC_RE.search(text):  # tech word only in description -> ask the LLM
            if not llm_relevant(e):
                log("drop (llm topic)", e["name"]); continue
        else:  # vague words ("innovation", "science") alone are not enough
            log("drop (topic kw)", e["name"]); continue
        keys.update({c, key2, key3})
        if e["source"] == "listing":  # listing JSON-LD lacks times/prices -> read the event page
            e = enrich(e)
        kept.append(e)
        log("KEEP", e["start"].date(), e["name"], "|", e["venue"], "|", e["verified"], e["url"])
    log("kept", len(kept), "of", len(events))

    # 7. Format (respect Telegram length; leftovers wait for tomorrow)
    header = "🎓 New AI/tech events (KL/Selangor)\n"
    blocks, shown = [], []
    kept.sort(key=lambda x: (x["online"] and not KL_RE.search(x["venue"]), x["start"]))
    for e in kept:
        b = fmt_event(e)
        if len(header) + sum(len(x) + 2 for x in blocks) + len(b) > MAX_MSG_CHARS:
            break
        blocks.append(b); shown.append(e)
    if len(shown) < len(kept):
        log("deferred", len(kept) - len(shown))

    if shown and not DRY:
        day_file = os.path.join(STATE_DIR, f"{TODAY.isoformat()}.md")
        with open(day_file, "a", encoding="utf-8") as f:
            f.write(f"\n<!-- run {NOW.strftime('%H:%M')} -->\n" + "\n\n".join(blocks) + "\n")
        with open(os.path.join(STATE_DIR, "telegram-digest.md"), "w", encoding="utf-8") as f:
            f.write(header + "\n" + "\n\n".join(blocks) + "\n")
        with open(SEEN_FILE, "a", encoding="utf-8") as f:
            for e in shown:
                f.write(e["url"] + "\n")
    with open(LOG_FILE if not DRY else LOG_FILE + ".dry", "w", encoding="utf-8") as f:
        f.write("\n".join(_log_lines) + "\n")

    if shown:
        print(header + "\n" + "\n\n".join(blocks))


def fmt_date(e):
    s, en = e["start"], e["end"]
    day = s.strftime("%a %-d %b %Y")
    if en and en.date() > s.date():
        if en.year == s.year and en.month == s.month:
            day = f"{s.strftime('%-d')}–{en.strftime('%-d %b %Y')}"
        else:
            day = f"{s.strftime('%-d %b')} – {en.strftime('%-d %b %Y')}"
    elif has_time(s):
        day += ", " + s.astimezone(TZ).strftime("%-I:%M %p")
        if en and has_time(en):
            day += "–" + en.astimezone(TZ).strftime("%-I:%M %p")
    return day


def fmt_event(e):
    money = f"💰 {e['price']}"
    if e["deadline"]:
        money += f"  ⏳ Register by: {e['deadline']}"
    lines = [f"• {e['name']}", f"  📅 {fmt_date(e)}", f"  📍 {e['venue']}", f"  {money}"]
    if e["desc"]:
        lines.append(f"  {e['desc']}")
    lines.append(f"  🔗 {e['url']}")
    return "\n".join(lines)


if __name__ == "__main__":
    main()

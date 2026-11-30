"""Hybrid tool use for Alfred's chat (plan: docs/plans/2026-11-29-tool-use.md).

Eight read-only lookups answered from the state dump and rulebook already in memory, a
prefetch that inlines the likely ones before the first model call, and a provider-neutral
tool loop (at most 2 tool rounds, 4 calls a round, a wall-clock budget) with two adapters:
the OpenAI-compatible shape Gemini speaks (Mode A: tools plus response_format on every call;
Mode B: tool rounds without response_format, the forced last call with it) and the
Anthropic Messages API (strict tools, tool_choice auto or none, output_config format).

Standard library only. Nothing here imports aigen: the daemon hands in its helpers through
Ctx, so this module stays a leaf (aigen runs as __main__, a back-import would load it twice).
Lookups never act: they return text, and building tuples that are already in `offers` (the
list validate() accepts), so a tool can widen what the model knows but never what it may order.
"""
import difflib
import json
import re
import statistics
import time
import unicodedata

RESULT_CAP = 1200      # chars per lookup result
PREFETCH_CAP = 1500    # chars of prefetched lookups inlined into the prompt
PREFETCH_MAX = 4       # lookups prefetched per message
BUDGET_S = 4.5         # wall clock from the first model call (his word: "~5 secs")
MAX_ROUNDS = 2
MAX_CALLS = 4
EST_CALL_S = 1.5       # first guess at one model call before any is measured (Gemini minimal, measured 1.4 s)

TOOLS_NOTE = (
    "\n\nLOOKUPS. The summary above is partial. For a fact it does not carry (a building's "
    "cost at another level, a unit's stats, a lord with no points, a region in full, every "
    "faction met, what happened last turns), call a lookup tool now, in this answer: never "
    "say you will check or look later. If no lookup has it, say it "
    "is unknown. Never guess a number. Most messages need no lookup: answer directly when the "
    "summary has the fact. Orders still come only from options printed in the summary or "
    "returned by a lookup, copied exactly.")


def _obj(props, required=None):
    return {"type": "object", "additionalProperties": False,
            "required": list(props) if required is None else required, "properties": props}


_S = {"type": "string"}
KINDS = ["any", "building", "unit", "skill", "region", "faction", "character", "army", "tech"]
SCHEMAS = [
    {"name": "find_name",
     "description": "Search Alfred's game data by name. Returns up to 8 matches as kind, display name and key. "
                    "Use it when the player names something loosely or misspells it, before calling another lookup. "
                    "kind narrows the search; use any if unsure. Technologies return name and flavour text only: "
                    "the rulebook has no tech costs or effects.",
     "parameters": _obj({"query": dict(_S, description="Name or part of a name, any case."),
                         "kind": {"type": "string", "enum": KINDS}})},
    {"name": "building_info",
     "description": "Everything the rulebook knows about one building chain: every level with cost, build turns, "
                    "upkeep, effects, units it unlocks and the settlement level it needs. Also lists where the "
                    "player can order it right now, as exact (region, slot, building) tuples. Use for cost, effect "
                    "or upgrade-path questions about a building not shown in the summary.",
     "parameters": _obj({"building": dict(_S, description="Display name or key of any level of the chain.")})},
    {"name": "unit_info",
     "description": "Stats for one unit: cost, upkeep, men, tier, class, armour, melee attack and defence, morale, "
                    "charge, accuracy, combat power, and which buildings unlock it. Says whether a building the "
                    "player owns unlocks it. For advice only: Alfred cannot recruit.",
     "parameters": _obj({"unit": dict(_S, description="Display name or key.")})},
    {"name": "region_info",
     "description": "One of the player's regions in full: every slot with its building (or empty, locked, being "
                    "built), control, output, climate, development points, edict, capital and siege flags, and "
                    "every option Alfred can order there with cost and the exact (region, slot, building) tuple.",
     "parameters": _obj({"region": dict(_S, description="Region display name or key; must be one the player owns.")})},
    {"name": "character_info",
     "description": "One lord or hero: rank, unspent points, loyalty where shown, every skill taken, and the legal "
                    "skill options Alfred can order. Works for characters with no unspent points too.",
     "parameters": _obj({"character": dict(_S, description="Display name, or cqi as digits.")})},
    {"name": "army_info",
     "description": "One army in full: general, every unit by name with count, per-unit upkeep and combat power, "
                    "total upkeep, stance, action points, position, militia flag. Enemy armies are not known.",
     "parameters": _obj({"army": dict(_S, description="General's display name, or the army's cqi as digits.")})},
    {"name": "diplomacy",
     "description": "Every faction the player has met, split into at war, allied, and met and not at war, by "
                    "display name. Uncapped. Strength, distance and other treaties are not known.",
     "parameters": _obj({})},
    {"name": "campaign_history",
     "description": "What happened over the last N turns of this campaign from Alfred's journal: treasury, income "
                    "and net per turn, orders Alfred issued, wars. turns is clamped to 1..20. Use for 'how am I "
                    "doing' or 'what did you build' questions.",
     "parameters": _obj({"turns": {"type": "integer"}})},
]
NAMES = {s["name"] for s in SCHEMAS}


def openai_tools():
    return [{"type": "function", "function": dict(s)} for s in SCHEMAS]


def anthropic_tools():
    return [{"name": s["name"], "description": s["description"], "input_schema": s["parameters"],
             "strict": True} for s in SCHEMAS]


# ------------------------------------------------------------------ names
def norm(text):
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode().casefold()
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text).split())


def ascii_line(text, cap=60):
    """One control-line-safe fragment: ASCII, one line, no '|', never starting '@@' or '>'."""
    s = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode()
    s = " ".join(s.replace("|", "/").split())
    s = s.lstrip("@>").strip()
    return s[:cap].rstrip()


_RULES_CACHE = {}  # id(rules) -> derived indexes; the rulebook object lives for the daemon's life


def _derived(rules):
    got = _RULES_CACHE.get(id(rules))
    if got is not None and got[0] is rules:
        return got[1]
    levels = ((rules.get("buildings") or {}).get("levels")) or {}
    chains = {}
    for k, v in levels.items():
        if isinstance(v, dict):
            chains.setdefault(v.get("chain") or k, []).append(k)
    for ks in chains.values():
        ks.sort(key=lambda k: (levels[k].get("level") or 0, k))
    units = (rules.get("units") or {})
    unlocked_by = {}
    for b, us in (units.get("by_building") or {}).items():
        for u in us or []:
            unlocked_by.setdefault(u, []).append(b)
    index = []  # (norm name, kind, display, key)
    for k, v in levels.items():
        if isinstance(v, dict) and v.get("name"):
            index.append((norm(v["name"]), "building", v["name"], k))
    for k, v in (units.get("stats") or {}).items():
        if isinstance(v, dict) and v.get("name"):
            index.append((norm(v["name"]), "unit", v["name"], k))
    locs = rules.get("locations") or {}
    for kind, table in (("region", "regions"), ("region", "provinces")):
        for k, n in (locs.get(table) or {}).items():
            index.append((norm(n), kind, n, k))
    for k, v in (((rules.get("mechanics") or {}).get("technologies")) or {}).items():
        if isinstance(v, dict) and v.get("name"):
            index.append((norm(v["name"]), "tech", v["name"], k))
    d = {"chains": chains, "unlocked_by": unlocked_by, "index": index}
    _RULES_CACHE.clear()
    _RULES_CACHE[id(rules)] = (rules, d)
    return d


class Ctx:
    """One chat message's snapshot: the same rules, state and offers the prompt was built from,
    so a lookup and the summary can never disagree. `helpers` are aigen's own renderers
    (skill_label, legal_skills, region_name, faction_name, fx_text, stance_name, skill_names,
    edict_name); any missing one degrades to the raw value."""

    def __init__(self, rules, state, offers=(), journal=(), helpers=None):
        self.rules = rules or {}
        self.state = state if isinstance(state, dict) else {}
        self.offers = [u for u in offers or [] if isinstance(u, dict)]
        self.journal = list(journal or [])
        self.h = helpers or {}
        self.d = _derived(self.rules)
        self.levels = ((self.rules.get("buildings") or {}).get("levels")) or {}
        self.stats = ((self.rules.get("units") or {}).get("stats")) or {}
        self.regions = [r for r in self.state.get("regions") or [] if isinstance(r, dict) and r.get("region")]
        self.chars = [c for c in self.state.get("characters") or [] if isinstance(c, dict)]
        self.armies = [a for a in self.state.get("armies") or [] if isinstance(a, dict)]
        _skill_entries(self.h.get("skill_names") or {})  # built once, here, not inside a timed lookup

    def call(self, name, *args):
        fn = self.h.get(name)
        if fn is None:
            return args[0] if args else ""
        return fn(*args)

    def region_name(self, key):
        return self.call("region_name", key) or key

    def building_name(self, key):
        return (self.levels.get(key) or {}).get("name") or key

    def unit_name(self, key):
        return (self.stats.get(key) or {}).get("name")

    def char_name(self, c):
        return c.get("name_display") or c.get("name") or f"cqi {c.get('cqi')}"

    def state_names(self):
        """Names the dump itself knows: his regions, characters, armies, met factions."""
        out = [(norm(self.region_name(r["region"])), "region", self.region_name(r["region"]), r["region"])
               for r in self.regions]
        out += [(norm(self.char_name(c)), "character", self.char_name(c), str(c.get("cqi"))) for c in self.chars]
        out += [(norm(self.char_name(a)), "army", self.char_name(a), str(a.get("cqi"))) for a in self.armies]
        names = self.state.get("faction_names") if isinstance(self.state.get("faction_names"), dict) else {}
        out += [(norm(n), "faction", n, k) for k, n in names.items() if isinstance(n, str)]
        return out


def _search(entries, query, cap=8):
    """Exact name, then key, then whole-phrase prefix, then substring, then shared words."""
    q = norm(query)
    raw = str(query).strip()
    if not q and not raw:
        return []
    exact, key, pre, sub, words = [], [], [], [], []
    qw = set(q.split())
    for e in entries:
        n = e[0]
        if n == q:
            exact.append(e)
        elif e[3] == raw:
            key.append(e)
        elif q and n.startswith(q):
            pre.append(e)
        elif q and q in n:
            sub.append(e)
        elif qw and qw & set(n.split()):
            words.append((len(qw & set(n.split())), e))
    words.sort(key=lambda x: -x[0])
    seen, out = set(), []
    for e in key + exact + pre + sub + [w[1] for w in words]:
        if (e[1], e[3]) not in seen:
            seen.add((e[1], e[3]))
            out.append(e)
        if len(out) >= cap:
            break
    return out


def _cap(lines):
    text = "\n".join(lines)
    if len(text) <= RESULT_CAP:
        return text
    kept, n = [], 0
    for i, ln in enumerate(lines):
        if n + len(ln) + 1 > RESULT_CAP - 40:
            return "\n".join(kept) + f"\n({len(lines) - i} more lines, narrow the query)"
        kept.append(ln)
        n += len(ln) + 1
    return "\n".join(kept)


class LookupError_(Exception):
    pass


def _unknown(what, query, entries):
    sug = [e[2] for e in _search(entries, query)]
    if not sug:  # a misspelling: difflib over names sharing the first letter only (fast)
        q = norm(query)
        names = sorted({e[0] for e in entries if e[0][:1] == q[:1]})
        close = set(difflib.get_close_matches(q, names, n=8, cutoff=0.75))
        sug = list(dict.fromkeys(e[2] for e in entries if e[0] in close))[:8]
    raise LookupError_(f"No {what} named {query!r}." + (f" Nearest: {', '.join(sug)}." if sug else ""))


def _tuple(u):
    return f"(region={u['region']}, slot={u['slot_idx']}, building={u['building']})"


# ------------------------------------------------------------------ the eight lookups
_SKILL_INDEX = {}  # id(skill_names) -> entries; the names table lives for the daemon's life


def _skill_entries(names):
    got = _SKILL_INDEX.get(id(names))
    if got is None or got[0] is not names:
        _SKILL_INDEX.clear()
        got = (names, [(norm(n), "skill", n, k) for k, n in names.items() if isinstance(n, str)])
        _SKILL_INDEX[id(names)] = got
    return got[1]


def find_name(ctx, query, kind):
    entries = ctx.d["index"] + ctx.state_names() + _skill_entries(ctx.h.get("skill_names") or {})
    if kind != "any":
        entries = [e for e in entries if e[1] == kind]
    hits = _search(entries, query)
    if not hits:
        return f"No match for {query!r}.", "", []
    return "\n".join(f"{k}: {d} = {key}" for _n, k, d, key in hits), hits[0][2], []


def _resolve_building(ctx, query):
    if query in ctx.levels:
        return query
    entries = [e for e in ctx.d["index"] if e[1] == "building"]
    # prefer what he owns or can order: the same display name exists in several cultures
    mine = {s.get("building") for r in ctx.regions for s in r.get("slots") or []} | {u["building"] for u in ctx.offers}
    mine_chains = {(ctx.levels.get(k) or {}).get("chain") for k in mine}
    hits = _search(entries, query, cap=40)
    q = norm(query)
    for pool in ([e for e in hits if e[0] == q], hits):
        for e in pool:
            if (ctx.levels.get(e[3]) or {}).get("chain") in mine_chains:
                return e[3]
        if pool:
            return pool[0][3]
    _unknown("building", query, entries)


def building_info(ctx, building):
    key = _resolve_building(ctx, building)
    chain = (ctx.levels.get(key) or {}).get("chain") or key
    lvls = ctx.d["chains"].get(chain) or [key]
    by_b = ((ctx.rules.get("units") or {}).get("by_building")) or {}
    lines = [f"{ctx.building_name(lvls[0])} chain ({len(lvls)} levels):"]
    for k in lvls:
        v = ctx.levels.get(k) or {}
        bits = [f"cost {v.get('cost', '?')}", f"{v.get('turns', '?')} turns", f"upkeep {v.get('upkeep', 0)}"]
        if v.get("primary_req"):
            bits.append(f"needs settlement level {v['primary_req']}")
        fx = ctx.call("fx_text", k) if "fx_text" in ctx.h else ""
        if fx:
            bits.append(fx)
        units = [n for n in (ctx.unit_name(u) for u in by_b.get(k) or []) if n]
        if units:
            bits.append("unlocks " + ", ".join(units[:4]) + (f" +{len(units) - 4}" if len(units) > 4 else ""))
        lines.append(f"- level {v.get('level', '?')} {ctx.building_name(k)}: " + ", ".join(bits))
    owned = sorted({ctx.region_name(r["region"]) for r in ctx.regions for s in r.get("slots") or []
                    if s.get("building") in lvls})
    if owned:
        lines.append("He has it in: " + ", ".join(owned) + ".")
    legal = [u for u in ctx.offers if u["building"] in lvls]
    if legal:
        lines.append("Orderable now (copy exactly):")
        lines += [f"  {ctx.region_name(u['region'])}: {ctx.building_name(u['building'])} cost {u['cost']} "
                  + _tuple(u) for u in legal]
    else:
        lines.append("Not among the options Alfred can order right now.")
    return _cap(lines), ctx.building_name(lvls[0]), legal


def unit_info(ctx, unit):
    key = unit if unit in ctx.stats else None
    entries = [e for e in ctx.d["index"] if e[1] == "unit"]
    if key is None:
        hits = _search(entries, unit, cap=1)
        if not hits:
            _unknown("unit", unit, entries)
        key = hits[0][3]
    s = ctx.stats[key]
    stat = ", ".join(f"{k.replace('_', ' ')} {s[k]}" for k in
                     ("cost", "upkeep", "men", "tier", "class", "category", "armour", "melee_attack",
                      "melee_defence", "morale", "charge", "accuracy", "cp") if k in s)
    lines = [f"{s.get('name') or key}: {stat}"]
    builds = ctx.d["unlocked_by"].get(key) or []
    if builds:
        names = sorted({ctx.building_name(b) for b in builds})
        lines.append("Unlocked by: " + ", ".join(names[:6]) + (f" +{len(names) - 6} more" if len(names) > 6 else ""))
        owned = {s2.get("building") for r in ctx.regions for s2 in r.get("slots") or []}
        lines.append("A building he owns unlocks it (recruitable somewhere he owns, location not checked)."
                     if owned & set(builds) else "No building he owns unlocks it.")
    lines.append("Alfred cannot recruit; advice only.")
    return _cap(lines), s.get("name") or key, []


def _find_region(ctx, query):
    for r in ctx.regions:
        if query == r["region"] or norm(query) in (norm(r["region"]), norm(ctx.region_name(r["region"]))):
            return r
    entries = [e for e in ctx.state_names() if e[1] == "region"]
    hits = _search(entries, query, cap=1)
    if hits:
        return next(r for r in ctx.regions if r["region"] == hits[0][3])
    _unknown("region of his", query, entries)


def region_info(ctx, region):
    r = _find_region(ctx, region)
    name = ctx.region_name(r["region"])
    facts = []
    if r.get("province"):
        facts.append("province " + (ctx.call("province_name", r["province"]) or r["province"]))
    for k, label in (("public_order", "control"), ("gdp", "output"), ("development_points", "development points")):
        if isinstance(r.get(k), (int, float)):
            facts.append(f"{label} {int(r[k])}")
    if r.get("climate"):
        facts.append(str(r["climate"]).replace("climate_", "climate ").replace("_", " "))
    if r.get("suitability"):
        facts.append(str(r["suitability"]).replace("suitability_", "").replace("_", " ") + " for his race")
    if r.get("edict"):
        facts.append("edict " + (ctx.call("edict_name", r["edict"]) or r["edict"]))
    for k, label in (("capital", "province capital"), ("under_siege", "UNDER SIEGE")):
        if r.get(k):
            facts.append(label)
    lines = [f"{name}: " + (", ".join(facts) or "no extra facts in the dump")]
    for s in r.get("slots") or []:
        b = s.get("building")
        what = ("locked" if s.get("locked") else "empty") if b == "EMPTY" else (ctx.building_name(b) if b else "unknown")
        if s.get("constructing"):
            what += " (being built)"
        lines.append(f"- slot {s.get('idx')} {s.get('kind', '')}: {what}")
    legal = [u for u in ctx.offers if u["region"] == r["region"]]
    if legal:
        lines.append("Orderable here (copy exactly):")
        lines += [f"  [{'NEW' if u.get('new') else 'UPGRADE'}] {ctx.building_name(u['building'])} cost {u['cost']} "
                  + _tuple(u) for u in legal]
    else:
        lines.append("Nothing Alfred can order here right now.")
    return _cap(lines), name, legal


def _find(ctx, items, query, kind):
    q = str(query).strip()
    if q.isdigit():
        for c in items:
            if str(c.get("cqi")) == q:
                return c
    for c in items:
        if norm(q) in (norm(ctx.char_name(c)), norm(c.get("name") or "")):
            return c
    entries = [e for e in ctx.state_names() if e[1] == kind]
    hits = _search(entries, q, cap=1)
    if hits:
        return next(c for c in items if str(c.get("cqi")) == hits[0][3])
    _unknown(kind, query, entries)


def character_info(ctx, character):
    c = _find(ctx, ctx.chars, character, "character")
    bits = [f"cqi {c.get('cqi')}", f"rank {c.get('rank', '?')}", f"points {c.get('points', '?')}"]
    if isinstance(c.get("loyalty"), (int, float)) and any(
            t in str(ctx.state.get("faction")) for t in ("_def_", "_skv_", "_cst_")):  # as build_prompt
        bits.append(f"loyalty {int(c['loyalty'])}")
    lines = [f"{ctx.char_name(c)}: " + ", ".join(bits)]
    taken = c.get("skills") if isinstance(c.get("skills"), list) else []
    names = ctx.h.get("skill_names") or {}
    lines.append("Taken: " + (", ".join(names.get(k, k) for k in taken[:30]) or "none")
                 + (f" +{len(taken) - 30} more" if len(taken) > 30 else ""))
    opts = ctx.call("legal_skills", c) if "legal_skills" in ctx.h else []
    if opts:
        lines.append("Legal options (copy the key exactly):")
        lines += ["  " + ctx.call("skill_label", k, lvl) for k, _t, lvl in opts]
    else:
        lines.append("No legal skill options known.")
    return _cap(lines), ctx.char_name(c), []


def army_info(ctx, army):
    a = _find(ctx, ctx.armies, army, "army")
    counts, unnamed = {}, 0
    for k in a.get("units") or []:
        s = ctx.stats.get(k)
        if s and s.get("name"):
            row = counts.setdefault(s["name"], [0, s.get("upkeep"), s.get("cp")])
            row[0] += 1
        else:
            unnamed += 1
    lines = [f"{ctx.char_name(a)} (cqi {a.get('cqi')})" + (" [militia]" if a.get("is_armed_citizenry") else "")]
    lines += [f"- {n} x{c}: upkeep {u} each, combat power {cp}" for n, (c, u, cp) in counts.items()]
    if unnamed:
        lines.append(f"- {unnamed} unit(s) with no name in the rulebook")
    facts = []
    if isinstance(a.get("upkeep"), (int, float)):
        facts.append(f"total upkeep {int(a['upkeep'])}")
    if a.get("stance"):
        facts.append("stance " + str(ctx.call("stance_name", a["stance"]) or a["stance"]))
    if isinstance(a.get("ap_pct"), (int, float)):
        facts.append(f"action points {int(a['ap_pct'])}%")
    if "x" in a and "y" in a:
        facts.append(f"position {a['x']},{a['y']}")
    if facts:
        lines.append(", ".join(facts))
    return _cap(lines), ctx.char_name(a), []


def diplomacy(ctx):
    dip = ctx.state.get("diplomacy") if isinstance(ctx.state.get("diplomacy"), dict) else {}
    lst = lambda k: [x for x in dip.get(k) or [] if isinstance(x, str)]
    name = lambda k: ctx.call("faction_name", k) if "faction_name" in ctx.h else k
    war, allies = lst("at_war_with"), lst("allies")
    met = [k for k in lst("met") if k not in war and k not in allies]
    lines = [f"At war ({len(war)}): " + (", ".join(map(name, war)) or "none"),
             f"Allied ({len(allies)}): " + (", ".join(map(name, allies)) or "none"),
             f"Met, not at war ({len(met)}): " + (", ".join(map(name, met)) or "none")]
    return _cap(lines), "diplomacy", []


def campaign_history(ctx, turns):
    n = max(1, min(20, int(turns)))
    rows = [r for r in ctx.journal if isinstance(r, dict)][-n:]
    if not rows:
        return "No journal for this campaign yet.", "campaign history", []
    lines = []
    for r in rows:
        line = (f"Turn {r.get('turn', '?')}: treasury {r.get('treasury', '?')}, income {r.get('income', '?')}, "
                f"net {r.get('net_income', '?')}")
        issued = []
        for x in r.get("issued") or []:
            if isinstance(x, dict):
                k = x.get("building") or x.get("skill") or x.get("kind")
                issued.append(ctx.building_name(k) if x.get("building") else
                              (ctx.h.get("skill_names") or {}).get(k, str(k)))
            else:
                issued.append(ctx.building_name(str(x)))
        if issued:
            line += "; Alfred issued: " + ", ".join(issued)
        if r.get("at_war_with"):
            line += f"; at war with {len(r['at_war_with'])}"
        lines.append(line)
    if len(rows) < 3:
        lines.append("(fewer than 3 turns recorded: no trend can be claimed)")
    return _cap(lines), "campaign history", []


LOOKUPS = {"find_name": find_name, "building_info": building_info, "unit_info": unit_info,
           "region_info": region_info, "character_info": character_info, "army_info": army_info,
           "diplomacy": diplomacy, "campaign_history": campaign_history}


def _check_args(name, args):
    schema = next(s["parameters"] for s in SCHEMAS if s["name"] == name)
    if not isinstance(args, dict):
        raise LookupError_("arguments must be an object")
    props = schema["properties"]
    extra = set(args) - set(props)
    if extra:
        raise LookupError_(f"unknown argument(s): {', '.join(sorted(extra))}")
    out = {}
    for k, p in props.items():
        if k not in args:
            raise LookupError_(f"missing argument: {k}")
        v = args[k]
        if p["type"] == "integer":
            if isinstance(v, bool) or not isinstance(v, (int, float, str)) or not str(v).strip().lstrip("-").isdigit():
                raise LookupError_(f"{k} must be an integer")
            v = int(v)
        elif not isinstance(v, str) or not v.strip() or len(v) > 200:
            raise LookupError_(f"{k} must be a non-empty string")
        if "enum" in p and v not in p["enum"]:
            raise LookupError_(f"{k} must be one of {', '.join(p['enum'])}")
        out[k] = v
    return out


def run(ctx, name, args):
    """-> (text, is_error, tuples, label). Never raises: a bad call is an error result the
    model can read and correct once."""
    if name not in LOOKUPS:
        return f"Unknown lookup {name!r}. Lookups: {', '.join(sorted(NAMES))}.", True, [], ascii_line(name)
    try:
        args = _check_args(name, args)
        text, label, tuples = LOOKUPS[name](ctx, **args)
        return text, False, tuples, ascii_line(label)
    except LookupError_ as e:
        return str(e), True, [], ascii_line(next(iter(args.values()), name) if isinstance(args, dict) and args else name)
    except Exception as e:  # a lookup bug must cost a fact, never the reply
        return f"lookup failed ({type(e).__name__}).", True, [], ascii_line(name)


# ------------------------------------------------------------------ prefetch
_SKILL_WORDS = ("skill", "points", "level up", "level-up", "levelup")
_DIP_WORDS = ("diplomacy", "allies", "allied", "factions", "at war", "who have i met", "met ")
_HIST_WORDS = ("last turn", "history", "what did you build", "what have you built", "how am i doing",
               "so far", "what did you do")


def _mentions(msg_n, name_n):
    return bool(name_n) and len(name_n) >= 4 and re.search(r"(^| )" + re.escape(name_n) + r"( |$)", msg_n)


def prefetch_calls(ctx, message):
    """Deterministic: which lookups the message plainly needs. Adds context only."""
    msg_n = norm(message)
    low = " " + str(message).casefold() + " "
    calls = []
    for r in ctx.regions:
        if _mentions(msg_n, norm(ctx.region_name(r["region"]))) or _mentions(msg_n, norm(r["region"])):
            calls.append(("region_info", {"region": r["region"]}))
    named_char = False
    for c in ctx.chars:
        if _mentions(msg_n, norm(ctx.char_name(c))):
            calls.append(("character_info", {"character": str(c.get("cqi"))}))
            named_char = True
    for a in ctx.armies:
        if _mentions(msg_n, norm(ctx.char_name(a))):
            calls.append(("army_info", {"army": str(a.get("cqi"))}))
    # buildings and units he owns or can order: the same name exists in several cultures
    seen = set()
    owned = [s.get("building") for r in ctx.regions for s in r.get("slots") or []]
    for k in owned + [u["building"] for u in ctx.offers]:
        chain = (ctx.levels.get(k) or {}).get("chain")
        for lk in ctx.d["chains"].get(chain) or [k]:
            n = norm(ctx.building_name(lk))
            if chain not in seen and _mentions(msg_n, n):
                seen.add(chain)
                calls.append(("building_info", {"building": lk}))
    useen = {norm(ctx.char_name(x)) for x in ctx.chars + ctx.armies}  # a lord's own unit is not news
    for a in ctx.armies:
        for u in a.get("units") or []:
            n = ctx.unit_name(u)
            if n and norm(n) not in useen and _mentions(msg_n, norm(n)):
                useen.add(norm(n))
                calls.append(("unit_info", {"unit": u}))
    if not named_char and any(w in low for w in _SKILL_WORDS):
        calls += [("character_info", {"character": str(c.get("cqi"))}) for c in ctx.chars
                  if isinstance(c.get("points"), int) and c["points"] > 0][:2]
    if any(w in low for w in _DIP_WORDS):
        calls.append(("diplomacy", {}))
    if any(w in low for w in _HIST_WORDS):
        calls.append(("campaign_history", {"turns": 5}))
    out, keys = [], set()
    for name, args in calls:
        k = (name, json.dumps(args, sort_keys=True))
        if k not in keys:
            keys.add(k)
            out.append((name, args))
    return out[:PREFETCH_MAX]


def prefetch(ctx, message):
    """-> (prompt block or "", tuples, [(name, label)]). Errors are left out: prefetch only adds."""
    parts, tuples, done, n = [], [], [], 0
    for name, args in prefetch_calls(ctx, message):
        text, err, tup, label = run(ctx, name, args)
        if err or n + len(text) > PREFETCH_CAP:
            continue
        parts.append(text)
        n += len(text)
        tuples += tup
        done.append((name, label))
    if not parts:
        return "", [], []
    return ("\n\nLOOKED UP FOR THIS MESSAGE (same snapshot as above):\n" + "\n".join(parts)), tuples, done


def merge_offers(ups, tuples):
    """Lookup tuples into the legal set validate() reads, deduped by (region, slot, building)."""
    have = {(u["region"], u["slot_idx"], u["building"]) for u in ups}
    out = list(ups)
    for u in tuples:
        k = (u["region"], u["slot_idx"], u["building"])
        if k not in have:
            have.add(k)
            out.append(u)
    return out


# ------------------------------------------------------------------ the loop
class Reply:
    def __init__(self, text="", calls=(), truncated=False, tokens=0):
        self.text, self.calls, self.truncated, self.tokens = text, list(calls), truncated, tokens


def _status(exc):
    return getattr(exc, "status", None)


def run_loop(adapter, ctx, parse, budget_s=BUDGET_S, max_rounds=MAX_ROUNDS, max_calls=MAX_CALLS,
             clock=time.monotonic, on_round=None, est_call_s=EST_CALL_S):
    """At most max_rounds tool rounds then a forced tool-less answer, inside budget_s from the
    first call. Before each call, tools go off when the time left is under the median call
    time so far. -> (decision, tuples, trace)."""
    start = clock()
    deadline = start + budget_s
    trace = {"model_calls": [], "lookups": [], "rounds": 0, "budget_cut": False, "mode": getattr(adapter, "mode", "")}
    times, tuples, cache, done_text = [], [], {}, []
    force = False
    for rnd in range(max_rounds + 1):
        est = statistics.median(times) if times else est_call_s
        tools_on = not force and rnd < max_rounds and (deadline - clock()) > est
        if not tools_on and not force and rnd < max_rounds:
            trace["budget_cut"] = True
        t0 = clock()
        try:
            resp = adapter.call(tools_on)
        except RuntimeError as e:
            if _status(e) == 429 and done_text:
                # a 429 mid-loop: no retry in a storm; answer from what was looked up
                trace["rate_limited"] = True
                trace["elapsed"] = clock() - start
                return ({"intent": "question", "skills": [], "buildings": [], "actions": [],
                         "reply": "The model is rate-limited right now, so here is what I looked up: "
                                  + " ".join(done_text)[:500]}, tuples, trace)
            raise
        times.append(clock() - t0)
        trace["model_calls"].append({"tools": tools_on, "s": round(times[-1], 3), "tokens": resp.tokens,
                                     "tool_calls": len(resp.calls)})
        if resp.calls and tools_on:
            trace["rounds"] += 1
            outs, labels, keys = [], [], set()
            for i, c in enumerate(resp.calls):
                k = (c["name"], json.dumps(c.get("args"), sort_keys=True, default=str))
                if i >= max_calls:
                    outs.append((f"Skipped: at most {max_calls} lookups per round.", True))
                    continue
                if k in keys or k in cache:
                    text, err = cache.get(k, ("", True))
                    outs.append(("(same lookup as before) " + text, err))
                    continue
                keys.add(k)
                text, err, tup, label = run(ctx, c["name"], c.get("args"))
                cache[k] = (text, err)
                outs.append((text, err))
                tuples += tup
                labels.append(label)
                trace["lookups"].append({"name": c["name"], "label": label, "error": err})
                if not err:
                    done_text.append(text.splitlines()[0] if text else "")
            if on_round and labels:
                try:
                    on_round(labels)
                except Exception:
                    pass  # the status line is garnish; never cost the reply
            adapter.add_results(resp, outs)
            continue
        if resp.truncated:
            raise RuntimeError("model response was truncated; no commands were issued")
        try:
            decision = parse(resp.text)
        except ValueError:
            # Mode B: a tool round's prose answer is not schema-bound; one forced JSON call
            if tools_on and getattr(adapter, "json_only_when_tools_off", False) and not force:
                force = True
                t0 = clock()
                resp = adapter.call(False)
                times.append(clock() - t0)
                trace["model_calls"].append({"tools": False, "s": round(times[-1], 3), "tokens": resp.tokens,
                                             "tool_calls": len(resp.calls)})
                decision = parse(resp.text)
            else:
                raise
        trace["elapsed"] = clock() - start
        trace["est"] = statistics.median(times)
        return decision, tuples, trace
    raise RuntimeError("tool loop ended without an answer; no commands were issued")  # unreachable


class OpenAIAdapter:
    """Gemini's OpenAI-compatible /chat/completions. Mode A: response_format on every call.
    Mode B: tool rounds without it, the tool-less call with it. A tool-less call after tool
    messages keeps the tools listed with tool_choice "none" so the history stays valid."""

    def __init__(self, post, url, model, system, prompt, schema, mode="A", effort=None):
        self.post, self.url, self.model, self.schema, self.effort = post, url, model, schema, effort
        self.mode = mode
        self.json_only_when_tools_off = mode == "B"
        self.messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]

    def payload(self, tools_on):
        p = {"model": self.model, "messages": list(self.messages), "temperature": 0}
        if self.effort is not None:
            p["reasoning_effort"] = self.effort
        history = any(m.get("role") == "tool" for m in self.messages)
        if tools_on:
            p["tools"], p["tool_choice"] = openai_tools(), "auto"
        elif history:
            p["tools"], p["tool_choice"] = openai_tools(), "none"
        if self.mode == "A" or not tools_on:
            p["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "alfred_decision", "strict": True, "schema": self.schema}}
        return p

    def call(self, tools_on):
        response = self.post(self.url, self.payload(tools_on))
        choices = response.get("choices") if isinstance(response, dict) else None
        choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
        msg = choice.get("message") if isinstance(choice.get("message"), dict) else {}
        calls = []
        for tc in msg.get("tool_calls") or []:
            fn = (tc or {}).get("function") or {}
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except (TypeError, json.JSONDecodeError):
                args = {"_unparsed": str(fn.get("arguments"))[:100]}
            calls.append({"id": tc.get("id"), "name": fn.get("name"), "args": args})
        usage = response.get("usage") if isinstance(response, dict) and isinstance(response.get("usage"), dict) else {}
        r = Reply(msg.get("content") or "", calls, choice.get("finish_reason") == "length",
                  (usage.get("prompt_tokens") or 0) + (usage.get("completion_tokens") or 0))
        r.raw = msg
        return r

    def add_results(self, resp, outs):
        self.messages.append(resp.raw)  # verbatim: unknown fields (thought signatures) included
        for c, (text, _err) in zip(resp.calls, outs):
            self.messages.append({"role": "tool", "tool_call_id": c["id"], "content": text})


class AnthropicAdapter:
    """Messages API: strict tools, tool_choice auto (never any/tool: 400 on current models),
    output_config.format on every call so a text reply is the final decision."""
    mode = "anthropic"
    json_only_when_tools_off = False

    def __init__(self, post, url, model, system, prompt, schema, effort="low"):
        self.post, self.url, self.model, self.system, self.schema = post, url, model, system, schema
        self.effort = effort
        self.messages = [{"role": "user", "content": prompt}]

    def payload(self, tools_on):
        p = {"model": self.model, "max_tokens": 8000, "system": self.system, "messages": list(self.messages),
             "output_config": {"effort": self.effort, "format": {"type": "json_schema", "schema": self.schema}}}
        history = len(self.messages) > 1
        if tools_on:
            p["tools"], p["tool_choice"] = anthropic_tools(), {"type": "auto"}
        elif history:
            p["tools"], p["tool_choice"] = anthropic_tools(), {"type": "none"}
        return p

    def call(self, tools_on):
        response = self.post(self.url, self.payload(tools_on))
        if not isinstance(response, dict):
            raise RuntimeError("model service returned no message; no commands were issued")
        if response.get("stop_reason") == "refusal":
            raise RuntimeError("Claude declined this request; no commands were issued")
        blocks = [b for b in response.get("content") or [] if isinstance(b, dict)]
        calls = [{"id": b.get("id"), "name": b.get("name"), "args": b.get("input")}
                 for b in blocks if b.get("type") == "tool_use"]
        text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        usage = response.get("usage") if isinstance(response.get("usage"), dict) else {}
        r = Reply("" if calls else text, calls, response.get("stop_reason") == "max_tokens",
                  (usage.get("input_tokens") or 0) + (usage.get("output_tokens") or 0))
        r.raw = response.get("content")
        return r

    def add_results(self, resp, outs):
        self.messages.append({"role": "assistant", "content": resp.raw})  # verbatim, thinking included
        results = []
        for c, (text, err) in zip(resp.calls, outs):
            block = {"type": "tool_result", "tool_use_id": c["id"], "content": text}
            if err:
                block["is_error"] = True
            results.append(block)
        self.messages.append({"role": "user", "content": results})  # results only, no text first

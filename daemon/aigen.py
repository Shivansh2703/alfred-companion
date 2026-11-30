#!/usr/bin/env python3
"""AI General daemon — watches the exchange dir, computes legal options from the
extracted rulebook, one LLM call per sweep (claude -p headless), writes validated
commands back for the mod to execute.

Usage: daemon/aigen.py            # run: Enter in this terminal = admin sweep (v1 hotkey)
       daemon/aigen.py --dry-run  # everything except the LLM call; prints the prompt
"""
import hashlib, inspect, json, os, re, select, ssl, subprocess, sys, tempfile, time, traceback, urllib.error, urllib.parse, urllib.request, uuid

_DAEMON_DIR = os.path.dirname(os.path.abspath(__file__))
if _DAEMON_DIR not in sys.path:
    sys.path.insert(0, _DAEMON_DIR)
from paths import (SetupError, check_setup, companion_manifest, data_dir, discover_exchange_dir,
                    find_game_manifest, game_build_id, game_version, write_exchange_hint)
import webui
import lookups

ROOT = os.path.dirname(_DAEMON_DIR)
EXCHANGE = discover_exchange_dir(required=False)
RULES = os.path.join(ROOT, "data", "rules.json")
PURPOSE_LABELS = os.path.join(ROOT, "data", "purpose_labels_vanilla.json")
STATE = TRIGGER = COMMANDS = CANDIDATES = None
SWEEP_REQUEST = CHAT_REQUEST = CHAT_REPLY = SETUP_REQUEST = EXECUTED = None
# TRANSCRIPT (not just the latest reply) — the in-game panel reads its scrollback straight out
# of this file, so no new exchange file has to exist before the game boots (Feral
# negative-lookup cache, docs/research/feral-file-visibility.md). If the panel fails to build,
# the old TriggerPopup path pops this same text and simply shows the history in a popup.
CHAT_HISTORY = os.path.join(data_dir(ROOT), "chat_history.json")  # survives a daemon restart
CHAT_KEEP = 10        # exchanges kept (both for Alfred's memory and for the panel scrollback)
CHAT_WRAP = 58        # chars per rendered row; chat_string rows do not wrap themselves
REPLY_CAP = 1200      # was 700 (a 58-char-wide window walled with text); CHAT_SYSTEM now
# invites an answer as long as the question needs, so the cap needs to be the panel's real
# ceiling, not an artificial second one — see _cap_reply for the truncation itself.
MAX_SKILL_OPTIONS = 12   # per character, keep the prompt terse
PROMPT_FX_MAX = 3        # effects shown per building option (rulebook keeps more)
# Below this, a building's gold figure is a side-effect rather than the reason to buy it, so
# no payback is computed and the payback rule does not apply to it. 5 not 1: the smallest real
# income buildings on both rulebooks are well above it, and the incidental effects seen are 1-3.
PAYBACK_MIN_GOLD = 5

PURPOSES = {"income", "growth", "public_order", "recruitment", "settlement_defence"}
STORED_PURPOSES = PURPOSES | {"unknown"}
_ACTIVE_PROFILE = None

MIN_SLOT_BREADTH = 3        # permitted slot templates below which a chain is a landmark, not an option
MAX_NEW_BUILD_OPTIONS = 8   # cheapest level-0 chains offered per empty slot, keep the prompt terse
MODEL_CONFIG = "alfred.local.json"


def bind_exchange(path):
    """Point every exchange-file global at one scripts directory."""
    global EXCHANGE, STATE, TRIGGER, COMMANDS, CANDIDATES
    global SWEEP_REQUEST, CHAT_REQUEST, CHAT_REPLY, SETUP_REQUEST, EXECUTED
    EXCHANGE = path or ""
    STATE = os.path.join(EXCHANGE, "aigen_state.json")
    TRIGGER = os.path.join(EXCHANGE, "aigen_trigger.txt")
    COMMANDS = os.path.join(EXCHANGE, "aigen_commands.lua")
    CANDIDATES = os.path.join(EXCHANGE, "aigen_candidates.lua")
    SWEEP_REQUEST = os.path.join(EXCHANGE, "aigen_sweep_request.txt")
    CHAT_REQUEST = os.path.join(EXCHANGE, "aigen_chat_request.txt")
    CHAT_REPLY = os.path.join(EXCHANGE, "aigen_chat_reply.txt")
    SETUP_REQUEST = os.path.join(EXCHANGE, "aigen_setup_request.txt")
    EXECUTED = os.path.join(EXCHANGE, "aigen_executed.txt")  # mod -> daemon: ids it has run


bind_exchange(EXCHANGE)


def _config_path():
    return os.path.join(data_dir(ROOT), MODEL_CONFIG)


def _credentials_path():
    return os.path.join(data_dir(ROOT), "alfred-credentials.json")


def _valid_base_url(value):
    """Return a safe endpoint base: HTTPS, or plain HTTP only to this machine."""
    if not isinstance(value, str) or not value:
        raise ValueError("model config base_url must be a non-empty URL")
    p = urllib.parse.urlparse(value)
    try:
        p.port  # reject malformed ports while this is still a config error
    except ValueError as e:
        raise ValueError("model config base_url has an invalid port") from e
    loopback = p.hostname in ("localhost", "127.0.0.1", "::1")
    if (p.scheme != "https" and not (p.scheme == "http" and loopback)) or not p.netloc \
       or p.username or p.password or p.query or p.fragment:
        raise ValueError("model config base_url must use HTTPS, or HTTP on localhost only")
    return value.rstrip("/")


def load_model_config():
    """Load the local-only provider choice. No file means the historical Claude path."""
    path = _config_path()
    legacy = os.path.join(ROOT, MODEL_CONFIG)  # pre-0.1.1 location; read until the next save
    if not os.path.exists(path) and os.path.exists(legacy):
        path = legacy
    if not os.path.exists(path):
        return {"provider": "claude", "model": "claude", "timeout_seconds": 240}
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            raw = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        raise ValueError(f"model config is unreadable: {e}") from e
    if not isinstance(raw, dict):
        raise ValueError("model config must be a JSON object")
    provider = raw.get("provider")
    model = raw.get("model")
    if provider not in ("claude", "ollama", "gemini", "openai_compatible", "anthropic"):
        raise ValueError("model config provider must be claude, ollama, gemini, openai_compatible, or anthropic")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model config model must be a non-empty string")
    timeout = raw.get("timeout_seconds", 240)
    if not isinstance(timeout, int) or timeout <= 0:
        raise ValueError("model config timeout_seconds must be a positive integer")
    config = {"provider": provider, "model": model, "timeout_seconds": timeout}
    if provider == "ollama":
        config["base_url"] = _valid_base_url(raw.get("base_url", "http://127.0.0.1:11434"))
    elif provider == "anthropic":
        config["base_url"] = ANTHROPIC_URL
        effort = raw.get("effort", "low")  # pre-picker configs have none: low, as before
        if effort not in dict(webui.CLAUDE_EFFORTS):
            raise ValueError("model config effort must be low, medium or high")
        config["effort"] = effort
        if raw.get("api_key_source") == "stored":
            config["api_key_source"] = "stored"
        else:
            config["api_key_env"] = "ANTHROPIC_API_KEY"
    elif provider in ("gemini", "openai_compatible"):
        config["base_url"] = _valid_base_url(raw.get(
            "base_url", "https://generativelanguage.googleapis.com/v1beta/openai" if provider == "gemini" else ""))
        source = raw.get("api_key_source")
        if source == "stored":
            config["api_key_source"] = source
        else:  # Existing explicit environment config remains supported.
            key_env = raw.get("api_key_env", "GEMINI_API_KEY" if provider == "gemini" else None)
            if not isinstance(key_env, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key_env):
                raise ValueError("model config api_key_env must be an environment-variable name")
            config["api_key_env"] = key_env
        effort = raw.get("reasoning_effort")
        if effort is None and provider == "gemini":
            # Defaults are model-specific; do not guess for an unfamiliar Gemini release.
            if model == "gemini-3.5-flash-lite": effort = "minimal"
            elif model.startswith("gemini-3.8-flash"): effort = "low"
            elif model.startswith("gemini-2.5"):
                effort = "low" if "pro" in model.lower() else "none"
        if effort is not None:
            if effort not in ("minimal", "none", "low"):
                raise ValueError("model config reasoning_effort must be minimal, none, or low")
            config["reasoning_effort"] = effort
        # Tool mode, chosen by the one-call probe when he presses Save/Test (test_model);
        # absent = prefetch only (docs/plans/2026-11-29-tool-use.md 5.2)
        if provider == "gemini" and raw.get("tool_mode") in ("A", "B"):
            config["tool_mode"] = raw["tool_mode"]
    return config


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


# His word 2026-11-29 00:22 ("yes" to the label; amends alfred-20261022-model-decides): the
# model states its reading of each message first; code sends orders and settings only on
# "request". Field order matters: intent comes before the order arrays.
INTENTS = ("request", "question", "chat")


def _schema_allowed():
    """Order fields the schemas carry, from the last chat prompt's permission table (Foundry
    rule 1: a switched-off type is not in the schema either). None (no prompt built yet, the
    sweep/eval callers of old) = every type, today's shape."""
    allowed = (_SCHEMA_PERMS or {}).get("allowed") or dict.fromkeys(CAPABILITIES, True)
    en = _ACTION_ENUMS or {}
    no_target = {"cheat_finish_build": "cheat_regions", "cheat_force_peace": "war_factions",
                 "cheat_confederate": "confed_factions"}  # a cheat with nothing to target is not offered
    return {"skills": allowed.get("skills"), "buildings": allowed.get("buildings"),
            "actions": [a for a, cap in ACTION_CAP.items() if allowed.get(cap)
                        and not (a in no_target and not en.get(no_target[a]))]}


def _decision_schema():
    on = _schema_allowed()
    props = {"intent": {"type": "string", "enum": list(INTENTS)}, "reply": {"type": "string"}}
    props.update({k: {"type": "array"} for k in ("skills", "buildings") if on[k]})
    # 11-29 final sweep: Gemini said "setting Eataine tax exempt" yet sent no action; with no
    # declared field its constrained output had nowhere to put actions or settings.
    if on["actions"]:
        props["actions"] = {"type": "array"}
    props["prefs"] = {"type": "object"}
    return {"type": "object", "properties": props,
            "required": ["intent", "reply"] + [k for k in ("skills", "buildings") if on[k]],
            "additionalProperties": True}


def _strict_decision_schema():
    """OpenAI strict json_schema: closed objects, every property required, typed arrays.
    Item keys are the ones validate() reads (cqi/skill/why; region/slot_idx/building/why) plus
    the prompt's advisory cost. Gemini keeps the loose _decision_schema()."""
    def obj(**props):
        return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}
    s, i = {"type": "string"}, {"type": "integer"}
    on = _schema_allowed()
    props = {"intent": {"type": "string", "enum": list(INTENTS)}, "reply": s}
    if on["skills"]:
        props["skills"] = {"type": "array", "items": obj(cqi=i, skill=s, why=s)}
    if on["buildings"]:
        props["buildings"] = {"type": "array", "items": obj(region=s, slot_idx=i, building=s, cost=i, why=s)}
    if on["actions"]:
        props["actions"] = {"type": "array", "items": _action_items_schema(obj, on["actions"])}
    return obj(**props)


def _action_items_schema(obj, names=None):
    """One closed object per typed action. Region keys and army cqis are enums from the last
    chat prompt's state (_ACTION_ENUMS); an empty or unknown list falls back to the plain type
    (an empty enum is an invalid schema). Tech is an enum only when the dump carries a complete
    research.available list (11-29 repack), else a plain string (the chunk checks it exists).
    Stance is the union of the armies' stances_ok when every army has one, else all eight."""
    en = _ACTION_ENUMS or {}
    def one(t, vals):
        return {"type": t, "enum": list(vals)} if vals else {"type": t}
    s, b = {"type": "string"}, {"type": "boolean"}
    items = {
        "set_tax_exempt": lambda: obj(action=one("string", ["set_tax_exempt"]),
                                      region=one("string", en.get("regions")), exempt=b, why=s),
        "start_research": lambda: obj(action=one("string", ["start_research"]),
                                      tech=one("string", en.get("techs")), confirm=b, why=s),
        "set_army_stance": lambda: obj(action=one("string", ["set_army_stance"]), army=one("integer", en.get("armies")),
                                       stance=one("string", en.get("stances") or ARMY_STANCES), why=s),
        "cheat_add_gold": lambda: obj(action=one("string", ["cheat_add_gold"]), amount={"type": "integer"}, why=s),
        "cheat_finish_build": lambda: obj(action=one("string", ["cheat_finish_build"]),
                                          region=one("string", en.get("cheat_regions")), slot_idx={"type": "integer"}, why=s),
        "cheat_force_peace": lambda: obj(action=one("string", ["cheat_force_peace"]),
                                         faction=one("string", en.get("war_factions")), why=s),
        "cheat_confederate": lambda: obj(action=one("string", ["cheat_confederate"]),
                                         faction=one("string", en.get("confed_factions")), why=s)}
    # no names = the first batch only: a cheat item is only ever built when the switch put it in `names`
    return {"anyOf": [items[n]() for n in (names or [a for a in ACTION_CAP if a not in CHEAT_KIND])]}


def _parse_decision(content, *, truncated=False):
    if truncated:
        raise RuntimeError("model response was truncated; no commands were issued")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("model response has no JSON content")
    text = content.strip()
    if text.startswith("```"):
        text = text.strip("`\n").removeprefix("json").strip()
    try:
        decision = json.loads(text)
    except json.JSONDecodeError as e:
        # A model without enforced structure sometimes wraps the object in a sentence.
        a, b = text.find("{"), text.rfind("}")
        try:
            decision = json.loads(text[a:b + 1]) if 0 <= a < b else None
        except json.JSONDecodeError:
            decision = None
        if decision is None:
            raise ValueError("model response is not valid JSON") from e
    if not isinstance(decision, dict):
        raise ValueError("model response must be a JSON object")
    return decision


def _ssl_context(cadata=None, runner=None):
    """Trusted-root TLS context. Never CERT_NONE, never check_hostname=False.
    On darwin with an empty default store (MEASURED on python.org builds — Box 1 step 4),
    fall back to the system root keychain exported via /usr/bin/security. `runner` is
    injectable so tests never spawn the real binary."""
    ctx = ssl.create_default_context(cadata=cadata) if cadata else ssl.create_default_context()
    if cadata is None and sys.platform == "darwin" and ctx.cert_store_stats()["x509_ca"] == 0:
        run = runner or subprocess.run
        result = run(
            ["/usr/bin/security", "find-certificate", "-a", "-p",
             "/System/Library/Keychains/SystemRootCertificates.keychain"],
            capture_output=True, text=True, check=True)
        ctx = ssl.create_default_context(cadata=result.stdout)
    return ctx


ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"


def _anthropic_decision_schema():
    """The strict shape plus the optional "prefs" field the chat instructions offer
    (alfred-20261022-prefs-model-decides); a closed schema without it would make settings
    changes impossible on this provider. Values are clamped in apply_model_prefs anyway."""
    schema = _strict_decision_schema()
    # no cheats key: cheats turn on only on the settings page, with his confirm
    schema["properties"]["prefs"] = {
        "type": "object", "additionalProperties": False,
        "properties": {"reserve_floor": {"type": "integer"},
                       "stance": {"type": "string", "enum": sorted(STANCES)},
                       "autonomy": {"type": "integer", "enum": sorted(AUTONOMY_STEPS)},
                       "capabilities": {"type": "object", "additionalProperties": False,
                                        "properties": {k: {"type": "boolean"} for k in CAPABILITIES
                                                       if k not in COMING_ORDERS}}}}
    if "diplomacy" not in COMING_ORDERS:  # 11-30 paid test: Sonnet set these and said diplomacy was on
        schema["properties"]["prefs"]["properties"]["diplomacy_orders"] = {
            "type": "object", "additionalProperties": False,
            "properties": {k: {"type": "boolean"} for k in DIPLOMACY_ORDERS}}
    return schema


def _anthropic_call(config, system, prompt, timeout):
    """Claude via the Messages API, stdlib HTTP like every other provider here (the app ships
    with no third-party libraries on Mac or Windows). Structured output pins the JSON shape;
    thinking stays on (current models reject turning it off) at low effort for a chat reply."""
    api_key = _stored_api_key("anthropic") if config.get("api_key_source") == "stored" \
        else os.environ.get(config.get("api_key_env", "ANTHROPIC_API_KEY"))
    if not api_key:
        raise RuntimeError("configured API key is unavailable; no commands were issued")
    payload = {"model": config["model"], "max_tokens": 8000, "system": system,
               "messages": [{"role": "user", "content": prompt}],
               "output_config": {"effort": config.get("effort", "low"),
                                 "format": {"type": "json_schema", "schema": _anthropic_decision_schema()}}}
    response = _http_json(config["base_url"], payload, timeout,
                          {"x-api-key": api_key, "anthropic-version": "2026-10-21"})
    if not isinstance(response, dict):
        raise RuntimeError("model service returned no message; no commands were issued")
    stop = response.get("stop_reason")
    if stop == "refusal":
        raise RuntimeError("Claude declined this request; no commands were issued")
    blocks = response.get("content") if isinstance(response.get("content"), list) else []
    content = "".join(b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text")
    usage = response.get("usage") if isinstance(response.get("usage"), dict) else {}
    tokens = (usage.get("input_tokens", 0) or 0) + (usage.get("output_tokens", 0) or 0)
    return content, stop == "max_tokens", tokens


def _http_json(url, payload, timeout, headers=(), context=None):
    body = json.dumps(payload).encode()
    request = urllib.request.Request(url, body, {"Content-Type": "application/json", **dict(headers)})
    opener = urllib.request.build_opener(
        _NoRedirect, urllib.request.HTTPSHandler(context=context or _ssl_context()))
    try:
        with opener.open(request, timeout=timeout) as response:
            return json.loads(response.read().decode())
    except urllib.error.HTTPError as e:
        err = RuntimeError(f"model service returned HTTP {e.code}; no commands were issued")
        err.status = e.code  # the tool loop ends on a 429 without retrying (plan section 7)
        raise err from e
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
        raise RuntimeError(f"model service request failed ({type(e).__name__}); no commands were issued") from e


def _key_field(provider):
    """One credentials file, one key per provider: Claude's key never stands in for Gemini's."""
    return "anthropic_api_key" if provider == "anthropic" else "api_key"


def _stored_api_key(provider="gemini"):
    try:
        with open(_credentials_path(), encoding="utf-8", errors="replace") as f:
            value = json.load(f).get(_key_field(provider))
    except (OSError, json.JSONDecodeError, AttributeError):
        return None
    return value if isinstance(value, str) and value else None


def _atomic_write_json(path, obj, mode, text=None):
    """Write a unique temp file in the same dir at `mode` then os.replace over `path` — a
    crash or concurrent reader never sees a partial file, and the mode is set before any
    content lands."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    data = text if text is not None else json.dumps(obj, indent=2, sort_keys=True) + "\n"
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path) or ".", prefix=os.path.basename(path) + ".tmp")
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(data)
        os.replace(tmp, path)
    except BaseException:
        try: os.remove(tmp)
        except OSError: pass
        raise


def _save_campaign_blob(path, cid, value):
    """Set blob[cid]=value in a multi-campaign JSON file, atomically. A file that exists but
    will not parse is moved aside (never deleted) so the other campaigns' data survives."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            blob = json.load(f)
    except FileNotFoundError:
        blob = {}
    except Exception:
        aside = f"{path}.corrupt-{time.strftime('%Y%m%d-%H%M%S')}"
        try: os.replace(path, aside)
        except OSError: pass
        print(f"  ({os.path.basename(path)} unreadable; kept as {os.path.basename(aside)})")
        blob = {}
    if not isinstance(blob, dict):
        blob = {}  # a pre-B5 flat list is discarded, not merged: it has no campaign
    blob[cid] = value
    _atomic_write_json(path, None, 0o644, text=json.dumps(blob))


def _write_setup_config(config, api_key=None):
    """Write only daemon-owned setup files; configuration intentionally has no secret."""
    if api_key is not None:
        try:
            with open(_credentials_path(), encoding="utf-8", errors="replace") as f:
                creds = json.load(f)
            creds = creds if isinstance(creds, dict) else {}
        except (OSError, json.JSONDecodeError):
            creds = {}
        creds[_key_field(config.get("provider"))] = api_key
        _atomic_write_json(_credentials_path(), None, 0o600, text=json.dumps(creds))
    _atomic_write_json(_config_path(), config, 0o600)


def forget_setup():
    for path in (_config_path(), os.path.join(ROOT, MODEL_CONFIG), _credentials_path()):
        try: os.remove(path)
        except FileNotFoundError: pass


def parse_setup_request(text):
    """Complete one-line JSON only. None means a torn request and must be retried."""
    if not text or not text.endswith("\n"):
        return None
    try: payload = json.loads(text)
    except json.JSONDecodeError: raise ValueError("setup request is not valid JSON")
    if not isinstance(payload, dict): raise ValueError("setup request must be a JSON object")
    return payload


def apply_setup_request(payload):
    if payload == {"action": "forget"}:
        forget_setup(); return
    if set(payload) - {"provider", "model", "base_url", "api_key", "reasoning_effort", "effort"}:
        raise ValueError("setup request has unknown fields")
    provider, model = payload.get("provider"), payload.get("model")
    if provider not in ("gemini", "ollama", "openai_compatible", "anthropic") or not isinstance(model, str) or not model.strip() or len(model) > 200:
        raise ValueError("setup provider or model is invalid")
    if provider == "anthropic":
        base_url, effort = ANTHROPIC_URL, None
        if model not in dict(webui.CLAUDE_MODELS) or payload.get("effort", "low") not in dict(webui.CLAUDE_EFFORTS):
            raise ValueError("setup Claude model or effort is invalid")
    elif provider == "gemini":
        base_url, effort = "https://generativelanguage.googleapis.com/v1beta/openai", "minimal"
    elif provider == "ollama":
        base_url, effort = "http://127.0.0.1:11434", None
    else:
        base_url, effort = payload.get("base_url"), payload.get("reasoning_effort")
        _valid_base_url(base_url)
        if effort not in (None, "minimal", "none", "low"):
            raise ValueError("setup reasoning_effort is invalid")
    key = payload.get("api_key")
    if provider == "ollama":
        if key is not None: raise ValueError("Ollama does not accept an API key")
        config = {"provider": provider, "model": model, "base_url": base_url, "timeout_seconds": 240}
    else:
        if key is None:
            key = _stored_api_key(provider)
        if not isinstance(key, str) or not key or len(key) > 1000:
            raise ValueError("setup API key is invalid")
        config = {"provider": provider, "model": model, "base_url": base_url, "api_key_source": "stored", "timeout_seconds": 240}
        if effort is not None: config["reasoning_effort"] = effort
        if provider == "anthropic": config["effort"] = payload.get("effort", "low")
        _write_setup_config(config, payload.get("api_key"))
        return
    _write_setup_config(config)


def request_decision(system, prompt, timeout_seconds=None):
    """Ask the configured model once and return only a complete JSON decision object."""
    config = load_model_config()
    started = time.monotonic()
    provider, model = config["provider"], config["model"]
    timeout = config["timeout_seconds"] if timeout_seconds is None else timeout_seconds
    tokens = "unavailable"
    if provider == "claude":
        try:
            result = subprocess.run(headless_argv(system, prompt), capture_output=True, text=True,
                                    timeout=timeout, stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired as e:
            raise RuntimeError("Claude timed out; no commands were issued") from e
        except FileNotFoundError as e:
            # No config file defaults to this provider (owner's own machine relies on that),
            # but a fresh install has no `claude` CLI at all — the historical default silently
            # assumed one exists. Caught here, not with a shutil.which precheck, so the same
            # line also covers the CLI vanishing between a check and this call.
            raise SetupError(
                "Alfred doesn't have a model yet. Set your model in the Alfred Companion app "
                "and press Save.") from e
        if result.returncode:
            raise RuntimeError(f"Claude exited {result.returncode}; no commands were issued")
        decision = _parse_decision(result.stdout)
    else:
        if provider == "ollama":
            url = config["base_url"] + "/api/chat"
            payload = {"model": model, "messages": [{"role": "system", "content": system},
                       {"role": "user", "content": prompt}], "stream": False,
                       "format": _decision_schema(), "think": False,
                       "options": {"temperature": 0, "num_ctx": 16384, "num_predict": 4096},
                       "keep_alive": 0}
            response = _http_json(url, payload, timeout)
            message = response.get("message") if isinstance(response, dict) else None
            content = message.get("content") if isinstance(message, dict) else None
            truncated = response.get("done_reason") == "length" if isinstance(response, dict) else False
            tokens = ((response.get("prompt_eval_count", 0) or 0) +
                      (response.get("eval_count", 0) or 0)) if isinstance(response, dict) else "unknown"
        elif provider == "anthropic":
            content, truncated, tokens = _anthropic_call(config, system, prompt, timeout)
        else:
            api_key = _stored_api_key(provider) if config.get("api_key_source") == "stored" \
                else os.environ.get(config["api_key_env"])
            if not api_key:
                raise RuntimeError("configured API key is unavailable; no commands were issued")
            url = config["base_url"] + "/chat/completions"
            payload = {"model": model, "messages": [{"role": "system", "content": system},
                       {"role": "user", "content": prompt}], "temperature": 0,
                       "response_format": {"type": "json_schema", "json_schema": {
                           "name": "alfred_decision", "strict": True,
                           "schema": _strict_decision_schema() if provider == "openai_compatible"
                           else _decision_schema()}}}
            if config.get("reasoning_effort") is not None:
                payload["reasoning_effort"] = config["reasoning_effort"]
            response = _http_json(url, payload, timeout,
                                  {"Authorization": "Bearer " + api_key})
            choices = response.get("choices") if isinstance(response, dict) else None
            choice = choices[0] if isinstance(choices, list) and choices else None
            message = choice.get("message") if isinstance(choice, dict) else None
            content = message.get("content") if isinstance(message, dict) else None
            truncated = choice.get("finish_reason") == "length" if isinstance(choice, dict) else False
            usage = response.get("usage") if isinstance(response, dict) else None
            tokens = ((usage.get("prompt_tokens", 0) or 0) + (usage.get("completion_tokens", 0) or 0)
                      if isinstance(usage, dict) else "unknown")
        decision = _parse_decision(content, truncated=truncated)
    print(f"model provider={provider} model={model} elapsed={time.monotonic() - started:.1f}s tokens={tokens}")
    return decision


# ------------------------------------------------------------------ hybrid tool use
# His word 2026-11-29 00:56 "yea agreed hybrid. try to keep it fast ~5 secs"; plan
# docs/plans/2026-11-29-tool-use.md. The chat path asks through request_with_tools; every other
# caller keeps request_decision's one-call contract.
BUDGETED_PROVIDERS = ("gemini", "anthropic", "openai_compatible")  # the ~5 s path (not the CLI, not Ollama)
_LAST_TRACE = None  # the last chat model call's tool trace (rounds, lookups, tuples, elapsed)


def tool_mode(config):
    """"anthropic", "A", "B" or None (prefetch only). Gemini needs the Save/Test probe first;
    the claude CLI eval path would need an MCP server and stays prefetch only."""
    if config.get("provider") == "anthropic":
        return "anthropic"
    if config.get("provider") == "gemini":
        return config.get("tool_mode")
    return None


def _api_key(config):
    key = (_stored_api_key(config["provider"]) if config.get("api_key_source") == "stored"
           else os.environ.get(config.get("api_key_env") or ""))
    if not key:
        raise RuntimeError("configured API key is unavailable; no commands were issued")
    return key


def _tool_adapter(config, system, prompt, mode=None, timeout=None):
    mode = mode or tool_mode(config)
    key, timeout = _api_key(config), timeout or config["timeout_seconds"]
    if mode == "anthropic":
        post = lambda url, payload: _http_json(url, payload, timeout,
                                               {"x-api-key": key, "anthropic-version": "2026-10-21"})
        return lookups.AnthropicAdapter(post, config["base_url"], config["model"], system, prompt,
                                        _anthropic_decision_schema(), effort=config.get("effort", "low"))
    post = lambda url, payload: _http_json(url, payload, timeout, {"Authorization": "Bearer " + key})
    return lookups.OpenAIAdapter(post, config["base_url"] + "/chat/completions", config["model"], system,
                                 prompt, _decision_schema(), mode, config.get("reasoning_effort"))


def request_with_tools(system, prompt, ctx, on_round=None, clock=time.monotonic):
    """request_decision plus up to 2 rounds of local read-only lookups inside a 4.5 s budget.
    -> (decision, lookup tuples, trace). No tool mode (CLI, Ollama, unprobed Gemini) or no ctx:
    exactly request_decision(system, prompt), trace None."""
    global _LAST_TRACE
    _LAST_TRACE = None
    config = load_model_config()
    mode = tool_mode(config)
    if mode is None or ctx is None:
        return request_decision(system, prompt), [], None
    started = time.monotonic()
    try:
        decision, tuples, trace = lookups.run_loop(
            _tool_adapter(config, system + lookups.TOOLS_NOTE, prompt, mode), ctx, _parse_decision,
            clock=clock, on_round=on_round)
    except RuntimeError as e:
        if getattr(e, "status", None) != 400:
            raise
        # the tool payload or its history was rejected (never measured live): the plain call
        # still answers, so a tool-shape bug costs the lookups, never the reply
        print(f"tools: HTTP 400 from provider={config['provider']} mode={mode}; plain call instead")
        return request_decision(system, prompt), [], None
    trace["tuples"] = tuples
    _LAST_TRACE = trace
    calls = trace["model_calls"]
    print(f"model provider={config['provider']} model={config['model']} tools={mode} "
          f"elapsed={time.monotonic() - started:.1f}s calls={len(calls)} rounds={trace['rounds']} "
          f"lookups={','.join(x['name'] for x in trace['lookups']) or '-'} budget_cut={trace['budget_cut']} "
          f"tokens={sum(c['tokens'] or 0 for c in calls)}")
    return decision, tuples, trace


TOOL_PROBE_PROMPT = 'Call find_name with query "Lothern" and kind "region".'


def probe_tool_mode(config):
    """ONE Gemini call carrying tools AND response_format (plan 5.2). -> (mode, decision, error):
    a tool call back = "A"; JSON that ignored the tools = "B" (decision kept for the model
    check); HTTP 400 = "B" pending the plain probe; anything else = no mode (prefetch only).
    Runs only from test_model (his Save or Test press), never at startup."""
    try:
        r = _tool_adapter(config, PROBE_SYSTEM, TOOL_PROBE_PROMPT, "A", PROBE_TIMEOUT).call(True)
    except RuntimeError as e:
        return ("B" if getattr(e, "status", None) == 400 else None), None, e
    if r.calls:
        return "A", None, None
    try:
        return "B", _parse_decision(r.text, truncated=r.truncated), None
    except (ValueError, RuntimeError) as e:
        return None, None, e


def _save_tool_mode(mode):
    """Record (or clear) the probed mode in the config file beside reasoning_effort."""
    try:
        with open(_config_path(), encoding="utf-8") as f:
            raw = json.load(f)
    except (OSError, json.JSONDecodeError):
        return
    if not isinstance(raw, dict) or raw.get("tool_mode") == mode:
        return
    raw.pop("tool_mode", None)
    if mode:
        raw["tool_mode"] = mode
    _atomic_write_json(_config_path(), raw, 0o600)


PROBE_SYSTEM = "Return only a JSON object."
PROBE_PROMPT = 'Return {"reply":"ok","skills":[],"buildings":[]}.'
PROBE_TIMEOUT = 30
_PROBE = None  # ((provider, model), ok, message) — one live call per helper start, again on Save


def _redact_probe_text(text):
    if not isinstance(text, str):
        return str(text)
    for key in (_stored_api_key("gemini"), _stored_api_key("anthropic")):
        if key:
            text = text.replace(key, "[redacted]")
    for env_name in ("GEMINI_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        val = os.environ.get(env_name)
        if val:
            text = text.replace(val, "[redacted]")
    return text


# Home page (plan docs/plans/2026-11-30-ui-build-plan.md): one classifier for both the chat-time
# problem alert (last_error) and the Save and test result line.
_PROBE_KIND = None  # kind of the last failed test: key / busy / net / ollama / other
STATUS_FILE = None  # set by _run_companion only, so tests and the dev loop never write his data dir


def _config_provider():
    try:
        return load_model_config().get("provider")
    except Exception:
        return None


def _error_kind(exc, provider=None):
    """key (401/403), busy (429, Claude's 529), ollama (Ollama not answering), net (no
    connection), other. Walks the cause chain: _http_json wraps HTTPError in RuntimeError."""
    text, code, offline, e = "", None, False, exc
    for _ in range(6):
        if e is None:
            break
        text += " " + str(e)
        if code is None:
            code = getattr(e, "status", None) if not isinstance(e, urllib.error.HTTPError) else e.code
        if isinstance(e, (urllib.error.URLError, ConnectionError, TimeoutError)) \
                and not isinstance(e, urllib.error.HTTPError):
            offline = True
        e = e.__cause__ or e.__context__
    if code is None:
        m = re.search(r"HTTP (\d{3})", text)
        code = int(m.group(1)) if m else None
    if code in (401, 403) or "API key is unavailable" in text:
        return "key"
    if code in (429, 529):
        return "busy"
    if offline or "request failed" in text or "timed out" in text.lower():
        return "ollama" if provider == "ollama" else "net"
    return "other"


def note_provider(ok, kind=None, provider=None):
    """Record a provider call's outcome for the page: last_error {kind, provider, time} on a
    failure, last_ok on a success (which clears the alert). Fail-soft; no-op outside the app."""
    if not STATUS_FILE:
        return
    try:
        status = _read_object(STATUS_FILE)
        if ok:
            status["last_ok"] = time.time()
        else:
            status["last_error"] = {"kind": kind or "other", "provider": provider, "time": time.time()}
        _atomic_write_json(STATUS_FILE, status, 0o600)
    except Exception as e:
        print(f"  (status not saved: {e})")


def last_error():
    """The chat-time provider error, only while it is newer than the last success."""
    status = _read_object(STATUS_FILE) if STATUS_FILE else {}
    err = status.get("last_error")
    if not isinstance(err, dict) or not isinstance(err.get("time"), (int, float)):
        return None
    ok_at = status.get("last_ok")
    if isinstance(ok_at, (int, float)) and ok_at >= err["time"]:
        return None
    return {"kind": err.get("kind"), "provider": err.get("provider")}


def _probe_message(exc):
    global _PROBE_KIND
    _PROBE_KIND = _error_kind(exc, _config_provider())
    text = _redact_probe_text(str(exc))
    if "HTTP 401" in text or "HTTP 403" in text:
        return "The model rejected the API key. Check it and Save again."
    if "HTTP 404" in text:
        return "That model is not available. Check the model name and Save again."
    if "HTTP 429" in text:
        return "The model is rate-limited. Wait a minute and Save again."
    lowered = text.lower()
    if "timed out" in lowered or "timeoutexpired" in lowered or "timeout" in lowered:
        return "The model did not answer in time. Check the connection and Save again."
    if "API key is unavailable" in text:
        return "Set your model and API key, then Save."
    return text or "The model test failed. Check the connection and Save again."


def probe_model():
    """One tiny request through the same path as a real decision. Issues no commands."""
    try:
        config = load_model_config()
    except ValueError as e:
        return False, str(e)
    if config["provider"] == "claude":
        return False, "Set your model and API key, then Save."
    try:
        decision = request_decision(PROBE_SYSTEM, PROBE_PROMPT, timeout_seconds=PROBE_TIMEOUT)
    except Exception as e:
        return False, _probe_message(e)
    if not isinstance(decision, dict) or "reply" not in decision:
        return False, "The model replied, but not in the shape Alfred needs."
    return True, "model check passed"


def test_model():
    """Run and cache the same harmless probe used by readiness checks and the dashboard."""
    global _PROBE, _PROBE_KIND
    _PROBE_KIND = None
    try:
        config = load_model_config()
    except ValueError as e:
        _PROBE_KIND = "key" if "key" in str(e).lower() else "other"
        return False, str(e)
    if config["provider"] == "claude":
        return False, "Set your model and API key, then Save."
    if config["provider"] == "gemini":
        ok, message = _test_gemini(config)
    else:
        ok, message = probe_model()
    _PROBE = ((config["provider"], config["model"]), ok, message)
    if ok:
        _PROBE_KIND = None
        note_provider(True)
    elif _PROBE_KIND is None:
        _PROBE_KIND = "other"
    return ok, message


def _test_gemini(config):
    """The model check and the tool-mode probe in one call when the endpoint takes tools plus
    response_format (the common case); a 400 falls back to the plain probe, and Mode B is kept
    only if that passes. Any failure clears the mode: prefetch only until the next Save/Test."""
    try:
        mode, decision, err = probe_tool_mode(config)
    except RuntimeError as e:  # e.g. no API key
        mode, decision, err = None, None, e
    if mode == "A":
        ok, message = True, "model check passed"
    elif mode == "B" and err is None:
        ok = isinstance(decision, dict) and "reply" in decision
        message = "model check passed" if ok else "The model replied, but not in the shape Alfred needs."
    elif mode == "B":
        ok, message = probe_model()
    else:
        ok, message = False, _probe_message(err)
    _save_tool_mode(mode if ok else None)
    return ok, message


def forget_api_key(provider=None):
    """Forget only the saved secret; provider choice and campaign data stay intact. With a
    provider, only that provider's key goes (the page's Forget key is per provider)."""
    global _PROBE
    if provider is None:
        try:
            os.remove(_credentials_path())
        except FileNotFoundError:
            pass
    else:
        try:
            with open(_credentials_path(), encoding="utf-8", errors="replace") as f:
                creds = json.load(f)
        except (OSError, json.JSONDecodeError):
            creds = None
        if isinstance(creds, dict) and _key_field(provider) in creds:
            creds.pop(_key_field(provider))
            _atomic_write_json(_credentials_path(), None, 0o600, text=json.dumps(creds))
        if provider != _config_provider():
            return  # the active setup's probe still holds: no fresh paid probe on the next page
    _PROBE = None


def _read_bytes(path):
    try:
        with open(path, "rb") as f:
            return f.read()
    except FileNotFoundError:
        return None


def _restore_bytes(path, data):
    if data is None:
        try: os.remove(path)
        except FileNotFoundError: pass
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path) or ".", prefix=os.path.basename(path) + ".tmp")
    os.fchmod(fd, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def save_setup(payload):
    """Write setup and run the test prompt; keep it only if the test passes (plan: "Provider,
    model, thinking time and key are saved only if the test passes"). On a fail the old config,
    credentials and probe come back byte for byte. Returns (ok, kind, message); kind is the
    failure class for the page's result line (key / busy / net / ollama / other)."""
    global _PROBE
    if payload == {"action": "forget"}:
        apply_setup_request(payload)
        _PROBE = None
        return True, None, ""
    saved = {p: _read_bytes(p) for p in (_config_path(), _credentials_path())}
    old_probe = _PROBE
    apply_setup_request(payload)  # a ValueError raises before anything is written
    ok, message = test_model()
    if ok:
        return True, None, message
    kind = _PROBE_KIND or "other"
    for path, data in saved.items():
        _restore_bytes(path, data)
    _PROBE = old_probe
    return False, kind, message


def save_reserve(cid, value):
    """The page's reserve field: per campaign, never below RESERVE_FLOOR_MIN."""
    prefs = load_prefs(cid)
    prefs["reserve_floor"] = max(int(value), RESERVE_FLOOR_MIN)
    save_prefs(cid, prefs)
    return prefs["reserve_floor"]


def ready_status():
    """Game folders, this companion's build, then a real model test. Ready means the test passed."""
    global _PROBE
    ok, message = check_setup()
    if not ok:
        return False, message
    try:
        verdict, build_message = build_gate(_expected_build_id())
        if verdict == "refuse":
            return False, build_message
    except SetupError as e:
        return False, str(e)
    try:
        config = load_model_config()
    except ValueError as e:
        return False, str(e)
    if config["provider"] == "claude":
        return False, "Set your model and API key, then Save."
    key = (config["provider"], config["model"])
    if _PROBE is None or _PROBE[0] != key:
        ok_p, msg_p = probe_model()
        _PROBE = (key, ok_p, msg_p)
    else:
        ok_p, msg_p = _PROBE[1], _PROBE[2]
    if not ok_p:
        return False, msg_p
    return True, "Alfred is ready. Start Warhammer III."

# skill display names, e.g. wh2_main_skill_hef_tyrion_army_buff_3 -> "Combined Elites".
# .cache is gitignored/per-machine extraction output — best-effort garnish for the prompt
# so the LLM sees names, not bare keys; rules.json (not this) is the durable rulebook.
SKILL_LOC_TSV = os.path.join(ROOT, ".cache", "loc", "text", "db", "character_skills__.loc.tsv")
SKILL_NAME_PREFIX = "character_skills_localised_name_"


def load_skill_names():
    """skill_key -> display name. Fails soft: missing/unreadable/malformed (non-UTF-8)
    file -> {} (options then show by bare key, still fully functional). Runs at import,
    so it must never raise — a bad loc TSV must never kill the daemon."""
    names = {}
    try:
        with open(SKILL_LOC_TSV, encoding="utf-8", errors="replace") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 2 and parts[0].startswith(SKILL_NAME_PREFIX):
                    names[parts[0][len(SKILL_NAME_PREFIX):]] = parts[1]
    except Exception:
        pass
    return names


SKILL_NAMES = load_skill_names()


_SKILL_FX = {}
_CAI = {}


def _cai_score(building_key, rules=None, have=0):
    """CA's own priority for this chain, DECAYED by how many already stand.

    The rulebook stores CA's pair [score_start, score_end] and this returned v[0] — the
    first-one score — always. That threw away the mechanism that makes CA's own AI build a
    BALANCED province instead of eight workshops: cai_construction_system_building_values
    carries per-province and per-faction LIMITS with discounts past them, and the score is a
    RANGE, not a number.

    Owner, 2026-09-01: "im sure CAI takes control and growth into account for buildings". He
    was right and this was the defect. MEASURED on the SFO rulebook, [first, saturated]:
        military 1500 -> 1100   (holds 73%)
        control  500  ->  250   (holds 50%)
        income   1000 ->  200   (holds 20%)
        growth   125  ->   20   (holds 16%)
    So in a province that already has two income buildings CA values the next CONTROL building
    (250) ABOVE the next income one (200) — and reading only the start score hid that
    completely, which is why control never won a ranking race no matter how much of it he
    already had. Income looked permanently twice as good as control.

    `have` is how many of this chain already stand in the province being ranked for. Linear
    interpolation over the first three, which is CA's own limit band shape rather than a curve
    invented here; past three the saturated score is used.

    GROWTH IS THE ONE PLACE WE DO NOT FOLLOW CA (see SYSTEM): 125 decaying to 20 is genuinely
    CA's opinion, and it is wrong for a human player because settlement levels gate 4099
    building levels and open up to 7 slots. That correction lives in the prompt, where it can
    be reasoned about, not smuggled into this function as a number with nothing behind it.
    """
    vals = _CAI.get("building_values") or {}
    # taught scores are consulted AFTER CA's own, never instead of them — but they must be
    # consulted even when CA's table is empty, which the first version got wrong by bailing
    # out on `vals` alone
    taught = _CAI.get("taught_values") or {}
    if not vals and not taught:
        return 0
    v = vals.get(building_key) or taught.get(building_key)
    if v is None and rules is not None:
        ch = (rules["buildings"]["levels"].get(building_key) or {}).get("chain")
        v = vals.get(ch) or taught.get(ch)
    if v is None and _RULES_CACHE:
        ch = (_RULES_CACHE["buildings"]["levels"].get(building_key) or {}).get("chain")
        v = vals.get(ch) or taught.get(ch)
    if not v:
        return 0
    start = v[0]
    end = v[1] if len(v) > 1 and v[1] is not None else start
    if not have:
        return start
    n = min(int(have), 3)
    return start + (end - start) * (n / 3.0)


_RULES_CACHE = None

# CA's own two constants for this, from cai_variables with their own descriptions:
#   CAI_VARIABLE_CONSTRUCTION_SYSTEM_VALUE_FOR_MONEY_CONSIDERATION_TARGET = 1000
#   CAI_VARIABLE_CNSTR_PRIORITY_OVER_COST_MODIFICATION                    = 0.1
CAI_VFM_TARGET = 1000
CAI_COST_WEIGHT = 0.1


def _cai_adjusted(building_key, cost, have=0):
    """CA's priority, adjusted for value for money the way their own AI does.

    Raw priority alone produced a monoculture: eight 6000g special colonies all scoring
    3000, crowding out everything affordable — checked, not assumed. Their value-for-money
    constants fix exactly that, treating 1000g as par and weighting cost at 0.1."""
    p = _cai_score(building_key, have=have)
    if not p or not cost:
        return p
    return p * (CAI_VFM_TARGET / float(cost)) ** CAI_COST_WEIGHT


def _cai_building(u, rules):
    """CA's own priority for this building chain, as a compact hint.

    Their campaign AI ships a start score per chain that decays as you build more of it
    (cai_construction_system_building_values, 2109 rows). It is the game designers' own
    ranking, which is a better prior than anything I could invent — and I previously told
    the owner this layer could not live in files. It could; CA had already written it down.
    Advisory only: it never changes what is legal."""
    # one lookup, shared with the ranking: this had a SECOND copy that consulted only CA's
    # own table, so a taught score ranked a building but then rendered as nothing
    score = _cai_score(u["building"], rules)
    if not score:
        return ""
    vals = _CAI.get("building_values") or {}
    lvl = rules["buildings"]["levels"].get(u["building"]) or {}
    is_ca = u["building"] in vals or lvl.get("chain") in vals
    v = [int(score)]
    # "est." when the number was derived rather than written by CA — Alfred should weigh a
    # 50%-accurate estimate slightly less than a designer's own figure
    return f", CA-priority {v[0]}" if is_ca else f", est. priority {v[0]}"


OPENING_PLAN = os.path.join(ROOT, "data", "opening_plan.json")


SANDBOX = os.path.join(ROOT, "tools", "sandbox.py")


def refresh_opening_plan(turns=40):
    """Recompute the build plan for the campaign as it stands now.

    Subprocess rather than an import: sandbox.py imports the daemon, so importing it back
    would be circular, and a crash in the planner must never take the daemon with it."""
    try:
        r = subprocess.run([sys.executable, SANDBOX, f"--turns={turns}"],
                           capture_output=True, text=True, timeout=60)
        if r.returncode != 0:
            print(f"  (plan not refreshed: {(r.stderr or '').strip()[-160:]})")
    except Exception as e:
        print(f"  (plan not refreshed: {e})")


def _opening_plan(state):
    """The sandbox's build order, but ONLY if it was computed for this campaign.

    A plan for another faction or another mod set is worse than no plan, so both are
    checked rather than assumed. Fails soft to None."""
    try:
        with open(OPENING_PLAN, encoding="utf-8", errors="replace") as f:
            p = json.load(f)
    except Exception:
        return None
    if p.get("faction") != (state or {}).get("faction"):
        return None
    try:
        if p.get("profile") != active_profile():
            return None
    except Exception:
        # active_profile now RAISES rather than guessing vanilla. This function's contract is
        # fail-soft, and "cannot tell which rulebook this is" is a good reason to distrust a
        # cached plan — but not a reason to take down the caller. The fail-CLOSED stop lives
        # in load_rules, where the choice of rulebook actually spends money.
        return None
    # A PLAN IS ONLY AS GOOD AS THE RULEBOOK IT WAS SEARCHED AGAINST. The profile can stay
    # the same while the legal move set changes underneath it — MEASURED 2026-09-01: after
    # the landmark and resource-slot filters landed, a plan computed twenty minutes earlier
    # was still recommending the Gold Mining Pit twice, so the prompt's own suggested order
    # named a building its option list no longer offered. The prompt contradicted itself.
    # Mtime rather than a stored fingerprint: the rulebook file IS the input, so "older than
    # its input" is exactly the staleness condition, and it needs no new field to drift.
    try:
        if os.path.getmtime(OPENING_PLAN) < os.path.getmtime(rules_path(active_profile())):
            return None
    except (OSError, RuntimeError):
        return None
    return p if p.get("plan") else None


def _skill_verdict(key):
    """CA tags skills USEFUL_ALWAYS or USELESS_ALWAYS. Surfacing the useless ones stops
    Alfred spending a real, irreversible skill point on something the game's own designers
    marked as worthless. Shown, not filtered — the enumerated set stays complete, so a bad
    tag costs a worse suggestion and never an unavailable option."""
    h = (_CAI.get("skill_hints") or {}).get(key, "")
    return " [CA: USELESS]" if "USELESS" in h else ""


def _skill_label(key, is_levelup=False, brief=False):
    """`brief` drops the effect text. Used only for a level-up whose skill is ALREADY spelled
    out on the character's `taken:` line directly above — MEASURED 2026-09-01, on a lord with
    five multi-level skills taken those repeats were 318 of the prompt's 1804 tokens, 18%,
    and prompt bloat costs option adherence (the reason the new-build list was deduped).
    Never applied to a skill the taken line truncated away: that line caps at 20 and the
    effects would then appear nowhere at all."""
    # em-dash, not parens: parens invite the model to echo "key (Name)" as the key
    label = f"{key} — {SKILL_NAMES[key]}" if key in SKILL_NAMES else key
    if brief:
        return label + (" (level-up)" if is_levelup else "")
    # What the skill DOES. Found 2026-09-01: a skill record carried only {tier, visible}, so
    # Alfred had been choosing skills BY NAME for half of what this mod does — the same
    # defect B3 fixed for buildings, never fixed here. Rendered in the game's own wording.
    fx = _SKILL_FX.get(key)
    if fx:
        parts = []
        for bit in fx.split(";")[:PROMPT_FX_MAX]:
            k, _, v = bit.rpartition(":")
            if not k or not _has_label(k):
                continue
            lbl = _label(k)
            parts.append(lbl.replace("{v}", v) if "{v}" in lbl else f"{lbl} {v}")
        if parts:
            label += " [" + ", ".join(parts) + "]"
    label += _skill_verdict(key)
    return label + " (level-up)" if is_levelup else label


def _rank_tag(rules, skill_key):
    """R1: advisory-only "(rank N+)" tag for a skill that carries a DB unlocked_at_rank gate
    (non-default = gate > 0). Never filters — see legal_skills for why."""
    gate = rules["skills"].get("rank_gate", {}).get(skill_key, 0)
    return f" (rank {gate}+)" if gate else ""


SYSTEM = """You are a competent, conservative campaign administrator for a Total War: \
Warhammer 3 player. You handle leftover admin only: unspent skill points and settlement \
building upgrades/new construction. Standard meta builds; never spend below the treasury \
reserve floor; \
when a building is bought FOR ITS INCOME, a payback longer than the campaign is a \
loss rather than a slow win. The campaign horizon to judge against is ABOUT 40 TURNS from \
now unless the player says otherwise — that number lived only in the planner, so the rule \
was stated without the yardstick it needs. Treat "pays back in 200 turns" as "do not buy", however \
affordable it looks, and say you are holding the money instead. That test applies ONLY \
to income: a building with no gold figure is bought for what it unlocks or defends, and \
is never refused for failing a test it was not taking. \
Prefer economy early because it compounds, and note CA prices a RECRUITMENT building equal \
to an income one at the same cost — do not treat military as a luxury. \
GROWTH AND CONTROL ARE NOT SIDE EFFECTS, they are what the rest of the province is built on. \
Growth accumulates into SETTLEMENT LEVELS, and 4099 building levels in this game are locked \
behind a minimum settlement level, while levels 4 and 5 open 5 and 7 more building slots. So \
a growth building buys BUILDING ACCESS AND SLOTS, not a little income — it raises the ceiling \
on every other building you will ever place there. It also carries army replenishment, so it \
sustains armies as well. Control keeps the province functioning at all: below zero it rebels \
and you can lose the settlement outright. \
CA'S OWN AI UNDERPRICES BOTH and you should not copy it: its valuation is what a building \
yields THIS TURN, which cannot see a compounding effect at all. Judge growth and control by \
what they unlock over the next 20-40 turns, not by their gold this turn. \
On skills, CA weights deepening an existing line at ~100:1 against \
starting a new one, so finish a line before opening another. CA's own AI weights control \
asymmetrically and so should you: +10 per \
point gained up to +2, but -50 per point that drops a province below zero, so never take a \
build that pushes control negative. Choose ONLY from the enumerated options given — never invent keys. \
When you refer to a faction, region, province, building or lord IN WORDS, use the display \
name the player sees on screen, never an internal key — the internal key exists only for \
commands, which you emit separately. \
CA'S OWN NUMBERS (its AI/advisor thresholds; advisory only, not orders): public order warns \
below -10 (act there, not later), calls revolt imminent below -70; pooled per PROVINCE not per region. Treasury < \
4000 warns, < 1000 while losing money is near-bankruptcy, <= 0 is bankruptcy; income bands \
2000/3000/6000 (low/moderate/substantial). Upkeep above 85% of income while losing money is \
CA's own overextension line, target back under 80. CA's own bar for a second army: one \
mobile army AND treasury >= 15000 AND not losing money AND >= 3 enemy mobile armies. Skills: \
CA weights deepening an existing line ~100:1 over opening a new one. Sieges cost the \
besieger too: 10%/turn attrition on both sides. Stances: Land Raid +200 general xp but -100 \
regional GDP/-5 growth/-5 PO; Set Camp +75 ambush defence, foreign replenishment; Forced \
March cannot recruit, -25 ambush defence; Channelling +15 Winds of Magic is HIGH-ELF-ONLY. \
High Elf: exempt from the confederation cooldown every other race pays; confederation needs \
Favour tier 5, +1 per confederation already done; Tyrion's Valiant Imperatives cost 40-150 \
Influence, no gold, 3-10 turn cooldowns; the four base rites are free once event-unlocked but share a 5-turn \
faction-wide cooldown on top of their own. CA prices all 19 strategic resources identically \
-- never claim gold outranks another resource because CA says so. \
Reply with ONLY a JSON object: {"skills": [{"cqi": <int>, "skill": "<key>", "why": "<8 \
words max>"}], "buildings": [{"region": "<key>", "slot_idx": <int>, "building": "<key>", \
"cost": <int>, "why": "<8 words max>"}]}. Empty lists are fine. No other text."""


# B13 (owner ruling 2026-08-31: "installed sfo overhaul ... the mod should work for vanilla
# and sfo"). Which extracted rulebook this campaign is played on. An overhaul rewrites the
# tables Alfred reads — MEASURED for SFO Grimhammer: 4233 vanilla building levels changed,
# 520 of them in COST, and 23 of those are High Elf buildings he can actually build. That
# matters more than missing options: buildings go through the game's OWN queue, so the game
# charges its price while validate() checked ours. A 5000g gate that really costs 10000
# would take him straight through the reserve floor while Alfred reported it was safe.
PROFILE_FILE = os.path.join(data_dir(ROOT), "profile")


EXTRACT_DB = os.path.join(ROOT, "tools", "extract_db.py")


def _extractor():
    """The extractor module, imported rather than duplicated — pack discovery and profile
    naming must agree between the tool that BUILDS a rulebook and the daemon that PICKS
    one, and two copies of that rule would eventually disagree."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("aigen_extract", EXTRACT_DB)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def active_profile():
    """The ruleset this campaign is played on.

    AUTO-DETECTED from the packs actually on disk (owner: "smaller incremental mods that
    are added in should be read by the llm and understood" — installing a mod has to change
    what Alfred knows without anyone editing a config). .cache/profile overrides it when
    present, which is the escape hatch for the one case detection cannot see: a mod that is
    downloaded but not enabled in the launcher. Nothing shipped tells us that — no CA script
    enumerates loaded packs (833 searched, 2026-08-31) and this Feral build's modified.log
    is stale (mtime June), so it is not evidence about tonight.

    A Workshop companion zip is Vanilla-locked: it must not auto-detect SFO from whatever
    else happens to sit in the game data directory."""
    man = companion_manifest(ROOT)
    if man is not None:
        if man.get("preset") != "vanilla":
            raise RuntimeError("companion preset is not vanilla — refusing to start")
        return "vanilla"
    try:
        with open(PROFILE_FILE, encoding="utf-8", errors="replace") as f:
            name = f.read().strip()
        if name:
            return name
    except OSError:
        pass
    try:
        ex = _extractor()
        return ex.profile_name(ex.discover_packs())
    except Exception as e:
        # FAIL CLOSED, not to vanilla. This used to return "vanilla" on any detection error,
        # and load_rules() would then happily load vanilla's rulebook — MEASURED 2026-09-01 by
        # injecting a RuntimeError: it printed "ruleset: vanilla (db.pack) — 5259 building
        # levels" and carried on. 520 buildings differ in COST between vanilla and SFO on this
        # machine (8000 -> 12500 among them), and buildings are issued into the game's OWN
        # queue, so the game charges SFO's price while validate() checked vanilla's. That takes
        # the owner through his reserve floor while the log says he is safe. load_rules' own
        # comment calls exactly this "the worst outcome available" — but its fail-closed guard
        # sat one function DOWNSTREAM of this fail-open, so it never fired.
        #
        # "vanilla" is still returned when detection SUCCEEDS and finds only the game's own
        # pack; that is a real answer. What is refused here is GUESSING vanilla after failing
        # to look.
        raise RuntimeError(
            f"pack detection failed, so which rulebook this campaign needs is unknown: {e}. "
            f"Refusing to guess vanilla — if SFO is installed, its prices are up to 2x "
            f"vanilla's and Alfred would spend against the wrong numbers. Fix the detection "
            f"or write the profile name into .cache/profile.") from e


def rules_path(profile):
    return RULES if profile == "vanilla" else os.path.join(
        ROOT, "data", f"rules_{profile}.json")


def purpose_labels(profile=None):
    """Reviewed Vanilla labels, bound to the exact loaded-rulebook input.

    A missing, malformed, changed, or non-Vanilla registry is deliberately indistinguishable
    from no labels.  The model never derives a purpose from effect text or a building name.
    """
    profile = profile if profile is not None else _ACTIVE_PROFILE
    if profile != "vanilla":
        return None
    try:
        with open(PURPOSE_LABELS, "rb") as f:
            raw = f.read()
        registry = json.loads(raw)
        with open(rules_path(profile), "rb") as f:
            rulebook = f.read()
    except (OSError, ValueError):
        return None
    coverage = registry.get("coverage") if isinstance(registry, dict) else None
    if not isinstance(registry, dict) or registry.get("schema_version") != 1 \
       or registry.get("rulebook_sha256") != hashlib.sha256(rulebook).hexdigest() \
       or not isinstance(coverage, dict) \
       or coverage.get("review_status") != "reviewed_offline_independent_approved":
        return None
    chains = registry.get("chains")
    if not isinstance(chains, dict):
        return None
    for label in chains.values():
        if not isinstance(label, dict) or label.get("purpose") not in STORED_PURPOSES \
           or not label.get("evidence"):
            return None
    return chains


def load_rules():
    try:
        profile = active_profile()
    except RuntimeError as e:
        # Same fail-closed reasoning as the rulebook-missing exit below: running on the wrong
        # prices is worse than not running. A clean message, not a traceback.
        # A4: SetupError (not sys.exit/SystemExit) so background mode (_run_companion)
        # can catch it and wait, instead of the whole companion dying silently.
        raise SetupError(str(e))
    path = rules_path(profile)
    if not os.path.exists(path) and companion_manifest(ROOT) is not None:
        raise SetupError(f"companion is missing its Vanilla rulebook ({os.path.basename(path)})")
    if not os.path.exists(path):
        # Build it. A new pack set means a rulebook that has never been extracted, and
        # making the owner run a tool by hand is exactly the per-campaign config this
        # project exists to remove. ~5s.
        print(f"ruleset {profile!r} has no rulebook yet — extracting it now")
        r = subprocess.run([sys.executable, EXTRACT_DB, f"--profile={profile}", "--fresh"],
                           capture_output=True, text=True)
        print("  " + (r.stdout.strip().replace("\n", "\n  ") or r.stderr.strip()[-400:]))
    if not os.path.exists(path):
        # FAIL CLOSED. Falling back to vanilla here would be the worst outcome available:
        # Alfred would run confidently on prices that are wrong by up to 2x, and under an
        # overhaul that takes the owner through his own reserve floor without saying so.
        raise SetupError(f"profile {profile!r} selected but {os.path.basename(path)} could not be "
                          f"built — run: tools/extract_db.py --profile={profile} --fresh")
    r = json.load(open(path, encoding="utf-8", errors="replace"))
    global _EFFECT_LABELS
    _EFFECT_LABELS = r.get("effect_labels") or {}
    global _SKILL_FX
    _SKILL_FX = (r.get("skills") or {}).get("fx") or {}
    global _ACTIVE_PROFILE, _CAI, _RULES_CACHE
    _ACTIVE_PROFILE = profile
    _CAI = r.get("cai") or {}
    _RULES_CACHE = r
    print(f"ruleset: {profile} ({r.get('source', 'unknown')}) — "
          f"{len(r['buildings']['levels'])} building levels")
    return r


def _lua_safe(s):
    """Model-authored strings (e.g. "why") get interpolated RAW into Lua source in the
    exec-channel code builder below (skill_cmds_as_exec) — not passed through lua_quote,
    which only escapes for a proper Lua string literal. A stray quote there breaks
    loadstring. Strip to a safe subset (no quotes at all) and cap length; used on every
    model-authored string embedded directly into generated Lua code."""
    # "/" is on the allowlist because Alfred writes "200 gold/turn" and stripping it left
    # "200 goldturn" in his log. It cannot break a Lua string literal and it cannot start
    # one: the characters that matter here are quotes, backslashes and newlines, and those
    # stay out. Anything not listed is dropped rather than escaped — an allowlist, so a
    # character nobody thought about is refused by default.
    return re.sub(r"[^A-Za-z0-9 _.,;:%+/-]", "", str(s))[:60]


def lua_quote(s):
    return ('"' + str(s).replace("\\", "\\\\").replace('"', '\\"')
            .replace("\n", "\\n") + '"')  # raw newline in a Lua string = syntax error


def write_candidates(rules, subtypes):
    """Per-subtype skill keys the mod probes has_skill against."""
    sk = rules["skills"]
    lines = ["return {"]
    for st in sorted(subtypes):
        set_key = sk["sets_by_subtype"].get(st)
        if not set_key:
            continue
        keys = []
        for item in sk["set_items"].get(set_key, []):
            node = sk["nodes"].get(item)
            if node and node["skill"]:
                keys.append(node["skill"])
        lines.append(f"  [{lua_quote(st)}] = {{")
        lines.extend(f"    {lua_quote(k)}," for k in sorted(set(keys)))
        lines.append("  },")
    lines.append("}")
    inplace_write(CANDIDATES, "\n".join(lines))


def inplace_write(path, content):
    """Rewrite content WITHOUT creating or renaming — the game must only ever see
    files that existed at its boot (Feral negative-lookup cache, measured 08-27).
    Half-read risk on the Lua side is self-healing: a torn commands file fails
    loadfile and is retried next tick."""
    with open(path, "r+" if os.path.exists(path) else "w", encoding="utf-8") as f:
        f.truncate(0)
        f.write(content)


def ensure_exchange_files():
    """Run while the game is CLOSED (or before boot): pre-create every file the
    game-side mod will ever read, so they exist at boot and stay poll-visible."""
    # No aigen_dev.lua: the mod stopped loading the dev hook on 2026-11-28 (check.sh guard),
    # so a player's folder no longer gets one.
    defaults = {TRIGGER: "init", COMMANDS: "return {}", CANDIDATES: "return {}",
                SWEEP_REQUEST: "init", CHAT_REQUEST: "init", CHAT_REPLY: "init",
                SETUP_REQUEST: "init", EXECUTED: ""}
    for path, content in defaults.items():
        if not os.path.exists(path):
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
            fd = os.open(path, flags, 0o600 if path == SETUP_REQUEST else 0o644)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(content)
            print(f"  pre-created {os.path.basename(path)}")
        if path == SETUP_REQUEST:
            os.chmod(path, 0o600)


def _skill_applicable(rec, faction, subculture):
    """A skill node or set restricted to a faction / subculture applies only inside it. Unknown
    faction or subculture (old dump) -> treated as applicable: fail open."""
    rec = rec or {}
    return ((not rec.get("faction") or faction is None or rec["faction"] == faction)
            and (not rec.get("subculture") or subculture is None
                 or rec["subculture"] == subculture))


def _skill_set_for(sk, subtype, faction, subculture):
    """Which node set this lord uses. Rulebooks with `subtype_sets`/`set_meta` can hold several
    sets per subtype (one per faction / subculture); prefer a set restricted to OUR
    faction/subculture, else an unrestricted one, else the first-wins `sets_by_subtype`."""
    default = sk["sets_by_subtype"].get(subtype)
    cands = (sk.get("subtype_sets") or {}).get(subtype) or ([default] if default else [])
    meta = sk.get("set_meta") or {}
    ok = [c for c in cands if _skill_applicable(meta.get(c), faction, subculture)]
    specific = [c for c in ok if (meta.get(c) or {}).get("faction") or (meta.get(c) or {}).get("subculture")]
    return (specific or ok or [default])[0]


def legal_skills(rules, char, state=None):
    """Enumerate legal next skills for one character. Returns [(key, tier, is_levelup), ...]
    — untaken options first (tier-sorted), then already-taken skills eligible for a
    level-up (skills are multi-level; measured 08-27, Tyrion's Combined Elites went
    2->3 on a taken skill). The mod's native add_skill self-refuses at max level, so
    over-offering a level-up that's actually maxed is safe. MAX_SKILL_OPTIONS caps the
    combined list, level-ups sorted after untaken options."""
    if not isinstance(char.get("skills"), list):
        return []  # candidates not yet probed
    sk = rules["skills"]
    state = state or {}
    fac, sub = state.get("faction"), state.get("subculture")
    set_key = _skill_set_for(sk, char["subtype"], fac, sub)
    if not set_key:
        return []
    taken = set(char["skills"])
    untaken, levelups = [], []
    for item in sk["set_items"].get(set_key, []):
        node = sk["nodes"].get(item)
        if not node or not node["skill"]:
            continue
        if not node.get("visible", True):
            continue
        if not _skill_applicable(node, fac, sub):
            continue  # restricted to another faction / subculture: never offered
        # R1: unlocked_at_rank is NOT a filter here (Synthesis §2: read-apis.md documents
        # character:rank() as 1-6, the DB gates go up to 21 — a live read is owed before
        # trusting either scale). A wrong blocking filter costs the owner every deep skill;
        # it is rendered as an advisory "(rank N+)" tag on the option line instead, below.
        is_taken = node["skill"] in taken
        if not is_taken:
            links = sk["parents"].get(item, [])
            # R1 fix, verified by reading 20590 vanilla character_skill_node_links rows:
            # REQUIRED (10470 rows) is a straight AND-prerequisite, SUBSET_REQUIRED (10120
            # rows) is a branch-merge OR-join satisfied once required_num_parents of them are
            # taken. The OLD code lumped every parent into one undifferentiated count
            # (need = required_num_parents or 1) — that already gave SUBSET_REQUIRED its
            # OR-join correctly, but silently UNDER-enforced REQUIRED: 7 vanilla nodes have
            # 2 REQUIRED parents with required_num_parents=0 (the field is only meaningful
            # for SUBSET_REQUIRED), so the old count-based check demanded only 1 of 2
            # mandatory parents. Treating link_type explicitly fixes both directions.
            # A pre-R1 rulebook stores a bare parent key; read it as REQUIRED so a stale
            # data/rules_*.json degrades to the old (stricter-or-equal) behaviour instead of
            # crashing the sweep — the same class of trap as the first-run rulebook gate.
            links = [(l, "REQUIRED") if isinstance(l, str) else tuple(l) for l in links]
            # a parent restricted to another faction/subculture can never be taken here, so it
            # neither blocks (REQUIRED) nor counts (SUBSET_REQUIRED)
            links = [(p, t) for p, t in links
                     if _skill_applicable(sk["nodes"].get(p), fac, sub)]
            required = [p for p, t in links if t == "REQUIRED"]
            subset = [p for p, t in links if t == "SUBSET_REQUIRED"]
            if any(sk["nodes"].get(p, {}).get("skill") not in taken for p in required):
                continue
            if subset:
                need = node.get("required_num_parents", 0) or 1
                have = sum(1 for p in subset
                           if sk["nodes"].get(p, {}).get("skill") in taken)
                if have < need:
                    continue
        # A SKILL WITH ONE LEVEL CANNOT BE LEVELLED UP. 4611 of 5810 skills cap at one, so
        # offering a level-up for every taken skill was offering a move the game cannot make
        # four times in five — the point spent on nothing, or the command refused. A skill
        # the caps table does not mention stays offerable: no effect rows is not evidence of
        # a one-level skill.
        if is_taken and sk.get("caps", {}).get(node["skill"], 99) < 2:
            continue
        (levelups if is_taken else untaken).append((node["skill"], node["tier"], is_taken))
    # RANK BY CA'S OWN USEFULNESS FIRST, tier second. Sorting by tier alone contradicted the
    # prompt beside it: Alfred is told CA weights a skill tagged useful-always at 100 against
    # a situational one at 1 and a useless one at 0.01, and then handed a list that ignored
    # the tags entirely. MEASURED on a rank-20 Prince: 12 slots held 3 USEFUL and 9 untagged
    # skills while FOUR more USEFUL ones were truncated away — Speed of Asuryan, both
    # Wardings, and Immortality. Tier stays the tie-break, since it encodes progression.
    def _useful_rank(skill_key):
        h = (_CAI.get("skill_hints") or {}).get(skill_key, "")
        if "USELESS" in h:
            return 2
        if "USEFUL" in h:
            return 0
        return 1

    untaken.sort(key=lambda x: (_useful_rank(x[0]), x[1]))
    levelups.sort(key=lambda x: (_useful_rank(x[0]), x[1]))
    # RESERVE ROOM FOR DEEPENING. Concatenating untaken + levelups and truncating meant
    # level-ups were never offered at all: this subtype's tree has 84 skills, so the 12
    # slots were always full of untaken ones before a single level-up was reached
    # (MEASURED 2026-09-01 — a lord with three multi-level skills taken saw zero of them).
    # That contradicted the prompt's own instruction, which tells Alfred that CA weights
    # deepening an existing line about 100:1 against starting a new one and to finish a line
    # before opening another. He was being told to deepen and never shown how.
    # Half the slots each, then whichever side has more tops up the remainder, so neither
    # kind can be starved and a short list is never padded with nothing.
    half = MAX_SKILL_OPTIONS // 2
    keep_lv = levelups[:half]
    keep_un = untaken[:MAX_SKILL_OPTIONS - len(keep_lv)]
    out = keep_lv + keep_un
    if len(out) < MAX_SKILL_OPTIONS:
        out += [x for x in levelups[half:]][:MAX_SKILL_OPTIONS - len(out)]
    return out


_RESOURCE_GATED = None


def resource_gated_chains(rules):
    """Chains that need a matching DEPOSIT, worked out from the permit data rather than named.

    The breadth heuristic (MIN_SLOT_BREADTH) asks how MANY slot templates permit a chain. That
    is the wrong question for resource buildings: a salt mine is permitted by 10 templates, so
    it sails past a threshold of 3 — but all 10 are salt slots. MEASURED 2026-09-01 on the SFO
    rulebook, an Empire level-1 settlement's ENTIRE option list was one salt mine, which the
    game refuses in any region without a salt deposit.

    The real question is what KIND of slot permits it. CA names its generic secondary
    templates `..._secondary_<resource>` (…_salt, …_gems, …_animals) and its one-off
    settlement templates `..._special_…_secondary`. A chain that ordinary slots accept is
    permitted across MANY different resource suffixes — a farm spans 139 templates covering
    animals, gems, medicine and the rest. A deposit-gated chain is permitted only by templates
    carrying ONE suffix, its own.

    MEASURED separation on this rulebook, six races: 0 of 168 ordinary chains have exactly one
    non-empty suffix; 36 of 58 resource chains do (the other 22 have breadth 0 and were
    already excluded). No overlap, so this is a gate and not a judgement call.

    CEILING, stated because it is a heuristic and heuristics rot: this reads CA's template
    NAMING. It is only ever the fallback — when the slot reports its own template, slot_allows
    answers exactly and this is not consulted. A mod that names templates differently loses
    the fallback and falls back in turn to breadth alone, i.e. today's behaviour.
    ponytail: naming-derived; the exact check supersedes it wherever a template is reported.
    """
    global _RESOURCE_GATED
    if _RESOURCE_GATED is not None:
        return _RESOURCE_GATED
    permits = ((rules or {}).get("buildings") or {}).get("slot_permits") or {}
    chain_sets = permits.get("chain_sets") or {}
    template_sets = permits.get("template_sets") or {}
    template_chains = permits.get("template_chains") or {}
    if not chain_sets or not template_sets:
        _RESOURCE_GATED = frozenset()
        return _RESOURCE_GATED
    # reverse index once: set -> templates, so each chain costs a few lookups instead of a
    # scan over every template
    by_set = {}
    for t, sets in template_sets.items():
        for st in sets:
            by_set.setdefault(st, []).append(t)
    out = set()
    for chain, sets in chain_sets.items():
        tmpl = set()
        for st in sets:
            tmpl.update(by_set.get(st, ()))
        tmpl.update(t for t, cs in template_chains.items() if chain in cs)
        sfx = set()
        for t in tmpl:
            if "_special_" in t:      # a one-off settlement slot says nothing about breadth
                continue
            m = re.search(r"_secondary(?:_(.+))?$", t)
            if m:
                sfx.add(m.group(1) or "")
        # build 25509431 added named-settlement slots with the resource as a prefix
        # (…_secondary_salt_al_haikk, …_wine_wurtbad) — same deposit, longer suffix; fold them
        # into the bare resource suffix or salt/wine stop looking single-resource.
        sfx = {s for s in sfx if not any(s != o and o and s.startswith(o + "_") for o in sfx)}
        if len(sfx) == 1 and "" not in sfx:
            out.add(chain)
    _RESOURCE_GATED = frozenset(out)
    return _RESOURCE_GATED


def slot_allows(chain, template, rules):
    """May this chain go in a slot carrying THIS template? None = cannot tell.

    The exact form of the question slot_breadth only approximates. Returns None rather than
    a guess when the slot reports no template (an old pack) or the rulebook has no permits
    index, so the caller keeps the heuristic instead of inventing an answer."""
    permits = ((rules or {}).get("buildings") or {}).get("slot_permits") or {}
    if not template or not permits:
        return None
    if chain in (permits.get("template_chains") or {}).get(template, ()):
        return True
    sets = set((permits.get("chain_sets") or {}).get(chain, ()))
    return bool(sets & set((permits.get("template_sets") or {}).get(template, ())))


def primary_level(region, levels):
    """The level of the region's PRIMARY slot building — the settlement itself.

    3850 of 5259 building levels gate on it (building_levels.primary_slot_building_
    building_level_requirement): the Handmaidens need a level-4 settlement, Hunters tier 3
    needs level 4. Returns None when the dump cannot say — an old pack with no slot "kind",
    or a region whose primary slot is empty — and every caller then declines to filter,
    because offering something the game refuses costs one wasted slot while dropping every
    option costs Alfred his whole answer."""
    for slot in region.get("slots", []) or []:
        if slot.get("kind") != "primary":
            continue
        b = slot.get("building")
        if b and b != "EMPTY" and b in levels:
            return levels[b].get("level")
    return None


def primary_ok(level_rec, prim):
    """Is this building allowed at a settlement of that level? Unknown level = allowed."""
    need = (level_rec or {}).get("primary_req")
    return need is None or prim is None or prim >= need


def _level_is_dead(levels, key):
    """True when this building level AND every level above it in its chain record no effect,
    no unit unlock and no opened slots — nothing recorded. Used for a prompt TAG only, never to
    filter (a garrison chain's benefit lives outside these fields). A stepping stone (empty itself, but a
    later level pays) is NOT dead. The VMP armoury/necromancers/ossuary chains are the
    case that found this (audit 2026-10-14 #9): 1000-6000 gold for nothing on build 25509431.
    Ceiling: only benefits recorded in rules.json count (not garrison tables)."""
    seen = 0
    while key and key in levels and seen < 30:
        v = levels[key]
        if v.get("fx") or v.get("unlocks") or v.get("opens_slots"):
            return False
        key, seen = v.get("next"), seen + 1
    return True


def dev_ok(level_rec, have):
    """Can the region pay this build's DEVELOPMENT POINT cost as well as its gold?

    739 building levels cost development points — the province growth pool — on top of
    gold, and High Elf settlement upgrades are among them. `have` is None until an installed
    pack dumps region.development_points, and None means allowed: the same fail-open rule as
    the settlement-level gate, because a refused build costs one slot while dropping every
    option costs Alfred his answer."""
    need = (level_rec or {}).get("dev_cost")
    return need is None or have is None or have >= need


def building_upgrades(rules, state):
    """Per owned slot with a building: its next level + cost."""
    levels = rules["buildings"]["levels"]
    # 2026-09-17 faction gate (alfred-20260917-faction-rules-affordability): _building_available
    # was only ever called from building_construction's new-build pool, so a settlement that
    # already carries a faction-locked chain (e.g. Aislinn's Dragonship Colony, captured or
    # inherited) kept offering its NEXT level to any faction with no faction check at all — the
    # race-token heuristic in building_construction never runs here. avail missing entirely
    # (old rulebook) fails OPEN, same convention as primary_ok/dev_ok above.
    avail = rules["buildings"].get("availability") or {}
    faction = state.get("faction")
    culture = state.get("culture")
    subculture = state.get("subculture")
    out = []
    for region in (state.get("regions") if isinstance(state.get("regions"), list) else []):
        if region.get("under_siege") is True:
            continue
        for slot in region["slots"]:
            b = slot["building"]
            if b == "EMPTY" or b not in levels:
                continue
            # mid-upgrade (`constructing`): already queued, same skip as building_construction
            if slot.get("constructing"):
                continue
            nxt = levels[b].get("next")
            # the next level can need a bigger settlement than this region has
            if nxt and not (primary_ok(levels.get(nxt), primary_level(region, levels))
                            and dev_ok(levels.get(nxt), region.get("development_points"))
                            and (not avail or _building_available(avail.get(nxt), faction,
                                                                   culture, subculture))):
                continue
            if nxt:
                out.append({"region": region["region"], "slot_idx": slot["idx"],
                            "building": nxt, "cost": levels[nxt]["cost"],
                            "turns": levels[nxt].get("turns", 1), "new": False,
                            "fx": levels[nxt].get("fx", ""),
                            "fx_scope": levels[nxt].get("fx_scope", ""),
                            "name": levels[nxt].get("name", ""),
                            "unlocks": levels[nxt].get("unlocks", 0),
                            "unlock_units": levels[nxt].get("unlock_units", ""),
                            "unlock_cp": levels[nxt].get("unlock_cp", 0),
                            "opens_slots": levels[nxt].get("opens_slots", 0),
                            "no_effect": _level_is_dead(levels, nxt),
                            # AN UPGRADE REPLACES what is there. Carrying the current
                            # building's income lets the prompt show the GAIN rather than
                            # the new building's absolute figure — see _fx_str.
                            "replaces_fx": (levels.get(b) or {}).get("fx", "")})
    return out


def _building_available(cond_list, faction, culture=None, subculture=None):
    """rules.json availability semantics (read + verified against HEF/TK keys):
    a building_key maps to a list of condition dicts (CA rows); it's available if ANY
    dict matches, and a dict matches when every field it sets (faction, culture,
    subculture) equals ours; an empty dict is unrestricted. Surprise: [{}] (unrestricted) is common on chains that are clearly faction-flavored
    by name — TK landmarks (wh2_dlc09_special_pyramid_settra, 6000g — harmless, priced
    out of the cheap cap), but also cheap ones (wh2_main_skv_farm_1 "skv" = Skaven,
    wh2_dlc09_tmb_growth_1 "tmb" = Tomb Kings, both 250g): real in-game restriction for
    those is by settlement/region TEMPLATE (which chains a slot's home settlement type
    offers), not by this availability table — rules.json doesn't capture that layer, so
    a HEF empty slot CAN surface a cheap Skaven-flavored option here. Per the owner's
    conservative instruction this is left as-is (not invented culture/template logic);
    flagging for a human decision, not silently patched."""
    # CA: one row per variant; available if ANY row matches; within a row every set
    # field must match, an empty field is a wildcard (fix1021-r3). Culture/subculture
    # unknown (None, legacy callers) can only satisfy a row through its faction. No
    # faction in the state at all = identity unknown: culture fields fail OPEN (the
    # pre-existing convention; faction-locked rows are still refused).
    ctx = {"culture": culture, "subculture": subculture}
    allowed = False
    for cond in cond_list or []:
        if cond.get("faction") and cond["faction"] != faction:
            continue
        if all(not cond.get(k) or cond[k] == ctx[k]
               or (cond.get("faction") and ctx[k] is None) or faction is None
               for k in ctx):
            if cond.get("disables"):
                return False    # a matching disables row vetoes any allowing row
            allowed = True
    return allowed


def _fx_has_positive(fx, tag):
    """F8: `fx` is CA's "key:value;key:value" effects string. A plain substring test
    (`tag in fx`) matches a NEGATIVE row too — e.g. `public_order_base:-2` — so 137
    building levels that HURT growth/control were being counted as growth/control seats
    and offers (wh2_main_def_slaves_1 among them). Only a key that STARTS WITH `tag` and
    carries a value > 0 counts."""
    for part in (fx or "").split(";"):
        k, _, v = part.partition(":")
        k = k.strip()
        if not k.startswith(tag):
            continue
        try:
            if float(v.strip()) > 0:
                return True
        except ValueError:
            continue
    return False


def building_construction(rules, state, prefs=None):
    """Empty slots: cheapest MAX_NEW_BUILD_OPTIONS level-0 chains available to our
    faction (same option set offered at every empty slot — faction doesn't vary)."""
    levels = rules["buildings"]["levels"]
    avail = rules["buildings"]["availability"]
    faction = (state.get("faction") or "")
    parts = faction.split("_")
    if len(parts) < 3:
        return []  # unrecognized faction-key shape: offer nothing rather than
        # skip the race filter, which would reopen the cross-faction leak below
    race = parts[2]   # "wh2_main_hef_eataine" -> "hef"
    # ponytail: race-token substring heuristic (rules.json availability doesn't gate
    # these chains by faction — see _building_available's surprise note) — closes the
    # cross-faction leak (Skaven farm offered to HEF) the owner vetoed. Ceiling: chains
    # that don't carry their race token in the key slip past it either way; real fix
    # needs region/settlement-template junctions extracted into rules.json.
    # A CHAIN THAT ONLY ONE SLOT IN THE GAME ACCEPTS IS NOT A GENERIC BUILD. Every slot
    # carries a slot_template, and slot_template_permitted_building_chains says which chains
    # each template takes; 644 chains are permitted by exactly one template, i.e. they are
    # landmarks and settlement-specific specials that exist in one region and nowhere else.
    # MEASURED 2026-09-01: they rank TOP on CA's own priority, so ranking by priority put
    # eight of them (Shrine of Khaine, Colony of Arnheim, Chamber of the Phoenix Crown...)
    # at the head of every empty-slot list and pushed out farm, court, barracks and worship
    # entirely. Those were dead options crowding out live ones.
    # Threshold 3, and the separation it sits in is wide, not marginal: across
    # hef/dwf/emp/grn/skv/def the ordinary chains run 5-139 permitted templates and no
    # "special" chain exceeds 2.
    # CEILING: this says a chain is buildable SOMEWHERE generic, not that it fits THIS slot.
    # The exact check needs the slot's own template, which the mod cannot report yet — that
    # is the real fix and this is the cheap one. Fails OPEN on an old rulebook with no
    # breadth map, since offering everything is the behaviour that was already shipping.
    breadth = rules["buildings"].get("slot_breadth") or {}

    res_gated = resource_gated_chains(rules)

    port_starts = {v["next"]: k for k, v in levels.items()
                   if "ruin" in k and v.get("next")}

    def _pool(template=None, port=False):
        """New secondary chains or first post-ruin port levels this faction may start.

        `template` = a slot whose own template the dump reported, in which case the EXACT permitted-chain check replaces the breadth
        heuristic — and a chain breadth excluded (a resource building, a landmark) is back in
        play, because in ITS slot it is perfectly legal. That recovery is the whole reason
        the mod reads slot:template_key(); filtering alone could only ever narrow."""
        for k, v in levels.items():
            if (k not in port_starts if port else v["level"] != 0) or \
                    "ruin" in k or f"_{race}_" not in k:
                continue
            # Port level 1 carries its culture requirement while its ruined predecessor
            # carries the faction availability that authorises rebuilding it.
            if not _building_available(avail.get(port_starts[k] if port else k), faction,
                                       state.get("culture"), state.get("subculture")):
                continue
            ch = v.get("chain") or k
            exact = slot_allows(ch, template, rules)
            if port and exact is not True:
                continue
            if exact is None:
                # No template reported, so the heuristic decides. TWO questions, not one:
                # how many templates permit this chain (breadth), and whether they are all
                # slots of a single resource kind (a deposit gate the count cannot see).
                if breadth and breadth.get(ch, 0) < MIN_SLOT_BREADTH:
                    continue
                if ch in res_gated:
                    continue
            elif not exact:
                continue
            yield k, v

    def _chain_of(key):
        return (levels.get(key) or {}).get("chain") or key

    def _rank(kv, have=None):
        # AFFORDABLE FIRST is applied by the caller; within that, CA's own adjusted priority
        # then cost. `have` counts what already stands in the province being ranked for, so
        # CA's own decay applies — the fifth workshop is not worth what the first was.
        n = (have or {}).get(_chain_of(kv[0]), 0)
        return (-_cai_adjusted(kv[0], kv[1]["cost"], n), kv[1]["cost"])

    opts = sorted(
        _pool(),
        # AFFORDABLE FIRST, then by CA's own priority, then by cost.
        #
        # MEASURED 2026-09-01 from CA's documented AI constants:
        #   CAI_VARIABLE_CNSTR_PRIORITY_OVER_COST_MODIFICATION = 0.1
        #   "how much should value for money count versus raw priority
        #    (0.0, not a bit, to 1.0, entirely)"
        # Their AI weights raw priority 90% against value-for-money 10%, so offering the
        # eight CHEAPEST chains was the opposite bias — mine, not the game's — and the best
        # building in a province could simply never appear.
        #
        # But ranking on priority ALONE was worse, and I checked before keeping it: it
        # filled every slot with 6000g special colonies of equal priority and hid every
        # affordable building. CA gets away with pure priority because affordability lives
        # elsewhere in their AI; here it has to live in the same place. So: what he can
        # actually afford, best-first — and if he can afford nothing, the cheapest anyway,
        # so he can still be told what to save for.
        key=_rank)
    # same floor build_prompt renders and validate() enforces (chat-set floor included)
    budget = (state.get("treasury") or 0) - effective_floor(
        state, prefs or {"reserve_floor": RESERVE_FLOOR_MIN})

    _shortlist_cache = {}

    def _family(k):
        # "wh3_dlc27_hef_special_colony_arnheim" -> "wh3_dlc27_hef_special_colony"
        return "_".join(k.split("_")[:5])

    def shortlist(template=None, prim=None, dev=None, have=None, port=False):
        """The offered set for one slot. Cached by template: templates repeat across slots,
        so rebuilding the pool per slot is the same answer at N times the cost.

        template=None keeps the faction-wide pool built above (breadth heuristic). A real
        template rebuilds it with the EXACT permitted-chain check, which both drops chains
        that cannot go there and RESTORES ones the heuristic excluded — a resource building
        or a landmark is perfectly legal in the slot it belongs to.
        """
        # CACHED ON EVERYTHING THAT CHANGES THE ANSWER. It used to key on `template` alone
        # while the settlement-level and development-point gates were applied by the CALLER,
        # AFTER this function had already truncated to the best 8 faction-wide. MEASURED
        # 2026-09-01 on the SFO rulebook: an Empire level-1 settlement saw ONE option and a
        # High Elf one saw its farm and public-order buildings vanish as the player got
        # RICHER — because expensive high-requirement chains became affordable, won the
        # priority race, and were then pruned to nothing. Ranking must choose among what is
        # LEGAL HERE, so the gates move inside.
        ck = (template, prim, dev, tuple(sorted((have or {}).items())), port)
        if ck in _shortlist_cache:
            return _shortlist_cache[ck]
        # Re-sorted with THIS province's counts even when the template is None: the
        # faction-wide `opts` order was computed with have={} and would otherwise ignore
        # everything he has already built here.
        pool = sorted(_pool(template, port) if template else _pool(port=port),
                      key=lambda kv: _rank(kv, have))
        pool = [kv for kv in pool if primary_ok(kv[1], prim) and dev_ok(kv[1], dev)]
        afford = [kv for kv in pool if kv[1]["cost"] <= budget]
        # DIVERSITY CAP. Checked at treasury 9000: without it the list was eight special
        # colonies of one family, all scoring within 8 points of each other — a monoculture
        # is not a choice. At most two per family, so he sees alternatives not synonyms.
        # RESERVED SEATS for growth and control. The decay above fixes their RELATIVE standing
        # as a province fills up, which was a real defect — but it cannot fix their BASE
        # ranking, and CA's base priorities are CA's preferences. MEASURED at a level-3 High
        # Elf settlement with the decay in place: the top eight came back ALL MILITARY, with
        # no growth or control option at all. Owner, 2026-09-01: "growht and control are some
        # of the most improtant mechanics in the game and both increase money and access to
        # better armies".
        #
        # Two measured reasons not to copy CA's ordering here:
        #  - GROWTH: CA scores it 125 against a barracks' 1500, but growth buys SETTLEMENT
        #    LEVELS, and 4099 building levels are gated on settlement level while levels 4-5
        #    open 5 and 7 more slots. CA's number is what a building yields THIS TURN and
        #    cannot see a compounding effect. (Checked whether AI growth cheats explain the
        #    low score — they do not: the only AI growth bonus is hordebuilding_growth_core,
        #    which is for HORDE factions, not settled ones.)
        #  - CONTROL: the HUMAN carries wh_main_effect_public_order_difficulty_level, ranging
        #    -8 to +1 across difficulty settings; the AI carries no equivalent. CA's control
        #    priority is calibrated for something that never faces the penalty the player
        #    does.
        #
        # A SEAT, not a boost. Inventing a multiplier above military would be a number with
        # nothing behind it; one reserved slot each guarantees he is OFFERED the choice, and
        # the prompt carries the reasons to weigh it. Same shape as the diversity cap below,
        # which exists because a monoculture is not a choice either.
        # ADDED, NOT SUBSTITUTED — and that distinction was found by the eval, not by thought.
        # The first version put the reserved options at the FRONT of the pick loop, so they
        # consumed two of the eight slots and EVICTED two better ones. MEASURED: "build the
        # best economy building you can, go" then failed, because the Elven Craftsman Alfred
        # correctly asked for had been pushed off the list and the validator refused it. A
        # guarantee that removes the obvious right answer is not a guarantee, it is a bug.
        # So the normal ranking fills the list first and the seats are appended after, costing
        # two extra prompt lines and no options at all.
        picked, fam = [], {}
        for kv in afford:
            f = _family(kv[0])
            if fam.get(f, 0) >= 2:
                continue
            fam[f] = fam.get(f, 0) + 1
            picked.append(kv)
            if len(picked) >= MAX_NEW_BUILD_OPTIONS:
                break
        if len(picked) < MAX_NEW_BUILD_OPTIONS:
            # top up with the cheapest unaffordable ones so he can still be told what to
            # save toward — a plan needs the thing that is out of reach today
            rest = sorted((kv for kv in pool if kv not in picked),
                          key=lambda kv: kv[1]["cost"])
            picked += rest[:MAX_NEW_BUILD_OPTIONS - len(picked)]
        for tag in ("province_growth", "public_order"):
            if any(_fx_has_positive(kv[1].get("fx"), tag) for kv in picked):
                continue
            for kv in afford:
                if _fx_has_positive(kv[1].get("fx"), tag) and kv not in picked:
                    picked.append(kv)
                    break
        _shortlist_cache[ck] = picked
        return picked

    # Empty ports start at the target after their ruined level, unlike secondary chains,
    # which start at level 0. They need both a known port kind and an exact template match;
    # primary and unknown slots still get no construction offers.
    out = []
    for region in (state.get("regions") if isinstance(state.get("regions"), list) else []):
        if region.get("under_siege") is True:
            continue
        # the shortlist is faction-wide, but whether a chain may START here depends on how
        # big this region's settlement is — so the level gate is applied per region, not
        # once when the shortlist is built
        prim = primary_level(region, levels)
        dev_have = region.get("development_points")
        # WHAT THIS PROVINCE ALREADY HAS, by chain. CA's limits are per-province and
        # per-faction (cai_construction_system_building_values), and the province is the scope
        # that decides whether the next one of a thing is still worth what the first was.
        have_here = {}
        for _r in (state.get("regions") or []):
            if _r.get("province") != region.get("province"):
                continue
            for _s in _r.get("slots") or []:
                b = _s.get("building")
                if b and b != "EMPTY":
                    c = _chain_of(b)
                    have_here[c] = have_here.get(c, 0) + 1
        for slot in region["slots"]:
            kind = slot.get("kind")
            if slot["building"] != "EMPTY" or kind not in ("secondary", "port"):
                continue
            # A slot with a construction already queued reads as EMPTY. When the mod says so
            # (`constructing`), it is occupied; an absent field changes nothing (fail open).
            if slot.get("constructing"):
                continue
            # BOX S: a LOCKED slot (settlement level hasn't unlocked it yet, mod-side
            # region:settlement():active_secondary_slots()) reads as EMPTY but the game
            # refuses any build into it. Refuse it here too, at the single place every
            # empty-slot option is generated, so it never enters `ups`/upgrade_options and
            # therefore never enters validate()'s legal_ups either.
            if slot.get("locked"):
                continue
            for k, v in shortlist(slot.get("template"), prim, dev_have, have_here,
                                  port=kind == "port"):
                out.append({"region": region["region"], "slot_idx": slot["idx"],
                            "building": k, "cost": v["cost"],
                            "turns": v.get("turns", 1), "new": True,
                            "fx": v.get("fx", ""),
                            "fx_scope": v.get("fx_scope", ""),
                            "name": v.get("name", ""),
                            "unlocks": v.get("unlocks", 0),
                            "unlock_units": v.get("unlock_units", ""),
                            "unlock_cp": v.get("unlock_cp", 0),
                            "opens_slots": v.get("opens_slots", 0),
                            "no_effect": _level_is_dead(levels, k)})
    return out


def recruit_candidates(rules, state):
    """Box C, daemon half, INERT (see src/lua/aigen_recruit.lua header — no capability row,
    so nothing calls this into a command yet).

    For each army in state["armies"] (shape {"cqi": int, "units": [unit_key,...]} — that
    field arrives from Box B; fail soft to [] if absent, same law as every other reader of
    data a sibling box owns), list the faction's recruitable unit keys (rules["units"]
    ["by_building"], keyed by building — B8's extractor, tools/extract_db.py:863) joined to
    the buildings currently standing, with cost and cp/cost ratio against the RULEBOOK'S OWN
    median ratio.

    ponytail: armies carry no region yet (that's a later box), so "buildings standing" is the
    union of buildings across every region in state instead of per-army locality — upgrade to
    per-army/per-region once armies report one.

    NEVER hardcode the median: docs/research/autoresolve.md measured it moves with the
    installed pack set (0.50 under SFO, ~1.0 vanilla) because SFO detaches cp from cost. It is
    computed here from whatever rulebook is actually loaded.
    """
    import statistics

    armies = state.get("armies") or []
    if not armies:
        return []

    units = rules.get("units", {})
    by_building = units.get("by_building", {})
    stats = units.get("stats", {})

    standing = set()
    for region in state.get("regions") or []:
        for slot in region.get("slots") or []:
            b = slot.get("building")
            if b and b != "EMPTY":
                standing.add(b)

    unit_keys = set()
    for b in standing:
        unit_keys.update(by_building.get(b, []))

    ratios = [u["cp"] / u["cost"] for u in stats.values()
              if u.get("cost") and u.get("cp")]
    median_ratio = statistics.median(ratios) if ratios else 0.0

    out = []
    for army in armies:
        candidates = []
        for unit_key in sorted(unit_keys):
            u = stats.get(unit_key) or {}
            cost = u.get("cost")
            if not cost:
                continue
            ratio = (u.get("cp") or 0) / cost
            candidates.append({"unit": unit_key, "cost": cost, "cp": u.get("cp"),
                                "ratio": ratio, "above_median": ratio >= median_ratio})
        out.append({"cqi": army.get("cqi"), "candidates": candidates,
                    "median_ratio": median_ratio})
    return out


def _disp(u):
    """The name the PLAYER sees, next to the key Alfred must emit.

    MEASURED 2026-09-01 01:2x: he asked Alfred to queue "the plaza". Alfred identified the
    right building from its effects but could not match the word, because the prompt carried
    only wh2_main_hef_order_1 while the game's tooltip says "Plaza". Names are in the loc
    tables and cost almost nothing to carry. The KEY stays first and unquoted so the model
    still copies it verbatim into a command.
    """
    n = u.get("name")
    return f' "{n}"' if n else ""


def _region_name(rules, key):
    """BOX E: the game's own onscreen name for a region key, or the key itself if the
    rulebook carries none (older rulebook, or the key is unknown). No shipped CA Lua idiom
    localises a region key directly (searched .cache/cascripts, none found), so this reads
    the loc table extract_db.py now pulls into rules['locations']['regions']."""
    return ((rules or {}).get("locations") or {}).get("regions", {}).get(key) or key


def _province_name(rules, key):
    """Same as _region_name, for provinces."""
    return ((rules or {}).get("locations") or {}).get("provinces", {}).get(key) or key


def _faction_name(state, key):
    """The player-visible faction name, dumped mod-side as state['faction_names'] (a
    key->name table covering the player faction plus every faction it has met — see
    src/lua/aigen.lua serialize_diplomacy/dump_state). Falls back to the raw key on an
    older pack that never dumped this."""
    if not key:
        return key
    return ((state or {}).get("faction_names") or {}).get(key) or key


def _edict_name(rules, key):
    """BOX D1 (fixed per review 61b7e4c): display name for an active region edict key
    (region:get_active_edict_key(), wh2_dlc11_vampire_coast_loyalty.lua:221 — dumped
    mod-side by Box M1).

    `rules['locations']['edicts']` is real CA loc now (extract_db.py loc_names(
    "provincial_initiative_records_localised_name_", ("provincial_initiative_records__",)))
    — 117 rows, e.g. wh2_main_edict_skv_devious_planning -> "Exploitative Planning", which
    the humaniser below got WRONG ("Devious Planning"). The humaniser survives only as a
    fail-open fallback for a key that dict doesn't carry (older rulebook, or a key it
    misses): strip the "edict_" marker and the short culture-code token that follows it."""
    name = ((rules or {}).get("locations") or {}).get("edicts", {}).get(key)
    if name:
        return name
    tail = key.split("edict_", 1)[-1] if key and "edict_" in key else (key or "")
    parts = [p for p in tail.split("_") if p]
    if len(parts) > 1 and len(parts[0]) <= 4:
        parts = parts[1:]
    return " ".join(p.capitalize() for p in parts) or key


def _corruption_label(rules, ptype):
    """BOX D1 (fixed per review 61b7e4c): CA's pooled-resource type key -> "<god>
    Corruption" for the corruption line (cm:get_highest_corruption_in_region(),
    lib_campaign_manager.lua:9808-9847, dumped by Box M1).

    `rules['locations']['corruption']` is real CA loc now (extract_db.py loc_names(
    "pooled_resources_display_name_", ("pooled_resources__",))) — 7 rows, e.g.
    wh3_main_corruption_khorne -> "Khorne Corruption". The humaniser below survives only as
    a fail-open fallback for a key that dict doesn't carry: strip CA's own
    "pooled_resource_corruption_"/"corruption_" prefix and title-case the remainder."""
    if not isinstance(ptype, str):
        return "Corruption"
    name = ((rules or {}).get("locations") or {}).get("corruption", {}).get(ptype)
    if name:
        return name
    s = ptype
    for pfx in ("pooled_resource_corruption_", "corruption_"):
        if pfx in s:
            s = s.split(pfx, 1)[-1]
            break
    s = s.replace("_", " ").title()
    return f"{s} Corruption" if s else "Corruption"


def _region_tags(rules, region, ups):
    """BOX D1: short non-default tags for one region line — climate suitability, capital,
    siege, active edict, and whether growth is banked for the primary slot's next level.
    Every source field is Box M1's, and every one fails open (list stays empty) when the
    dump predates it — see the module docstring's "old dumps render identically" rule."""
    tags = []
    suit = region.get("suitability")
    if isinstance(suit, str) and suit.startswith("suitability_"):
        lvl = suit[len("suitability_"):]
        if lvl in ("poor", "verypoor"):
            tags.append(f"climate {lvl}")
    if region.get("capital"):
        tags.append("CAPITAL")
    if region.get("under_siege"):
        tags.append("UNDER SIEGE")
    edict = region.get("edict")
    if edict:
        tags.append(f"edict: {_edict_name(rules, edict)}")
    if region.get("can_upgrade_dev"):
        prim_idx = next((s.get("idx") for s in region.get("slots", []) or []
                          if s.get("kind") == "primary"), None)
        if prim_idx is not None and any(
                u["region"] == region["region"] and u["slot_idx"] == prim_idx and not u["new"]
                for u in ups):
            tags.append("dev-points ready")
    return tags


_EFFECT_LABELS = {}


def _label(key):
    """The game's own wording for an effect key, e.g. economy_gdp_culture -> "Income
    generated". Falls back to the raw key: a missing label is less readable, never wrong."""
    return _EFFECT_LABELS.get(key, key)


def _has_label(key):
    """Does this effect have the game's own on-screen wording?

    BOX E audit, 2026-09-01: three effect keys (wh_rite_cost_hidden,
    wh_effect_siege_defending_defence, cap_hef_sea_guard) reached the prompt as bare
    "<key> <value>" — _label()'s fallback. They have no effects_description_ loc entry at
    all, in vanilla or any profile pack, which means the game itself never shows the player
    a name for them either. An effect hidden from the player in-game is hidden from Alfred
    too: this lets callers OMIT the bit rather than print a key the model would echo back as
    if it were meaningful."""
    return key in _EFFECT_LABELS


def _fx_str(u):
    """What a building does, for one option line: top effects, then what it unlocks.

    B8: a military building has NO effect rows — its value is the units it unlocks. Without
    that, barracks reads "cost 3000" next to "farm (cost 1000, +18 growth)" and the model
    deprioritises military with apparent evidence. 210 unit-unlocking buildings have no fx at
    all, so for them the unlock list is the ONLY thing on the line."""
    # Render effects in the GAME'S OWN WORDS, not raw keys. Owner 2026-09-01: Alfred was
    # reasoning over economy_gdp_culture:50 while the player's tooltip says "Income
    # generated: 50". The wording ships in the game's loc tables (17033 of them), so this
    # costs nothing to know and is what he actually sees on screen.
    parts = []
    for bit in (u.get("fx") or "").split(";")[:PROMPT_FX_MAX]:
        if not bit:
            continue
        key, _, val = bit.rpartition(":")
        if not key:
            parts.append(bit)
            continue
        if not _has_label(key):
            # No on-screen wording for this effect anywhere in the game's own loc — it is
            # hidden from the player in-game too, so it is omitted here rather than printed
            # as a bare key the model would treat as meaningful. See _has_label.
            continue
        lbl = _label(key)
        # GDP IS GOLD PER TURN, 1:1. B3 refused to say so — "GDP is an abstract contribution
        # CA aggregates with tax/tech/subculture, so a gold figure would be fabricated" —
        # and that was over-cautious. MEASURED 2026-09-01 against the live campaign:
        # faction_gdp_other 3000 + building GDP 625 + difficulty bonus 1000 = 4625 against a
        # reported 4905. The GDP term enters the total unscaled. "+400 gold/turn" is now a
        # statement of fact, and it is the number a spending decision actually turns on.
        if key.startswith("economy_gdp") and "_mod_" not in key and lbl.startswith("Income"):
            try:
                shown = float(val)
                if u.get("replaces_fx"):
                    # show the GAIN over what is being replaced, not the absolute
                    prev = 0.0
                    for pb in (u["replaces_fx"] or "").split(";"):
                        pk, _, pv = pb.rpartition(":")
                        if pk == key:
                            prev = float(pv)
                    shown -= prev
                if shown:
                    parts.append(f"{'+' if shown > 0 else ''}{int(shown)} gold/turn")
                continue
            except ValueError:
                pass
        parts.append(lbl.replace("{v}", val) if "{v}" in lbl else f"{lbl} {val}")
    # PAYBACK. cost / gold-per-turn is the number a spending decision actually turns on, and
    # it only became computable once the income formula was measured (GDP enters income 1:1).
    # Alfred could reason about "+175 gold/turn" and "cost 2500" separately all night; he
    # could not divide them, because until now nobody had established that the first was gold.
    def _gold(fx):
        g = 0.0
        for bit in (fx or "").split(";"):
            k, _, v = bit.rpartition(":")
            if k.startswith("economy_gdp") and "_mod_" not in k:
                try:
                    g += float(v)
                except ValueError:
                    pass
        return g

    # AN UPGRADE REPLACES the building already there, so its GAIN is the difference — not
    # the new building's absolute income. MEASURED 2026-09-01: the Harbour of Lothern
    # upgrade was being shown as "+400 gold/turn, pays back in 15 turns" when port_1
    # already produces 200, so the real figures are +200 and 30 turns. Every upgrade was
    # overstated by whatever the existing building already earned, and the payback with it.
    gold = _gold(u.get("fx")) - _gold(u.get("replaces_fx"))
    # MATERIALITY. The prompt tells Alfred that a payback longer than the campaign means "do
    # not buy" — so rendering a payback figure is what puts a building on trial. A building
    # with an incidental 1 gold/turn tweak is not "bought FOR ITS INCOME", but it used to
    # render as "pays back in 2500 turns" and read exactly like a building that is. Audit
    # finding, 2026-09-01: reachable on SFO, where military buildings carry small economy
    # side-effects vanilla's do not. Below the threshold the figure is simply not shown, which
    # returns the building to the prompt's own other branch — bought for what it unlocks or
    # defends, and never refused for failing a test it was not taking.
    if gold >= PAYBACK_MIN_GOLD and u.get("cost"):
        parts.append(f"pays back in {int(round(u['cost'] / gold))} turns")
    elif gold > 0:
        parts.append(f"+{gold:g} gold/turn (incidental)")
    # A settlement upgrade's real value is mostly the SLOTS it opens — level 4 gives 5,
    # level 5 gives 7 (MEASURED, campaign_building_chain_slot_unlocks). Without this a
    # 10000g settlement upgrade reads as a weak income building, when what it actually buys
    # is room for five more buildings. Appended BEFORE the join: the first version added it
    # to `parts` after they had already been joined, so it never appeared.
    if u.get("opens_slots"):
        parts.append(f"OPENS {u['opens_slots']} BUILDING SLOTS")
    fx = ", ".join(parts)
    if u.get("unlocks"):
        bit = "unlocks: " + (u.get("unlock_units") or f"{u['unlocks']} units")
        # COMBAT POTENTIAL of what it unlocks. B8 gave military buildings their unit NAMES
        # so they would not read as pure cost beside an economy building — but a name is not
        # a quantity, and Alfred still had no way to weigh "unlocks Sea Guard" against "+400
        # gold/turn". cp is CA's own measure of what a unit is worth in a fight, and it
        # prices ~1:1 against recruitment gold (exact for 44% of costed units), so the two
        # sides of that comparison are finally in comparable units.
        cp = u.get("unlock_cp") or 0
        if cp:
            bit += f" ({int(cp)} combat power)"
        fx = f"{fx}, {bit}" if fx else bit
    if not fx and u.get("no_effect"):
        # ANNOTATION ONLY, never a filter: rules.json holds no fx/unlocks/slots for this level
        # or any above it, but the benefit may live elsewhere (e.g. garrison troops in the
        # armed-citizenry tables), so "none recorded" is not "none in the game".
        fx = "(no effect found in game data)"
    return fx


# R2: 179 distinct effect_scope values exist (Synthesis §6); only tag the ones that change
# what the winning effect (fx's first, largest-magnitude key) means for THIS option's price —
# region_to_region_own is the common case and stays untagged. Everything else not listed here
# is left untagged too (proposal's own rule), not guessed at.
_SCOPE_TAGS = {
    "building_to_building_own": "this building only",
    "province_to_province_own_unseen": "province-wide",
    "region_to_province_own_unseen": "province-wide",
    "building_to_forces_own_regionwide_if_garrison": "only with a garrison",
}


def _fx_scope_tag(u):
    """`[province-wide]` etc. for the winning (first/biggest) effect in u["fx"], from the
    parallel "key:scope;key:scope" string extract_db.py emits. Untagged when the winning key
    carries no non-default scope, or when fx_scope has nothing for it (old rulebook)."""
    fx = u.get("fx") or ""
    if not fx:
        return ""
    top_key = fx.split(";", 1)[0].rpartition(":")[0]
    if not top_key:
        return ""
    for bit in (u.get("fx_scope") or "").split(";"):
        k, _, scope = bit.partition(":")
        if k == top_key:
            tag = _SCOPE_TAGS.get(scope)
            return f" [{tag}]" if tag else ""
    return ""


def _cai_cap_tag(rules, building_key, faction_counts, province_counts, province=None):
    """`[CA caps this chain at N per faction/province]` — only when the limit column is
    non-zero AND this chain is already at or over it (R3). Module-level (not a build_prompt
    closure) so it is directly testable."""
    ch = _chain_of(building_key, rules)
    lim = ((rules.get("cai") or {}).get("building_limits") or {}).get(ch) or {}
    pf_lim = lim.get("per_faction_limit") or 0
    if pf_lim > 0 and faction_counts.get(ch, 0) >= pf_lim:
        return f" [CA caps this chain at {pf_lim} per faction]"
    pp_lim = lim.get("per_province_limit") or 0
    if province is not None and pp_lim > 0 and province_counts.get(province, {}).get(ch, 0) >= pp_lim:
        return f" [CA caps this chain at {pp_lim} per province]"
    return ""


# CA's own synergy weights, MEASURED from cai_construction_system_synergy_levels. The scale
# is symmetric — low 0.15, medium_low 0.5, medium 0.75, high 2.5 — applied as a modifier to
# the candidate's priority. "absolute" is not on that scale: its row also carries a huge
# negative absolute_effect, i.e. a veto rather than a penalty, so it is kept separate.
SYNERGY_WEIGHT = {
    "cai_cs_synergy_level_low": 0.15,
    "cai_cs_synergy_level_medium_low": 0.5,
    "cai_cs_synergy_level_medium": 0.75,
    "cai_cs_synergy_level_high": 2.5,
    "cai_cs_negative_level_low": -0.15,
    "cai_cs_negative_level_medium_low": -0.5,
    "cai_cs_negative_level_medium": -0.75,
    "cai_cs_negative_level_high": -2.5,
    "cai_cs_negative_level_absolute": None,   # veto, not a penalty
}
SYNERGY_POLICY = "cai_cs_synergy_policy_default"   # the 294 universal rows


def _chain_of(key, rules=None):
    lv = ((rules or _RULES_CACHE or {}).get("buildings") or {}).get("levels") or {}
    return (lv.get(key) or {}).get("chain")


def _level_of(key, rules=None):
    lv = ((rules or _RULES_CACHE or {}).get("buildings") or {}).get("levels") or {}
    return (lv.get(key) or {}).get("level")


def _in_level_range(present_key, a_from, a_to, rules=None):
    """Is the building actually standing there inside the row's level range?

    The range endpoints are level KEYS, and the key suffix is not the level — a chain can
    start at _1/level 0 (farm) or at _3/level 3 (settlement_major). Both ends are therefore
    resolved through the same "level" int the present building is read with, so the
    comparison is in one set of units. An endpoint we cannot resolve widens the range
    rather than narrowing it: a missed veto is a build the model still has to justify,
    while a phantom veto silently removes a legal option."""
    lo = _level_of(a_from, rules) if a_from else None
    hi = _level_of(a_to, rules) if a_to else None
    cur = _level_of(present_key, rules)
    if cur is None:
        return True
    if lo is not None and cur < lo:
        return False
    if hi is not None and cur > hi:
        return False
    return True


def synergy_verdicts(state, rules):
    """CA's own read on each candidate chain, given what is ALREADY standing.

    Their construction AI does not score a building in isolation — it scores it against the
    province it would go in, and 319 of the 450 rows are NEGATIVE. Alfred scored every
    option alone, so the whole table sat in the rulebook unread: the single largest piece of
    CA's building judgement we had already extracted and were not using.

    Returns {(region, chain): (worst_weight_or_None, reason)}; None means CA vetoes it.

    ADVISORY, NOT ENFORCED. The verdict annotates the option and does not drop it: the
    scope/level matching here is READ off column names, never watched firing in-game, and a
    silent drop of a legal option is a worse failure than a note the model can weigh. Tighten
    to a hard filter only once real turns agree with it."""
    lv = ((rules or {}).get("buildings") or {}).get("levels") or {}
    syn = (_CAI or {}).get("synergies") or []
    if not syn or not isinstance(syn[0], dict):
        return {}          # pre-scope rulebook (list rows): nothing reliable to say
    # What is standing, by region and by province. The dump is a FLAT region list carrying
    # its own province field — the same shape building_upgrades reads — and the province
    # fallback matches build_prompt's exactly (an old pack predates the field, and a region
    # without one is its own province). Grouping differently here from the prompt would put
    # a province-scoped verdict on a line the model reads as a different province.
    by_region, by_province, prov_of = {}, {}, {}
    for region in (state.get("regions") if isinstance(state.get("regions"), list) else []):
        rk = region.get("region") or ""
        pk = region.get("province") or rk
        prov_of[rk] = pk
        present = [s.get("building") for s in region.get("slots", []) or []
                   if s.get("building") and s.get("building") != "EMPTY"]
        by_region[rk] = present
        by_province.setdefault(pk, []).extend(present)

    out = {}
    for row in syn:
        if row.get("policy") and row["policy"] != SYNERGY_POLICY:
            continue
        w = SYNERGY_WEIGHT.get(row.get("level"))
        if row.get("level") not in SYNERGY_WEIGHT:
            continue
        for rk, present in by_region.items():
            pool = present if row.get("scope") == "region" else by_province.get(prov_of.get(rk, ""), [])
            hit = next((k for k in pool if _chain_of(k, rules) == row["a"]
                        and _in_level_range(k, row.get("a_from"), row.get("a_to"), rules)), None)
            if not hit:
                continue
            reason = _disp_name(hit, lv)
            key = (rk, row["b"], row.get("b_from") or "", row.get("b_to") or "")
            # a veto outranks any weight; otherwise the most negative reading wins, so a
            # candidate is never sold on a bonus that a penalty in the same province cancels
            rank = float("-inf") if w is None else w
            prev = out.get(key)
            if prev is None or rank < (float("-inf") if prev[0] is None else prev[0]):
                out[key] = (w, reason)
    return out


def _disp_name(key, levels):
    return (levels.get(key) or {}).get("name") or key


def _syn_note(building_key, regions, verdicts, rules=None):
    """CA's own verdict on putting this chain in these regions, as a short prompt suffix.

    NEW options are collapsed across every empty slot in the prompt (one line for all of
    them), so a verdict that differs by region has to name the region or it would read as a
    blanket claim. Upgrades pass a single region and get the short form."""
    ch = _chain_of(building_key, rules)
    if not ch:
        return ""
    return _syn_note_for_chain(ch, regions, verdicts, rules, building_key)


def _syn_note_for_chain(ch, regions, verdicts, rules=None, building_key=None):
    """The rendering half, keyed by chain so its precedence is assertable on its own."""
    # The row's CANDIDATE side is level-ranged too, and it is the level being BUILT that has
    # to fall inside it. Ignoring this read "never build a level-1 court in a minor
    # settlement" as "never own a court there", and vetoed the upgrade of one already
    # standing — the opposite of what CA wrote.
    hits = [(r, v) for (r, c, bf, bt), v in verdicts.items()
            if c == ch and r in regions
            and (building_key is None or _in_level_range(building_key, bf, bt, rules))]
    if not hits:
        return ""
    vetoes = [r for r, (w, _) in hits if w is None]
    if vetoes:
        why = next(why for _, (w, why) in hits if w is None)
        where = "" if len(regions) == 1 else " in " + ",".join(
            _region_name(rules, r) for r in vetoes)
        return f", CA'S AI NEVER BUILDS THIS{where} (alongside {why})"
    # no veto: report the strongest signed weight, which is what CA would actually apply
    r, (w, why) = max(hits, key=lambda h: abs(h[1][0]))
    where = "" if len(regions) == 1 else f" in {_region_name(rules, r)}"
    verb = "rates this higher" if w > 0 else "rates this lower"
    return f", CA's AI {verb}{where} ({w:+.2f}, alongside {why})"


def _stance_name(raw):
    """MILITARY_FORCE_ACTIVE_STANCE_TYPE_DEFAULT -> "default".

    NOT a loc lookup: searched .cache/cascripts for a shipped idiom that localises a stance
    type (grepped for MILITARY_FORCE_ACTIVE_STANCE_TYPE, military_force_stance, stance_name,
    current_stance across script/_lib/*.lua) and campaign_stances_tables itself carries no
    localised_fields in the schema — nothing shipped names these for the player. This is a
    plain string fallback, stated as one: strip CA's constant prefix and lowercase, never
    presented as the game's own wording."""
    if not raw or not isinstance(raw, str):
        return "unknown stance"
    s = raw
    for pfx in ("MILITARY_FORCE_ACTIVE_STANCE_TYPE_", "MILITARY_FORCE_STANCE_TYPE_"):
        if s.startswith(pfx):
            s = s[len(pfx):]
            break
    return s.lower().replace("_", " ") if s else "unknown stance"


def situation_lines(state, rules=None, cap_armies=4):
    """BOX B: the SITUATION block — war list + a few armies. Capped ~6 lines total.

    FAIL SOFT, not fail open: an older pack's dump has no 'armies'/'diplomacy' keys at all
    (mod-side reads never shipped), and this must render NOTHING, not a crash and not a
    misleading "0 armies, at peace with everyone". Presence of the key, not its content, is
    the fail-open/fail-soft boundary here — the mod side already turned "API missing" into
    "field absent" (src/lua/aigen.lua serialize_armies/serialize_diplomacy)."""
    armies = state.get("armies")
    dip = state.get("diplomacy")
    if not isinstance(armies, list) or not isinstance(dip, dict):
        return []
    war = dip.get("at_war_with")
    war = war if isinstance(war, list) else []
    lines = ["\nSITUATION:"]
    war_names = [_faction_name(state, k) for k in war]
    lines.append("At war with: " + (", ".join(war_names) if war_names else "nobody"))
    # R3: CA's own construction-budget weight for the state we're actually in (war/peace
    # already computed above, no new dump field needed) — one line, advisory only.
    tmpl = ((rules or {}).get("cai") or {}).get("templates") or {}
    ctx = "war" if war_names else "peace"
    w = tmpl.get(ctx)
    if w:
        lines.append(
            f"CA's own AI, {'at war' if ctx == 'war' else 'at peace'}, would weight "
            f"military {w.get('military', 0)} / defence {w.get('defence', 0)} / "
            f"support {w.get('support', 0)} of its construction budget (advisory).")
    # BOX D1 (M3 dump: upkeep, ap_pct, is_armed_citizenry). A militia force
    # (military_force:is_armed_citizenry(), lib_campaign_invasion_manager.lua:1227) is a
    # garrison auto-raise, not a force he commands — counting it in "{N} armies" alongside
    # his real stacks was the wrong number to hand the model, so it gets its own tally.
    n_militia = sum(1 for a in armies if isinstance(a, dict) and a.get("is_armed_citizenry"))
    n_regular = len(armies) - n_militia
    militia_str = f", +{n_militia} militia" if n_militia else ""
    lines.append(f"{n_regular} armies{militia_str}:")
    for a in armies[:cap_armies]:
        if not isinstance(a, dict):
            continue
        name = a.get("name_display") or a.get("name") or "unknown lord"
        units = a.get("units")
        n_units = len(units) if isinstance(units, list) else 0
        x, y = a.get("x"), a.get("y")
        pos = f"{x},{y}" if isinstance(x, (int, float)) and isinstance(y, (int, float)) \
            else "unknown position"
        stance = _stance_name(a.get("stance"))
        tags = []
        upkeep = a.get("upkeep")
        if isinstance(upkeep, (int, float)):
            tags.append(f"upkeep {int(upkeep)}")
        ap = a.get("ap_pct")
        if isinstance(ap, (int, float)):
            tags.append(f"AP {int(ap)}%" + (" (stuck)" if ap < 8 else ""))
        tag_str = (", " + ", ".join(tags)) if tags else ""
        prefix = "[militia] " if a.get("is_armed_citizenry") else ""
        lines.append(f"- {prefix}{name} at {pos}, {n_units} units, {stance}{tag_str}")
    if len(armies) > cap_armies:
        lines.append(f"  +{len(armies) - cap_armies} more")
    return lines


def build_prompt(rules, state, journal=(), prefs=None):
    prefs = prefs or default_prefs()
    floor = effective_floor(state, prefs)
    # .get, not [] — a state dump missing a key must degrade, never crash the daemon.
    # MEASURED 2026-09-01 in a robustness pass: a dump without 'income' or 'turn' raised
    # KeyError and took the whole daemon down. An older pack, or a dump interrupted
    # mid-write, produces exactly that.
    lines = [f"Turn {state.get('turn', '?')}. "
             f"Faction {_faction_name(state, state.get('faction', 'unknown'))}. "
             f"Treasury {state.get('treasury', 0)} (reserve floor {floor}, "
             f"spendable {_spendable(state, floor)}), "
             f"income {state.get('income', '?')}, net {state.get('net_income', '?')}."]
    # BOX D1 (M2 dump: trade_value, upkeep_income_percent, influence, losing_money). Every
    # field is optional and omitted when absent, so an old dump's header is untouched.
    _hdr = []
    tv = state.get("trade_value")
    if isinstance(tv, (int, float)):
        _hdr.append(f"trade {int(tv)}")
    uip = state.get("upkeep_income_percent")
    if isinstance(uip, (int, float)):
        _hdr.append(f"upkeep {int(uip)}% of income" + (" — OVEREXTENDED" if uip > 85 else ""))
    infl = state.get("influence")
    if isinstance(infl, (int, float)):
        _hdr.append(f"influence {int(infl)}")
    # dumped losing_money is CA's own bookkeeping (wh3_narrative_shared_chains.lua:2203);
    # fall back to the net<0 inference only for a dump too old to carry the field.
    losing = state.get("losing_money")
    if losing is None:
        _ni = state.get("net_income")
        losing = isinstance(_ni, (int, float)) and _ni < 0
    if losing:
        _hdr.append("losing money")
    if _hdr:
        lines[0] += " " + ", ".join(_hdr) + "."
    if prefs.get("stance", "balanced") != "balanced":
        lines.append("PLAYER PREFERENCE: " + STANCES[prefs["stance"]])
    perms = permissions(prefs)
    caps = perms["allowed"]  # the one permission table (dial, switches), never the raw prefs
    lines.append(TONE_LINE)
    # Foundry rule 4 (11-30): a switched-off type's options are not in the prompt at all; one
    # short line names what is off so he can be told "it is off here" without the option text.
    if off_line(perms):
        lines.append(off_line(perms))
    # B6a: this campaign's own measured record. Kept to one line — it is context, and the
    # sweep prompt has a hard-won token budget (19.8k -> 3.5k, 2026-08-31).
    # rows from a later turn than the one on screen belong to a save that was rolled back
    # (audit 2026-10-14 #7); journal_record trims them on disk only AFTER the first prompt
    if isinstance(state.get("turn"), int):
        journal = [r for r in journal if not (isinstance(r.get("turn"), int)
                                              and r["turn"] > state["turn"])]
    econ = econ_summary(journal)
    if econ:
        lines.append("THIS CAMPAIGN SO FAR: " + econ)
    # BOX D: shrink the DESCRIPTIVE half of the prompt once the journal has history to lean
    # on. NEVER touches `ups` (below) — the enumerated option list stays full and legal
    # either way, only how much standing state gets described around it changes.
    prior_rows = _prior_rows(journal, state.get("turn"))
    is_full = render_full(state, prior_rows)
    if not is_full and prior_rows:  # guard: delta needs a prior row (review MED, unreachable in normal flow)
        lines += delta_lines(state, prior_rows[-1])
    lines += situation_lines(state, rules)
    # THE SANDBOX PLAN. tools/sandbox.py searches build orders against CA's own income
    # formula (faction_gdp_other + building GDP x modifiers + difficulty bonus, measured
    # within 6% of his real income) and writes the best order it found. This is what
    # "training Alfred" amounts to without a fine-tuning API: hand him a plan computed from
    # the game's own numbers, the way CA's priorities are already handed to him.
    #
    # GUIDANCE, NOT ORDERS. It is stale the moment the campaign moves, it models no war,
    # diplomacy or public order, and it is only offered when it matches the campaign the
    # prompt is actually about.
    plan = _opening_plan(state)
    if plan:
        lines.append("SUGGESTED ORDER (searched against the game's own income formula over "
                     f"{plan['turns']} turns; guidance, not orders — it knows nothing of "
                     "war, corruption or public order):")
        for i, step in enumerate(plan["plan"][:6], 1):
            lines.append(f"  {i}. {step['name']} ({step['kind']}, {step['cost']}g)")

    movers = region_movers(journal)
    if movers:
        lines.append("REGION OUTPUT: " + movers)
    if caps["skills"]:
        lines.append("\nCharacters with unspent skill points — role and existing build, and LEGAL "
                     "options (pick in-role, continue lines already started):")
    n_chars = 0
    # CAPABILITY GATE, done by emptying the list rather than by branching around the section:
    # the renderer below already handles "no characters" and prints "- none", so switching
    # skills off reuses a path that is exercised every time a campaign has no spare points.
    # Branching around 25 lines would have been a second, untested rendering path.
    _chars = state.get("characters") if isinstance(state.get("characters"), list) else []
    if not caps["skills"]:
        _chars = []
    # BOX D1 (M1 dump: loyalty). CA only runs the loyalty mechanic for Dark Elves and
    # Skaven (wh_campaign_interventions.lua:640,750: only those cultures' start_loyalty_
    # interventions fire) and the pirate variant for Vampire Coast (:797-799) — a High Elf
    # character's loyalty() call, if it even returns a number, describes nothing the player
    # sees in the UI, so the daemon (not the mod) decides whether to show it.
    _loyalty_culture = any(t in (state.get("faction") or "") for t in ("_def_", "_skv_", "_cst_"))
    unk_lines = []  # lords whose points were not reported: own heading, never "unspent points"
    for c in _chars:
        pts = c.get("points")
        unknown_pts = _points_unknown(c)
        out = unk_lines if unknown_pts else lines
        if pts is None or (pts == 0 and not unknown_pts):
            continue
        opts = legal_skills(rules, c, state)
        if not opts:
            continue
        n_chars += 1
        taken = c["skills"] if isinstance(c.get("skills"), list) else []
        taken_labels = [_skill_label(k) for k in taken]
        if len(taken_labels) > 20:
            taken_str = ", ".join(taken_labels[:20]) + f", +{len(taken_labels) - 20} more"
        else:
            taken_str = ", ".join(taken_labels) or "none"
        # a level-up whose effects are already on the taken line above is rendered brief;
        # `shown` is what that line actually printed, so a truncated one keeps its effects
        shown = set(taken[:20]) if len(taken_labels) > 20 else set(taken)
        opts_str = ", ".join(
            _skill_label(k, lvl, brief=(lvl and k in shown)) + _rank_tag(rules, k)
            for k, _, lvl in opts)
        loyalty_str = ""
        if _loyalty_culture and isinstance(c.get("loyalty"), (int, float)):
            loyalty_str = f", loyalty {int(c['loyalty'])}"
        out.append(f"- cqi={c['cqi']} {c.get('name_display') or c['name']} "
                   f"({c['subtype']}, rank {c['rank']}"
                   + ("" if unknown_pts else f", {pts} points") + f"{loyalty_str})")
        out.append(f"    taken: {taken_str}")
        out.append(f"    options: {opts_str}")
    if unk_lines:
        lines.append("\nLords whose points the game did not report (you may spend at most "
                     f"{UNKNOWN_POINTS_CAP} each; do not say they have points waiting or ready):")
        lines.extend(unk_lines)
    if n_chars == 0 and caps["skills"]:
        lines.append("- none")
    # CAPABILITY GATE for buildings, at the ONE place the option list is built. `ups` is both
    # what the prompt renders and what validate() builds its legal set from, so emptying it
    # here switches off the suggestion and the permission together — they cannot drift apart.
    ups = ((building_upgrades(rules, state) + building_construction(rules, state, prefs))
           if caps["buildings"] else [])
    # Single source for offers AND validate(): a slot that already has a building order for
    # this campaign+turn takes no OTHER building (the dump still calls it EMPTY). The exact
    # building already ordered stays listed so the existing "already sent" paths can name it.
    _busy = slots_ordered_this_turn(campaign_id(state), state.get("turn"))
    if _busy:
        ups = [u for u in ups if u["building"] in _busy.get((u["region"], u["slot_idx"]),
                                                            {u["building"]})]
    # RENDER-ONLY: a slot already ordered this turn is not offered again (its region line says
    # so); `ups` keeps it so validate() names it "order already sent this turn".
    show_ups = [u for u in ups if (u["region"], u["slot_idx"]) not in _busy]
    budget = (state.get("treasury") or 0) - floor
    labels = purpose_labels() or {}

    def _facts(u):
        """Printed facts, never a veto (alfred-20261022-softcut-overrides items 2 and 4): the
        reviewed purpose label, and how far over his reserve floor the option would go."""
        purpose = (labels.get(_chain_of(u["building"], rules)) or {}).get("purpose")
        over = u["cost"] - budget
        return ((f", purpose {purpose.replace('_', ' ')}"
                 if purpose and purpose != "unknown" else "")
                + (f", over your reserve by {over}" if over > 0 else ""))
    # CA scores a building against the province it goes in, not in isolation (450 rows,
    # 319 of them negative). Computed once here and attached to every option line below.
    verdicts = synergy_verdicts(state, rules)
    # R3: how many of each chain stand already, faction-wide and per province — the two
    # scopes CA's own per-faction/per-province building_limits are counted against. Counted
    # once here, used by _cai_cap_tag below on every option line.
    faction_counts, province_counts = {}, {}
    for region in (state.get("regions") if isinstance(state.get("regions"), list) else []):
        prov_key = region.get("province") or region["region"]
        pc = province_counts.setdefault(prov_key, {})
        for slot in region.get("slots") or []:
            b = slot.get("building")
            if not b or b == "EMPTY":
                continue
            ch = _chain_of(b, rules)
            faction_counts[ch] = faction_counts.get(ch, 0) + 1
            pc[ch] = pc.get(ch, 0) + 1

    lines.append("\nBuildings by province (existing chains + empty slots, then UPGRADE/NEW "
                 "options — so the LLM can diversify instead of judging slots blind):")
    # old installed pack predates the province field (fixed pack loads at his next
    # relaunch) — fall back to region key as its own group so this never KeyErrors.
    provinces, region_prov = {}, {}
    for region in (state.get("regions") if isinstance(state.get("regions"), list) else []):
        prov_key = region.get("province") or region["region"]
        provinces.setdefault(prov_key, []).append(region)
        region_prov[region["region"]] = prov_key
    if not provinces:
        lines.append("- none")
    levels = (rules.get("buildings") or {}).get("levels") or {}
    for prov in sorted(provinces):
        lines.append(f"\n[{_province_name(rules, prov)}]")
        # BOX D1 (M1 dump: province-scoped corruption, `state['provinces'][<key>]`). CA's
        # own first band is 50 (cm:get_highest_corruption_in_region(),
        # lib_campaign_manager.lua:9808-9847); 75 is its second, rendered here as "severe".
        prov_data = (state.get("provinces") or {}).get(prov)
        if isinstance(prov_data, dict):
            val = prov_data.get("value")
            if isinstance(val, (int, float)) and val >= 50:
                sev = " (severe)" if val >= 75 else ""
                lines.append(f"{_corruption_label(rules, prov_data.get('type'))} "
                             f"{int(val)}{sev}")
        region_keys = {r["region"] for r in provinces[prov]}
        for region in provinces[prov]:
            chains = [levels.get(s["building"], {}).get("name") or s["building"]
                      for s in region["slots"] if s["building"] != "EMPTY"]
            # BOX S: a LOCKED slot reads as EMPTY but the game refuses any build into it
            # (the settlement level hasn't unlocked it) — never count it as an option, but
            # tell Alfred it exists so he knows an upgrade opens it.
            empty = sum(1 for s in region["slots"]
                        if s["building"] == "EMPTY" and not s.get("locked"))
            locked_n = sum(1 for s in region["slots"] if s.get("locked"))
            po = region.get("public_order")
            po_str = ""
            if isinstance(po, (int, float)):
                # flagged, not just reported: CA penalises a build that pushes control
                # negative at -50 per point against +10 for gaining it, and a bare number
                # is easy to skim past
                po_str = f", control {int(po)}" + (" — DO NOT push lower" if po <= 0 else "")
            # BOX D: in delta mode, a region with nothing on offer this turn (no empty slot,
            # no upgrade below) doesn't need its full chain list re-stated every sweep — one
            # line is enough to keep it in view. A region WITH an option still gets the full
            # line, same as full mode, since that's what the [UPGRADE] lines below are about.
            has_upgrade = any(u["region"] == region["region"] and not u["new"] for u in show_ups)
            rname = _region_name(rules, region["region"])
            rtags = _region_tags(rules, region, show_ups)
            tag_str = (" [" + ", ".join(rtags) + "]") if rtags else ""
            if not is_full and empty == 0 and not has_upgrade:
                lines.append(f"- {rname}: {len(chains)} buildings{po_str}{tag_str}")
                continue
            locked_str = f", {locked_n} locked" if locked_n else ""
            sent_here = sorted({levels.get(b, {}).get("name") or b
                                for (r, _s), bs in _busy.items() if r == region["region"]
                                for b in bs})
            sent_str = (f", order already sent this turn: {', '.join(sent_here)}"
                        if sent_here else "")
            lines.append(f"- {rname}: {', '.join(chains) or 'none'} "
                         f"({empty} empty slot{'s' if empty != 1 else ''}"
                         f"{locked_str}{po_str}{sent_str}){tag_str}")
        for u in show_ups:
            if u["region"] not in region_keys:
                continue
            # NEW options are rendered ONCE below, not per empty slot. Measured 2026-08-31:
            # the same 8 buildings were repeated across 49 empty slots = 392 lines and 16,641
            # of 19,831 prompt tokens, and B3/B8 had just made each of those lines 5x longer.
            # The option set is identical for every empty secondary slot, so collapsing is
            # lossless. PRESENTATION ONLY — `ups` is unchanged, so validate()'s legal set
            # still contains every (region, slot, building) combination.
            if u["new"]:
                continue
            # CEILING, MEASURED 2026-09-01: upgrade lines are NOT capped — every upgradeable
            # slot gets one — so the prompt grows linearly with the empire. 2 regions = 786
            # tokens, 12 = 2464, 24 = 4491, 40 = 7193, 60 = 10571 against a 3-5k target.
            # Deliberately left uncapped: he is on 2 regions, and every capping rule tried
            # tonight (cheapest-first, raw priority) hid the best option before Alfred saw
            # it, twice. A cap here would need the same ranking-and-proving work the
            # new-build list got, and it is not worth doing before it bites. If a sweep ever
            # reads long or adherence drops on a wide empire, this is the line to revisit —
            # rank by _cai_adjusted and cap, the way building_construction does.
            tag = "UPGRADE"
            # B3: what the building DOES, straight from the game's own effect table. Before
            # this the model saw a key and a price and nothing else, so any claim about what a
            # building was worth came from its training memory rather than this campaign's data.
            # Raw keys/values on purpose — GDP is an abstract contribution, not gold, and
            # fabricating a gold figure would be quietly wrong.
            # prompt-side trim: the rulebook keeps 6 effects, the prompt shows the top 3.
            # Measured 2026-08-31: untrimmed fx grew this prompt 69% (11.5k -> 19.5k tokens)
            # against a 3-5k spec target, and prompt bloat costs option adherence — the exact
            # thing the enumerate-the-options design exists to protect.
            fx = _fx_str(u)
            lines.append(f"  [{tag}] region={u['region']} slot={u['slot_idx']} -> "
                         f"{u['building']}{_disp(u)} (cost {u['cost']}" + _facts(u)
                         + _cai_building(u, rules)
                         + _syn_note(u["building"], [u["region"]], verdicts, rules)
                         + (f", {fx}" if fx else "") + ")"
                         + _fx_scope_tag(u)
                         + _cai_cap_tag(rules, u["building"], faction_counts, province_counts,
                                        region_prov.get(u["region"])))

    # Keep the costly explanation once per building, but print every legal command triple.
    new_opts, slots = {}, []
    for u in show_ups:
        if not u["new"]:
            continue
        pair = (u["region"], u["slot_idx"])
        if pair not in slots:
            slots.append(pair)
        new_opts.setdefault(u["building"], []).append(u)
    if new_opts:
        by_region = {}
        for r, i in slots:
            by_region.setdefault(r, []).append(str(i))
        slot_str = "; ".join(f"{_region_name(rules, r)} slots {','.join(v)}"
                              for r, v in by_region.items())
        lines.append(f"\nEMPTY SLOTS ({len(slots)}): {slot_str}")
        lines.append("NEW build options:")
        for building, options in sorted(new_opts.items(),
                                        key=lambda item: (item[1][0]["cost"], item[0])):
            u = options[0]
            fx = _fx_str(u)
            triples = "; ".join(
                f"(region={v['region']}, slot={v['slot_idx']}, building={v['building']})"
                for v in sorted(options, key=lambda v: (v["region"], v["slot_idx"])))
            cap_tags = { _cai_cap_tag(rules, building, faction_counts, province_counts,
                                      region_prov.get(v["region"])) for v in options }
            lines.append(f"  [NEW] {building}{_disp(u)} (cost {u['cost']}" + _facts(u)
                         + _cai_building(u, rules)
                         + _syn_note(building, sorted({v["region"] for v in options}), verdicts, rules)
                         + (f", {fx}" if fx else "") + ")"
                         + _fx_scope_tag(u)
                         + "".join(sorted(cap_tags))
                         + f"\n    legal: {triples}")
    return "\n".join(lines), ups


def headless_argv(system, prompt):
    """The one place that builds argv for a headless `claude -p` call.

    WHY (measured 2026-09-01): each unflagged `claude -p` boots the full Claude
    Code harness -- context7 + apple-events MCP servers, hooks, settings, CLAUDE.md -- for
    one prompt, then exits. The eval fired one every few seconds: 23 claude + 12 node
    processes, 1-min load 294 against a hard cap of 100, zombies, and ~100 finished-session
    hook firings onto the fleet board. A one-shot rulebook call has no business paying for
    any of that.

    Flags:
      --restricted          no user/project/local settings, no hooks, no CLAUDE.md
      --strict-mcp-config    only use MCP servers named by --mcp-config
      --mcp-config '{"mcpServers":{}}'   ...and name none (bare '{}' is rejected: the flag
                                          wants an mcpServers record, not an empty object)
    """
    return ["claude", "-p", "--restricted", "--strict-mcp-config",
            "--mcp-config", '{"mcpServers":{}}', "--system-prompt", system, prompt]


# B1b: how many skills one character may receive in a sweep when the mod could not
# read their real unspent-point count. One, not unlimited.
UNKNOWN_POINTS_CAP = 1


def _points_unknown(c):
    """True when the point count was not really read: the mod says "unknown", or it says the
    number came from its own counter (`points_src` == "counter", never "game") and that
    counter shows 0, which only means nothing was counted. An absent `points_src` keeps the
    old reading, so an older mod behaves exactly as before."""
    pts = c.get("points")
    return pts == "unknown" or (c.get("points_src") == "counter" and pts == 0)


def _dropped_building_label(rules, b):
    """Player-facing label for a DROP entry — display name + region, same lookup
    _describe_option uses, so a re-ask about a dropped building reads like the rest of the
    prompt rather than a raw key."""
    levels = (rules.get("buildings") or {}).get("levels") or {}
    name = (levels.get(b.get("building")) or {}).get("name") or "a building"
    return f"{name} in {_region_name(rules, b.get('region'))}"


def _dropped_skill_label(chars, s):
    c = chars.get(s.get("cqi"))
    return ((c.get("name_display") or c.get("name")) if c else None) or f"cqi {s.get('cqi')}"


def _skill_cmd_label(chars, s):
    """"Route Marcher for Tyrion"; an unknown key is never shown raw."""
    name = SKILL_NAMES.get(s.get("skill")) if isinstance(s.get("skill"), str) else None
    return f"{name or 'a skill'} for {_dropped_skill_label(chars, s)}"


def _off_reason(perms, cap):
    """Plain words for an order of a type the permission table does not allow."""
    if perms["step"] == 1:
        return "Alfred is set to advice only in this campaign; change it in Alfred's settings"
    if cap in CORE_CAPS:
        return (f"{cap} are switched off in Alfred's settings: turn them on there or on the Alfred "
                "page of the Mod Configuration Tool")
    return f"{ACTION_NAMES.get(cap, cap)} is switched off; ask me to turn it on"


def validate(decision, rules, state, upgrade_options, prefs=None, dropped=None):
    """Belt: only enumerated choices survive (mod is the suspenders). Hard checks only:
    whether he asked is the model's call (alfred-20261022-model-decides).

    `dropped`, when given a list, gets one {"kind", "label", "reason"} entry appended per
    command this call refuses, so chat()'s outcome line can say what was not sent and why."""
    cmds = []
    prefs = prefs or default_prefs()
    floor = effective_floor(state, prefs)
    # THE MODEL'S OUTPUT IS UNTRUSTED SHAPE, not just untrusted content. Everything below
    # assumes a dict of two lists of dicts, and MEASURED 2026-09-01 it threw AttributeError
    # on six of nine malformed shapes — including {"skills": null}, which is not adversarial
    # at all: the prompt says those keys may be omitted, and a null is one obvious reading of
    # that. In a sweep the throw is caught by poll() and the sweep is silently lost; in chat
    # it costs the reply. Coerced instead, so a bad shape yields "no commands" rather than an
    # exception, and the enumerated-options check still decides everything that survives.
    if not isinstance(decision, dict):
        print(f"  DROP everything: the model returned {type(decision).__name__}, not an object")
        return []

    def _entries(key):
        v = decision.get(key)
        if not isinstance(v, list):
            if v not in (None, ""):
                print(f"  DROP {key}: expected a list, got {type(v).__name__}")
            return []
        return [x for x in v if isinstance(x, dict)]

    decision = {"skills": _entries("skills"), "buildings": _entries("buildings")}
    # SECOND, INDEPENDENT CAPABILITY GATE. build_prompt already refuses to offer an unchecked
    # capability, but a gate that only exists in the prompt is a sentence the model can be
    # talked past — the same reason the reserve floor lives in Python.
    # This one drops the command whatever the prompt said. Logged, never silent: a refused
    # command is indistinguishable from a completed one from outside, which is the failure
    # mode this whole file is built around.
    chars = {c["cqi"]: c for c in (state.get("characters") or [])}
    perms = permissions(prefs)  # the one table: switches and dial (Foundry rule 2)
    for key in ("skills", "buildings"):
        if decision[key] and not perms["allowed"][key]:
            print(f"  DROP all {len(decision[key])} {key} command(s): "
                  f"{key} not allowed in this campaign (step {perms['step']})")
            if dropped is not None:
                for item in decision[key]:
                    label = (_dropped_building_label(rules, item) if key == "buildings"
                             else _skill_cmd_label(chars, item))
                    dropped.append({"kind": key[:-1], "label": label, "reason": _off_reason(perms, key)})
            decision[key] = []
    skill_used = {}  # cqi -> accepted skill commands so far this sweep
    for s in decision.get("skills", []):
        if not (isinstance(s.get("skill"), str) and isinstance(s.get("cqi"), (int, str))):
            print(f"  DROP skill {s} (malformed: skill/cqi of the wrong type)")
            if dropped is not None:
                dropped.append({"kind": "skill", "label": "a skill order",
                                 "reason": "the skill order was malformed (wrong field types)"})
            continue  # a list cqi/skill is unhashable and crashed the lookups below
        c = chars.get(s.get("cqi"))
        legal = {k for k, _, _ in legal_skills(rules, c, state)} if c else set()
        cqi = s.get("cqi")
        pts = c.get("points") if c else None
        # B1b: an unknown point count is NOT a licence to spend freely. When the mod has
        # not probed points, `pts` is the string "unknown" and the old test
        # (`not isinstance(pts, int) or ...`) short-circuited the cap entirely, so the
        # model could stack any number of skills on one character. Unknown now means the
        # most conservative real answer: at most one skill this sweep.
        is_legal = bool(c and s.get("skill") in legal)
        cap = (UNKNOWN_POINTS_CAP if c and _points_unknown(c)
               else pts if isinstance(pts, int) else UNKNOWN_POINTS_CAP)
        under_cap = skill_used.get(cqi, 0) < cap
        # A SKILL CANNOT BE LEVELLED PAST ITS LAST LEVEL. The point cap alone does not stop
        # two points going into one skill that has only one level left: it counts points per
        # character, not per skill. The dump says a skill is taken but not at which level, so
        # the tightest sound bound is (levels - 1) — a taken skill is at level 1 or higher,
        # and 739 skills have three levels while 460 have two, so this is a real ceiling
        # rather than a formality. An untaken skill spends its first point on level 1 and is
        # bounded by the cap itself.
        same = sum(1 for x in cmds
                   if x.get("kind") == "skill" and x.get("cqi") == cqi
                   and x.get("skill") == s.get("skill"))
        lv_cap = (rules["skills"].get("caps") or {}).get(s.get("skill"))
        taken_already = bool(c and s.get("skill") in set(c.get("skills") or []))
        room = None if lv_cap is None else (lv_cap - 1 if taken_already else lv_cap)
        under_levels = room is None or same < room
        if is_legal and under_cap and under_levels:
            cmds.append({"id": uuid.uuid4().hex[:12], "kind": "skill",
                         "cqi": s["cqi"], "skill": s["skill"],
                         "why": s.get("why", "")})
            skill_used[cqi] = skill_used.get(cqi, 0) + 1
        elif not is_legal:
            print(f"  DROP skill {s} (not in enumerated options)")
            if dropped is not None:
                dropped.append({"kind": "skill", "label": _skill_cmd_label(chars, s),
                                 "reason": "not a legal skill for that lord now"})
        elif not under_levels:
            print(f"  DROP skill {s} (only {room} level(s) left in that skill)")
            if dropped is not None:
                dropped.append({"kind": "skill", "label": _skill_cmd_label(chars, s),
                                 "reason": "already at the highest level"})
        else:
            print(f"  DROP skill {s} (exceeds {cqi}'s {pts} skill points this sweep)")
            if dropped is not None:
                dropped.append({"kind": "skill", "label": _skill_cmd_label(chars, s),
                                 "reason": "no skill points left this sweep"})
    legal_ups = {(u["region"], u["slot_idx"], u["building"]) for u in upgrade_options}
    sieged_regions = {r.get("region") for r in (state.get("regions") or [])
                      if r.get("under_siege") is True}
    budget = state.get("treasury") or 0
    used_slots = set()  # (region, slot_idx): first accepted command per slot wins
    ordered_slots = slots_ordered_this_turn(campaign_id(state), state.get("turn"))
    for b in decision.get("buildings", []):
        # slot_idx is specified as an int and the prompt shows it as one, but a model that
        # returns "1" would have every pick silently dropped as "illegal" — the tuple simply
        # would not match. Coerced when it is a digit string, which cannot weaken anything:
        # the enumerated-options check below still decides, on exactly the same set.
        if isinstance(b.get("slot_idx"), str) and b["slot_idx"].strip().lstrip("-").isdigit():
            b = dict(b, slot_idx=int(b["slot_idx"]))
        if not (isinstance(b.get("region"), str) and isinstance(b.get("building"), str)
                and isinstance(b.get("slot_idx"), (int, float))):
            print(f"  DROP building {b} (malformed: region/slot/building of the wrong type)")
            if dropped is not None:
                dropped.append({"kind": "building", "label": "a building order",
                                 "reason": "the building order was malformed (wrong field types)"})
            continue  # a list field is unhashable and crashed the set lookups below
        key = (b.get("region"), b.get("slot_idx"), b.get("building"))
        slot_key = (b.get("region"), b.get("slot_idx"))
        if key[0] in sieged_regions:
            print(f"  DROP building {b} (region is under siege)")
            if dropped is not None:
                dropped.append({"kind": "building", "label": _dropped_building_label(rules, b),
                                 "reason": "the region is under siege"})
            continue
        cost = next((u["cost"] for u in upgrade_options
                     if (u["region"], u["slot_idx"], u["building"]) == key), None)
        if b.get("building") not in ordered_slots.get(slot_key, {b.get("building")}):
            # The dump reports a slot under construction as EMPTY, so an order already sent
            # this turn does not show in the state; the commands file is the only witness.
            print(f"  DROP building {b} (slot {slot_key} already has a building order this turn)")
            if dropped is not None:
                dropped.append({"kind": "building", "label": _dropped_building_label(rules, b),
                                 "reason": "that slot already has a building order this turn"})
        elif slot_key in used_slots:
            print(f"  DROP building {b} (slot {slot_key} already has a command this sweep)")
            if dropped is not None:
                dropped.append({"kind": "building", "label": _dropped_building_label(rules, b),
                                 "reason": "another order already takes that slot"})
        elif key in legal_ups and budget - cost >= floor:
            budget -= cost
            used_slots.add(slot_key)
            turns = next(u.get("turns", 1) for u in upgrade_options
                         if (u["region"], u["slot_idx"], u["building"]) == key)
            cmds.append({"id": uuid.uuid4().hex[:12], "kind": "building",
                         "region": b["region"], "slot_idx": b["slot_idx"],
                         "building": b["building"], "cost": cost, "turns": turns,
                         "why": b.get("why", "")})
        elif key not in legal_ups:
            print(f"  DROP building {b} (not in the enumerated options)")
            if dropped is not None:
                dropped.append({"kind": "building", "label": _dropped_building_label(rules, b),
                                 "reason": "not a legal option this turn"})
        else:
            # SAY WHICH. "illegal or breaks reserve floor" conflated a hallucinated key with
            # a legal pick he simply cannot afford — two very different problems reading
            # identically in the log, and the second is the one worth telling him about.
            print(f"  DROP building {b} (costs {cost}, leaves "
                  f"{budget - (cost or 0)} against a floor of {floor})")
            if dropped is not None:
                dropped.append({"kind": "building", "label": _dropped_building_label(rules, b),
                                 "reason": f"would take treasury below the {floor} reserve"})
    return cmds


def _action_offer(state):
    """What the typed actions may target this turn, from the dump: one function for both the
    prompt offer and validate_actions, so offer and permission cannot drift."""
    regions = {r["region"]: r for r in (state.get("regions") or [])
               if isinstance(r, dict) and isinstance(r.get("region"), str)}
    armies = {a["cqi"]: a for a in (state.get("armies") or [])
              if isinstance(a, dict) and isinstance(a.get("cqi"), int) and not isinstance(a.get("cqi"), bool)}
    return regions, armies


def _tech_offer(state):
    """(current, techs, complete) from the dump's research key (11-29 repack, src/lua/aigen.lua
    serialize_research). techs = {key: display name or None}, None when the dump has no list
    (old pack or the read failed). complete = the list may be enforced: present and not capped
    at 40. When not complete, any well-formed key goes to the chunk, as before."""
    rs = state.get("research") if isinstance(state, dict) else None
    if not isinstance(rs, dict):
        return None, None, False
    cur = rs.get("current") if isinstance(rs.get("current"), str) and rs.get("current") else None
    av = [] if rs.get("available") == {} else rs.get("available")  # jenc: empty table -> []
    if not isinstance(av, list):
        return cur, None, False
    techs = {}
    for t in av:
        if isinstance(t, dict) and isinstance(t.get("key"), str) and _TECH_KEY_RE.match(t["key"]):
            nm = t.get("name")
            techs[t["key"]] = nm if isinstance(nm, str) and nm.strip() else None
    return cur, techs, not rs.get("truncated")


def _army_stances(army):
    """The stances the dump says this army can take now (stances_ok, 11-29 repack), in
    ARMY_STANCES order; None when the key is absent (old pack or every read failed)."""
    ok = army.get("stances_ok") if isinstance(army, dict) else None
    ok = [] if ok == {} else ok
    if not isinstance(ok, list):
        return None
    return [x for x in ARMY_STANCES if x in ok]


def _stance_short(raw):
    """MILITARY_FORCE_ACTIVE_STANCE_TYPE_MARCH -> "march" (an ARMY_STANCES name), else None."""
    if not isinstance(raw, str) or not raw.upper().startswith(STANCE_PREFIX):
        return None
    return raw[len(STANCE_PREFIX):].lower()


def _action_label(rules, state, c):
    regions, armies = _action_offer(state)
    if c["kind"] == "tax":
        return f"{'tax exemption' if c['exempt'] else 'taxes back on'} in {_region_name(rules, c['region'])}"
    if c["kind"] == "research":
        return f"research {c['tech']}"
    if c["kind"] == "cheat_gold":
        return f"{c['amount']:,} gold added"
    if c["kind"] == "cheat_build":
        return f"the build in {_region_name(rules, c['region'])} slot {c['slot_idx']} finished at once"
    if c["kind"] == "cheat_peace":
        return f"peace with {_faction_name(state, c['faction'])}"
    if c["kind"] == "cheat_confed":
        return f"{_faction_name(state, c['faction'])} confederated into your faction"
    lord = (armies.get(c["army"]) or {}).get("name_display") or f"army {c['army']}"
    return f"{_stance_name(STANCE_PREFIX + c['stance'].upper())} stance for {lord}"


ACTION_NAMES = {"taxes": "tax exemption", "research": "research", "stances": "army stance", "cheats": "cheats"}


def validate_actions(decision, rules, state, prefs, dropped=None, confirmable=(), now_on=()):
    """The typed actions in decision["actions"] -> validated commands. Hard checks only: the
    action's capability box (pass the prefs as they were BEFORE this answer's own prefs, so a
    model cannot switch a box on and use it in one answer), targets from _action_offer, the
    tech key's shape, one order per target. confirm=true survives only for a tech in
    `confirmable` (a needs_confirm note this campaign+turn), so the model cannot pre-approve.
    Called after _intent_gate by chat(), and by the turn sweep at dial steps 4 and 5 (with no
    confirmable research, so it never replaces one); steps 1-3 sweep nothing."""
    acts = decision.get("actions") if isinstance(decision, dict) else None
    if not isinstance(acts, list):
        return []
    perms = permissions(prefs)
    caps = perms["allowed"]
    regions, armies = _action_offer(state)
    cur_tech, techs, techs_complete = _tech_offer(state)
    cmds, seen = [], set()

    def drop(label, reason):
        print(f"  DROP action {label} ({reason})")
        if dropped is not None:
            dropped.append({"kind": "action", "label": label, "reason": reason})
    for a in acts:
        if not isinstance(a, dict) or a.get("action") not in ACTION_CAP:
            drop("an action", "not an action Alfred has")
            continue
        name, kind = a["action"], ACTION_KIND[a["action"]]
        if name in CHEAT_KIND and not caps["cheats"]:
            drop("an action", "not an action Alfred has")  # switch off: no cheat exists, not even by name
            continue
        c = {"id": uuid.uuid4().hex[:12], "kind": kind, "why": str(a.get("why", ""))}
        if name in CHEAT_KIND:
            co = _cheat_offer(state)
            if name == "cheat_add_gold":
                n = a.get("amount")
                n = int(n) if isinstance(n, str) and n.strip().isdigit() else n
                if not (isinstance(n, int) and not isinstance(n, bool) and CHEAT_GOLD_MIN <= n <= CHEAT_GOLD_MAX):
                    drop("a gold cheat", f"the amount must be a whole number from {CHEAT_GOLD_MIN:,} to {CHEAT_GOLD_MAX:,}")
                    continue
                c["amount"] = n
                target = (kind,)
            elif name == "cheat_finish_build":
                k = a.get("slot_idx")
                k = int(k) if isinstance(k, str) and k.strip().isdigit() else k
                if isinstance(k, bool) or (a.get("region"), k) not in co["build"]:
                    drop("a finish-build cheat", "no build in progress in that slot")
                    continue
                c.update(region=a["region"], slot_idx=k)
                target = (kind, a["region"], k)
            else:
                ok = co["war"] if name == "cheat_force_peace" else co["confed"]
                if a.get("faction") not in ok:
                    drop("a peace cheat" if name == "cheat_force_peace" else "a confederation cheat",
                         "not a faction you are at war with" if name == "cheat_force_peace"
                         else "not a faction of your culture you have met")
                    continue
                c["faction"] = a["faction"]
                target = (kind, a["faction"])
        elif name == "set_tax_exempt":
            if a.get("region") not in regions or not isinstance(a.get("exempt"), bool):
                drop("a tax order", "not one of his regions, or exempt was not true/false")
                continue
            c.update(region=a["region"], exempt=a["exempt"])
            target = (kind, a["region"])
        elif name == "start_research":
            if not (isinstance(a.get("tech"), str) and _TECH_KEY_RE.match(a["tech"])):
                drop("a research order", "not a technology key")
                continue
            # the dump's complete researchable list (when present) is the offer; the current
            # research passes so the chunk can answer "already"
            if techs_complete and a["tech"] not in techs and a["tech"] != cur_tech:
                drop(f"research {a['tech']}", "not a technology he can research now")
                continue
            c.update(tech=a["tech"], confirm=a.get("confirm") is True and a["tech"] in confirmable)
            target = (kind,)  # one research at a time: a second would replace the first
        else:
            army = a.get("army")
            if isinstance(army, str) and army.strip().isdigit():
                army = int(army)
            st = str(a.get("stance", "")).lower()
            st = st[len(STANCE_PREFIX):] if st.upper().startswith(STANCE_PREFIX) else st
            if army not in armies or isinstance(army, bool) or st not in ARMY_STANCES:
                drop("a stance order", "not one of his armies, or not a stance")
                continue
            c.update(army=army, stance=st)
            ok = _army_stances(armies[army])
            # stances_ok (when the dump has it) is the offer; the army's current stance passes
            # so the chunk can answer "already" (can_activate_stance on the active stance is unmeasured)
            if ok is not None and st not in ok and st != _stance_short(armies[army].get("stance")):
                drop(_action_label(rules, state, c), "that army cannot take that stance now")
                continue
            target = (kind, army)
        label = _action_label(rules, state, c)
        if not caps[ACTION_CAP[name]]:
            nm = ACTION_NAMES[ACTION_CAP[name]]
            drop(label, f"{nm} was switched off when you asked; it is on now, ask again"
                 if ACTION_CAP[name] in now_on and perms["step"] != 1 else _off_reason(perms, ACTION_CAP[name]))
            continue
        if target in seen:
            drop(label, "another order already does that this message")
            continue
        seen.add(target)
        cmds.append(c)
    return cmds


CCO_ENV_BRIDGE = ('local env for l=1,6 do local ok,e=pcall(getfenv,l) '
                  'if ok and type(e)=="table" and type(e.find_uicomponent)=="function" '
                  'then env=e break end end')


def _build_chunk(c, why):
    """Lua for one building order (plan 2026-11-29 item 4). Every result starts with
    "R <id> ok|refused|unconfirmed" so the daemon can pair it with the order and classify it on
    a code-authored token, never on model text ("why" comes last, after a ';').
    Refused only BEFORE the order is issued: no game context, no settlement, no slot, the slot
    already building (same reads as the dump's slot_constructing, src/lua/aigen.lua:262-276),
    or the issue call itself throwing. After issuing, confirmed by those constructing reads or a
    treasury drop (f:treasury(), as the dump reads it); anything else is "unconfirmed", because
    a build once landed while the same-chunk ConstructionItemContext read said nothing.
    UNVERIFIED IN-GAME: whether the same-chunk reads see the new build is only provable live."""
    i, b, tag = c["id"], c["building"], f'{c["region"]} slot {c["slot_idx"]}; {why}'
    return (
        f'{CCO_ENV_BRIDGE} '
        f'if not env then return "R {i} refused no game context; BUILD {b} {tag}" end '
        f'local sett = env.cco("CcoCampaignRoot",""):Call(\'SettlementList.FirstContext(RegionRecordKey == "{c["region"]}")\') '
        f'if sett == nil then return "R {i} refused settlement not found; BUILD {b} {tag}" end '
        f'local slot = sett:Call("BuildingSlotList.At({c["slot_idx"]})") '
        f'if slot == nil then return "R {i} refused building slot not found; BUILD {b} {tag}" end '
        'local function busy() local r = false pcall(function() '
        'if slot:Call("IsBuildingNew") == true or slot:Call("IsUpgrading") == true then r = true return end '
        'local t = slot:Call("ConstructionItemContext.TurnsToCompletion") '
        'if type(t) == "number" and t > 0 then r = true end end) return r end '
        'local function gold() local g = nil pcall(function() '
        'local v = cm:get_faction(cm:get_local_faction_name(true)):treasury() '
        'if type(v) == "number" then g = v end end) return g end '
        f'if busy() then return "R {i} refused that slot is already building; BUILD {b} {tag}" end '
        'local g0 = gold() '
        'local oki, ierr = pcall(function() '
        f'slot:Call(\'DatabaseRecordContext("CcoBuildingLevelRecord", "{b}").IssueCommandForBuildingBrowser(this)\') end) '
        f'if not oki then return "R {i} refused the build order failed; BUILD {b} " .. tostring(ierr) .. " {tag}" end '
        'local g1 = gold() '
        'local money = " treasury " .. tostring(g0) .. " -> " .. tostring(g1) '
        f'if busy() then return "R {i} ok BUILD {b} queued, slot constructing;" .. money .. " {tag}" end '
        'if type(g0) == "number" and type(g1) == "number" and g1 < g0 then '
        f'return "R {i} ok BUILD {b} queued, treasury dropped;" .. money .. " {tag}" end '
        f'return "R {i} unconfirmed BUILD {b} sent, no construction seen;" .. money .. " {tag}"')


def _skill_chunk(c, why):
    """Lua for one skill order (plan 2026-11-29 item 3). Reads SkillPointsAvailable (through
    CCO_ENV_BRIDGE, as env.cco, the dump's read at src/lua/aigen.lua:205) and has_skill BEFORE
    add_skill. Points a number equal to 0: refused, add_skill never called. Granted when the
    points dropped or the skill is newly held; points unreadable on a held skill (a level-up)
    cannot be told apart, so "unconfirmed". A missing env or points read never stops the grant:
    grants worked without it. B1b stays: native (false, false) only."""
    i, k, q = c["id"], c["skill"], c["cqi"]
    return (
        f'local c = cm:get_character_by_cqi({q}) '
        f'if not c then return "R {i} refused character not found; skill: no cqi {q}" end '
        f'{CCO_ENV_BRIDGE} '
        'local function pts() local v = nil if env then pcall(function() '
        f'local x = env.cco("CcoCampaignCharacter", {q}):Call("SkillPointsAvailable") '
        'if type(x) == "number" then v = x end end) end return v end '
        'local function has() local h = false pcall(function() '
        f'h = c:has_skill("{k}") == true end) return h end '
        'local rk = "?" pcall(function() rk = tostring(c:rank()) end) '
        'local had, p0 = has(), pts() '
        f'if p0 == 0 then return "R {i} refused no skill points; SKILL {k} points 0, rank " .. rk .. " {why}" end '
        f'cm:add_skill(c, "{k}", false, false) '
        'local now, p1 = has(), pts() '
        'local info = " points " .. tostring(p0) .. " -> " .. tostring(p1) .. ", rank " .. rk '
        'local st '
        'if (type(p0) == "number" and type(p1) == "number" and p1 < p0) or (not had and now) then st = "ok" '
        'elseif had and not (type(p0) == "number" and type(p1) == "number") then st = "unconfirmed" '
        'else st = "refused the game did not take it" end '
        f'return "R {i} " .. st .. "; SKILL {k}" .. info .. " {why}"')


# ---------------------------------------------------------------- typed actions (first batch)
#
# His word 2026-11-29 00:38 ("access to all of the api commands in game, like different clicks")
# and 00:41 ("want all of this done"). Contracts: docs/plans/2026-11-29-action-catalogue.md
# "Typed contracts" 1-3. Every chunk: refuse in MP or off his turn (unreadable counts as
# refuse), pre-check with the game's own gate, return "R <id> already" when the state is
# already as asked (rule 1: no toggles), act, read back, three-state result. Refusal codes
# come first after "refused" so _outcome_line can word them. UNVERIFIED IN-GAME: every CCO
# path below is READ from shipped layouts (twui), not yet run; Probe 0 (/probe) measures them.
ARMY_STANCES = ("default", "march", "ambush", "land_raid", "set_camp", "set_camp_raiding",
                "channeling", "tunneling")  # wh_campaign_scripted_tours.lua:11976-12011
STANCE_PREFIX = "MILITARY_FORCE_ACTIVE_STANCE_TYPE_"
_TECH_KEY_RE = re.compile(r"^[a-z0-9_]{3,100}$")  # goes inside a CCO expression string
_LUA_TURN_GUARD = (
    'local function turn_bad() local mp, mine = nil, nil '
    'pcall(function() mp = cm:is_multiplayer() end) '
    'pcall(function() mine = cm:is_local_players_turn(true) end) '
    'if mp ~= false then return "mp" end '
    'if mine ~= true then return "not_your_turn" end return nil end ')


def _tax_chunk(c, why):
    """set_tax_exempt: settlement CCO (the measured build path) -> FactionProvinceManagerContext
    (twui:building_browser:9345-9367: IsTaxExempt, IsLocalPlayersTurn, ToggleTaxExempt).
    IsTaxExempt unreadable = refuse, never a blind toggle (a toggle replayed undoes itself)."""
    i, r, want = c["id"], c["region"], "true" if c["exempt"] else "false"
    tag = f"TAX {r} exempt={want}; {why}"
    return (
        f'{CCO_ENV_BRIDGE} {_LUA_TURN_GUARD}'
        f'if not env then return "R {i} refused no_object no game context; {tag}" end '
        f'local tb = turn_bad() if tb then return "R {i} refused " .. tb .. "; {tag}" end '
        'local pm = nil pcall(function() '
        f'local sett = env.cco("CcoCampaignRoot",""):Call(\'SettlementList.FirstContext(RegionRecordKey == "{r}")\') '
        'if sett ~= nil then pm = sett:Call("FactionProvinceManagerContext") end end) '
        f'if pm == nil then return "R {i} refused no_province_manager; {tag}" end '
        'local function ex() local v = nil pcall(function() v = pm:Call("IsTaxExempt") end) return v end '
        'local mine = nil pcall(function() mine = pm:Call("IsLocalPlayersTurn") end) '
        f'if mine == false then return "R {i} refused not_your_turn; {tag}" end '
        'local e0 = ex() '
        f'if type(e0) ~= "boolean" then return "R {i} refused unreadable tax state " .. tostring(e0) .. "; {tag}" end '
        f'if e0 == {want} then return "R {i} already exempt=" .. tostring(e0) .. "; {tag}" end '
        'local ok, err = pcall(function() pm:Call("ToggleTaxExempt") end) '
        f'if not ok then return "R {i} refused toggle_failed " .. tostring(err) .. "; {tag}" end '
        'local e1 = ex() '
        f'if e1 == {want} then return "R {i} ok exempt " .. tostring(e0) .. " -> " .. tostring(e1) .. "; {tag}" end '
        f'return "R {i} unconfirmed exempt " .. tostring(e0) .. " -> " .. tostring(e1) .. "; {tag}"')


def _research_chunk(c, why):
    """start_research: PlayersFaction.TechnologyList.FirstContext(RecordContext.Key == k)
    (twui:technology_panel, shipped expression). The click binding calls StartResearching even
    when CanResearch is false, so the chunk gates on CanResearch itself. Replacing a current
    research needs confirm (the order's confirm flag, set only after his yes)."""
    i, k, conf = c["id"], c["tech"], "true" if c.get("confirm") else "false"
    tag = f"RESEARCH {k}; {why}"
    cur = "PlayersFaction.TechnologyManagerContext.CurrentResearchingTechnologyContext.RecordContext.Key"
    return (
        f'{CCO_ENV_BRIDGE} {_LUA_TURN_GUARD}'
        f'if not env then return "R {i} refused no_object no game context; {tag}" end '
        f'local tb = turn_bad() if tb then return "R {i} refused " .. tb .. "; {tag}" end '
        'local root, t = nil, nil pcall(function() root = env.cco("CcoCampaignRoot","") '
        f't = root:Call(\'PlayersFaction.TechnologyList.FirstContext(RecordContext.Key == "{k}")\') end) '
        f'if t == nil then return "R {i} refused no_object no such technology; {tag}" end '
        'local function rd(q) local v = nil pcall(function() v = t:Call(q) end) return v end '
        'local function current() local v = nil pcall(function() '
        f'v = root:Call("{cur}") end) if v == "" then v = nil end return v end '
        f'if rd("IsResearched") == true then return "R {i} refused researched; {tag}" end '
        f'if rd("IsResearching") == true or current() == "{k}" then return "R {i} already researching; {tag}" end '
        f'if rd("CanResearch") ~= true then return "R {i} refused cannot_research; {tag}" end '
        'local c0 = current() '
        f'if type(c0) == "string" and not {conf} then return "R {i} refused needs_confirm current=" .. c0 .. "; {tag}" end '
        'local ok, err = pcall(function() t:Call("StartResearching") end) '
        f'if not ok then return "R {i} refused start_failed " .. tostring(err) .. "; {tag}" end '
        'local c1 = current() '
        f'if c1 == "{k}" or rd("IsResearching") == true then return "R {i} ok researching, was " .. tostring(c0) .. "; {tag}" end '
        f'return "R {i} unconfirmed current " .. tostring(c0) .. " -> " .. tostring(c1) .. "; {tag}"')


def _stance_chunk(c, why):
    """set_army_stance: script reads (active_stance, can_activate_stance: the dump's own reads
    and the doc mirror), then the click route: Select(false) on the general's character CCO
    (wh3_prologue_kislev_expedition_advice.lua:626), read the selection back (fail closed:
    a click with the wrong army selected would change HIS other army), find
    hud_campaign > BL_parent > land_stance_button_stack > button_<STANCE> (tours:11976-12011),
    check visible and not inactive, SimulateLClick, read active_stance back. Moves his selection."""
    i, q, s = c["id"], c["army"], STANCE_PREFIX + c["stance"].upper()
    tag = f"STANCE {s} army {q}, selection moved; {why}"
    return (
        f'{CCO_ENV_BRIDGE} {_LUA_TURN_GUARD}'
        f'if not env then return "R {i} refused no_object no game context; {tag}" end '
        f'local tb = turn_bad() if tb then return "R {i} refused " .. tb .. "; {tag}" end '
        'local force = nil pcall(function() '
        f'local ch = cm:get_character_by_cqi({q}) '
        'if ch and ch:has_military_force() then force = ch:military_force() end end) '
        f'if force == nil then return "R {i} refused no_object no army; {tag}" end '
        'local function st() local v = nil pcall(function() v = force:active_stance() end) return v end '
        'local s0 = st() '
        f'if s0 == "{s}" then return "R {i} already " .. tostring(s0) .. "; {tag}" end '
        f'local can = nil pcall(function() can = force:can_activate_stance("{s}") end) '
        f'if can ~= true then return "R {i} refused cannot_activate " .. tostring(can) .. "; {tag}" end '
        'local cmn = env.common or common '
        f'local oks = pcall(function() cmn.call_context_command("CcoCampaignCharacter", {q}, "Select(false)") end) '
        f'if not oks then return "R {i} refused select_failed; {tag}" end '
        'local sel = nil pcall(function() sel = env.cco("CcoCampaignRoot",""):Call("SelectedCharacter.CQI") end) '
        'if sel == nil then pcall(function() sel = cm:get_campaign_ui_manager():get_char_selected_cqi() end) end '
        f'if tonumber(sel) ~= {q} then return "R {i} refused selection_unconfirmed selected=" .. tostring(sel) .. "; {tag}" end '
        'local btn = nil pcall(function() '
        f'btn = env.find_uicomponent(env.core:get_ui_root(), "hud_campaign", "BL_parent", "land_stance_button_stack", "button_{s}") end) '
        f'if not btn then return "R {i} refused button_missing; {tag}" end '
        'local vis, cs = nil, nil pcall(function() vis = btn:Visible() cs = btn:CurrentState() end) '
        f'if vis ~= true or (type(cs) == "string" and cs:find("inactive")) then return "R {i} refused button_inactive " .. tostring(cs) .. "; {tag}" end '
        'local okc, err = pcall(function() btn:SimulateLClick() end) '
        f'if not okc then return "R {i} refused click_failed " .. tostring(err) .. "; {tag}" end '
        'local s1 = st() '
        f'if s1 == "{s}" then return "R {i} ok " .. tostring(s0) .. " -> " .. tostring(s1) .. "; {tag}" end '
        f'return "R {i} unconfirmed " .. tostring(s0) .. " -> " .. tostring(s1) .. "; {tag}"')


# ---------------------------------------------------------------- cheats (behind his Cheats switch)
#
# His word 2026-11-30 15:07 "Cheats switch, off": the game's script shortcuts only behind a separate
# switch, off by default, each confirmed in chat before it runs. Every cheat is HELD for his yes in
# chat() at every dial step, never in the turn sweep (sweep_prefs forces cheats off), and nothing of
# them exists in the prompt, the schema or validate_actions while the switch is off. Each signature
# below is READ from a shipped CA call site (cited); none is run in game yet.
CHEAT_GOLD_MIN, CHEAT_GOLD_MAX = 100, 50000
_FACTION_KEY_RE = re.compile(r"^[a-z0-9_]{3,100}$")  # goes inside a Lua string


def _culture_code(key):
    """"wh2_main_hef_eataine" -> "hef". The dump carries no culture for other factions, so the
    offer list filters on the key's culture token; the chunk checks :culture() in the game."""
    parts = key.split("_") if isinstance(key, str) else []
    return parts[2] if len(parts) > 2 else None


def _cheat_offer(state):
    """What each cheat may target now, from the dump: one function for the prompt, the schema
    enums and validate_actions. build: [(region, slot_idx)] with a construction in progress;
    war: factions he is at war with; confed: met factions of his culture (not allies at war)."""
    build = []
    for r in (state.get("regions") or []):
        if isinstance(r, dict) and isinstance(r.get("region"), str) and _TECH_KEY_RE.match(r["region"]):
            for sl in r.get("slots") or []:
                if isinstance(sl, dict) and sl.get("constructing") and isinstance(sl.get("idx"), int):
                    build.append((r["region"], sl["idx"]))
    dip = state.get("diplomacy") if isinstance(state.get("diplomacy"), dict) else {}
    lst = lambda k: [x for x in (dip.get(k) if isinstance(dip.get(k), list) else [])
                     if isinstance(x, str) and _FACTION_KEY_RE.match(x)]
    war = lst("at_war_with")
    mine = _culture_code(state.get("culture")) or _culture_code(state.get("faction"))
    confed = [k for k in lst("met") if k != state.get("faction") and mine and _culture_code(k) == mine]
    return {"build": build, "war": war, "confed": confed}


def _cheat_gold_chunk(c, why):
    """cheat_add_gold: cm:treasury_mod(faction_key, amount), as shipped at
    wh3_campaign_daemon_cults.lua:104 (`cm:treasury_mod(faction_key, 5000)`). Read back through
    faction:treasury() (the dump's read)."""
    i, n = c["id"], int(c["amount"])
    tag = f"CHEAT gold {n}; {why}"
    return (
        f'{_LUA_TURN_GUARD}'
        f'local tb = turn_bad() if tb then return "R {i} refused " .. tb .. "; {tag}" end '
        'local fk = nil pcall(function() fk = cm:get_local_faction_name(true) end) '
        f'if type(fk) ~= "string" then return "R {i} refused no_object no faction; {tag}" end '
        'local function gold() local g = nil pcall(function() local v = cm:get_faction(fk):treasury() '
        'if type(v) == "number" then g = v end end) return g end '
        'local g0 = gold() '
        f'local ok, err = pcall(function() cm:treasury_mod(fk, {n}) end) '
        f'if not ok then return "R {i} refused cheat_failed " .. tostring(err) .. "; {tag}" end '
        'local g1 = gold() '
        'local money = " treasury " .. tostring(g0) .. " -> " .. tostring(g1) '
        f'if type(g0) == "number" and type(g1) == "number" and g1 > g0 then return "R {i} ok" .. money .. "; {tag}" end '
        f'return "R {i} unconfirmed" .. money .. "; {tag}"')


def _cheat_build_chunk(c, why):
    """cheat_finish_build: the key of the building under construction from the slot CCO
    (ConstructionItemContext.BuildingLevelRecordContext, ca-idioms.md:55-57; `.Key` on a record
    context as at lib_campaign_manager.lua:5002), then cm:region_slot_instantly_upgrade_building(slot,
    key), as shipped at wh2_campaign_custom_starts.lua:629 (slot from slot_list():item_at as at
    wh3_dlc24_mother_ostankya.lua:918). Key unreadable = refuse (never a guessed building). Read
    back: the slot's building():name() equals the key. UNVERIFIED IN GAME: what happens to the
    queued construction item after an instant upgrade."""
    i, r, k = c["id"], c["region"], int(c["slot_idx"])
    tag = f"CHEAT finish build {r} slot {k}; {why}"
    return (
        f'{CCO_ENV_BRIDGE} {_LUA_TURN_GUARD}'
        f'if not env then return "R {i} refused no_object no game context; {tag}" end '
        f'local tb = turn_bad() if tb then return "R {i} refused " .. tb .. "; {tag}" end '
        'local key = nil pcall(function() '
        f'local sett = env.cco("CcoCampaignRoot",""):Call(\'SettlementList.FirstContext(RegionRecordKey == "{r}")\') '
        f'key = sett:Call("BuildingSlotList.At({k})"):Call("ConstructionItemContext.BuildingLevelRecordContext.Key") end) '
        f'if type(key) ~= "string" or key == "" then return "R {i} refused not_constructing " .. tostring(key) .. "; {tag}" end '
        f'local function slot() return cm:get_region("{r}"):settlement():slot_list():item_at({k}) end '
        'local s = nil pcall(function() s = slot() end) '
        f'if s == nil then return "R {i} refused no_object no slot; {tag}" end '
        'local ok, err = pcall(function() cm:region_slot_instantly_upgrade_building(s, key) end) '
        f'if not ok then return "R {i} refused cheat_failed " .. tostring(err) .. "; {tag}" end '
        'local now = nil pcall(function() local s1 = slot() if s1:has_building() then now = s1:building():name() end end) '
        f'if now == key then return "R {i} ok " .. key .. " built; {tag}" end '
        f'return "R {i} unconfirmed wanted " .. key .. ", slot has " .. tostring(now) .. "; {tag}"')


def _cheat_peace_chunk(c, why):
    """cheat_force_peace: cm:force_make_peace(faction_key, target_key), as shipped at
    wh2_campaign_custom_starts.lua:998 (and wh2_campaign_confederation_missions.lua:336). Pre-check
    and read back: faction:at_war_with(other) (lib_campaign_manager.lua:8336)."""
    i, t = c["id"], c["faction"]
    tag = f"CHEAT peace {t}; {why}"
    return (
        f'{_LUA_TURN_GUARD}'
        f'local tb = turn_bad() if tb then return "R {i} refused " .. tb .. "; {tag}" end '
        'local fk, me, other = nil, nil, nil pcall(function() fk = cm:get_local_faction_name(true) '
        f'me = cm:get_faction(fk) other = cm:get_faction("{t}") end) '
        f'if not me or not other or other:is_null_interface() then return "R {i} refused no_object; {tag}" end '
        'local function war() local w = nil pcall(function() w = me:at_war_with(other) end) return w end '
        'local w0 = war() '
        f'if w0 == false then return "R {i} already not at war; {tag}" end '
        f'if w0 ~= true then return "R {i} refused unreadable war state " .. tostring(w0) .. "; {tag}" end '
        f'local ok, err = pcall(function() cm:force_make_peace(fk, "{t}") end) '
        f'if not ok then return "R {i} refused cheat_failed " .. tostring(err) .. "; {tag}" end '
        f'if war() == false then return "R {i} ok at peace; {tag}" end '
        f'return "R {i} unconfirmed still at war after the call; {tag}"')


def _cheat_confed_chunk(c, why):
    """cheat_confederate: cm:force_confederation(absorber_key, absorbed_key), absorber first, as
    shipped at wh2_campaign_confederation_missions.lua:323 and wh3_campaign_subjugation.lua:199.
    Pre-check: same culture (faction:culture() compared as at wh3_campaign_harmony.lua:13) and not
    dead (:is_dead(), wh2_campaign_confederation_missions.lua:335). Read back: the target is dead."""
    i, t = c["id"], c["faction"]
    tag = f"CHEAT confederate {t}; {why}"
    return (
        f'{_LUA_TURN_GUARD}'
        f'local tb = turn_bad() if tb then return "R {i} refused " .. tb .. "; {tag}" end '
        'local fk, me, other = nil, nil, nil pcall(function() fk = cm:get_local_faction_name(true) '
        f'me = cm:get_faction(fk) other = cm:get_faction("{t}") end) '
        f'if not me or not other or other:is_null_interface() then return "R {i} refused no_object; {tag}" end '
        'local function dead() local d = nil pcall(function() d = cm:get_faction("' + t + '"):is_dead() end) return d end '
        f'if dead() ~= false then return "R {i} refused gone; {tag}" end '
        'local same = nil pcall(function() same = other:culture() == me:culture() end) '
        f'if same ~= true then return "R {i} refused other_culture; {tag}" end '
        f'local ok, err = pcall(function() cm:force_confederation(fk, "{t}") end) '
        f'if not ok then return "R {i} refused cheat_failed " .. tostring(err) .. "; {tag}" end '
        f'if dead() == true then return "R {i} ok confederated; {tag}" end '
        f'return "R {i} unconfirmed the faction is still there; {tag}"')


CHEAT_KIND = {"cheat_add_gold": "cheat_gold", "cheat_finish_build": "cheat_build",
              "cheat_force_peace": "cheat_peace", "cheat_confederate": "cheat_confed"}
CHEAT_KINDS = set(CHEAT_KIND.values())


def cheat_lines(rules, state):
    """The short CHEATS block, only ever called with the switch on."""
    off = _cheat_offer(state)
    out = ["", "CHEATS (his Cheats switch is on; use one only when he asks for that cheat; each is held until he replies yes in this chat, so tell him 'it waits for your yes'):",
           f'- cheat_add_gold {{"amount": {CHEAT_GOLD_MIN}..{CHEAT_GOLD_MAX}}}']
    if off["build"]:
        out.append('- cheat_finish_build {"region": key, "slot_idx": n} (finishes a build in progress now): '
                   + "; ".join(f"{_region_name(rules, r)} slot {k} = {r}, {k}" for r, k in off["build"]))
    if off["war"]:
        out.append('- cheat_force_peace {"faction": key}: '
                   + "; ".join(f"{_faction_name(state, k)} = {k}" for k in off["war"]))
    if off["confed"]:
        out.append('- cheat_confederate {"faction": key}: '
                   + "; ".join(f"{_faction_name(state, k)} = {k}" for k in off["confed"]))
    return out


PROBE_CMD = "/probe"


def _probe_chunk(c):
    """Probe 0 (catalogue "What the in-game probes must prove first"): READ-ONLY. Every read is
    its own pcall and logs one line "PROBE <id> <name> ok|err <value>" (the chunk's return value
    is logged by the mod as "exec result: R <id> ok probe ..." followed by these lines). No
    Toggle, StartResearching, selection or click; a test pins that. c: id, regions (keys), army
    (a general's cqi or None), slots {region: n}."""
    i = c["id"]
    regions = [r for r in c.get("regions") or [] if re.fullmatch(r"[A-Za-z0-9_]+", r)][:12]
    army = c.get("army") if isinstance(c.get("army"), int) else None
    cur = "PlayersFaction.TechnologyManagerContext.CurrentResearchingTechnologyContext"
    L = [CCO_ENV_BRIDGE,
         'local L, n = {}, 0',
         'local function put(name, f) local ok, v = pcall(f) n = n + 1 '
         f'local s = (string.gsub(tostring(v), "[\\r\\n]", " ")) L[#L + 1] = "PROBE {i} " .. name .. " " .. (ok and "ok " or "err ") .. s end',
         'local root = nil pcall(function() root = env.cco("CcoCampaignRoot", "") end)',
         'local function cc(q) return function() return root:Call(q) end end',
         'put("env", function() return env ~= nil end)',
         'put("multiplayer", function() return cm:is_multiplayer() end)',
         'put("local_turn", function() return cm:is_local_players_turn(true) end)',
         'put("players_faction", cc("PlayersFaction.FactionRecordContext.Key"))',
         'put("tech_list_size", cc("PlayersFaction.TechnologyList.Size"))',
         f'put("tech_current", cc("{cur}.RecordContext.Key"))',
         f'put("tech_current_valid", cc("IsContextValid({cur})"))',
         f'put("tech_current_duration", cc("{cur}.Duration"))',
         'put("research_queue_idle", function() return cm:get_faction(cm:get_local_faction_name(true)):research_queue_idle() end)',
         # scan: counts, and the first 25 researchable keys (the enum start_research lacks)
         'put("tech_scan", function() local size = root:Call("PlayersFaction.TechnologyList.Size") '
         'local can, done, queued, shown = 0, 0, 0, 0 '
         'for k = 0, math.min(tonumber(size) or 0, 400) - 1 do '
         'local t = root:Call("PlayersFaction.TechnologyList.At(" .. k .. ")") '
         'if t ~= nil then local key = t:Call("RecordContext.Key") '
         'if t:Call("IsResearched") == true then done = done + 1 end '
         'if t:Call("IsQueued") == true then queued = queued + 1 end '
         'if t:Call("CanResearch") == true then can = can + 1 '
         f'if shown < 25 then shown = shown + 1 L[#L + 1] = "PROBE {i} tech_can ok " .. tostring(key) end end end end '
         'return "researched=" .. done .. " can=" .. can .. " queued=" .. queued end)',
         'put("selected_cqi_cco", cc("SelectedCharacter.CQI"))',
         'put("selected_cqi_uim", function() return cm:get_campaign_ui_manager():get_char_selected_cqi() end)',
         'put("stance_stack", function() local b = env.find_uicomponent(env.core:get_ui_root(), '
         '"hud_campaign", "BL_parent", "land_stance_button_stack") return b ~= nil and tostring(b:Visible()) or "missing" end)',
         'put("initiative_sets", function() local sz = root:Call("PlayersFaction.InitiativeSetList.Size") local out = {} '
         'for k = 0, math.min(tonumber(sz) or 0, 8) - 1 do '
         'out[#out + 1] = tostring(root:Call("PlayersFaction.InitiativeSetList.At(" .. k .. ").InitiativeSetContext.Name")) end '
         'return tostring(sz) .. " " .. table.concat(out, " | ") end)']
    for r in regions:
        sett = f'SettlementList.FirstContext(RegionRecordKey == \\"{r}\\")'
        L.append(f'put("tax_exempt {r}", cc("{sett}.FactionProvinceManagerContext.IsTaxExempt"))')
        L.append(f'put("tax_turn {r}", cc("{sett}.FactionProvinceManagerContext.IsLocalPlayersTurn"))')
    for r in regions[:3]:
        sett = f'SettlementList.FirstContext(RegionRecordKey == \\"{r}\\")'
        for k in range(min(int((c.get("slots") or {}).get(r) or 0), 10)):
            for q in ("IsRepairing", "CanRepair", "RepairCost", "BuildingContext.IsDamaged"):
                L.append(f'put("slot {r}#{k} {q}", cc("{sett}.BuildingSlotList.At({k}).{q}"))')
            L.append(f'put("slot {r}#{k} percent_health", function() local s = cm:get_region("{r}"):settlement():slot_list():item_at({k}) '
                     'if not s:has_building() then return "empty" end return s:building():percent_health() end)')
    if army is not None:
        L.append(f'local force = nil pcall(function() force = cm:get_character_by_cqi({army}):military_force() end)')
        L.append('put("army_active_stance", function() return force:active_stance() end)')
        L.append('put("army_recruitment_item_count", function() return force:recruitment_item_count() end)')
        for s in ARMY_STANCES:
            st = STANCE_PREFIX + s.upper()
            L.append(f'put("can_activate_stance {s}", function() return force:can_activate_stance("{st}") end)')
    L.append(f'return "R {i} ok probe reads=" .. n .. "\\n" .. table.concat(L, "\\n")')
    return "\n".join(L)


def probe_order(state):
    """The /probe command as a probe cmd dict, from the dump (no model call)."""
    regions = [r.get("region") for r in (state.get("regions") or []) if isinstance(r, dict)
               and isinstance(r.get("region"), str)]
    armies = [a.get("cqi") for a in (state.get("armies") or []) if isinstance(a, dict)
              and isinstance(a.get("cqi"), int)]
    slots = {r.get("region"): len(r.get("slots") or []) for r in (state.get("regions") or [])
             if isinstance(r, dict)}
    return {"id": uuid.uuid4().hex[:12], "kind": "probe", "regions": regions,
            "army": armies[0] if armies else None, "slots": slots, "why": "probe 0"}


# Panel probes (his words 16:22 "Treaty screen clicks", 16:28 "yea id prefer if it was clicks"):
# READ-ONLY walks of one open panel's UI tree, so the click sequences can be built from measured
# component names. Panel roots and open checks are READ from shipped code:
# diplo: diplomacy_dropdown, open via is_panel_open("diplomacy_dropdown") (lib_campaign_manager.lua:15699),
#   faction list rows at faction_panel > sortable_list_factions > list_clip > list_box (lib_campaign_ui.lua:4158),
#   status panels faction_left/right_status_panel (lib_campaign_ui.lua:4263, 4295).
# skills: character_details_panel (lib_campaign_ui.lua:3448), skill tree skills_subpanel (lib_campaign_ui.lua:3910,
#   wh_campaign_scripted_tours.lua:1072), character_context_parent (lib_campaign_ui.lua:3356).
# Node reads: Id, Visible(true), CurrentState, IsInteractive (lib_common.lua:571-578), IsDisabled
# (wh3_prologue_kislev_expedition_interventions.lua:5964), GetStateText (lib_help_pages.lua:2640),
# ChildCount/Find via UIComponent (wh3_battle_prologue_values.lua:86-88), GetContextObjectId
# (wh3_battle_prologue_values.lua:91; the campaign type names tried here are UNMEASURED, that is
# what the probe is for).
UI_PROBES = {
    "diplo": {"panel": "diplomacy_dropdown", "why": "diplomacy probe",
              # an overview of the whole screen, then the parts the treaty clicks live in, each
              # with its own budget so the faction list cannot use it all up
              "walks": ((("diplomacy_dropdown",), 3, 120),
                        (("diplomacy_dropdown", "offers_panel"), 8, 250),           # lib_campaign_ui.lua:10095
                        (("diplomacy_dropdown", "faction_panel_bottom"), 6, 80),    # lib_campaign_ui.lua:10065
                        (("diplomacy_dropdown", "faction_left_status_panel"), 5, 60),
                        (("diplomacy_dropdown", "faction_right_status_panel"), 5, 60)),
              "rows": ("diplomacy_dropdown", "faction_panel", "sortable_list_factions", "list_clip", "list_box"),
              "ctx": ("CcoCampaignFaction",),
              "who": (("left_faction", ("diplomacy_dropdown", "faction_left_status_panel"), "CcoCampaignFaction"),
                      ("right_faction", ("diplomacy_dropdown", "faction_right_status_panel"), "CcoCampaignFaction"))},
    "skills": {"panel": "character_details_panel", "why": "skills probe",
               "walks": ((("character_details_panel",), 1, 40),
                         (("character_details_panel", "skills_subpanel"), 9, 300)),
               "rows": None,
               "ctx": ("CcoCampaignCharacter", "CcoCharacterSkill", "CcoCampaignCharacterSkill"),
               "who": (("character", ("character_details_panel", "character_context_parent"), "CcoCampaignCharacter"),)},
}
UI_PROBE_TEXT_MAX = 40
UI_PROBE_KIDS_MAX = 40


def _ui_probe_chunk(c):
    """Lua for a panel probe. Every read is pcall-fenced; output is bounded (walk depth and node
    caps per UI_PROBES, children per node, text length). One line when the panel is not open.
    Lines: "PROBE <id> <tag>_ui ok <path>|vis=..|state=..|inter=..|dis=..|kids=..|ctx=..|text=.."
    (path joined by ">" so the report's " ok " split cannot land inside it)."""
    i, tag = c["id"], c["panel_kind"]
    cfg = UI_PROBES[tag]
    lua_path = lambda p: ", ".join(f'"{x}"' for x in p)
    ctx = ", ".join(f'"{x}"' for x in cfg["ctx"])
    L = [CCO_ENV_BRIDGE,
         'local L, n = {}, 0',
         'local function clean(v) local s = (string.gsub(tostring(v), "[\\r\\n|]", " ")) '
         f'if #s > {UI_PROBE_TEXT_MAX} then s = string.sub(s, 1, {UI_PROBE_TEXT_MAX}) .. "..." end return s end',
         'local function put(name, f) local ok, v = pcall(f) n = n + 1 '
         f'L[#L + 1] = "PROBE {i} " .. name .. " " .. (ok and "ok " or "err ") .. clean(v) end',
         'local UIC = (env and env.UIComponent) or UIComponent',
         'local function find(...) local a = {...} local u = nil pcall(function() '
         'u = env.find_uicomponent(env.core:get_ui_root(), (unpack or table.unpack)(a)) end) return u end',
         'local open = nil pcall(function() open = cm:get_campaign_ui_manager():is_panel_open("' + cfg["panel"] + '") end)',
         # open = the panel manager says so OR the root is found and visible (CA reads it both ways,
         # lib_campaign_manager.lua:15699 and lib_campaign_ui.lua:4219); both reads go in the closed line
         f'local pr = find({lua_path((cfg["panel"],))}) local vis = nil '
         'if pr then pcall(function() vis = pr:Visible(true) end) end',
         f'if not env or not pr or (open ~= true and vis ~= true) then '
         f'return "R {i} ok probe {tag} reads=1\\nPROBE {i} {tag}_panel ok closed open=" .. tostring(open) '
         '.. " found=" .. tostring(pr ~= nil) .. " visible=" .. tostring(vis) end',
         f'local CTX = {{{ctx}}}',
         'local function node(u, path, d, maxd, cap, cnt) '
         'if cnt[1] >= cap then if not cnt[2] then cnt[2] = true '
         f'L[#L + 1] = "PROBE {i} {tag}_truncated ok " .. tostring(cnt[3]) .. " cap=" .. cap end return end cnt[1] = cnt[1] + 1 '
         'local id = "?" pcall(function() id = u:Id() end) '
         'local p = path == "" and tostring(id) or (path .. ">" .. tostring(id)) '
         'local function rd(f) local ok, v = pcall(f, u) if ok then return v end return "err" end '
         'local kids = rd(function(x) return x:ChildCount() end) '
         'local cx = {} for _, t in ipairs(CTX) do local ok, v = pcall(function() return u:GetContextObjectId(t) end) '
         'if ok and v ~= nil and v ~= "" then cx[#cx + 1] = t .. "=" .. tostring(v) end end '
         'local s = p .. "|vis=" .. tostring(rd(function(x) return x:Visible(true) end)) '
         '.. "|state=" .. tostring(rd(function(x) return x:CurrentState() end)) '
         '.. "|inter=" .. tostring(rd(function(x) return x:IsInteractive() end)) '
         '.. "|dis=" .. tostring(rd(function(x) return x:IsDisabled() end)) '
         '.. "|kids=" .. tostring(kids) .. "|ctx=" .. table.concat(cx, ",") '
         '.. "|text=" .. clean(rd(function(x) return x:GetStateText() end)) '
         f'L[#L + 1] = "PROBE {i} {tag}_ui ok " .. (string.gsub(s, "[\\r\\n]", " ")) n = n + 1 '
         'if d < maxd and type(kids) == "number" then '
         f'for k = 0, math.min(kids, {UI_PROBE_KIDS_MAX}) - 1 do local ch = nil '
         'pcall(function() ch = UIC(u:Find(k)) end) if ch then node(ch, p, d + 1, maxd, cap, cnt) end end end end']
    for path, depth, cap in cfg["walks"]:
        L.append(f'do local u = find({lua_path(path)}) if u then node(u, "", 0, {depth}, {cap}, {{0, false, "{">".join(path)}"}}) '
                 f'else L[#L + 1] = "PROBE {i} {tag}_missing ok {">".join(path)}" end end')
    if cfg["rows"]:
        L.append(f'do local lb = find({lua_path(cfg["rows"])}) local seen = 0 '
                 f'put("{tag}_rows", function() return lb and lb:ChildCount() or "missing" end) '
                 'if lb then for k = 0, math.min(lb:ChildCount(), 80) - 1 do local r = nil pcall(function() r = UIC(lb:Find(k)) end) '
                 'if r then local st = "" pcall(function() st = tostring(r:CurrentState()) end) '
                 'if string.find(string.lower(st), "^selected") then seen = seen + 1 '
                 f'put("{tag}_chosen_row", function() return r:Id() .. " state=" .. st .. " text=" .. clean(r:GetStateText()) end) '
                 'end end end end end')
    for name, path, ctype in cfg["who"]:
        L.append(f'put("{tag}_{name}", function() return find({lua_path(path)}):GetContextObjectId("{ctype}") end)')
    if tag == "skills":
        L.append(f'put("skills_char_cqi_uim", function() return cm:get_campaign_ui_manager():get_char_selected_cqi() end)')
    L.append(f'return "R {i} ok probe {tag} reads=" .. n .. "\\n" .. table.concat(L, "\\n")')
    return "\n".join(L)


def ui_probe_order(kind):
    return {"id": uuid.uuid4().hex[:12], "kind": "probe_ui", "panel_kind": kind, "why": UI_PROBES[kind]["why"]}


_PROBE_LINE_RE = re.compile(r"^PROBE (\w+) (.+?) (ok|err) ?(.*)$")


def _panel_kind(rows):
    """Which probe a run is: "diplo", "skills" or None (Probe 0), from its read names."""
    for name, _s, _v in rows:
        for k in UI_PROBES:
            if name.startswith(k + "_"):
                return k
    return None


def _panel_report(kind, pid, rows):
    """A panel probe run as an indented tree plus the chosen faction / character lines."""
    title = {"diplo": "Diplomacy screen", "skills": "Skills panel"}[kind]
    if any(n == f"{kind}_panel" for n, _s, _v in rows):
        cmd = f"/probe {kind}"
        return [f"\n## {title} (run {pid})",
                f"- not open when the probe ran; open it and type {cmd} again."]
    out = [f"\n## {title} (run {pid}, {len(rows)} lines). Each component: path, then "
           "visible, state, interactive, disabled, children, context ids, text."]
    tree = [(v, s) for n, s, v in rows if n == f"{kind}_ui"]
    for v, s in tree:
        path, _, rest = v.partition("|")
        parts = path.split(">")
        out.append("  " * (len(parts) - 1) + f"- {parts[-1]}  " + rest.replace("|", "  ")
                   + ("" if s == "ok" else "  ERR"))
    other = [(n, s, v) for n, s, v in rows if n != f"{kind}_ui"]
    if other:
        out.append(f"\n### {title}: who is chosen, and other reads")
        out += [f"- {n}: {'MEASURED' if s == 'ok' else 'ERR'} {v}".rstrip() for n, s, v in other]
    return out


def probe_report(log_text):
    """The last probe run of each kind in the mod log (Probe 0, /probe diplo, /probe skills), as
    docs-ready text: one line per read, grouped, each marked MEASURED (the read returned) or ERR
    (it threw, with the error); panel probes print their component tree indented."""
    runs = {}
    order = []
    for line in (log_text or "").splitlines():
        m = _PROBE_LINE_RE.match(line.strip())
        if not m:
            continue
        pid, name, status, value = m.groups()
        if pid not in runs:
            runs[pid] = []
            order.append(pid)
        runs[pid].append((name, status, value))
    if not order:
        return ("No probe results in the log. Type /probe (or /probe diplo with the diplomacy screen "
                "open, or /probe skills with a character's skills open) in Alfred's chat during a "
                "campaign, then run this again.")
    last = {}
    for pid in order:
        last[_panel_kind(runs[pid])] = pid
    out = []
    if None in last:
        out += _probe0_report(last[None], runs[last[None]])
    for kind in UI_PROBES:
        if kind in last:
            out += _panel_report(kind, last[kind], runs[last[kind]])
    return "\n".join(out).lstrip("\n")


def _probe0_report(pid, rows):
    heads = (("Turn and context", ("env", "multiplayer", "local_turn", "players_faction",
                                   "selected_cqi", "stance_stack", "initiative_sets")),
             ("Technology", ("tech_", "research_queue")),
             ("Tax exemption", ("tax_",)), ("Slots and repair", ("slot ",)),
             ("Army", ("army_", "can_activate_stance")))
    out = [f"Probe 0 results (run {pid}, {len(rows)} reads). MEASURED = the read returned in game; "
           "ERR = it threw."]
    used = set()
    for title, prefixes in heads:
        sel = [r for r in rows if r[0].startswith(prefixes) and r[0] not in used]
        if not sel:
            continue
        out.append(f"\n## {title}")
        for name, status, value in sel:
            used.add(name)
            out.append(f"- {name}: {'MEASURED' if status == 'ok' else 'ERR'} {value}".rstrip())
    rest = [r for r in rows if r[0] not in used]
    if rest:
        out.append("\n## Other")
        out += [f"- {n}: {'MEASURED' if s == 'ok' else 'ERR'} {v}".rstrip() for n, s, v in rest]
    return out


ACTION_CHUNKS = {"tax": _tax_chunk, "research": _research_chunk, "stance": _stance_chunk,
                 "cheat_gold": _cheat_gold_chunk, "cheat_build": _cheat_build_chunk,
                 "cheat_peace": _cheat_peace_chunk, "cheat_confed": _cheat_confed_chunk}
ACTION_CAP = {"set_tax_exempt": "taxes", "start_research": "research", "set_army_stance": "stances",
              **dict.fromkeys(CHEAT_KIND, "cheats")}
ACTION_KIND = {"set_tax_exempt": "tax", "start_research": "research", "set_army_stance": "stance", **CHEAT_KIND}


def skill_cmds_as_exec(cmds):
    """Bridge both command kinds over the live exec channel (installed pack predates
    the fixes). Skills: CA's real 4-arg add_skill, native mode, verified. Buildings:
    the REAL game queue via CcoBuildingLevelRecord.IssueCommandForBuildingBrowser —
    idiom from CA's own wh3_dlc24_matters_of_state.lua; gold charged up-front,
    visible timer, no internal pending queue."""
    out = []
    for c in cmds:
        why = _lua_safe(c.get("why", ""))
        if c["kind"] == "skill":
            # B1b: NATIVE ONLY. The retry with ignore_requirements=true is gone. It
            # disabled the game's own prerequisite check — the suspenders half of this
            # design's belt-and-suspenders — so a skill whose in-game prereqs are unmet
            # would be granted anyway. It was also never the call that worked: the one
            # owner-witnessed grant (2026-08-31 19:31:27, Tyrion's Combined Elites) came
            # from the native (false, false) form. A refusal here is the game correctly
            # saying no, and is reported rather than overridden.
            code = _skill_chunk(c, why)
        elif c["kind"] == "building":
            code = _build_chunk(c, why)
        elif c["kind"] in ACTION_CHUNKS or c["kind"] in ("probe", "probe_ui"):
            # NO cap stamp (only skills and buildings are tagged): taxes, research and stances
            # have no MCT row, and packs older than today's (2026-11-30, the mod's DAEMON_CAPS)
            # refuse a tagged order whose row is missing (src/lua/aigen.lua F10 gate). So they
            # stay untagged until the new pack is the minimum. validate_actions is the
            # capability gate for them; the probes are read-only and need none.
            code = (_probe_chunk(c) if c["kind"] == "probe" else _ui_probe_chunk(c) if c["kind"] == "probe_ui"
                    else ACTION_CHUNKS[c["kind"]](c, why))
            out.append({"id": c["id"], "kind": "exec", "code": code})
            continue
        else:
            out.append(c)
            continue
        # CAPABILITY STAMP, carried through the rewrite. Every command becomes kind="exec"
        # here, so the executor in-game cannot tell a building from a skill any more — it
        # would have to read the generated Lua. The capability travels as its own field
        # instead, and the mod refuses anything whose capability the player has switched off.
        #
        # HONEST SCOPE, because a gate that overclaims is worse than none: this defends
        # against a daemon BUG and against a stale commands file — a batch decided before he
        # unchecked the box, which is a real case since the file outlives the decision. It is
        # NOT a defence against a maliciously rewritten daemon, which could simply stamp a
        # different capability. The daemon-side gates in validate() are the real enforcement;
        # this is the one that survives them being wrong.
        out.append({"id": c["id"], "kind": "exec", "code": code,
                    "cap": "skills" if c["kind"] == "skill" else "buildings"})
    return out


CARRY_CAP = 50  # ponytail: cap carried-forward commands so a long session's file can't
# grow unbounded; oldest carried entries fall off first, new writes always win

_ENTRY_RE = re.compile(r'^\{\s*(.*?)\s*\},?$')
_ID_RE = re.compile(r'\bid\s*=\s*("(?:[^"\\]|\\.)*"|-?\d+)')


def _id_token(v):
    return str(v) if isinstance(v, int) else lua_quote(v)


def _read_existing_commands():
    """Parse aigen_commands.lua's entry lines before we truncate-rewrite it, so
    write_commands can carry forward anything the mod hasn't executed yet (it dedupes by
    id, tracked in aigen_done_<id>) instead of wholesale-clobbering an in-flight sweep's
    or chat's not-yet-consumed commands (finding 7). Returns [(id_token_or_None, raw_line)]
    in file order; a line that doesn't parse is kept with id_token=None so it's always
    carried forward verbatim rather than dropped."""
    if not os.path.exists(COMMANDS):
        return []
    try:
        text = open(COMMANDS, encoding="utf-8", errors="replace").read()
    except OSError:
        return []
    entries = []
    for line in text.splitlines():
        s = line.strip()
        m = _ENTRY_RE.match(s)
        if not m:
            continue
        idm = _ID_RE.search(m.group(1))
        entries.append((idm.group(1) if idm else None, s.rstrip(",")))
    return entries


def write_commands(cmds, cid=None, turn=None):
    """B5: stamp the campaign this batch was decided for. aigen_commands.lua is ONE file
    shared by every campaign while the done-flags that stop re-execution live in the
    savegame, so an unstamped command written for campaign A executes in campaign B the
    first time he switches saves. The mod skips anything whose stamp isn't its own.

    cid None (pre-B5 pack, which never reports an id) writes no stamp — and the pre-B5 mod
    doesn't check for one, so the old pack keeps working exactly as it does today."""
    if cid is not None:
        cmds = [dict(c, campaign=cid) for c in cmds]
    # AND THE TURN IT WAS DECIDED ON. The campaign stamp above stops commands leaking
    # between campaigns; it cannot stop them leaking BACKWARDS inside one. The done-flags
    # that prevent re-execution live in the savegame and roll back with it, while this file
    # does not — so loading a save from ten turns ago finds up to CARRY_CAP carried commands
    # with their flags gone, and replays orders decided for a position that no longer
    # exists. The executor skips anything stamped later than the current turn.
    if turn is not None:
        cmds = [dict(c, turn=int(turn)) for c in cmds]
    new_tokens = {_id_token(c["id"]) for c in cmds if c.get("id") is not None}
    carried = [raw for (tok, raw) in _read_existing_commands()
               if tok is None or tok not in new_tokens]
    _emit_commands(carried[-CARRY_CAP:], cmds)


def _emit_commands(carried, cmds=()):
    lines = ["return {"]
    for raw in carried:
        lines.append("  " + raw + ",")
    for c in cmds:
        fields = ", ".join(
            f"{k} = {v if isinstance(v, int) else lua_quote(v)}"
            for k, v in c.items())
        lines.append("  { " + fields + " },")
    lines.append("}")
    inplace_write(COMMANDS, "\n".join(lines))


def process_executed_report(text):
    """The mod lists the ids it has run (one per line, aigen_executed.txt). MARK them
    `done = true` in aigen_commands.lua and keep the entry: the done-flag that stops a re-run
    lives in the SAVEGAME, so reloading the same turn's save loses it, but a new mod skips
    any entry carrying `done` (audit 2026-10-14 #1). The entry must stay in the file because
    _already_sent reads it as this turn's record of what was sent (duplicate-order guard,
    cancel notes); the CARRY_CAP pushes it out in time. An old mod ignores the unknown field
    (today's behaviour). Unknown ids are a no-op; an old mod never writes the report."""
    done = {_id_token(i) for i in (text or "").split() if i}
    if not done:
        return
    entries = _read_existing_commands()
    keep, changed = [], False
    for tok, raw in entries:
        if tok in done and not re.search(r"\bdone\s*=\s*true\b", raw):
            raw = raw[:-1].rstrip() + ", done = true }"
            changed = True
        keep.append(raw)
    if changed:
        _emit_commands(keep)


RESULT_WAIT = 5.0  # seconds chat() waits for the game's verdict on its orders; tests shorten it
_FAILED_RE = re.compile(r"\bfailed = true\b")
_FAIL_NOTE_RE = re.compile(r'\bfail = ("(?:[^"\\]|\\.)*")')
_RESULT_RE = re.compile(r"exec result: R (\w+) (ok|already|refused|unconfirmed)\s*([^;]*)")
_EXECLINE_RE = re.compile(r"\b(EXEC FAIL|EXEC|DROP) (\w+):? ?(.*)$")
# The executor's turn skip (src/lua/aigen.lua execute_commands): the order was not run because
# the save is on another turn. The other-campaign SKIP is not this campaign's order: not read.
_SKIP_TURN_RE = re.compile(r"\bSKIP (\w+): decided on turn (\d+), this save is on turn (\d+)")


def _mod_log():
    """The mod's log (aigen_log.txt, src/lua/aigen.lua:14), beside the commands file in the
    exchange dir. Taken from COMMANDS so a test that moves COMMANDS never reads the live log."""
    return os.path.join(os.path.dirname(COMMANDS), "aigen_log.txt")


def _log_size():
    try:
        return os.path.getsize(_mod_log())
    except OSError:
        return None  # no log yet: nothing to wait on


def read_results(offset, ids):
    """{id: (status, reason)} for `ids` from whole log lines written after byte `offset`, plus
    the set of ids whose EXEC/DROP line (always the mod's last word on an id,
    src/lua/aigen.lua:906-945) has landed. status: ok / refused / unconfirmed, classified on the
    code-authored "R <id> <status>" token of the exec result, never on model text. A DROP with
    no result line (capability off, compile or run error) is a refusal; EXEC FAIL is never done."""
    ids, res, final = set(ids), {}, set()
    try:
        with open(_mod_log(), "rb") as f:
            f.seek(0, 2)
            if f.tell() < offset:
                offset = 0  # the log was replaced: read it all
            f.seek(offset)
            data = f.read()
    except OSError:
        return res, final
    for line in data.decode("utf-8", "replace").split("\n")[:-1]:  # whole lines only
        m = _SKIP_TURN_RE.search(line)
        if m:
            # refused only when the save is past the order's turn + 1 (the position is gone); a
            # save BEFORE the stamp still runs it once it reaches that turn, so no verdict yet
            if m.group(1) in ids and int(m.group(3)) > int(m.group(2)) + 1:  # a later answer wins
                res[m.group(1)] = ("refused", "turn_moved")
                final.add(m.group(1))
            continue
        m = _RESULT_RE.search(line)
        if m:
            if m.group(1) in ids:
                res[m.group(1)] = (m.group(2), m.group(3).strip())
            continue
        m = _EXECLINE_RE.search(line)
        if not m or m.group(2) not in ids:
            continue
        kind, i, rest = m.groups()
        final.add(i)
        if kind == "DROP":
            res[i] = ("refused", "switched off in the game settings" if "capability" in rest
                      else "the game could not run it")
        elif kind == "EXEC FAIL":
            res[i] = ("unconfirmed", "")
        elif i not in res or res[i][1] == "turn_moved":
            res[i] = ("unconfirmed", "")  # an older chunk with no result token
    return res, final


def wait_for_results(offset, ids):
    """Poll the mod log up to RESULT_WAIT seconds until every id has its final line. No log at
    write time (offset None) means no game to hear from: return at once."""
    if offset is None or not ids:
        return {}
    deadline = time.monotonic() + RESULT_WAIT
    while True:
        res, final = read_results(offset, ids)
        if set(ids) <= final or time.monotonic() >= deadline:
            return res
        time.sleep(0.2)
        poll_executed()


def mark_failed(notes):
    """notes {id: "label (reason)"}: the game refused these. Mark the entry `failed = true` and
    keep the note on it (same rewrite as process_executed_report), so the dedupe lets a retry
    through and the next prompt can name it. The mod ignores both fields."""
    toks = {_id_token(i): n for i, n in notes.items()}
    keep, changed = [], False
    for tok, raw in _read_existing_commands():
        if tok in toks and not _FAILED_RE.search(raw):
            raw = raw[:-1].rstrip() + f", failed = true, fail = {lua_quote(toks[tok])} }}"
            changed = True
        keep.append(raw)
    if changed:
        _emit_commands(keep)


_PENDING_RE = re.compile(r'\bpending = ("(?:[^"\\]|\\.)*")')
_PSLOT_RE = re.compile(r'\bpslot = "([^"#]+)#(\d+)"')


def _unquote(q):
    return re.sub(r"\\(.)", lambda x: "\n" if x.group(1) == "n" else x.group(1), q[1:-1])


def mark_pending(notes):
    """notes {id: (label, (region, slot_idx) or None)}: sent but the game's verdict did not
    arrive inside RESULT_WAIT. Tag the entry so the next chat can settle it from the late log
    line or from the next state dump (plan 2026-11-29, fake-game cases b and d)."""
    toks = {_id_token(i): n for i, n in notes.items()}
    keep, changed = [], False
    for tok, raw in _read_existing_commands():
        if tok in toks and not _PENDING_RE.search(raw):
            label, where = toks[tok]
            extra = f", pending = {lua_quote(label)}"
            if where:
                extra += f', pslot = "{where[0]}#{int(where[1])}"'
            raw = raw[:-1].rstrip() + extra + " }"
            changed = True
        keep.append(raw)
    if changed:
        _emit_commands(keep)


def _slot_constructing(state, region, idx):
    for r in (state.get("regions") if isinstance(state, dict) and isinstance(state.get("regions"), list) else []):
        if r.get("region") == region:
            for sl in r.get("slots") or []:
                if sl.get("idx") == idx:
                    return bool(sl.get("constructing"))
    return False


def drop_spent_cheats():
    """A cheat entry leaves aigen_commands.lua as soon as the game answered it (any result line).
    The done-flag lives in the savegame, so loading a save from before the cheat ran would replay
    a carried entry: free gold twice with no yes. Called after each send and at each chat start
    (a late answer). Window left: a cheat the game has not answered yet stays until it does."""
    cheats = {tok.strip('"'): tok for tok, raw in _read_existing_commands() if tok and "CHEAT " in raw}
    if not cheats:
        return
    res, _final = read_results(0, list(cheats))
    spent = {cheats[i] for i in cheats if res.get(i, (None,))[0] is not None}
    if spent:
        _emit_commands([raw for tok, raw in _read_existing_commands() if tok not in spent])


def reconcile_late(cid, state):
    """Settle orders left pending by an earlier chat: a result line that landed after the wait
    (refused -> failed, so the retry is free; ok -> landed), or a build the fresh dump shows
    under construction. Returns the labels newly confirmed, for the next prompt."""
    if cid is None:
        return []
    stamp = f"campaign = {lua_quote(cid)}"
    pend = {}
    for tok, raw in _read_existing_commands():
        m = _PENDING_RE.search(raw)
        if tok and m and stamp in raw and not _FAILED_RE.search(raw):
            ps = _PSLOT_RE.search(raw)
            pend[tok] = (_unquote(m.group(1)), (ps.group(1), int(ps.group(2))) if ps else None)
    if not pend:
        return []
    ids = {t.strip('"'): t for t in pend}
    res, _final = read_results(0, list(ids))
    refused, landed = {}, set()
    for i, tok in ids.items():
        st, why = res.get(i, (None, ""))
        label, where = pend[tok]
        if st == "refused":
            refused[i] = _note_from(label, why)
        elif st in ("ok", "already") or (where and _slot_constructing(state, *where)):
            landed.add(tok)
    if refused:
        mark_failed(refused)
    # the journal rows are settled by settle_orders (log answer, second look, turn close)
    _clear_needs_yes(cid, [m.group(1) for t in landed for m in [re.match(r"research (\S+)$", pend[t][0])] if m])
    if landed:
        keep = []
        for tok, raw in _read_existing_commands():
            if tok in landed:
                raw = _PSLOT_RE.sub("", _PENDING_RE.sub("", raw)).replace(", ,", ",")
                raw = re.sub(r",\s*}$", " }", raw.rstrip())
            keep.append(raw)
        _emit_commands(keep)
    return [pend[t][0] for t in landed]


def refused_this_turn(cid, turn):
    """The notes of every failed entry stamped with exactly this campaign+turn."""
    if cid is None or not isinstance(turn, int):
        return []
    stamp = f"campaign = {lua_quote(cid)}"
    turn_re = re.compile(rf"\bturn = {int(turn)}(?!\d)")
    out = []
    for _tok, raw in _read_existing_commands():
        m = _FAIL_NOTE_RE.search(raw)
        if m and _FAILED_RE.search(raw) and stamp in raw and turn_re.search(raw):
            out.append(re.sub(r"\\(.)", lambda x: "\n" if x.group(1) == "n" else x.group(1),
                              m.group(1)[1:-1]))
    return out


_last_executed = None  # last aigen_executed.txt body handed to process_executed_report


def poll_executed():
    """Read the mod's executed-ids report and mark them. Called every loop tick AND from the
    dump wait loop, so a chat/sweep in flight does not widen the reload window."""
    global _last_executed
    try:
        cur = open(EXECUTED, encoding="utf-8", errors="replace").read() if os.path.exists(EXECUTED) else None
    except OSError:
        return  # torn read; retry next tick
    if cur is not None and cur != _last_executed:
        _last_executed = cur
        process_executed_report(cur)


def _load_state_retry(tries=10, pause=0.5):
    """The mod rewrites aigen_state.json in place (truncate, then write), so the mtime moves
    before the content is whole. Retry a torn/empty read a few times before failing."""
    for i in range(tries):
        try:
            return json.load(open(STATE, encoding="utf-8", errors="replace"))
        except ValueError:
            if i == tries - 1:
                raise
            time.sleep(pause)


def trigger_and_wait_for_state(rules):
    """Shared by sweep() and chat(): fire the mod's state dump and block for it.
    Returns the fresh state dict, or None if the game never answered (30s)."""
    print("sweep: triggering state dump...")
    inplace_write(TRIGGER, uuid.uuid4().hex)
    mtime0 = os.path.getmtime(STATE) if os.path.exists(STATE) else 0
    for _ in range(90):
        time.sleep(1)
        poll_executed()
        if os.path.exists(STATE) and os.path.getmtime(STATE) > mtime0:
            break
    else:
        print("  no state dump appeared in 30s — is the game running with the mod?")
        return None
    state = _load_state_retry()
    # first contact: mod had no candidates file -> ship one and re-trigger once
    if any(not isinstance(c.get("skills"), list) for c in (state.get("characters") or [])):
        print("  shipping skill candidates for", (state.get("faction") or ""))
        write_candidates(rules, {c.get("subtype") for c in (state.get("characters") or []) if c.get("subtype")})
        inplace_write(TRIGGER, uuid.uuid4().hex)
        time.sleep(3)
        if os.path.exists(STATE):
            state = _load_state_retry()
    return state


def sweep(rules):
    state = trigger_and_wait_for_state(rules)
    if state is None:
        return
    cid = campaign_id(state)
    try:  # a new turn closes the last turn's books before anything new; never costs the sweep
        settle_orders(cid, state)
    except Exception as e:
        print(f"  (order settle failed: {type(e).__name__}: {e})")
    # Refresh the sandbox plan against THIS state before deciding. It costs 0.3s against a
    # ~9s model call, so there is no reason to serve a stale plan: the previous one was
    # computed for a different treasury, and possibly a different set of slots. Failure is
    # silent by design — a missing plan simply adds nothing to the prompt.
    refresh_opening_plan()
    # record BEFORE deciding, so the prompt sees this turn's numbers in the trend and a
    # turn regression is trimmed before anything is read back out of it
    journal_record(cid, state)
    prefs = load_prefs(cid)
    prefs, _mct_note = apply_dumped_settings(cid, state, prefs)
    if _mct_note:
        print("  " + _mct_note)
    perms = permissions(prefs)
    turn = state.get("turn")
    # Dial steps 1-3 never spend here: a file/hotkey sweep carries no request of his, and must
    # never revive one from transcript text.
    if perms["sweep_share"] is None or not perms["sweep_types"]:
        print("sweep: no order (Alfred spends on his own only at steps 4 and 5 of the dial)")
        journal_record(cid, state, [])
        return
    if cid is None or _auto_turn(cid) == turn:
        print("sweep: this turn's automatic orders already ran" if cid else "sweep: no campaign id, no orders")
        return
    # One paid call and one spend per turn, whatever happens next. FAIL CLOSED (review
    # 2026-11-30): this record is the only thing that stops a second spend in the same turn
    # (reloading the turn-start autosave makes the mod ask for a second sweep), so when it
    # cannot be written, nothing is spent this turn.
    if not _save_auto_turn(cid, turn):
        print("sweep: no automatic orders this turn (could not record that the turn ran)")
        return
    auto_turn(rules, state, cid, prefs)


def _auto_turn(cid):  # campaign -> last turn the sweep spent on
    return _read_object(_beside_prefs("auto_turns.json")).get(cid)


def _save_auto_turn(cid, turn):
    """Record that this turn's automatic run happened. True only when the record reads back."""
    try:
        _save_campaign_blob(_beside_prefs("auto_turns.json"), cid, turn)
    except Exception as e:
        print(f"  (automatic turn not recorded: {e})")
        return False
    return _auto_turn(cid) == turn


AUTO_MESSAGE = ("Start of turn {turn}. He set Alfred to spend on his own each turn, so this is a "
                "request: order what pays most within the spendable gold shown above, and spend any "
                "unspent skill points you may spend (they cost no gold); order nothing only if nothing "
                "pays. Keep the reply to one short line.")


def sweep_prefs(state, prefs):
    """The prefs the turn sweep runs on: only the allowed types it may use (never diplomacy or
    cheats), the dial as "when asked" (his standing order is the request), and the reserve
    raised so the spendable gold is the step's budget: step 4 AUTONOMY_SMALL_SHARE of the gold
    above the reserve, step 5 all of it. validate() enforces that floor in code, cumulatively,
    so the model cannot spend past the budget whatever it answers."""
    perms = permissions(prefs)
    floor = effective_floor(state, prefs)
    above = _spendable(state, floor)
    budget = int(above * perms["sweep_share"])
    caps = {k: k in perms["sweep_types"] for k in CAPABILITIES}
    return dict(prefs, capabilities=caps, cheats=False, autonomy=AUTONOMY_DEFAULT,
                reserve_floor=floor + above - budget), budget


def auto_turn(rules, state, cid, prefs):
    """Dial steps 4 and 5: the same prompt, validate and execute path as chat, with no message
    of his. Each order lands in the journal like a chat order, so his page shows it."""
    turn = state.get("turn")
    sp, budget = sweep_prefs(state, prefs)
    print(f"sweep: automatic turn {turn}, budget {budget} gold above the reserve")
    prompt, ups = build_chat_prompt(rules, state, AUTO_MESSAGE.format(turn=turn), (),
                                    load_journal(cid), sp)
    reply, decision, err = _chat_call(prompt, system=chat_system(permissions(sp)))
    if err:
        print(f"sweep: no automatic orders ({err})")
        journal_record(cid, state, [])
        return []
    decision = _intent_gate(decision)
    dropped = []
    cmds = validate(decision, rules, state, ups, sp, dropped=dropped)
    cmds = _dedupe_sent(rules, state, cid, turn, cmds, dropped)
    cmds += validate_actions(decision, rules, state, sp, dropped)  # confirm never pre-approved
    for c in cmds:
        c["why"] = ("automatic: " + str(c.get("why") or "")).strip()
        c["auto"] = True  # the order log's `auto` field; write_commands sends only named fields
    results = _send_orders(rules, state, cid, turn, cmds, dropped)
    print("sweep: " + _outcome_line(cmds, dropped, rules, state, results))
    return cmds


# Facts and the answer format only; no scripted conversation (alfred-20261022-model-decides:
# "let the model decide what to do and j give it the infrastructure to actually do the things").
CHAT_SYSTEM = """You are Alfred, campaign administrator to a Total War: Warhammer 3 player, \
talking to him in a narrow in-game chat window. You advise on the whole campaign: threats, \
armies, money, provinces, war and diplomacy. Today you can order buildings, skill points and \
his settings, plus tax exemption, research and army stance once he switches those on; \
everything else is advice for now.

HOW TO WRITE. Short plain sentences, display names only (never an internal key or a slot \
number), no em dashes. Answer as long as the question needs. A thank-you or a greeting gets \
one short line back, with no campaign report.

WHAT YOU CAN DO. You decide what he wants: answer a question, or act on it. A question gets \
an answer, not an order. Start every answer with "intent": "request" when he asks you to \
do, take, build, spend or change something; "question" when he asks for information or \
advice; "chat" for anything else (a greeting, a test, a remark). Only a request carries \
orders or settings changes; anything else gets a reply and no orders. If he has not asked you \
to do something, order nothing and just reply. When he asks you to take, pick or build something without naming \
which (say "take a skill for Tyrion"), choose the best legal option yourself and order it. When he names a skill or building you \
cannot order, say why and order nothing in its place; offer the alternatives and let him pick. To act, put the \
orders in "skills" and "buildings"; the system checks each one against the game's rules and \
then appends a line saying exactly what was sent to the game and what was not, and why. So \
never claim yourself that something was sent, queued or done; just say what you are doing. \
An order sent is not built: the game runs it asynchronously, so never claim a building \
exists, is upgraded, or is finished unless the state lists it. Nothing already sent can be \
cancelled from here; he can cancel a build in that settlement's build queue in-game. To \
change his settings when he asks, use "prefs": reserve_floor (gold, never below \
{RESERVE_FLOOR_MIN}, the floor is his safety setting), stance (economy, military, hold, \
balanced), autonomy (1 advice only, 2 he confirms each order, 3 when asked, 4 a little each \
turn, 5 full each turn; raising it to 4 or 5 is held until he replies yes in this chat: tell him "that waits for your yes"), capabilities \
({"buildings", "skills", "taxes", "research", "stances": true/false}; turn one on only when he asks). ACTIONS: tax exemption, research and army stance go in \
"actions" exactly as the ACTIONS list shows, only when that action is listed (a switched-off \
one is named on the "Off in this campaign" line: say it is off); the game is checked first and asked again after, and \
replacing a current research waits for his yes. An option marked \
"over your reserve by N" will be refused until the treasury grows by N; the floor is his \
safety setting, so never suggest lowering the reserve floor to get an order through. A type on the "Off in this campaign" line is switched off by his setting, not a \
fault: if he asks for one, say it is switched off and that he can turn it on in Alfred's settings or by \
asking you (building orders and skill spending also have a box on the Alfred page of the Mod Configuration Tool). Each option may print its reviewed purpose (income, growth, public \
order, recruitment, settlement defence) as a fact.

ADVICE. For advice, tactics or a plan, use only the facts given: money and upkeep, armies \
(units, upkeep, stance, AP), who he is at war with, allied with or has met, and each region's \
control, siege and corruption. Lead with the most urgent: a settlement under siege, control at \
or below zero, losing money, a war. Name the real region, faction or lord. You cannot see enemy \
armies or their strength, unit health, the map or distances, or treaties beyond war, alliance \
and met; say these are unknown, never guess. You cannot recruit, move armies or do diplomacy \
yet: say so plainly, then advise what he can do himself. A turn plan is three or four short \
points. Advice is never an order.

THE GAME. It is an economy builder. Money buys armies, armies take regions, regions make \
more money. Every building you pick should end up serving one of: more money, better armies, \
or holding what he has so the first two keep compounding. Early on, economy compounds and \
military does not — but a province that falls loses everything in it, so enough defence to \
keep it is economy too.

HOW CA PRICES EACH KIND OF BUILDING, measured by holding cost constant at 1000g so the \
comparison is fair (their scores scale with investment): income 1000, RECRUITMENT 1000, \
growth 250, control 125. A RECRUITMENT building is worth the SAME as an income building at \
the same price — CA does not treat military as a luxury. \
BUT DO NOT COPY CA ON GROWTH AND CONTROL. Those two numbers are what a building yields THIS \
TURN, and both of those things pay in ways a single-turn valuation cannot see: \
GROWTH accumulates into SETTLEMENT LEVELS, and 4099 building levels in this game are locked \
behind a minimum settlement level while levels 4 and 5 open 5 and 7 more building slots. A \
growth building buys BUILDING ACCESS AND SLOTS — it raises the ceiling on everything you will \
ever place in that province — and it carries army replenishment besides. Judge it on the next \
20-40 turns, not on its gold this turn. \
CONTROL is worth more to YOU than to CA: the human player carries a public-order handicap that \
scales with campaign difficulty (down to -8) and the AI carries none, so CA's own valuation \
was calibrated without the penalty you are paying. \
CA also DECAYS these scores as a province fills up — the first building of a CHAIN is worth \
1000 and the fourth of that SAME chain about 200, while control holds 500 down to 250. So \
when the second or third building of the SAME chain is being weighed against a fresh control \
chain, the control building outranks it by CA's own maths — this is per chain, not per \
category, so two different income chains in one province do not decay each other. \
When a building is bought FOR ITS INCOME, a payback longer than the campaign is a loss \
rather than a slow win: refusing those was worth 4-17% of the treasury simulated against \
CA's own income formula, more than any ordering change, so buying nothing is a real move. \
That test applies only to income — a building with no gold figure is bought for what it \
unlocks or defends and is judged on that. \
CONTROL IS ASYMMETRIC: CA penalises losing it at -50 per point against +10 for gaining it, \
and the gain stops counting once a province is comfortably positive. So chase it when a \
province is near or below zero — losing control loses you the settlement outright — ease off \
once it is safely positive, and never take a build that pushes one negative. \
Food has the same shape at +0.9 to gain against -3.0 to spend.

HOW CA SPENDS, measured from their own budget tables — useful sanity checks, not orders. \
Their default AI spends 90% of net income each turn rather than hoarding, and splits the \
budget army 55% / construction 40% / agents 3% / diplomacy 2%. An economy-focused province \
template is 75% support buildings to 25% military. So: sitting on a large treasury is a \
mistake whenever something passes the payback test above, and roughly two economy \
buildings per military one is the shape CA aims at. Those two are one rule: spend freely \
on what pays, hold when nothing does, and never buy merely because the money is there.

HOW CA PICKS SKILLS, measured from their own selection policy: they weight DEEPENING a line \
the character has already started at mean 100 (range 1-200), against starting a fresh chain \
at mean 1 (range 1-10). That is roughly 100:1 for continuing what is begun, so finish a line \
before opening another unless the new one is plainly better. They also weight a skill marked useful-always at 100, a \
situational one at 1, and one marked useless at 0.01 — a ten-thousand-fold spread. Treat \
anything tagged USELESS in the options below as effectively never worth a point, and prefer \
skills that help every turn over ones that help in a single kind of fight.

The thresholds above are CA's own AI/advisor numbers, advisory only — never orders. CA \
prices all 19 strategic resources identically: never claim gold outranks another resource \
because CA says so.

RULES. Choose ONLY from the enumerated options — never invent a key. For each building command, \
copy one exact `(region=..., slot=..., building=...)` tuple from a NEW option, or the exact \
triple on an UPGRADE option; do not derive, rename, or translate any field. On RETRY, correct \
the prior JSON by copying that exact triple. An order below the reserve floor is refused. In \
your reply, refer to factions, regions, buildings and lords by their display names.

Reply with ONLY a JSON object: {"intent": "request|question|chat", "reply": "<plain text, <=600 chars>", "skills": \
[{"cqi": <int>, "skill": "<key>", "why": "<8 words max>"}], "buildings": [{"region": \
"<key>", "slot_idx": <int>, "building": "<key>", "cost": <int>, "why": "<8 words max>"}], \
"actions": [{"action": "set_tax_exempt|start_research|set_army_stance", ...}], \
"prefs": {"reserve_floor": <int>, "stance": "<name>", "autonomy": <1-5>, "capabilities": {...}}}. \
skills/buildings/actions/prefs are optional (omit or empty if none). No other text."""

_SYS_ORDERS = ('"skills": [{"cqi": <int>, "skill": "<key>", "why": "<8 words max>"}], "buildings": [{"region": '
               '"<key>", "slot_idx": <int>, "building": "<key>", "cost": <int>, "why": "<8 words max>"}], ')
_SYS_ACTIONS = '"actions": [{"action": "set_tax_exempt|start_research|set_army_stance", ...}], '
assert _SYS_ORDERS in CHAT_SYSTEM and _SYS_ACTIONS in CHAT_SYSTEM  # an edit above must keep these exact


def chat_system(perms=None):
    """CHAT_SYSTEM with the answer format cut to what the permission table allows (Foundry
    rule 1): no switched-off action name, and at step 1 (advice only) no order field at all."""
    if perms is None:
        return CHAT_SYSTEM
    on = perms["allowed"]
    acts = [a for a, cap in ACTION_CAP.items() if on.get(cap)]
    text = CHAT_SYSTEM.replace(_SYS_ACTIONS, '"actions": [{"action": "' + "|".join(acts) + '", ...}], '
                               if acts else "")
    if perms["step"] == 1 or not (on["skills"] or on["buildings"]):
        text = text.replace(_SYS_ORDERS, "")
    return text


def advice_lines(rules, state, cap_met=8, cap_armies=6, cap_regions=3):
    """General advice (his word 2026-11-29 00:35): dump facts the sweep prompt leaves out or
    shows unreadably. Chat only. Each line fails soft: a missing dump key renders nothing."""
    out = []
    dip = state.get("diplomacy")
    if isinstance(dip, dict):
        lst = lambda k: dip.get(k) if isinstance(dip.get(k), list) else []
        war, allies = set(lst("at_war_with")), lst("allies")
        met = [k for k in lst("met") if k not in war and k not in allies]
        more = f" (+{len(met) - cap_met} more)" if len(met) > cap_met else ""
        out.append("Allies: " + (", ".join(_faction_name(state, k) for k in allies) or "none")
                   + ". Met, not at war: "
                   + (", ".join(_faction_name(state, k) for k in met[:cap_met]) or "none")
                   + more + ".")
    up = state.get("upkeep")
    if isinstance(up, (int, float)):
        ex = state.get("expenditure")
        out.append(f"Faction upkeep {int(up)} a turn"
                   + (f", total expenditure {int(ex)}" if isinstance(ex, (int, float)) else "")
                   + ".")
    stats = ((rules or {}).get("units") or {}).get("stats") or {}
    armies = [a for a in (state.get("armies") or []) if isinstance(a, dict)]
    if armies:
        out.append("Army units:")
        for a in armies[:cap_armies]:
            counts, unnamed = {}, 0
            for k in a.get("units") or []:
                n = (stats.get(k) or {}).get("name")
                if n:
                    counts[n] = counts.get(n, 0) + 1
                else:
                    unnamed += 1  # never a raw key: it would leak into his reply
            parts = [f"{n} x{c}" for n, c in counts.items()] + (
                [f"+{unnamed} unnamed"] if unnamed else [])
            name = a.get("name_display") or a.get("name") or "unknown lord"
            mil = "[militia] " if a.get("is_armed_citizenry") else ""
            out.append(f"- {mil}{name}: {', '.join(parts) or 'no units'}")
        if len(armies) > cap_armies:
            out.append(f"  +{len(armies) - cap_armies} more armies")
    provs = state.get("provinces") if isinstance(state.get("provinces"), dict) else {}
    regs = [r for r in (state.get("regions") or []) if isinstance(r, dict)
            and (isinstance(r.get("public_order"), (int, float)) or r.get("under_siege"))]
    regs.sort(key=lambda r: (not r.get("under_siege"),
                             r.get("public_order") if isinstance(r.get("public_order"),
                                                                 (int, float)) else 99))
    bits = []
    for r in regs[:cap_regions]:
        tags = ["under siege"] if r.get("under_siege") else []
        if isinstance(r.get("public_order"), (int, float)):
            tags.append(f"control {int(r['public_order'])}")
        cor = (provs.get(r.get("province")) or {}).get("value")
        if isinstance(cor, (int, float)) and cor >= 50:
            tags.append(f"corruption {int(cor)}")
        bits.append(f"{_region_name(rules, r.get('region'))} ({', '.join(tags)})")
    if bits:
        out.append("Weakest regions: " + "; ".join(bits) + ".")
    if not out:
        return []
    return ["\nFOR ADVICE (facts from the game; anything not listed here is unknown to you):"] + out


_ACTION_ENUMS = None  # {"regions", "armies", "techs", "stances"} from the last chat prompt, for the schemas


def _tax_now(region):
    """The dump's tax_exempt (11-29 repack) as a prompt suffix; nothing when absent."""
    v = region.get("tax_exempt")
    return (" (exempt now)" if v else " (taxed now)") if isinstance(v, bool) else ""


def action_lines(rules, state, prefs=None):
    """The ACTIONS block of the chat prompt: each action group's targets when its box is on,
    one line naming the switched-off ones otherwise. Also records the enums the strict
    schemas offer (set here, not in chat(), so the eval's prompt path gets them too)."""
    global _ACTION_ENUMS
    regions, armies = _action_offer(state)
    cur_tech, techs, techs_complete = _tech_offer(state)
    oks = {q: _army_stances(a) for q, a in armies.items()}
    union = [x for x in ARMY_STANCES if any(x in (ok or ()) for ok in oks.values())]
    _ACTION_ENUMS = {"regions": sorted(regions), "armies": sorted(armies),
                     # None = the schema keeps today's plain string / all eight stances
                     "techs": sorted(set(techs) | ({cur_tech} if cur_tech else set()))
                     if techs_complete and techs else None,
                     "stances": union if oks and all(ok is not None for ok in oks.values()) and union else None}
    caps = permissions(prefs)["allowed"]
    cheats = []
    if caps["cheats"]:  # the switch off: no cheat text and no cheat enums at all
        co = _cheat_offer(state)
        _ACTION_ENUMS.update(cheat_regions=sorted({r for r, _k in co["build"]}), war_factions=co["war"],
                             confed_factions=co["confed"])
        cheats = cheat_lines(rules, state)
    if not any(caps[k] for k in ACTION_CAPS):
        return cheats  # nothing else to offer (build_prompt's off line names the off types)
    out = ["", "ACTIONS you can order in \"actions\" (only on a request; each checked in the game):"]
    if caps["taxes"]:
        out.append('- set_tax_exempt {"region": key, "exempt": true|false} (exempt = no tax in that '
                   "region's whole province): " + "; ".join(
                       f"{_region_name(rules, k)} = {k}" + _tax_now(regions[k])
                       for k in sorted(regions)))
    if caps["research"] and techs is None:
        out.append('- start_research {"tech": key, "confirm": false}: you do not see the tech tree, '
                   "so only with a technology key he gives you; set confirm true only when told "
                   "below he is waiting to say yes and he said yes.")
    elif caps["research"]:
        now = f" Researching now: {cur_tech}." if cur_tech else " Nothing is being researched now."
        avail = ("; ".join(f"{nm} = {k}" if nm else k for k, nm in techs.items())
                 or "nothing can be researched now")
        more = " (the first 40; others exist, a key he gives you may still work)" if not techs_complete else ""
        out.append('- start_research {"tech": key, "confirm": false}: can be researched now' + more
                   + ": " + avail + "." + now + " Set confirm true only when told below he is "
                   "waiting to say yes and he said yes.")
    if caps["stances"]:
        out.append('- set_army_stance {"army": cqi, "stance": one of ' + ", ".join(ARMY_STANCES)
                   + "}: " + "; ".join(f"{a.get('name_display') or 'army'} = {q} (now "
                                       f"{_stance_name(a.get('stance'))}"
                                       + ("" if oks[q] is None else
                                          "; can take " + (", ".join(oks[q]) or "none now"))
                                       + ")" for q, a in sorted(armies.items())))
    return out + cheats


_SCHEMA_PERMS = None  # permissions() of the last chat prompt, for the schemas (None = every type)


def build_chat_prompt(rules, state, message, history=(), journal=(), prefs=None):
    global _SCHEMA_PERMS
    _SCHEMA_PERMS = permissions(prefs or default_prefs())
    prompt, ups = build_prompt(rules, state, journal, prefs)
    prompt += "\n".join([""] + advice_lines(rules, state) + action_lines(rules, state, prefs))
    if history:
        # Alfred was single-shot until now: he could not follow up on his own last answer.
        # Prior turns go in before the current message so "and the other thing?" resolves.
        prompt += "\n\nCONVERSATION SO FAR (oldest first):\n" + "\n".join(
            f"Player: {t.get('you','')}\nYou: {t.get('alfred','')}" for t in history)
    if (prefs or {}).get("cheats") is not True and _CHEAT_ASK_RE.search(message or ""):
        prompt += "\n\n" + CHEATS_OFF_LINE
    prompt += "\n\nPLAYER MESSAGE:\n" + message
    return prompt, ups


# 11-30 paid test: with cheats off nothing names them, so "turn cheats on" got "I can only act
# within the game's rules" and "give me gold" got "the game gives no way to create it". The line
# is added only when his message looks like a cheat ask, and is worded so a false match is harmless.
_ASK = r"^\W*(?:alfred\W+)?(?:(?:please|just|can you|could you|now)\s+)*"
# Narrow on purpose (an income ask like "which building would give me the most gold" must not match):
# the word cheat anywhere; an imperative gold grant; forced peace; an imperative confederate; an imperative instant finish.
_CHEAT_ASK_RE = re.compile(r"cheat|" + _ASK + r"(?:give|add|grant)\b.{0,20}\bgold\b|\bfree gold\b|\bforce\b.{0,12}\bpeace\b|"
                           + _ASK + r"(?:force\s+)?confederat|" + _ASK + r"(?:finish|complete)\b.{0,40}\b(?:build\w*|construction)\b"
                           r".{0,30}\b(?:now|instantly|immediately|at once|right away|this turn)\b", re.I)
CHEATS_OFF_LINE = ("If he is asking for a cheat (free gold, a forced peace or confederation, an instant build): "
                   "cheats are off in this campaign, so order nothing for it and say the Cheats switch is on "
                   "this campaign's Settings page in the Alfred app; it cannot be turned on from chat.")


# ------------------------------------------------------------------- B7: preferences
#
# Owner's frame: Alfred should understand "the player's preferences". The obvious build —
# let him tell Alfred in chat and store what Alfred understood — is the one thing this must
# not do. Chat history already goes into the prompt verbatim, so a stored free-text
# preference is durable prompt injection against Alfred's own rules, written by whoever
# types into the box. So preferences are an ENUM THE DAEMON OWNS. The model never authors
# one; Python recognises an exact phrase and sets a value from a fixed list.
PREFS = os.path.join(data_dir(ROOT), "prefs.json")

# The floor lives HERE, in Python, not in the Lua dump it used to be read from. The dump is
# a trusted-client value: whatever the mod says the floor is, validate() believed. A
# preference that could lower it would then be a preference that widens a hard gate. It
# cannot: prefs may RAISE the floor and never lower it, and a dumped value below this
# constant is ignored.
RESERVE_FLOOR_MIN = 1500

# ---------------------------------------------------------------- capability checkboxes
#
# Owner ruling 2026-09-01: "make the capabilities checkboxes so alfred knows what to suggest
# and do". A capability is a checkbox, not a rung on a ladder: the spec's Advisor/Steward/
# Governor/Lord-Administrator tiers forced capabilities to arrive in a fixed order, so he had
# to accept army movement to get recruitment. He can now take one and refuse the other.
#
# ONLY WHAT IS REAL GOES IN THIS TABLE. A checkbox for something Alfred cannot actually do is
# a lie told by the UI, so a capability is added here in the same change that makes it work —
# never in advance as a placeholder. Today that is buildings and skills, both owner-witnessed
# in-game. Recruitment and movement have APIs named in SPEC.md and NEVER run, so they are not
# here yet; see the blast-radius note below for why that ordering matters more than usual.
#
# BLAST RADIUS is recorded per capability because it is the thing that decides how much
# caution a capability deserves, and it is not obvious from the name. Buildings and skills are
# RECOVERABLE: gold comes back, a skill point is one point. Movement and diplomacy are not — a
# lord walked into a doomstack loses a campaign and no setting undoes it.
CAPABILITIES = {
    "buildings": ("construct and upgrade buildings",
                  "recoverable: gold and a build slot"),
    "skills": ("spend lord and hero skill points",
               "recoverable: one skill point"),
    # Typed actions, first batch (his word 2026-11-29 00:38/00:41; catalogue
    # docs/plans/2026-11-29-action-catalogue.md). Built but NOT yet seen in his game, so they
    # default OFF and no MCT checkbox exists for them (that is a repack); he turns one on by
    # asking Alfred in chat, which goes through apply_model_prefs on a request only.
    "taxes": ("set a province tax exempt or taxed",
              "recoverable: flip it back"),
    "research": ("start technology research",
                 "recoverable, but switching may lose progress (unmeasured)"),
    "stances": ("set an army's stance",
                "recoverable: change it back next turn"),
    # 11-30 settings contract: the switch exists and saves now; the diplomacy orders themselves
    # are a later box, so with it on nothing is offered yet (no action type exists).
    "diplomacy": ("send diplomacy orders",
                  "not recoverable: a war declared or a treaty broken stays"),
}
CORE_CAPS = ("buildings", "skills")   # owner-witnessed, default ON, on the MCT page
ACTION_CAPS = ("taxes", "research", "stances")

# Buildings and skills default ON: they are what Alfred already does, and this change must
# not silently take away working behaviour. The unmeasured actions default OFF.
CAP_DEFAULTS = {k: k in CORE_CAPS for k in CAPABILITIES}


def clamp_caps(got):
    """Coerce anything into a full set of real booleans, on READ as well as write.

    Unknown keys are DROPPED rather than carried: a capability that no longer exists in this
    build must not keep an entry that some later table lookup would treat as enabled."""
    out = dict(CAP_DEFAULTS)
    if isinstance(got, dict):
        for k in CAPABILITIES:
            if k in got:
                out[k] = bool(got[k])
    return out


# ---------------------------------------------------------------- 11-30 settings: dial and switches
#
# His word 2026-11-30 15:45 "Confirmed, build it" (contract docs/plans/2026-11-30-settings-
# build-contract.md) and 15:14 "build the toggles well like how its done in foundry". Every
# switch below is an order-type permission, read through ONE table (permissions()) by the
# prompt, the schemas, validate(), validate_actions(), the hold for "You confirm" and the
# turn sweep, so no path re-derives it.
AUTONOMY_STEPS = {1: "Advice only", 2: "You confirm", 3: "When asked",
                  4: "A little each turn", 5: "Full each turn"}
AUTONOMY_DEFAULT = 3
AUTONOMY_SMALL_SHARE = 0.25  # step 4: share of the gold above the reserve spent per turn (his figure)
DIPLOMACY_ORDERS = ("war", "peace", "trade", "nap", "alliance")
ORDER_NAMES = {"buildings": "building orders", "skills": "skill spending", "taxes": "tax exemption",
               "research": "research", "stances": "army stance"}  # the order types that exist today


def clamp_autonomy(v):
    """1..5; junk (a bool, a string, a float) reads as the default step."""
    return v if isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= 5 else AUTONOMY_DEFAULT


def clamp_diplomacy(got):
    out = dict.fromkeys(DIPLOMACY_ORDERS, True)
    if isinstance(got, dict):
        for k in DIPLOMACY_ORDERS:
            if k in got:
                out[k] = bool(got[k])
    return out


def permissions(prefs):
    """THE permission table: which order types are allowed now, from the capabilities, the
    diplomacy orders, the cheats switch and the dial. Every path reads this, never the raw
    prefs. Diplomacy with no order ticked counts as off; step 1 allows nothing; step 2 holds
    every order for his yes; steps 4 and 5 let the turn sweep spend (never diplomacy or cheats)."""
    prefs = prefs if isinstance(prefs, dict) else {}
    caps = clamp_caps(prefs.get("capabilities"))
    dip = clamp_diplomacy(prefs.get("diplomacy_orders"))
    step = clamp_autonomy(prefs.get("autonomy"))
    allowed = {k: caps[k] for k in CAPABILITIES}
    allowed["diplomacy"] = caps["diplomacy"] and any(dip.values())
    allowed["cheats"] = prefs.get("cheats") is True
    if step == 1:
        allowed = dict.fromkeys(allowed, False)
    return {"step": step, "allowed": allowed,
            "diplomacy_orders": {k: allowed["diplomacy"] and v for k, v in dip.items()},
            "hold": step == 2,
            "sweep_share": {4: AUTONOMY_SMALL_SHARE, 5: 1.0}.get(step),
            "sweep_types": [k for k, v in allowed.items() if v and k not in ("diplomacy", "cheats")]}


def off_line(perms):
    """The one short line naming what is off (Foundry rule 4), or "" when nothing is.
    Only order types that exist today are named: diplomacy and cheats have no action yet,
    and naming cheats in every prompt is the opposite of "nothing cheat-like anywhere"."""
    if perms["step"] == 1:
        return ("Advice only in this campaign (his setting): order nothing. If he asks for an order, "
                "say Alfred is set to advice only and he can change that in Alfred's settings or by "
                "telling you to. If he tells you to change it, set autonomy in prefs; any order then "
                "needs a new message from him.")
    off = [ORDER_NAMES[k] for k in ORDER_NAMES if not perms["allowed"][k]]
    out = []
    if off:  # bare list: what to say about it lives once in CHAT_SYSTEM
        out.append("Off in this campaign: " + ", ".join(off) + ".")
    if perms["hold"]:
        out.append("He confirms every order in this campaign: your orders are held and shown to him "
                   "as a yes or no question, so say what you would do and that it waits for his yes.")
    return " ".join(out)


# ---------------------------------------------------------------- tone (was: the TARS sliders)
#
# Owner ruling 2026-09-01 on: trust+discretion -> authority (Box F); 2026-09-05: humour
# removed (Box H); 2026-09-16: authority removed (alfred-20260916-question-never-acts),
# leaving honesty as the last slider. 2026-09-17 (alfred-20260917-no-sliders-strip-bloat),
# owner verbatim: "just remove all sliders for now". Honesty is gone the same way the rest
# went: not read from anywhere, not on the MCT page, not settable in chat. An old prefs.json
# or an older pack's dump carrying a "sliders" key (honesty or any earlier name) loads fine
# and the key is simply never read — no code anywhere still looks for it.
#
# Tone is now ONE FIXED LINE (see TONE_LINE below): honest and direct, never softens a hard
# truth. HARD_TRUTHS is kept — it is not slider machinery, it is the standing carve-out that
# a bad plan is always called out regardless of tone.
HARD_TRUTHS = ("a payback longer than the campaign horizon", "a spend that breaches the "
               "reserve floor", "a build the game will refuse")

TONE_LINE = ("Be honest and direct. Always state plainly, never softened: " +
             ", ".join(HARD_TRUTHS) + ". Narrate moderately: report what matters — a real "
             "choice, a risk, a spend — without a line for every routine move.")


STANCES = {
    "economy": "Prefer economy buildings; take growth and income over military.",
    "military": "Prefer military buildings and recruitment capacity over pure economy.",
    "hold": "Hold cash. Spend only on clearly high-value options.",
    "balanced": "No stated preference; judge each option on its merits.",
}


def default_prefs():
    return {"stance": "balanced", "reserve_floor": RESERVE_FLOOR_MIN,
            "capabilities": dict(CAP_DEFAULTS), "autonomy": AUTONOMY_DEFAULT,
            "diplomacy_orders": clamp_diplomacy(None), "cheats": False}


def load_prefs(cid):
    """Preferences for one campaign. Fails soft, and refuses to serve another campaign's.
    An old file (no autonomy, diplomacy or cheats keys) reads as the defaults for those."""
    out = default_prefs()
    if cid is None:
        return out
    try:
        with open(PREFS, encoding="utf-8", errors="replace") as f:
            blob = json.load(f)
        got = blob.get(cid) if isinstance(blob, dict) else None
    except Exception:
        got = None
    if isinstance(got, dict):
        if got.get("stance") in STANCES:
            out["stance"] = got["stance"]
        if isinstance(got.get("mct_seen"), dict):
            out["mct_seen"] = got["mct_seen"]
        # "sliders" (honesty, or any earlier slider name) is read from neither an old
        # prefs.json nor a dumped settings blob any more — the key loads fine and is simply
        # ignored (alfred-20260917-no-sliders-strip-bloat).
        out["capabilities"] = clamp_caps(got.get("capabilities"))
        out["autonomy"] = clamp_autonomy(got.get("autonomy"))
        out["diplomacy_orders"] = clamp_diplomacy(got.get("diplomacy_orders"))
        out["cheats"] = got.get("cheats") is True
        rf = got.get("reserve_floor")
        # RAISE-ONLY, enforced on read as well as on write: a hand-edited file must not be
        # able to lower the floor either.
        if isinstance(rf, int) and rf > RESERVE_FLOOR_MIN:
            out["reserve_floor"] = rf
    return out


def save_prefs(cid, prefs):
    if cid is None:
        return
    try:
        _save_campaign_blob(PREFS, cid, prefs)
    except Exception as e:
        print(f"  (prefs not saved: {e})")


def save_prefs_from_page(cid, changes):
    """The settings page's save (contract: save_prefs_fn). Validates and clamps: unknown keys
    ignored, reserve at least RESERVE_FLOOR_MIN, autonomy 1..5, cheats turn on only with
    cheats_confirmed, an unknown campaign rejected. -> (ok, plain-words message)."""
    known = (set(_read_object(PREFS)) | set(_read_object(JOURNAL)) | set(_read_object(CHAT_HISTORY))
             | {campaign_id(read_state())})
    if not isinstance(cid, str) or not cid or cid not in known:
        return False, "That campaign is not known to Alfred."
    if not isinstance(changes, dict):
        return False, "Nothing to save."
    prefs, said, cheat_note = load_prefs(cid), [], ""

    def _int(v):
        if isinstance(v, bool):
            return None
        try:
            return int(str(v).replace(",", "").strip()) if isinstance(v, (str, int, float)) else None
        except ValueError:
            return None

    def _on(v):
        return v is True or str(v).strip().lower() in ("on", "1", "true", "yes")
    if "reserve_floor" in changes:
        rf = _int(changes["reserve_floor"])
        if rf is not None:
            prefs["reserve_floor"] = max(rf, RESERVE_FLOOR_MIN)
            said.append(f"reserve {prefs['reserve_floor']}")
    if changes.get("stance") in STANCES:
        prefs["stance"] = changes["stance"]
        said.append(f"priority {changes['stance']}")
    if "autonomy" in changes:
        a = _int(changes["autonomy"])
        if a is not None:
            prefs["autonomy"] = min(5, max(1, a))
            said.append(f"autonomy {prefs['autonomy']}")
    if isinstance(changes.get("capabilities"), dict):
        cur = clamp_caps(prefs.get("capabilities"))
        for k in CAPABILITIES:
            if k in changes["capabilities"]:
                cur[k] = _on(changes["capabilities"][k])
        prefs["capabilities"] = cur
        said.append("order types")
    if isinstance(changes.get("diplomacy_orders"), dict):
        cur = clamp_diplomacy(prefs.get("diplomacy_orders"))
        for k in DIPLOMACY_ORDERS:
            if k in changes["diplomacy_orders"]:
                cur[k] = _on(changes["diplomacy_orders"][k])
        prefs["diplomacy_orders"] = cur
        said.append("diplomacy orders")
    if "cheats" in changes:
        want = _on(changes["cheats"])
        if not want:
            prefs["cheats"] = False
        elif _on(changes.get("cheats_confirmed")):
            prefs["cheats"] = True
        # on without the confirm: unchanged (off stays off, on stays on)
        if want and not prefs["cheats"]:
            cheat_note = "Cheats stay off until you confirm them on the Settings page."
        else:
            said.append("cheats " + ("on" if prefs["cheats"] else "off"))
    if not said:
        return True, cheat_note or "Nothing changed."
    save_prefs(cid, prefs)
    return True, "Saved: " + ", ".join(said) + "." + (" " + cheat_note if cheat_note else "")


def apply_dumped_settings(cid, state, prefs):
    """Take the harness controls (capability checkboxes) from the state dump, if the player
    moved one.

    TWO WRITERS, ONE OWNER. He can set a checkbox in the MCT menu or say it in chat, and both
    must work without fighting. The rule: PREFS ARE THE VALUE, the dump is an EVENT. A dumped
    setting is applied only when it DIFFERS from what the dump last said — so moving a
    checkbox in the menu changes it, while a menu that keeps reporting its unchanged default
    does not overwrite something set in chat five minutes ago. Without that, every dump would
    silently revert a chat command, which is the kind of bug that looks like the model
    ignoring you.

    Everything is re-clamped: clamp_caps runs on whatever arrives, so a modded or older MCT
    cannot put a junk value into a gate. MCT is an input surface, never the authority — the
    standing rule for this harness.
    """
    got = (state or {}).get("settings")
    if not isinstance(got, dict):
        return prefs, None
    seen = prefs.get("mct_seen") or {}
    # "sliders" in a dump (this pack's or an older one's) is not read here any more — no
    # slider gate exists to apply it to (alfred-20260917-no-sliders-strip-bloat).
    new_cp = clamp_caps(got.get("caps"))
    old_cp = clamp_caps(seen.get("caps"))
    changed = []
    out = dict(prefs)
    if new_cp != old_cp:
        cur = clamp_caps(out.get("capabilities"))
        for k, v in new_cp.items():
            if v != old_cp.get(k) and v != cur.get(k):
                cur[k] = v
                changed.append(f"{k} {'on' if v else 'off'}")
        out["capabilities"] = cur
    # mct_seen must be persisted on EVERY dump, even when nothing applied — a value skipped
    # by the per-key guard above (because it already matched the current pref) must still
    # update "last seen", or a LATER genuinely-changed dump gets compared against a stale
    # snapshot and reverts a chat command with an untouched menu (F2).
    out["mct_seen"] = {"caps": new_cp}
    if not changed:
        if out.get("mct_seen") != seen:
            save_prefs(cid, out)
        return out, None
    save_prefs(cid, out)
    names = {"buildings": "building orders", "skills": "skill spending"}
    plain = ", ".join(f"{names.get(c.split()[0], c.split()[0])} {c.split()[1]}" for c in changed)
    return out, f"Noted: {plain}, as set on the Alfred page of the Mod Configuration Tool."


def effective_floor(state, prefs):
    """The floor validate() actually enforces: the Python constant, the dumped value and
    the preference, whichever is HIGHEST. Never lower than RESERVE_FLOOR_MIN."""
    floors = [RESERVE_FLOOR_MIN, prefs.get("reserve_floor") or 0]
    dumped = (state or {}).get("reserve_floor")
    if isinstance(dumped, int):
        floors.append(dumped)
    return max(floors)


# ---------------------------------------------------------------- B6: campaign journal
#
# Owner's frame (2026-08-31): "the mod should have a per campaign memory and also a better
# understanding of the campaign, game and player's preferences."
#
# The four-layer answer he was given: what a thing CAN do and what it DOES belong in files
# (that is the rulebook). What a thing is WORTH does not — GDP is an abstract contribution
# CA aggregates with tax, tech, subculture and province, so a modelled gold figure would be
# invented, it would drift every patch, and it would be wrong under any overhaul. So value
# is MEASURED here instead: journal what the treasury and income actually did, alongside
# what was issued, and let the record say what a building was worth IN THIS CAMPAIGN.
#
# His own standing law applies hard: ONE READING IS NOT A STATE. Income moves for many
# reasons in a turn — conquest, corruption, tax changes, several buildings completing at
# once — so a single before/after delta proves nothing and is never reported as if it did.
JOURNAL = os.path.join(data_dir(ROOT), "journal.json")
JOURNAL_KEEP = 200        # turns retained per campaign
ECON_MIN_SAMPLES = 3      # agreeing samples before a per-chain figure is stated at all


def load_journal(cid):
    """Turn entries for one campaign, oldest first. Fails soft to []."""
    if cid is None:
        return []
    try:
        with open(JOURNAL, encoding="utf-8", errors="replace") as f:
            blob = json.load(f)
    except Exception:
        return []
    if not isinstance(blob, dict):
        return []
    rows = blob.get(cid)
    return rows if isinstance(rows, list) else []


def save_journal(cid, rows):
    if cid is None:
        return
    try:
        _save_campaign_blob(JOURNAL, cid, rows[-JOURNAL_KEEP:])
    except Exception as e:
        print(f"  (journal not saved: {e})")


def _merge_issued(carried, cmds):
    """This turn's issued commands, earlier ones kept, deduped by (kind, what).

    Deduped because the sweep records the same turn twice and the mod's own carry-forward can
    re-present a command that has not executed yet; counting one build twice would inflate the
    only measurement this project has of what a building was actually worth."""
    out, seen = [], set()
    for c in list(carried) + [c for c in cmds if c.get("kind") in ("building", "skill")]:
        what = c.get("what") if "what" in c else (c.get("building") or c.get("skill"))
        key = (c.get("kind"), what)
        if key in seen:
            continue
        seen.add(key)
        out.append({"kind": c.get("kind"), "what": what, "cost": c.get("cost")})
    return out


def _prior_rows(journal, turn):
    """Journal rows strictly before this turn — works whether `journal` already carries
    a same-turn stub (sweep's own journal_record call) or not (chat's load_journal)."""
    if not isinstance(turn, int):
        return []
    return [r for r in journal if isinstance(r.get("turn"), int) and r["turn"] < turn]


def render_full(state, prior_rows):
    """BOX D: does this sweep need the whole empire re-rendered, or can it lean on history?

    Full on: no history yet (first sweep of a campaign — nothing to delta against), the
    dump's own schema changed since the last row (a mod update may have changed what a
    field means, so a stale delta could misdescribe the campaign), or every 10th turn (a
    delta-only prompt would otherwise never re-state ground truth, and small per-turn
    rounding could drift silently forever)."""
    if not prior_rows:
        return True
    if prior_rows[-1].get("schema") != state.get("schema"):
        return True
    turn = state.get("turn")
    if isinstance(turn, int) and turn % 10 == 0:
        return True
    return False


def _unspent_points(state):
    total = 0
    for c in (state.get("characters") if isinstance(state.get("characters"), list) else []):
        p = c.get("points")
        if isinstance(p, int):
            total += p
    return total


def delta_lines(state, prior):
    """BOX D: what changed since the last sweep, in <=6 lines total (header included).

    Deliberately narrower than econ_summary (the whole-campaign trend) — this is one hop:
    last row to now. Any field absent or non-numeric on either side is simply not spoken to,
    same fail-soft shape as the rest of this file."""
    if prior is None:
        return []
    lines = [f"\nSINCE LAST SWEEP (turn {prior.get('turn', '?')} -> {state.get('turn', '?')}):"]

    def d(cur, prev):
        return cur - prev if isinstance(cur, (int, float)) and isinstance(prev, (int, float)) \
            else None

    money = []
    for label, key, cur in (("treasury", "treasury", state.get("treasury")),
                             ("income", "income", state.get("income")),
                             ("net", "net_income", state.get("net_income"))):
        delta = d(cur, prior.get(key))
        if delta is not None:
            money.append(f"{label} {'+' if delta >= 0 else ''}{int(delta)}")
    if money:
        lines.append(", ".join(money))
    issued = prior.get("issued") or []
    if issued:
        lines.append("Issued last sweep: " + ", ".join(i.get("what") or "?" for i in issued[:6]))
    rdelta = d(len(state.get("regions") or []), prior.get("regions"))
    if rdelta:
        lines.append(f"Regions {'+' if rdelta >= 0 else ''}{int(rdelta)}")
    pdelta = d(_unspent_points(state), prior.get("points"))
    if pdelta:
        lines.append(f"Unspent skill points {'+' if pdelta >= 0 else ''}{int(pdelta)}")
    dip = state.get("diplomacy") if isinstance(state.get("diplomacy"), dict) else {}
    cur_war = set(dip.get("at_war_with") or []) if isinstance(dip.get("at_war_with"), list) else set()
    prior_war = set(prior.get("at_war_with") or [])
    if cur_war != prior_war:
        parts = []
        gained, ended = cur_war - prior_war, prior_war - cur_war
        if gained:
            parts.append("new war with " + ", ".join(sorted(gained)))
        if ended:
            parts.append("peace with " + ", ".join(sorted(ended)))
        if parts:
            lines.append("; ".join(parts))
    return lines[:6]


ORDERS_KEEP = 60  # order rows kept per turn for the home page


def _split_label(label, kind=None):
    """"Plaza in Lothern" -> ("Lothern", "Plaza"); "Battle Howl for Emil" -> ("Emil", "Battle
    Howl"); "research x" -> ("", "research x"). The page shows place, then what. The separator
    follows the kind's own label shape (_cmd_label)."""
    sep = {"building": " in ", "tax": " in ", "skill": " for ", "stance": " for "}.get(kind)
    if sep and sep in label:
        what, place = label.rsplit(sep, 1)
        return place, what
    return "", label


def _look(state, c):
    """What the next state dump must show for this order to count as done ("checked": "dump"),
    or None when the dump carries no field that can tell (the row then ends unconfirmed
    unless the game's own read-back said ok). Fields read from src/lua/aigen.lua's dump:
    slot building/constructing, regions[].tax_exempt, research.current, armies[].stance,
    characters[].skills (a has_skill list with no level: proves a FIRST point only)."""
    k = c.get("kind")
    if k == "building":
        return {"building": c.get("building")}
    if k == "tax":
        return {"exempt": bool(c.get("exempt"))}
    if k == "research":
        return {"tech": c.get("tech")}
    if k == "stance":
        return {"army": c.get("army"), "stance": STANCE_PREFIX + str(c.get("stance") or "").upper()}
    if k == "skill":
        ch = next((x for x in (state.get("characters") or []) if isinstance(x, dict)
                   and x.get("cqi") == c.get("cqi")), None)
        had = ch.get("skills") if isinstance(ch, dict) else None
        if isinstance(had, list) and c.get("skill") not in had:
            return {"skill": c.get("skill")}
    return None  # a skill level-up, cheats: no dump field for it


def order_rows(rules, state, cmds, results, dropped=()):
    """Journal rows for the home page and the order log: every order sent with the game's
    answer, and every order the hard checks refused. status: done / refused / pending /
    unconfirmed (only settle_orders writes unconfirmed); why is plain words. at = epoch
    seconds when sent, auto = sent by the automatic turn run, checked = "game" when the
    game's read-back confirmed it ("dump" is written later by settle_orders)."""
    rows, now = [], round(time.time(), 3)  # sub-second: a dump counts only if written after the send
    for c in cmds:
        st, why = results.get(c.get("id"), (None, ""))
        why = why or ""
        checked = None
        if st in ("ok", "already"):
            status, words, checked = "done", "", "game"
        elif st == "refused" and why.startswith("needs_confirm"):
            status, words = "pending", "Needs your yes"
        elif st == "refused":
            status, words = "refused", _refusal_words(why)
        elif st == "unconfirmed":
            status, words = "pending", ""  # the next dump takes the second look (settle_orders)
        else:
            status, words = "pending", ""
        place, what = _split_label(_cmd_label(rules, state, c), c.get("kind"))
        rows.append({"id": c.get("id"), "kind": c.get("kind"), "place": place, "what": what,
                     "status": status, "why": words, "cost": c.get("cost"), "turns": c.get("turns"),
                     "region": c.get("region"), "slot_idx": c.get("slot_idx"), "cqi": c.get("cqi"),
                     "at": now, "auto": bool(c.get("auto")), "checked": checked, "look": _look(state, c)})
    for d in dropped:
        if d.get("reason") == "order already sent this turn":
            continue  # the first copy is already on the list
        place, what = _split_label(str(d.get("label") or ""), d.get("kind"))
        rows.append({"id": None, "kind": d.get("kind"), "place": place, "what": what,
                     "status": "refused", "why": d.get("reason") or "", "at": now, "auto": False,
                     "checked": None})
    return rows


def held_rows(rules, state, cmds):
    """Dial step 2 (and every cheat): held for his yes, nothing sent. One row each so the log
    shows it; no id and no slot or lord, so Before End Turn does not treat it as in flight."""
    rows = order_rows(rules, state, cmds, {})
    for r in rows:
        r.update({"id": None, "status": "pending", "why": "Needs your yes", "held": True,
                  "region": None, "slot_idx": None, "cqi": None, "look": None})
    return rows


def _merge_orders(carried, new):
    """Same-turn merge: a row with the same id is replaced (its answer came in), an id-less
    refusal is kept once."""
    out = list(carried)
    for row in new:
        i = next((n for n, r in enumerate(out) if row.get("id") and r.get("id") == row.get("id")), None)
        if i is not None:
            out[i] = row
        elif row.get("id") or not any(r.get("id") is None and (r.get("place"), r.get("what"), r.get("why"))
                                       == (row.get("place"), row.get("what"), row.get("why")) for r in out):
            out.append(row)
    return out[-ORDERS_KEEP:]


def journal_settle(cid, answers):
    """A late game answer ({id: (status, why)} or {id: (status, why, checked)}) updates the
    pending order row it belongs to. Writes only when something changed. A settled row is
    marked told=False so the next chat reply names it once."""
    if cid is None or not answers:
        return
    rows, changed = load_journal(cid), False
    for r in rows:
        for o in r.get("orders") or []:
            if isinstance(o, dict) and o.get("id") in answers and o.get("status") == "pending":
                ans = answers[o["id"]]
                o["status"], o["why"] = ans[0], ans[1]
                if len(ans) > 2:
                    o["checked"] = ans[2]
                o["told"] = False
                changed = True
    if changed:
        save_journal(cid, rows)


def _dump_shows(state, row):
    """True when the state dump shows the order's effect, False when it shows otherwise, None
    when it cannot tell (no look for this type, or the field is missing from the dump)."""
    look = row.get("look")
    if not isinstance(look, dict) or not isinstance(state, dict):
        return None
    if "building" in look:
        for r in state.get("regions") or []:
            if isinstance(r, dict) and r.get("region") == row.get("region"):
                for sl in r.get("slots") or []:
                    if isinstance(sl, dict) and sl.get("idx") == row.get("slot_idx"):
                        # ponytail: the dump says a slot is building, not WHAT is building. An order
                        # is never sent into a slot already under construction (options, validate
                        # and the chunk's pre-check all skip one), so "building after the order" is
                        # read as the order. Ceiling: the player queueing something else in that slot
                        # before the game answers reads as done. Exact match needs the mod to dump
                        # the key under construction (TASKS.md 11-30 17:40).
                        return bool(sl.get("constructing")) or sl.get("building") == look["building"]
        return None
    if "exempt" in look:
        for r in state.get("regions") or []:
            if isinstance(r, dict) and r.get("region") == row.get("region"):
                v = r.get("tax_exempt")
                return v == look["exempt"] if isinstance(v, bool) else None
        return None
    if "tech" in look:
        cur = (state.get("research") or {}).get("current") if isinstance(state.get("research"), dict) else None
        return None if cur is None and not isinstance(state.get("research"), dict) else cur == look["tech"]
    if "stance" in look:
        for a in state.get("armies") or []:
            if isinstance(a, dict) and a.get("cqi") == look.get("army"):
                return a.get("stance") == look["stance"] if a.get("stance") is not None else None
        return None
    if "skill" in look:
        for ch in state.get("characters") or []:
            if isinstance(ch, dict) and ch.get("cqi") == row.get("cqi"):
                return look["skill"] in ch["skills"] if isinstance(ch.get("skills"), list) else None
        return None
    return None


NO_ANSWER = "No answer from the game"
NOT_SEEN = "The game ran it but its check did not see the change"
EXPIRED = "Expired: no yes before the turn ended"


def settle_orders(cid, state, dump_at=None):
    """Close the books on pending order rows (contract 2026-11-30 gaps 1-5). Called on every
    fresh state dump from the main loop, from chat (same thread) and from the sweep; never
    from dashboard_snapshot. Order matters: the game's own log answer first (it may still run
    an order on the next turn), then the second look from the dump, then the turn close.
      log ok/already -> done (checked game); refused -> refused; turn SKIP -> refused
      dump newer than the send shows the effect -> done (checked dump)
      the game answered unconfirmed and the dump cannot confirm -> unconfirmed
      the campaign's turn has moved on -> unconfirmed "No answer from the game", or a held /
      needs-yes row -> refused "Expired: no yes before the turn ended".
    A dump only counts when written after the send (`at`, epoch seconds with milliseconds):
    the dump chat takes before sending must never judge the orders it sends. Returns nothing; settled rows
    carry told=False for the next reply. Commands-file tags are settled by reconcile_late."""
    if cid is None or not isinstance(state, dict):
        return
    try:
        reconcile_late(cid, state)
    except Exception as e:  # the journal close below must still run
        print(f"  (late settle of the commands file failed: {e})")
    turn = state.get("turn")
    if dump_at is None:
        try:
            dump_at = os.path.getmtime(STATE) if STATE and os.path.exists(STATE) else None
        except OSError:
            dump_at = None
    rows = load_journal(cid)
    dropped_asks = _drop_answered_needs_yes(rows)  # before the turn close can call one expired
    # unconfirmed rows stay open to the game's own answer: an "R ok" logged after the books
    # closed (the mod still runs an order on the next turn) turns "No answer" into done
    pend = [(r, o) for r in rows for o in (r.get("orders") or [])
            if isinstance(o, dict) and (o.get("status") == "pending"
                                        or (o.get("status") == "unconfirmed" and o.get("id")))]
    if not pend:
        if dropped_asks:
            save_journal(cid, rows)
        return
    res, _final = read_results(0, [o["id"] for _r, o in pend if o.get("id")])
    changed = dropped_asks
    for r, o in pend:
        st, why = res.get(o.get("id"), (None, "")) if o.get("id") else (None, "")
        why = why or ""
        new = None
        if st == "refused" and why.startswith("needs_confirm") and o.get("why") != "Needs your yes":
            o["why"], changed = "Needs your yes", True  # the game's own yes, asked after the wait
        waiting_yes = o.get("held") or o.get("why") == "Needs your yes"
        if st in ("ok", "already"):
            new = ("done", "", "game")
        elif st == "refused" and not why.startswith("needs_confirm"):
            new = ("refused", _refusal_words(why), None)
        elif o.get("status") == "unconfirmed":
            continue  # only the game's own answer reopens a closed row
        elif not waiting_yes:
            at = o.get("at")
            fresh = (isinstance(dump_at, (int, float)) and isinstance(at, (int, float)) and dump_at > at
                     and isinstance(turn, int) and turn >= r.get("turn", turn))
            shown = _dump_shows(state, o) if fresh else None
            if shown:
                new = ("done", "", "dump")
            elif st == "unconfirmed" and (fresh or o.get("look") is None):
                new = ("unconfirmed", NOT_SEEN, None)
        if new is None and isinstance(turn, int) and isinstance(r.get("turn"), int) and turn > r["turn"]:
            new = ("refused", EXPIRED, None) if waiting_yes else ("unconfirmed", NO_ANSWER, None)
        if new:
            # told once in the next reply, only when recent: a first start on an old journal
            # closes stale rows quietly instead of a burst of old "not confirmed" lines
            recent = not isinstance(turn, int) or not isinstance(r.get("turn"), int) or r["turn"] >= turn - 1
            o["status"], o["why"], o["checked"], o["told"] = new[0], new[1], new[2], not recent
            changed = True
    changed = _drop_answered_needs_yes(rows) or changed
    if changed:
        save_journal(cid, rows)


def _drop_answered_needs_yes(rows):
    """A research the game asked his yes for (pending "Needs your yes") is answered once the
    same tech runs (a later row done): drop the asking row, or the turn close would call it
    expired beside the done one. In place; True when something was dropped."""
    done = {(o.get("look") or {}).get("tech") for r in rows for o in r.get("orders") or []
            if isinstance(o, dict) and o.get("kind") == "research" and o.get("status") == "done"}
    done.discard(None)
    changed = False
    for r in rows:
        keep = [o for o in r.get("orders") or [] if not (
            isinstance(o, dict) and o.get("kind") == "research" and o.get("status") == "pending"
            and o.get("why") == "Needs your yes" and not o.get("held")
            and (o.get("look") or {}).get("tech") in done)]
        if len(keep) != len(r.get("orders") or []):
            r["orders"], changed = keep, True
    return changed


def close_held_rows(cid, outcome):
    """His answer to held orders: "yes" removes the held rows (the orders he said yes to are
    re-validated and journalled with their own ids), "no" -> refused "You said no", anything
    else -> refused "Not sent: no yes"."""
    if cid is None:
        return
    rows, changed = load_journal(cid), False
    for r in rows:
        orders = r.get("orders") or []
        held = [o for o in orders if isinstance(o, dict) and o.get("held") and o.get("status") == "pending"]
        if not held:
            continue
        changed = True
        if outcome == "yes":
            r["orders"] = [o for o in orders if o not in held]
        else:
            for o in held:
                o["status"], o["why"] = "refused", ("You said no" if outcome == "no" else "Not sent: no yes")
    if changed:
        save_journal(cid, rows)


def _row_label(o):
    sep = {"building": " in ", "tax": " in ", "skill": " for ", "stance": " for "}.get(o.get("kind"))
    return f"{o.get('what')}{sep}{o.get('place')}" if sep and o.get("place") else str(o.get("what") or "an order")


NO_SIGN = " (the game's state shows no sign of it)"


def untold(cid, state=None):
    """Rows settled since the last reply (told=False): (done labels, unconfirmed labels).
    Refusals are named by refused_this_turn already. mark_told() once the reply is built.
    With the state, an unconfirmed row the dump shows did NOT take effect says so in code
    (11-30 paid test: Sonnet read another build in progress in the same settlement as this one)."""
    if cid is None:
        return [], []
    done, unconf = [], []
    for r in load_journal(cid):
        for o in r.get("orders") or []:
            if isinstance(o, dict) and o.get("told") is False:
                if o.get("status") == "done":
                    done.append(_row_label(o))
                elif o.get("status") == "unconfirmed":
                    unconf.append(_row_label(o) + (NO_SIGN if _dump_shows(state, o) is False else ""))
    return done, unconf


def mark_told(cid):
    """Each settled row is told once: called after the reply that named it was built."""
    if cid is None:
        return
    rows, changed = load_journal(cid), False
    for r in rows:
        for o in r.get("orders") or []:
            if isinstance(o, dict) and o.get("told") is False:
                o["told"], changed = True, True
    if changed:
        save_journal(cid, rows)


def take_untold(cid):
    """untold() then mark_told(): (done labels, unconfirmed labels), each shown once."""
    got = untold(cid)
    mark_told(cid)
    return got


def journal_record(cid, state, cmds=(), orders=None):
    """Append (or replace) this turn's entry and return the trimmed journal.

    TURN REGRESSION TRIMS FORWARD ENTRIES. cm:set_saved_value rolls back with the savegame
    but .cache does not, so loading an older save leaves the journal describing a future
    that no longer exists — Alfred would confidently recount spends that never happened in
    the campaign now being played. Anything recorded at a turn later than the one actually
    on screen is dropped."""
    if cid is None:
        return []
    turn = state.get("turn")
    if not isinstance(turn, int):
        return load_journal(cid)
    prior = load_journal(cid)
    # SAME-TURN MERGE, not replace. This function drops any row at or after `turn` and appends
    # a fresh one, which was correct while only the sweep called it — the sweep calls it twice
    # per turn and the second call carries the commands. The chat path now calls it too, and
    # the owner can chat several times in one turn: without merging, the second exchange's row
    # would silently erase what the first one issued, and the economics summary attributes
    # value using exactly that list.
    same = [r for r in prior if r.get("turn") == turn]
    carried = list(same[-1].get("issued") or []) if same else []
    carried_orders = list(same[-1].get("orders") or []) if same else []
    rows = [r for r in prior if r.get("turn", 0) < turn]
    # BOX D: recorded for future sweeps to delta against, and to log which render mode
    # THIS sweep got — build_prompt makes its own (identical) call from the journal it's
    # handed, this field is the visible record of that decision, not its source of truth.
    rows.append({
        "turn": turn,
        "recorded_at": int(time.time()),
        "campaign_name": state.get("campaign_name"),
        "faction": state.get("faction"),
        "faction_name": _faction_name(state, state.get("faction")),
        "treasury": state.get("treasury"),
        "income": state.get("income"),
        "net_income": state.get("net_income"),
        "regions": len(state.get("regions") or []),
        "points": _unspent_points(state),
        "schema": state.get("schema"),
        "render": "full" if render_full(state, rows) else "delta",
        # B12: per-region economic output, so a change can be attributed to the region
        # where a building actually completed instead of to faction-level noise.
        "gdp": {r["region"]: r["gdp"] for r in (state.get("regions") or [])
                if isinstance(r.get("gdp"), (int, float))},
        "issued": _merge_issued(carried, cmds),
        "orders": _merge_orders(carried_orders, orders or []),
        # BOX B: military/diplomatic situation, same fail-soft shape as gdp above — an
        # older dump without these keys writes 0/[] rather than raising.
        "armies": len(state.get("armies")) if isinstance(state.get("armies"), list) else 0,
        "at_war_with": (state.get("diplomacy") or {}).get("at_war_with")
        if isinstance((state.get("diplomacy") or {}).get("at_war_with"), list) else [],
    })
    save_journal(cid, rows)
    return rows[-JOURNAL_KEEP:]


def region_movers(rows, top=3):
    """Regions whose own output moved most across the journal window.

    B12. Faction income is noise for this question — conquest, corruption, tax and several
    completions all move it in the same turn. Region gdp is the narrower measurement, and
    it is the one CA itself uses for gold maths (region:gdp(), 7 shipped call sites).

    Still reports a MOVEMENT, never a cause. A region's output changes for reasons that have
    nothing to do with what Alfred built there, and the journal cannot separate them. Same
    sample floor as econ_summary: below it, nothing is said."""
    have = [r for r in rows if isinstance(r.get("gdp"), dict) and r["gdp"]]
    if len(have) < ECON_MIN_SAMPLES:
        return None
    first, last = have[0]["gdp"], have[-1]["gdp"]
    deltas = [(k, last[k] - first[k]) for k in last if k in first]
    deltas = [d for d in deltas if abs(d[1]) >= 1]
    if not deltas:
        return None
    deltas.sort(key=lambda kv: -abs(kv[1]))
    span = have[-1]["turn"] - have[0]["turn"]
    parts = [f"{k} {'+' if v > 0 else ''}{int(v)}" for k, v in deltas[:top]]
    return (f"Region output moved most over {span} turns: {', '.join(parts)}. "
            f"Movement only — not attributed to any building.")


def econ_summary(rows):
    """What this campaign's own numbers say, stated only as strongly as the data allows.

    Deliberately does NOT attribute income changes to individual buildings. A turn's delta
    has many causes and the journal cannot separate them; claiming 'the farm earned you
    340g' from one sample would be exactly the fabricated-value problem the rulebook was
    kept clear of. What IS honest from this data: the trend, and how much of it is real."""
    pts = [r for r in rows if isinstance(r.get("net_income"), (int, float))]
    if len(pts) < ECON_MIN_SAMPLES:
        return None  # one reading is not a state
    recent = pts[-ECON_MIN_SAMPLES:]
    first, last = recent[0], recent[-1]
    span = last["turn"] - first["turn"]
    if span <= 0:
        return None
    delta = last["net_income"] - first["net_income"]
    built = sum(len([i for i in r.get("issued", []) if i["kind"] == "building"])
                for r in rows)
    trend = "flat" if abs(delta) < 50 else ("rising" if delta > 0 else "falling")
    return (f"Net income over the last {span} turns: {first['net_income']} -> "
            f"{last['net_income']} ({trend}). {built} building order(s) issued this "
            f"campaign so far. Measured in this campaign, not a game constant.")


def read_state():
    """The last state dump the mod wrote, or None. Used only on error paths that need the
    campaign id without triggering a fresh dump."""
    try:
        with open(STATE, encoding="utf-8", errors="replace") as f:
            return json.load(f)
    except Exception:
        return None


def campaign_id(state):
    """B5. The playthrough this state dump came from, or None.

    None is the honest answer for a pack older than B5, and it FAILS CLOSED: no memory is
    read and none is written. The alternative — falling back to a shared key — is what
    makes "per-campaign memory" a lie the first time he starts a second campaign, because
    campaign B would silently inherit campaign A's conversation."""
    if not isinstance(state, dict):
        return None
    cid = state.get("campaign_id")
    return cid if isinstance(cid, str) and cid else None


def load_history(cid, turn=None):
    """[{"you": str, "alfred": str}, ...], oldest first, for ONE campaign. Fails soft to
    [] — a missing or corrupt history must never stop Alfred answering — and returns []
    for an unknown campaign rather than serving another playthrough's transcript."""
    if cid is None:
        return []
    try:
        with open(CHAT_HISTORY, encoding="utf-8", errors="replace") as f:
            h = json.load(f)
    except Exception:
        return []
    if not isinstance(h, dict):
        return []  # pre-B5 flat list: not attributable to a campaign, so not inherited
    turns = h.get(cid)
    if not isinstance(turns, list):
        return []
    if isinstance(turn, int):
        # after loading an older save, exchanges from a LATER turn describe a future that no
        # longer exists. Old entries with no "turn" field are kept: they cannot be dated.
        turns = [t for t in turns if not (isinstance(t, dict) and isinstance(t.get("turn"), int)
                                          and t["turn"] > turn)]
    return turns[-CHAT_KEEP:]


def save_history(cid, history):
    """Best-effort: .cache may not exist on a fresh machine, and losing the transcript is
    never worth killing the daemon over. A write for an unknown campaign is dropped —
    writing it under any shared key would leak into the next campaign that asks."""
    if cid is None:
        return
    try:
        _save_campaign_blob(CHAT_HISTORY, cid, history[-CHAT_KEEP:])
    except Exception as e:
        print(f"  (history not saved: {e})")


def _split_inline_options(text):
    """A model sometimes runs its numbered offer together on one line ("... 1) A 2) B").
    When a line carries "1) " and "2) ", break before each "N) " marker so every option gets
    its own row. A "N) " that closes an open "(" ("... rate 3) Which one?") is not a marker:
    markers are only read at parenthesis depth 0, and do not count as parens themselves.
    Anything else is left alone."""
    out = []
    for ln in text.splitlines() or [""]:
        if "1) " in ln and "2) " in ln:
            parts, start, depth, i = [], 0, 0, 0
            while i < len(ln):
                c = ln[i]
                if (c.isdigit() and ln[i + 1:i + 2] == ")" and ln[i + 2:i + 3].isspace()
                        and i > 0 and ln[i - 1].isspace() and ln[:i].strip()
                        and re.match(r"[.):,;\w]", ln[:i].rstrip()[-1])):
                    if depth == 0:
                        parts.append(ln[start:i].rstrip())
                        start = i
                        i += 2  # the marker's own ")" is not a paren
                        continue
                    # depth > 0: this "N)" closes an open "(", handled as a paren below
                depth = depth + 1 if c == "(" else max(depth - 1, 0) if c == ")" else depth
                i += 1
            parts.append(ln[start:])
            ln = "\n".join(parts)
        else:
            ln = _split_dot_rows(ln)
        out.append(ln)
    return "\n".join(out)


def _split_dot_rows(ln):
    """"1. A 2. B 3. C" on one line -> one row each. Only a run that starts at 1 and counts up
    in order, each marker preceded by whitespace and followed by a space, at paren depth 0
    ("1.5", "v2. " and a lone "1. " never split)."""
    marks, depth = [], 0
    for m in re.finditer(r"[()]|(?<=\s)(\d{1,2})\. (?=\S)", ln):
        if m.group(1) is None:
            depth = depth + 1 if m.group() == "(" else max(depth - 1, 0)
        elif depth == 0:
            marks.append((int(m.group(1)), m.start()))
    cuts, want = [], 1
    for n, pos in marks:
        if n == want:
            cuts.append(pos)
            want += 1
    if len(cuts) < 2:
        return ln
    cuts = [c for c in cuts if ln[:c].strip()]
    parts, start = [], 0
    for c in cuts:
        parts.append(ln[start:c].rstrip())
        start = c
    parts.append(ln[start:])
    return "\n".join(parts)


ECHO_CAP = 300  # chars of the player's own message shown back in the panel


def render_transcript(history):
    """History -> the exact lines the in-game panel renders, one chat_string row per line.
    Rows do not wrap themselves, so each LINE of a message is wrapped here and a line break
    stays a line break (the panel draws one row per line): a numbered offer reads one option
    per row instead of one run-together paragraph (live 10-15). Continuation rows are
    indented."""
    import textwrap
    rows = []
    for turn in history[-CHAT_KEEP:]:
        for who, key in (("You", "you"), ("Alfred", "alfred")):
            text = str(turn.get(key, ""))
            if key == "you" and len(text) > ECHO_CAP:  # shown capped; the model still gets it all
                text = text[:ECHO_CAP] + "…"
            lines = [" ".join(ln.split()) for ln in
                     _split_inline_options(text).splitlines()]
            lines = [ln for ln in lines if ln]
            if not lines:
                continue
            first = True
            for ln in lines:
                wrapped = textwrap.wrap(ln, CHAT_WRAP) or [""]
                rows.append((f"{who}: " if first else "    ") + wrapped[0])
                first = False
                rows.extend("    " + w for w in wrapped[1:])
        rows.append("")
    return "\n".join(rows).rstrip("\n")


def chat_stamp(cid):
    """Which campaign a chat reply was rendered for, as ONE whitespace-only row: "\\t\\t" then
    16 tab/space bits of (h*31+byte) mod 65536 over the id. Whitespace-only so a mod that
    predates the stamp draws one blank row and nothing else. Must match
    src/lua/aigen_chat_stamp.lua (tests pin one shared vector). 1 in 65536 collision: the
    old behaviour, not a new failure."""
    h = 0
    for b in cid.encode():
        h = (h * 31 + b) % 65536
    return "\t\t" + "".join("\t" if (h >> i) & 1 else " " for i in range(15, -1, -1))


def stamp_reply(transcript, cid):
    """Prefix the rendered transcript with the campaign stamp; no id -> today's format."""
    if not cid:
        return transcript
    return chat_stamp(cid) + ("\n" + transcript if transcript else "")


def stamp_legacy_reply():
    """Startup, once: a reply file left by a pre-stamp companion ("<token>\\n<transcript>\\n",
    unstamped) is rewritten IN PLACE as that campaign's stamped transcript, same token, when
    exactly one saved campaign's rendered history equals it. Otherwise untouched. Without
    this the new mod draws another campaign's chat at boot (unstamped -> draw, for compat)."""
    try:
        with open(CHAT_REPLY, encoding="utf-8", errors="replace") as f:
            text = f.read()
        if not text.endswith("\n"):
            return
        token, _, body = text[:-1].partition("\n")
        if not token or not body.strip() or body.startswith("\t\t"):
            return
        blob = _read_object(CHAT_HISTORY)
        hits = [cid for cid, h in blob.items()
                if isinstance(h, list) and render_transcript([r for r in h if isinstance(r, dict)]) == body]
        if len(hits) == 1:
            inplace_write(CHAT_REPLY, token + "\n" + stamp_reply(body, hits[0]) + "\n")
            print("  stamped the saved chat reply for its campaign")
    except Exception as e:
        print(f"  (legacy chat reply not stamped: {e})")


def _read_object(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            value = json.load(f)
    except Exception:
        return {}
    return value if isinstance(value, dict) else {}


LOW_CONTROL = -10  # CA's own "act there" line (CHAT_SYSTEM thresholds); the scale runs -100..100
GAME_PROCESS_PATTERN = os.environ.get("ALFRED_GAME_PROCESS_PATTERN",
                                      "Total War WARHAMMER III.app/Contents/MacOS")  # tools/lib_game_process.sh


def game_running():
    """True/False on a Mac (same pattern as tools/lib_game_process.sh); None elsewhere: the
    Windows process name was never measured, so the page shows no Game closed state there."""
    if sys.platform != "darwin":
        return None
    try:
        return subprocess.run(["pgrep", "-f", GAME_PROCESS_PATTERN], capture_output=True,
                              timeout=5).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return None


def needs(state, orders=(), rules=None):
    """Before End Turn: empty build slots, low control, unspent skill points, in that order.
    A slot or character with a Queued or Pending order this turn is skipped, so a need never
    contradicts an order in flight. Losing money is not a need (the budget warnline says it)."""
    busy_slots = {(o.get("region"), o.get("slot_idx")) for o in orders
                  if o.get("kind") == "building" and o.get("status") in ("done", "pending")}
    busy_chars = {o.get("cqi") for o in orders
                  if o.get("kind") == "skill" and o.get("status") in ("done", "pending")}
    regions = [r for r in (state.get("regions") or []) if isinstance(r, dict)]
    out = []
    for r in regions:
        slots = r.get("slots") if isinstance(r.get("slots"), list) else []
        if any(isinstance(x, dict) and x.get("building") == "EMPTY" and not x.get("locked")
               and (r.get("region"), x.get("idx")) not in busy_slots for x in slots):
            out.append({"who": _region_name(rules, r.get("region")), "text": "has an empty building slot"})
    for r in regions:
        po = r.get("public_order")
        if isinstance(po, (int, float)) and not isinstance(po, bool) and po < LOW_CONTROL:
            out.append({"who": _region_name(rules, r.get("region")), "text": "control is low, unrest is close",
                        "warn": True})
    for c in (state.get("characters") or []):
        if not isinstance(c, dict) or c.get("cqi") in busy_chars or _points_unknown(c):
            continue
        p = c.get("points")
        if isinstance(p, int) and not isinstance(p, bool) and p > 0:
            out.append({"who": c.get("name_display") or c.get("name") or "A lord",
                        "text": "has a skill point to spend" if p == 1 else f"has {p} skill points to spend"})
    return out


ORDER_LOG_KEYS = ("kind", "place", "what", "status", "why", "cost", "turns", "at", "auto", "checked")
ORDER_LOG_TURNS = 200  # the journal's own cap


def order_log(rows):
    """Snapshot field `order_log` (contract 2026-11-30): newest turn first, every journal turn
    with at least one order row, rows in the order sent, contract keys only. Old rows without
    at/auto/checked read as None/False/None. Read-only: copies, never writes."""
    out = []
    for r in reversed(rows if isinstance(rows, list) else []):
        if not isinstance(r, dict) or not isinstance(r.get("turn"), int):
            continue
        orders = [{k: (bool(o.get(k)) if k == "auto" else o.get(k)) for k in ORDER_LOG_KEYS}
                  for o in (r.get("orders") or []) if isinstance(o, dict)]
        if orders:
            out.append({"turn": r["turn"], "orders": orders})
        if len(out) >= ORDER_LOG_TURNS:
            break
    return out


def dashboard_snapshot(selected_campaign=None):
    """Return the safe, read-only state rendered by the local companion dashboard."""
    try:
        config = load_model_config()
        provider, model, config_error = config["provider"], config["model"], None
    except ValueError as e:
        provider, model, config_error = None, None, str(e)
    probe = None
    if provider and _PROBE and _PROBE[0] == (provider, model):
        probe = {"ok": bool(_PROBE[1]), "message": _redact_probe_text(_PROBE[2])}

    history_blob = _read_object(CHAT_HISTORY)
    journal_blob = _read_object(JOURNAL)
    prefs_blob = _read_object(PREFS)
    state = read_state()
    current_id = campaign_id(state)
    ids = set(history_blob) | set(journal_blob) | set(prefs_blob)
    if current_id:
        ids.add(current_id)

    campaigns = []
    for cid in ids:
        if not isinstance(cid, str) or not cid:
            continue
        rows = journal_blob.get(cid) if isinstance(journal_blob.get(cid), list) else []
        latest = rows[-1] if rows and isinstance(rows[-1], dict) else {}
        current = cid == current_id
        source = state if current and isinstance(state, dict) else latest
        faction = source.get("faction")
        faction_name = (_faction_name(state, faction) if current else source.get("faction_name")) \
            or faction
        if not faction_name or faction_name == faction:
            faction_name = f"Campaign …{cid[-6:]}"
        prefs = load_prefs(cid)
        history = history_blob.get(cid)
        if not isinstance(history, list):
            history = []
        history = [row for row in history[-CHAT_KEEP:] if isinstance(row, dict)]
        if current:
            diplomacy = source.get("diplomacy") if isinstance(source.get("diplomacy"), dict) else {}
            wars = [_faction_name(state, key) for key in diplomacy.get("at_war_with", [])]
            regions = len(source.get("regions")) if isinstance(source.get("regions"), list) else None
            armies = len(source.get("armies")) if isinstance(source.get("armies"), list) else None
            last_seen = int(os.path.getmtime(STATE)) if STATE and os.path.exists(STATE) else None
        else:
            wars = latest.get("at_war_with") if isinstance(latest.get("at_war_with"), list) else []
            regions, armies = latest.get("regions"), latest.get("armies")
            last_seen = latest.get("recorded_at")
        caps = prefs.get("capabilities") or {}
        context = [
            f"Turn {source.get('turn', '?')} with {regions if regions is not None else '?'} regions and "
            f"{armies if armies is not None else '?'} armies.",
            f"Treasury {source.get('treasury', '?')}; net income {source.get('net_income', '?')}; "
            f"reserve floor {prefs.get('reserve_floor', RESERVE_FLOOR_MIN)}.",
            f"Preference: {prefs.get('stance', 'balanced')}. Buildings "
            f"{'enabled' if caps.get('buildings') else 'disabled'}; skills "
            f"{'enabled' if caps.get('skills') else 'disabled'}.",
            f"Alfred remembers {len(history)} recent chat {'exchange' if len(history) == 1 else 'exchanges'} "
            f"and {len(rows)} campaign journal {'entry' if len(rows) == 1 else 'entries'}.",
        ]
        campaigns.append({
            "id": cid, "label": faction_name, "name": faction_name, "current": current,
            "_rows": rows,
            "campaign_name": source.get("campaign_name"), "faction": faction,
            "turn": source.get("turn"), "last_seen": last_seen,
            "treasury": source.get("treasury"), "income": source.get("income"),
            "net_income": source.get("net_income"), "regions": regions, "armies": armies,
            "wars": wars, "prefs": prefs, "history": history, "context": context,
            **settings_fields(prefs, state if current else None),
        })
    # Two campaigns of one faction (or a re-minted id after reloading a save from before Alfred's
    # first save, kept separate on purpose) must be tellable apart: id tail + latest turn
    # (audit 2026-10-14 #13/#14).
    _seen = {}
    for row in campaigns:
        _seen[row["label"]] = _seen.get(row["label"], 0) + 1
    for row in campaigns:
        if _seen[row["label"]] > 1:
            t = row.get("turn")
            row["label"] = f"{row['label']} (…{row['id'][-6:]}, turn {t if t is not None else '?'})"
    campaigns.sort(key=lambda row: (not row["current"], -(row.get("turn") or -1), row["id"]))
    selected = next((row for row in campaigns if row["id"] == selected_campaign), None)
    if selected is None and campaigns:  # no ?c=: the campaign seen most recently
        selected = max(campaigns, key=lambda row: (row.get("last_seen") or 0, row["current"]))
    for row in campaigns:
        rows = row.pop("_rows")
        if row is not selected:
            continue
        latest = rows[-1] if rows and isinstance(rows[-1], dict) else {}
        orders = [o for o in (latest.get("orders") or []) if isinstance(o, dict)] \
            if latest.get("turn") == row.get("turn") else []
        floor = effective_floor(state if row["current"] else None, row["prefs"])
        found = needs(state, orders, _RULES_CACHE) if row["current"] and isinstance(state, dict) else None
        row.update({
            "orders": orders, "reserve": floor, "order_log": order_log(rows),
            "spendable": _spendable({"treasury": row.get("treasury")}, floor)
            if isinstance(row.get("treasury"), (int, float)) else None,
            # None = unknown (only the campaign in the live dump has slots and characters)
            "needs": found[:3] if found is not None else None,
            "needs_more": found[3:] if found is not None else [],
        })
    try:
        old_app = build_gate(_expected_build_id())[0] == "refuse"
    except Exception:
        old_app = False
    if probe is not None and not probe["ok"]:
        probe["kind"] = _PROBE_KIND
    return {
        "provider": provider, "model": model, "config_error": config_error,
         "effort": config.get("effort") if provider else None,
        "key_saved": _stored_api_key(provider or "gemini") is not None, "probe": probe,
        "keys_saved": {p: _stored_api_key(p) is not None for p in ("gemini", "anthropic")},
        "campaigns": campaigns, "selected": selected,
        "game_running": game_running(), "last_error": last_error(), "old_app": old_app,
        **({"start": "browse"} if selected_campaign is None else {}),
    }


# Shown on the page as "Coming soon", never offered. Diplomacy stays here until its treaty-screen
# clicks are built (his 11-30 16:22 ruling; the buttons are traced with /probe diplo first): a
# live switch with no order behind it would be a promise.
COMING_ORDERS = ["recruit", "diplomacy"]


def settings_fields(prefs, state=None):
    """The settings page's per-campaign fields (contract: snapshot fields). game_caps is what
    the game's own Mod Settings last reported for buildings and skills, None when never."""
    seen = prefs.get("mct_seen")
    seen_caps = seen.get("caps") if isinstance(seen, dict) and isinstance(seen.get("caps"), dict) else None
    return {"autonomy": clamp_autonomy(prefs.get("autonomy")), "stance": prefs.get("stance", "balanced"),
            "reserve": effective_floor(state, prefs), "cheats": prefs.get("cheats") is True,
            "caps": clamp_caps(prefs.get("capabilities")),
            "diplomacy_orders": clamp_diplomacy(prefs.get("diplomacy_orders")),
            "game_caps": {k: (bool(seen_caps[k]) if seen_caps is not None and k in seen_caps else None)
                          for k in CORE_CAPS},
            "coming": list(COMING_ORDERS)}


def token_campaign(token):
    """The new mod's chat token is "<campaign_id>:<time>:<n>"; the old one is "<time>:<n>"
    (one colon). Returns the campaign id, or None for an old/unreadable token."""
    parts = (token or "").rsplit(":", 2)
    return parts[0] if len(parts) == 3 and parts[0] else None


def parse_chat_request(text):
    """"<token>\\n<message>\\n" -> (token, message), or None if malformed/torn/empty.
    The mod's write_file (open "w" then write) truncates before writing, so the 1s-
    polling daemon can catch a request file mid-write: empty, or a token with no
    message yet. The trailing "\\n" is a completeness sentinel — the mod always writes
    it last, so a torn/partial read simply won't have it -> None -> retried next tick."""
    if not text or not text.endswith("\n"):
        return None
    token, _, rest = text[:-1].partition("\n")
    if not token:
        return None
    return token, rest


def _delint_keys(rules, state, text):
    """CHAT_SYSTEM already tells the model to use display names, never internal keys — this
    is the enforcement, since a system prompt is a request the model can still miss. Swaps
    any building/region key that leaked into reply text for its display name."""
    if not text:
        return text
    levels = (rules.get("buildings") or {}).get("levels") or {}
    keymap = {}
    for k, v in levels.items():
        name = (v or {}).get("name")
        if name and name != k:
            keymap[k] = name
    for r in (state.get("regions") if isinstance(state.get("regions"), list) else []):
        rk = r.get("region")
        if rk and rk not in keymap:
            name = _region_name(rules, rk)
            if name != rk:
                keymap[rk] = name
    # longest key first: a short key that is a PREFIX of a longer one must not clobber it
    # ("wh2_main_hef_farm_1" replaced before "wh2_main_hef_farm_1_something" gets a chance).
    for key in sorted(keymap, key=len, reverse=True):
        if key in text:
            text = text.replace(key, keymap[key])
    return text


def _cmd_key(c):
    if c.get("kind") == "building":
        return ("building", c.get("region"), c.get("slot_idx"), c.get("building"))
    if c.get("kind") == "skill":
        return ("skill", c.get("cqi"), c.get("skill"))
    return None


def _already_sent(cid, turn, cmds):
    """Which of `cmds` already sit in COMMANDS for this exact campaign+turn — a defence
    against the model reissuing an identical order it already sent (owner-reported, real
    Gemini replay: seven copies of the same building landed in one turn). Matches on the
    literal strings skill_cmds_as_exec bakes into each command's generated Lua, since that
    rewrite is what actually reaches COMMANDS and it loses the structured region/slot/
    building/cqi/skill fields — there is nothing more structured left to compare."""
    if cid is None or turn is None or not cmds:
        return set()
    try:
        text = open(COMMANDS, encoding="utf-8", errors="replace").read()
    except OSError:
        return set()
    # exact turn: "turn = 1" is a prefix of "turn = 12", so a substring test dropped real orders
    # after loading an older save
    stamp = (f"campaign = {lua_quote(cid)}", re.compile(rf"\bturn = {int(turn)}(?!\d)"))
    dup = set()
    for line in text.splitlines():
        raw = _ENTRY_RE.match(line.strip())
        if not raw:
            continue
        raw = raw.group(1)
        if stamp[0] not in raw or not stamp[1].search(raw) or _FAILED_RE.search(raw):
            continue
        for c in cmds:
            key = _cmd_key(c)
            if key is None or key in dup:
                continue
            # The whole generated "code" string is itself lua_quote()d, so every embedded
            # string literal's quotes come out ESCAPED (\") in the written file — a bare
            # '"value"' search never matches. Bare numbers (slot_idx, cqi) are never quoted
            # in the generated code, so those stay unescaped.
            if key[0] == "building":
                _, region, slot_idx, building = key
                if (f'\\"{region}\\"' in raw and f"({slot_idx})" in raw
                        and f'\\"{building}\\"' in raw):
                    dup.add(key)
            elif key[0] == "skill":
                _, cqi, skill = key
                if f"get_character_by_cqi({cqi})" in raw and f'\\"{skill}\\"' in raw:
                    dup.add(key)
    return dup


_CMD_REGION_RE = re.compile(r'RegionRecordKey == \\+"([^"\\]+)')
_CMD_SLOT_RE = re.compile(r'BuildingSlotList\.At\((\d+)\)')
_CMD_BUILDING_RE = re.compile(r'CcoBuildingLevelRecord\\+"\s*,\s*\\+"([^"\\]+)')


def slots_ordered_this_turn(cid, turn):
    """{(region, slot_idx): {building keys}} for every slot that already holds a building
    order in COMMANDS for exactly this campaign+turn. Read from the generated Lua like
    _already_sent does (the rewrite to kind="exec" keeps nothing structured), so it works
    from the file alone."""
    if cid is None or turn is None or not isinstance(turn, int):
        return {}
    try:
        text = open(COMMANDS, encoding="utf-8", errors="replace").read()
    except (OSError, TypeError):
        return {}
    stamp = f"campaign = {lua_quote(cid)}"
    turn_re = re.compile(rf"\bturn = {int(turn)}(?!\d)")
    out = {}
    for line in text.splitlines():
        m = _ENTRY_RE.match(line.strip())
        if not m:
            continue
        raw = m.group(1)
        if stamp not in raw or not turn_re.search(raw) or _FAILED_RE.search(raw):
            continue
        r, sl, b = (_CMD_REGION_RE.search(raw), _CMD_SLOT_RE.search(raw),
                    _CMD_BUILDING_RE.search(raw))
        if r and sl and b:
            out.setdefault((r.group(1), int(sl.group(1))), set()).add(b.group(1))
    return out


def record_turn(cid, history, message, reply, turn=None):
    """Append this exchange, persist it, and return the WHOLE rendered transcript — which is
    what now goes into CHAT_REPLY for the panel to draw. Every return path in chat() goes
    through here, so an error reply is remembered and shown like any other. `cid` None
    (pre-B5 pack) still renders the transcript for this session; it just isn't persisted."""
    entry = {"you": message, "alfred": reply}
    if isinstance(turn, int):
        entry["turn"] = turn
    history = list(history) + [entry]
    save_history(cid, history)
    return render_transcript(history)


def _cap_reply(text, cap=REPLY_CAP):
    """Truncate at a sentence or word boundary with '...' rather than mid-word with nothing —
    a blunt `[:cap]` slice used to cut a name or a number in half with no sign anything was
    lost. Looks back up to 40 chars from the cut for a boundary; a text with none that close
    (one very long word) falls back to the blunt cut rather than eating a third of the reply."""
    if not text or len(text) <= cap:
        return text
    cut = text[:cap]
    for pat in (r"[.!?]\s", r"\s"):
        m = None
        for m in re.finditer(pat, cut[-40:]):
            pass
        if m:
            boundary = len(cut) - 40 + m.start()
            if boundary > cap * 0.5:  # don't chop off most of the reply hunting a boundary
                return cut[:boundary].rstrip() + "..."
    return cut.rstrip() + "..."


def _list_of_dicts(v):
    """The model's list field, untrusted shape: only its dict entries, [] for anything else."""
    return [x for x in v if isinstance(x, dict)] if isinstance(v, list) else []


def _chat_call(prompt, ctx=None, on_round=None, system=None):
    """Ask the model (with lookups when the provider has a tool mode and ctx is given); return
    (reply_text, decision_dict, error_text). error_text is set (decision None) only on a
    transport/shape failure the model itself never got a chance to speak to — those two lines
    stay Python's, because there is no reply to shape. The tool trace is in _LAST_TRACE."""
    print("--- chat prompt ---\n" + prompt + "\n-------------------")
    try:
        system = system or CHAT_SYSTEM
        if ctx is None:
            decision = request_decision(system, prompt)
        else:
            decision = request_with_tools(system, prompt, ctx, on_round)[0]
    except SetupError as e:
        return None, None, str(e)  # already the one plain-words sentence; don't re-wrap it
    except (ValueError, RuntimeError, subprocess.TimeoutExpired) as e:
        provider = _config_provider()
        note_provider(False, _error_kind(e, provider), provider)
        return None, None, f"couldn't get a reply ({e})."
    note_provider(True)
    if not isinstance(decision, dict):
        return None, None, f"got a {type(decision).__name__} instead of an answer. Ask again?"
    reply = _cap_reply(str(decision.get("reply", ""))) or "(no reply text)"
    return reply, decision, None


_CHAT_CID = None  # the campaign the last chat() call established (None = none yet this call)


def lookup_ctx(rules, state, ups, journal=(), cid=None, prefs=None):
    """The lookups' snapshot: the prompt's own rules, state and offers. Offers drop slots already
    ordered this turn (as the prompt does), and skills off means no skill options, so a lookup
    can never offer what the summary would not."""
    busy = slots_ordered_this_turn(cid, state.get("turn")) if cid else {}
    offers = [u for u in ups if (u["region"], u["slot_idx"]) not in busy]
    levels = (rules.get("buildings") or {}).get("levels") or {}
    skills_on = permissions(prefs)["allowed"]["skills"] if prefs else True
    return lookups.Ctx(rules, state, offers, journal, {
        "region_name": lambda k: _region_name(rules, k),
        "province_name": lambda k: _province_name(rules, k),
        "faction_name": lambda k: _faction_name(state, k),
        "edict_name": lambda k: _edict_name(rules, k),
        "stance_name": _stance_name,
        "skill_names": SKILL_NAMES,
        "skill_label": lambda k, lvl: _skill_label(k, lvl) + _rank_tag(rules, k),
        "legal_skills": (lambda c: legal_skills(rules, c, state)) if skills_on else (lambda c: []),
        "fx_text": lambda k: _fx_str({**(levels.get(k) or {}), "building": k}),
    })


def _with_prefetch(prompt, ctx, message):
    """Prefetch never costs the reply: any failure is logged and the prompt goes out as is."""
    try:
        block, tuples, done = lookups.prefetch(ctx, message)
    except Exception as e:
        print(f"  (prefetch skipped: {type(e).__name__}: {e})")
        return prompt, [], []
    return prompt + block, tuples, [label for _n, label in done]


def _k8_fits(started, trace):
    """K8's retry is a whole model call. On the ~5 s providers it runs only when it still fits
    the budget (his 2026-11-29 ruling: skip the retry rather than pass the time); the CLI and
    Ollama paths keep the old always-retry."""
    try:
        provider = load_model_config()["provider"]
    except ValueError:
        return True
    if provider not in BUDGETED_PROVIDERS:
        return True
    elapsed = time.monotonic() - started
    est = (trace or {}).get("est", elapsed)
    return elapsed + est <= lookups.BUDGET_S


def _tech_name(rules, key):
    t = (((rules or {}).get("mechanics") or {}).get("technologies") or {}).get(key) or {}
    return t.get("name") or key


def control_block(rules, state, cmds, dropped, results, looked=(), needs_yes=(), reply="", intent=None, prefs=None,
                  held=(), unconfirmed=()):
    """Contract v1 (docs/plans/2026-11-29-chat-harness.md section 6): the @@turn line, one
    @@ledger line per order, refusal and lookup, and the "> Reply:" line or None. Every
    fragment goes through lookups.ascii_line (one line, ASCII, no "|", no leading @@ or >)."""
    a = lookups.ascii_line
    ledger, done, waiting, asks_yes = [], 0, 0, False
    for c in cmds:
        st, why = results.get(c.get("id"), (None, ""))
        why = why or ""
        label = a(_cmd_label(rules, state, c) + (" (cheat)" if c.get("kind") in CHEAT_KINDS else ""))
        if st in ("ok", "already"):
            done += 1
            kind = "LEARNED" if c.get("kind") == "skill" else "DONE"  # 11-30 page words: Learned for a skill point
            ledger.append(f"@@ledger {kind} {label}" + (" | already so" if st == "already" else ""))
        elif st == "refused" and why.startswith("needs_confirm"):
            asks_yes = True
            ledger.append(f"@@ledger NEEDS {label} | replaces the current research")
        elif st == "refused":
            ledger.append(f"@@ledger REFUSED {label} | {a(_refusal_words(why), 80)}")
        else:
            waiting += 1
            ledger.append(f"@@ledger WAITING {label} | sent, not confirmed yet")
    for label in held:  # dial step 2: held for his yes, nothing sent
        asks_yes = True
        ledger.append(f"@@ledger NEEDS {a(label)} | waiting for your yes")
    for d in dropped:
        ledger.append(f"@@ledger REFUSED {a(d.get('label', 'an order'))} | not sent: {a(d.get('reason', ''), 80)}")
    # an order from an earlier message the game never confirmed, shown once (take_untold). The
    # installed panel knows DONE REFUSED WAITING NEEDS LEARNED LOOKUP and no word for it, so
    # REFUSED (red), never a new kind it cannot draw (contract 2026-11-30 gap 7).
    for label in unconfirmed:
        ledger.append(f"@@ledger REFUSED {a(label)} | not confirmed by the game")
    if not any(c.get("kind") == "research" for c in cmds):  # a yes still owed from an earlier message
        for r in needs_yes:
            m = _NEEDS_YES_RE.match(r)
            asks_yes = True
            ledger.append(f"@@ledger NEEDS {a('Research ' + _tech_name(rules, m.group(1)) if m else r.split(' (')[0])}"
                          " | replaces the current research")
    ledger += [f"@@ledger LOOKUP {a(x)}" for x in looked if a(x)]
    # 11-30 in-game match (docs/plans/2026-11-30-ingame-chat-match.md, Control lines): title like the
    # page's band, then budget, Before End Turn and crest lines the 11-30 mod draws (older mods drop them).
    faction = a(_faction_name(state, state.get("faction", "")), 30) or "Campaign"
    war = (state.get("diplomacy") or {}).get("at_war_with") if isinstance(state.get("diplomacy"), dict) else None
    war = [a(_faction_name(state, k), 24) for k in war] if isinstance(war, list) else []
    war_txt = ("At war with " + war[0] + (f" and {len(war) - 1} more" if len(war) > 1 else "")) if war else "At peace"
    head = f"@@turn {faction} | Turn {state.get('turn', '?')} | {war_txt}"[:80]
    extra = []
    def _int(v):
        return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None
    treasury, net = _int(state.get("treasury")), _int(state.get("net_income"))
    if treasury is not None:
        floor = effective_floor(state, prefs or {})
        parts = [f"spendable={max(0, treasury - floor)}", f"treasury={treasury}", f"reserve={floor}"]
        if net is not None:
            parts.append(f"net={net}")
        extra.append("@@budget " + " ".join(parts))
    def _st(c):  # fail closed: only the game's ok/already is done; unconfirmed is still in flight
        st = results.get(c.get("id"), (None, ""))[0]
        if st in ("ok", "already"):
            return "done"
        if st == "refused":
            return "refused"
        return "pending"  # unconfirmed, no answer yet, or a status this code does not know
    orders = [{"kind": c.get("kind"), "region": c.get("region"), "slot_idx": c.get("slot_idx"), "cqi": c.get("cqi"),
               "status": _st(c)} for c in cmds]
    try:
        for n in needs(state, orders, rules)[:3]:
            line = a(f"{n.get('who', '')} {n.get('text', '')}".strip(), 31)
            if line:
                extra.append(f"@@need {line}")
    except Exception as e:  # a needs bug must never cost the reply
        print(f"  needs for the chat panel failed: {e}")
    if state.get("faction"):
        extra.append(f"@@crest {webui.crest_index(state.get('faction'))}")
    reply_line = "> Reply: [Yes] [No]" if asks_yes else None
    if reply_line is None and str(intent).lower() != "request":
        # the one obvious quick reply: an offer of exactly two numbered options
        nums = re.findall(r"(?<!\S)([1-9])\)\s", re.sub(r"\([^()]*\)", "", reply or ""))
        if nums == ["1", "2"]:
            reply_line = "> Reply: [1] [2]"
    return [head] + extra + ledger, reply_line


def with_control(transcript, block, reply_line=None):
    """Control lines on top, the transcript (any line that could pass for a control line
    indented), then the Reply line last. Never stored: history keeps the plain exchange."""
    body = [(" " + ln) if ln.startswith(("@@", "> Reply:")) else ln for ln in transcript.split("\n")]
    return "\n".join(list(block) + body + ([reply_line] if reply_line else []))


def _cmd_label(rules, state, c):
    """Display label for a validated command: "Route Marcher for Tyrion", "Plaza in Lothern"."""
    if c["kind"] == "skill":
        chars = {x.get("cqi"): x for x in (state.get("characters") or []) if isinstance(x, dict)}
        return _skill_cmd_label(chars, c)
    if c["kind"] in ACTION_CHUNKS:
        return _action_label(rules, state, c)
    return _dropped_building_label(rules, c)


REFUSAL_WORDS = {
    "mp": "Alfred does not act in multiplayer", "not_your_turn": "it is not your turn",
    "no_object": "the game could not find it", "no_province_manager": "the game could not find that province",
    "researched": "already researched", "cannot_research": "the game will not allow that research now",
    "cannot_activate": "that army cannot take that stance now", "button_missing": "the stance button was not found",
    "button_inactive": "the stance button is greyed out", "selection_unconfirmed": "the army could not be selected",
    "select_failed": "the army could not be selected", "toggle_failed": "the game rejected the click",
    "start_failed": "the game rejected the click", "click_failed": "the game rejected the click",
    "unreadable": "the game's current setting could not be read",
    "cheat_failed": "the game rejected the cheat", "not_constructing": "nothing is building in that slot now",
    "gone": "that faction is already gone", "other_culture": "that faction is not of your culture",
    "turn_moved": "The turn had moved on",
}


def _selected(result):
    """True when a stance chunk got past Select(false): ok, unconfirmed, or a refusal raised
    after it (the codes below). Refusals before it (mp, turn, no army, cannot_activate) and a
    still-waiting order never claim his selection moved."""
    st, why = result
    return st in ("ok", "unconfirmed") or (st == "refused" and (why or "").split(" ", 1)[0] in (
        "selection_unconfirmed", "button_missing", "button_inactive", "click_failed"))


def _refusal_words(why):
    """Plain words for a chunk's refusal code ("cannot_activate False" -> words); free-text
    reasons (the build and skill chunks) pass through."""
    code = (why or "").split(" ", 1)[0]
    return REFUSAL_WORDS.get(code) or why or "the game said no"


def _outcome_line(cmds, dropped, rules, state, results=None):
    """The one Python-authored sentence in a chat reply: what really went to the game and what
    did not, and why (alfred-20261022-softcut-overrides item 3). Built from the validated
    commands and the drop list only, so it cannot claim anything that was not sent. Never the
    "Order sent this turn. Issued: building X at Y slot N" shape (alfred-20261016-fix-live-bugs)."""
    out, results = [], results or {}
    groups = {"ok": [], "cheat": [], "already": [], "confirm": [], "refused": [], "unconfirmed": [], None: []}
    for c in cmds:
        st, why = results.get(c.get("id"), (None, ""))
        st = st if st in groups else None
        label = _cmd_label(rules, state, c)
        if c.get("kind") in CHEAT_KINDS and st != "ok":
            label += " (cheat)"
        if st == "ok" and c.get("kind") in CHEAT_KINDS:
            groups["cheat"].append(label)
        elif st == "refused" and why.startswith("needs_confirm"):
            groups["confirm"].append(f"{label} (it would replace the current research, "
                                     f"{why.partition('current=')[2].strip() or 'unknown'})")
        elif st == "refused":
            groups[st].append(f"{label} ({_refusal_words(why)})")
        else:
            groups[st].append(label)
    # plan 2026-11-29 item 1: say what the GAME said, never "sent" for a refused order
    for st, head in (("ok", "Done in the game: "), ("cheat", "Done in the game (cheat): "),
                     ("already", "Already so in the game: "),
                     ("confirm", "Needs your yes: "), ("refused", "The game refused it: "),
                     ("unconfirmed", "Sent, not confirmed yet: "),
                     (None, "Sent, waiting for the game: ")):
        if groups[st]:
            out.append(head + "; ".join(groups[st]) + ".")
    if any(c.get("kind") == "stance" and _selected(results.get(c.get("id"), (None, "")))
           for c in cmds):  # catalogue rule 3: say the click route moved his selection
        out.append("To press the stance button I selected that army, so your selection moved.")
    if dropped:
        out.append("Not sent: " + "; ".join(f"{d['label']} ({d['reason']})" for d in dropped) + ".")
    # alfred-20261022-always-outcome: every reply says what reached the game, even nothing.
    return " ".join(out) or "Nothing sent to the game."


def apply_model_prefs(cid, got, prefs):
    """The model's structured "prefs" field, clamped in code: the floor never below
    RESERVE_FLOOR_MIN, stance only from STANCES, capabilities through clamp_caps. Anything
    else is ignored. Returns (prefs, note); the note states plainly what changed."""
    if not isinstance(got, dict):
        return prefs, ""
    new, said = dict(prefs), []
    rf = got.get("reserve_floor")
    if (isinstance(rf, (int, float)) and not isinstance(rf, bool)
            and max(int(rf), RESERVE_FLOOR_MIN) != prefs.get("reserve_floor")):
        new["reserve_floor"] = max(int(rf), RESERVE_FLOOR_MIN)
        said.append(f"reserve floor {new['reserve_floor']}")
    # 11-30 rerun: asked for 500, the model said "setting it to 500" and the clamp stayed silent.
    floor_note = (f" The reserve floor cannot go below {RESERVE_FLOOR_MIN}, so it is {new['reserve_floor']}."
                  if isinstance(rf, (int, float)) and not isinstance(rf, bool) and int(rf) < RESERVE_FLOOR_MIN else "")
    if got.get("stance") in STANCES and got["stance"] != prefs.get("stance"):
        new["stance"] = got["stance"]
        said.append(f"stance {got['stance']}")
    caps = got.get("capabilities")
    if isinstance(caps, dict):
        cur = clamp_caps(new.get("capabilities"))
        for k in CAPABILITIES:
            if k in COMING_ORDERS:  # 11-30 paid test: "turn diplomacy on" saved it and promised treaty orders
                continue
            if isinstance(caps.get(k), bool) and caps[k] != cur[k]:
                cur[k] = caps[k]
                said.append(f"{k} {'on' if caps[k] else 'off'}")
        new["capabilities"] = cur
    # 11-30: the dial and the diplomacy orders by chat too; cheats never (the page, with his confirm)
    a = got.get("autonomy")
    if isinstance(a, int) and not isinstance(a, bool) and 1 <= a <= 5 and a != clamp_autonomy(prefs.get("autonomy")):
        new["autonomy"] = a
        said.append(f"autonomy {a} ({AUTONOMY_STEPS[a]})")
    dip = got.get("diplomacy_orders")
    if isinstance(dip, dict) and "diplomacy" not in COMING_ORDERS:
        cur = clamp_diplomacy(new.get("diplomacy_orders"))
        for k in DIPLOMACY_ORDERS:
            if isinstance(dip.get(k), bool) and dip[k] != cur[k]:
                cur[k] = dip[k]
                said.append(f"diplomacy {k} {'on' if dip[k] else 'off'}")
        new["diplomacy_orders"] = cur
    if not said:
        return prefs, floor_note.strip()
    save_prefs(cid, new)
    return new, "Settings: " + ", ".join(said) + "." + floor_note


def _spendable(state, floor):
    """Gold above the reserve floor, computed in code so the model never does the sum
    (11-28 live: 5727 against 1500 refused as 'keep safely above the floor')."""
    try:
        return max(0, int(state.get("treasury", 0)) - int(floor))
    except (TypeError, ValueError):
        return 0


NEEDS_YES = "(needs your yes:"
_NEEDS_YES_RE = re.compile(r"^research (\S+) \(needs your yes:")


def _fail_note(rules, state, c, why):
    return _note_from(_cmd_label(rules, state, c), why)


def _note_from(label, why):
    """The note mark_failed keeps on a refused entry (named in the next prompt), for the
    in-wait and the late (reconcile_late) path alike. A needs_confirm research is not a
    refusal: it is held for his yes, in its own wording."""
    why = why or ""
    if why.startswith("needs_confirm"):
        return (f"{label} {NEEDS_YES} it would replace the current research "
                f"{why.partition('current=')[2].strip() or 'unknown'})")
    return f"{label} ({_refusal_words(why)})"


def _clear_needs_yes(cid, techs):
    """His yes is single-use: once a research runs (ok or already), drop the fail note of its
    earlier needs-yes entries, so they stop feeding `confirmable` and the waiting line."""
    if cid is None or not techs:
        return
    stamp = f"campaign = {lua_quote(cid)}"
    keep, changed = [], False
    for _tok, raw in _read_existing_commands():
        m = _FAIL_NOTE_RE.search(raw)
        if m and stamp in raw and any(_unquote(m.group(1)).startswith(f"research {t} {NEEDS_YES}")
                                      for t in techs):
            raw = raw.replace(", fail = " + m.group(1), "")
            changed = True
        keep.append(raw)
    if changed:
        _emit_commands(keep)


# ---------------------------------------------------------------- dial step 2: held orders
# "You confirm" (11-30 contract item 3): every order the model proposes is held here, shown as
# a Yes/No quick reply, and runs only on his yes in the next message, through the same
# validate path. One hold per campaign; a new message that is not a yes drops it; a new turn
# expires it. Generalises the research needs-yes (that one is the game asking; this is him).
def _beside_prefs(name):
    """Daemon state files live beside PREFS, resolved at call time, so a test that points PREFS
    at a temp dir never reads or writes his live files."""
    return os.path.join(os.path.dirname(PREFS), name)


YES_WORDS = {"yes", "y", "yes please", "yep", "yeah", "do it", "go ahead", "ok", "okay", "sure", "confirm"}
NO_WORDS = {"no", "n", "nope", "no thanks", "cancel", "dont", "don't"}


def _plain_answer(message):
    return " ".join(re.sub(r"[^a-z' ]", " ", (message or "").lower()).split())


def load_held(cid, turn):
    """The held orders for this campaign and turn, or None (none, or a past turn's: expired)."""
    got = _read_object(_beside_prefs("held_orders.json")).get(cid) if cid else None
    if isinstance(got, dict) and got.get("turn") == turn and isinstance(got.get("decision"), dict):
        return got
    return None


def save_held(cid, turn, decision, labels):
    if cid is None:
        return
    try:
        _save_campaign_blob(_beside_prefs("held_orders.json"), cid, {"turn": turn, "decision": decision, "labels": labels}
                            if decision else None)
    except Exception as e:
        print(f"  (held orders not saved: {e})")


def _as_decision(cmds):
    """Validated commands back into the model's answer shape, so a yes re-runs validate()."""
    out = {"intent": "request", "skills": [], "buildings": [], "actions": []}
    for c in cmds:
        k = c.get("kind")
        if k == "skill":
            out["skills"].append({"cqi": c["cqi"], "skill": c["skill"], "why": c.get("why", "")})
        elif k == "building":
            out["buildings"].append({"region": c["region"], "slot_idx": c["slot_idx"],
                                     "building": c["building"], "why": c.get("why", "")})
        elif k == "tax":
            out["actions"].append({"action": "set_tax_exempt", "region": c["region"], "exempt": c["exempt"],
                                   "why": c.get("why", "")})
        elif k == "research":
            out["actions"].append({"action": "start_research", "tech": c["tech"], "confirm": False,
                                   "why": c.get("why", "")})
        elif k == "stance":
            out["actions"].append({"action": "set_army_stance", "army": c["army"], "stance": c["stance"],
                                   "why": c.get("why", "")})
        elif k in CHEAT_KINDS:
            name = next(a for a, kk in CHEAT_KIND.items() if kk == k)
            out["actions"].append({"action": name, "why": c.get("why", ""),
                                   **{f: c[f] for f in ("amount", "region", "slot_idx", "faction") if f in c}})
    return out


def _send_orders(rules, state, cid, turn, cmds, dropped):
    """Write validated commands, wait for the game's verdict, keep the notes, journal them.
    One path for chat and the turn sweep. -> results {id: (status, why)}."""
    results = {}
    if cmds:  # don't clobber a sweep's not-yet-executed commands with an empty write
        offset = _log_size()  # before the write: only lines after it can be about these orders
        write_commands(skill_cmds_as_exec(cmds), cid, turn)
        # plan 2026-11-29 item 1: the outcome line reports what the game said, not what was written
        results = wait_for_results(offset, [c["id"] for c in cmds])
        notes = {c["id"]: _fail_note(rules, state, c, results[c["id"]][1])
                 for c in cmds if results.get(c["id"], ("",))[0] == "refused"}
        if notes:
            mark_failed(notes)
        _clear_needs_yes(cid, [c["tech"] for c in cmds if c.get("kind") == "research"
                               and results.get(c["id"], ("",))[0] in ("ok", "already")])
        waiting = {c["id"]: (_cmd_label(rules, state, c),
                             (c["region"], c["slot_idx"]) if c.get("kind") == "building" else None)
                   for c in cmds if results.get(c["id"], (None,))[0] in ("unconfirmed", None)}
        if waiting:
            mark_pending(waiting)
        if any(c.get("kind") in CHEAT_KINDS for c in cmds):
            drop_spent_cheats()
    # journalled on every path, so his page shows chat and automatic orders alike; an order
    # the game refused was never issued.
    journal_record(cid, state, [c for c in cmds if results.get(c["id"], ("",))[0] != "refused"],
                   order_rows(rules, state, cmds, results, dropped))
    if cid is not None and any(c.get("kind") == "research" for c in cmds):
        rows = load_journal(cid)
        if _drop_answered_needs_yes(rows):
            save_journal(cid, rows)
    return results


def _dedupe_sent(rules, state, cid, turn, cmds, dropped):
    """K3: DEDUPE against what THIS campaign+turn already sent (seven copies of one building
    once landed in one turn). Actions are idempotent in the chunk, so they skip this."""
    if not cmds:
        return cmds
    dup_keys = _already_sent(cid, turn, cmds)
    for c in cmds:
        if _cmd_key(c) in dup_keys:
            print(f"  DROP {c['kind']} (already sent this turn): {c.get('skill') or c.get('building')}")
            dropped.append({"kind": c["kind"], "label": _cmd_label(rules, state, c),
                            "reason": "order already sent this turn"})
    return [c for c in cmds if _cmd_key(c) not in dup_keys]


def _intent_gate(decision):
    """Orders and settings only when the model read the message as a request. A missing or
    unknown label counts as not a request: no order goes out on a guess."""
    if str(decision.get("intent", "")).strip().lower() == "request":  # Claude may recase enums
        return decision
    if decision.get("skills") or decision.get("buildings") or decision.get("prefs") or decision.get("actions"):
        print(f"intent gate: {decision.get('intent')!r}, orders and settings dropped")
    return {**decision, "skills": [], "buildings": [], "actions": [], "prefs": None}


def chat(rules, message, token=None):
    """The model decides (alfred-20261022-model-decides): it sees every legal option as a fact
    and answers with a reply plus any orders. Python only checks orders are real and legal
    (validate), writes them, and appends the true outcome."""
    global _CHAT_CID
    print(f"chat: {message!r}")
    _CHAT_CID = None
    # B5: state FIRST. History is keyed by campaign and the campaign id only exists in the
    # state dump, so loading history before the dump could only ever load the wrong thing.
    state = trigger_and_wait_for_state(rules)
    cid = campaign_id(state)
    _CHAT_CID = cid
    if cid is None:
        print("  (no campaign id in the state dump — pre-B5 pack; memory is OFF this turn)")
    # Audit #2: the message was typed in the campaign named by the token. If the game now
    # shows another one, do not act on it or remember it.
    history = load_history(cid, state.get("turn") if isinstance(state, dict) else None)
    sent_from = token_campaign(token)
    if cid is not None and sent_from is not None and sent_from != cid:
        print("  chat refused: typed in another campaign")
        return render_transcript(history + [{
            "you": message,
            "alfred": "That message was sent from a different campaign; send it again here."}])
    if state is None:
        return record_turn(cid, history, message,
                           "couldn't reach the campaign — is the game running?")
    turn = state.get("turn")
    if message.strip() == PROBE_CMD:  # Probe 0: read-only chunk, no model call
        write_commands(skill_cmds_as_exec([probe_order(state)]), cid, turn)
        return record_turn(cid, history, message, "Probe sent; results go to the log.", turn)
    panel = " ".join(message.lower().split())
    if panel in (f"{PROBE_CMD} {k}" for k in UI_PROBES):  # panel probes: read-only, no model call
        kind = panel.split()[1]
        write_commands(skill_cmds_as_exec([ui_probe_order(kind)]), cid, turn)
        return record_turn(cid, history, message, f"{UI_PROBES[kind]['why'].capitalize()} sent; results go "
                           "to the log. If the panel was closed, the log says so in one line.", turn)
    prefs, mct_note = apply_dumped_settings(cid, state, load_prefs(cid))
    perms = permissions(prefs)
    journal = load_journal(cid)
    held = load_held(cid, turn)
    from_yes = False
    if held is not None:
        save_held(cid, turn, None, None)  # single use: a yes runs it, anything else drops it
        answer = _plain_answer(message)
        from_yes = answer in YES_WORDS
        close_held_rows(cid, "no" if answer in NO_WORDS else "yes" if from_yes else "other")
        if answer in NO_WORDS:
            return record_turn(cid, history, message, "Fine. Nothing sent to the game.", turn)
    prompt, ups = build_chat_prompt(rules, state, message, history, journal, prefs)
    confirmed, unconfirmed = [], []
    try:  # also run by the main loop on each fresh dump; same thread. Never costs the reply.
        settle_orders(cid, state)
        confirmed, unconfirmed = untold(cid, state)
    except Exception as e:
        print(f"  (order settle failed: {type(e).__name__}: {e})")
    drop_spent_cheats()
    if confirmed:  # an order the last reply could not confirm has since landed
        prompt += "\nConfirmed in the game since the last message: " + "; ".join(confirmed) + "."
    if unconfirmed:  # never counted as done: the model must not say they happened
        prompt += ("\nNot confirmed by the game (do not say these happened, and do not guess from another build in progress): " + "; ".join(unconfirmed) + ".")
    refused = refused_this_turn(cid, turn)
    needs_yes = [r for r in refused if NEEDS_YES in r]
    refused = [r for r in refused if NEEDS_YES not in r]
    if refused:  # plan 2026-11-29 item 2: the model must not re-pick what the game just refused
        prompt += "\nRefused by the game this turn: " + "; ".join(refused) + "."
    if needs_yes:  # start_research held for his yes; only these techs may carry confirm=true
        prompt += ("\nWaiting for his yes this turn: " + "; ".join(needs_yes) + ". If he now says "
                   "yes, send that same start_research with confirm true; otherwise never set confirm.")
    confirmable = {m.group(1) for r in needs_yes for m in [_NEEDS_YES_RE.match(r)] if m}
    global _LAST_TRACE
    _LAST_TRACE = None
    started = time.monotonic()
    looked = []
    if from_yes:
        # his yes to held orders: no model call; the held orders go through validate below
        reply, decision, trace = "As you said.", held["decision"], None
    else:
        # Hybrid tool use: prefetch inlines the lookups the message plainly needs; the model may
        # call more (request_with_tools). Lookup tuples join `ups` before K8 and validate().
        ctx = None
        extra = []
        try:
            ctx = lookup_ctx(rules, state, ups, journal, cid, prefs)
            prompt, extra, looked = _with_prefetch(prompt, ctx, message)
        except Exception as e:
            print(f"  (lookups unavailable: {type(e).__name__}: {e})")
        interims = [0]

        def _interim(labels):
            """Contract v1 live status: "<token>~N" with an @@status line, while a lookup round
            runs. Never stored; skipped with no token (tests, eval) or no reply file."""
            if not token or not CHAT_REPLY:
                return
            interims[0] += 1
            body = render_transcript(history + [{"you": message, "alfred": ""}])
            body += "\n@@status Looking up " + lookups.ascii_line(", ".join(labels), 60) + "..."
            inplace_write(CHAT_REPLY, f"{token}~{interims[0]}\n{stamp_reply(body, cid)}\n")

        system = chat_system(perms)
        reply, decision, err = _chat_call(prompt, ctx=ctx, on_round=_interim, system=system)
        trace = _LAST_TRACE
        if err:
            return record_turn(cid, history, message, err, turn)
        if trace:
            looked += [x["label"] for x in trace["lookups"] if not x["error"]]
            extra += trace.get("tuples") or []
        ups = lookups.merge_offers(ups, extra)
        decision = _intent_gate(decision)  # before the K8 retry: a question never earns one

        # K8: ONE retry when a proposed building tuple matches no printed option, against the
        # same full list; validate() is the backstop either way.
        legal = {(u["region"], u["slot_idx"], u["building"]) for u in ups}

        def _is_legal(b):
            try:
                return (b.get("region"), b.get("slot_idx"), b.get("building")) in legal
            except TypeError:  # a list-valued field is unhashable: not a legal tuple
                return False
        proposed = _list_of_dicts(decision.get("buildings"))
        if proposed and not all(_is_legal(b) for b in proposed) and not _k8_fits(started, trace):
            print("  K8 retry skipped: it would pass the time budget; validate() drops the bad tuple")
        elif proposed and not all(_is_legal(b) for b in proposed):
            reply2, decision2, err2 = _chat_call(
                prompt + "\n\nRETRY: Copy one exact printed (region, slot, building) tuple; do not "
                "derive a region key. Return such buildings, or no buildings.", system=system)
            if not err2:
                reply, decision = reply2, decision2

    decision = _intent_gate(decision)
    # C3 (review 2026-11-30): lowering the dial by chat applies at once; raising it above 3
    # (Alfred spending on his own each turn) is held for his yes like any held order.
    got_prefs, dial_hold = decision.get("prefs"), None
    if not from_yes and isinstance(got_prefs, dict):
        a = got_prefs.get("autonomy")
        if (isinstance(a, int) and not isinstance(a, bool) and 3 < a <= 5
                and a > clamp_autonomy(prefs.get("autonomy"))):
            dial_hold = a
            got_prefs = {k: v for k, v in got_prefs.items() if k != "autonomy"}
    prefs_asked, (prefs, pref_note) = prefs, apply_model_prefs(cid, got_prefs, prefs)
    dropped = []
    # buildings and skills see this answer's settings (a raised floor binds at once, as before);
    # the dial is the one he had when he typed, so an answer cannot move it and use it at once
    cmds = validate(decision, rules, state, ups, dict(prefs, autonomy=prefs_asked.get("autonomy")),
                    dropped=dropped)
    acts = validate_actions(decision, rules, state, prefs_asked, dropped, confirmable,
                            [k for k, v in clamp_caps(prefs.get("capabilities")).items() if v])
    cmds = _dedupe_sent(rules, state, cid, turn, cmds, dropped)
    cmds += acts  # idempotent in the chunk ("already"), so no cross-message dedupe
    held_labels = []
    if not from_yes:
        # dial step 2 holds every order; a cheat is held at EVERY step (his 15:07 ruling: each
        # confirmed in chat before it runs). A research carrying a surviving confirm IS his yes
        # (to the game's needs-yes): not held again.
        step2 = permissions(prefs_asked)["hold"]
        hold = [c for c in cmds if c.get("kind") in CHEAT_KINDS
                or (step2 and not (c.get("kind") == "research" and c.get("confirm")))]
        if hold or dial_hold:
            held_labels = [_cmd_label(rules, state, c) + (" (cheat)" if c.get("kind") in CHEAT_KINDS else "")
                           for c in hold]
            held_decision = _as_decision(hold)
            if dial_hold:
                held_labels.append(f"Alfred's dial to step {dial_hold} ({AUTONOMY_STEPS[dial_hold]})")
                held_decision["prefs"] = {"autonomy": dial_hold}
            save_held(cid, turn, held_decision, held_labels)
            print(f"  HELD for his yes: {'; '.join(held_labels)}")
            cmds = [c for c in cmds if c not in hold]
    reply = _delint_keys(rules, state, reply)
    results = _send_orders(rules, state, cid, turn, cmds, dropped)
    if held_labels and not from_yes and hold:
        journal_record(cid, state, [], held_rows(rules, state, hold))  # the log shows held orders too
    held_line = ("Needs your yes: " + "; ".join(held_labels) + (". Say yes to send it." if hold else ". Say yes to set it.")
                 if held_labels else "")
    tail = " ".join(x for x in (held_line, _outcome_line(cmds, dropped, rules, state, results), pref_note,
                                mct_note) if x)
    for c in cmds:
        print(f"  CMD {c['kind']}: {c.get('skill') or c.get('building') or _cmd_label(rules, state, c)} — {c['why']}")
    print(f"chat done: {len(cmds)} commands written, elapsed={time.monotonic() - started:.1f}s from the first model call")
    transcript = record_turn(cid, history, message, (reply + "\n" + tail) if tail else reply, turn)
    block, reply_line = control_block(rules, state, cmds, dropped, results, looked, needs_yes, reply,
                                      decision.get("intent"), prefs=prefs, held=held_labels,
                                      unconfirmed=unconfirmed)
    try:
        mark_told(cid)  # after the reply that names them, so an error reply does not lose them
    except Exception as e:
        print(f"  (order log not updated: {e})")
    return with_control(transcript, block, reply_line)



def _build_mismatch_message(expected):
    # Dev checkout (no alfred.companion.json): the old actionable hint stays, since
    # whoever sees it can actually re-run the extractor. A companion build's player
    # cannot, so it gets the plain "download the newest Alfred Companion" text instead.
    if companion_manifest(ROOT) is None:
        return (f"the rulebook is for game build {expected} but the installed game "
                 f"differs — re-run tools/extract_db.py")
    return ("Warhammer III was updated and this Alfred Companion does not match it "
            "yet. Download the newest Alfred Companion.")


def _built_for_major():
    """The game's major version this companion was built for (vanilla.lock.json
    game_major_version), or None if absent/unreadable."""
    try:
        with open(os.path.join(ROOT, "vanilla.lock.json"), encoding="utf-8") as f:
            return str(json.load(f)["game_major_version"])
    except (OSError, ValueError, KeyError):
        return None


def build_verdict(expected_build, live_build, built_major, live_version):
    """owner ruling alfred-20261014-major-version-gate: same build -> ok; a different
    build on the same major game version (or an unreadable version) -> warn and run;
    a different major -> refuse."""
    if expected_build is None or expected_build == live_build:
        return "ok"
    if built_major is None or not live_version:
        return "warn"
    return "warn" if live_version.split(".")[0] == built_major else "refuse"


def build_gate(expected_build):
    """(verdict, message) for this machine's game against the rulebook's build."""
    if expected_build is None:
        return "ok", ""
    live_build = game_build_id_live()
    if expected_build == live_build:
        return "ok", ""
    built_major = _built_for_major()
    live_version = game_version(find_game_manifest())
    verdict = build_verdict(expected_build, live_build, built_major, live_version)
    if verdict == "refuse":
        return verdict, _build_mismatch_message(expected_build)
    shown = live_version or "a version Alfred could not read"
    built = f"{built_major}.x" if built_major else "an earlier version"
    return verdict, (f"Warhammer III was updated ({shown}); this Alfred Companion was built "
                     f"for {built}. Alfred still runs, but new or changed buildings and skills "
                     "may be missing or wrong until the next Alfred Companion.")


def _disarm_setup_request():
    """A3: the daemon never reads or applies aigen_setup_request.txt (key entry moved
    to the companion app). Any leftover content from an older build or a stray write is
    cleared in place at startup and never parsed; apply_setup_request stays importable
    as a plain function for Box 3."""
    try:
        cur = open(SETUP_REQUEST, encoding="utf-8", errors="replace").read() if os.path.exists(SETUP_REQUEST) else None
    except OSError:
        return
    if cur not in (None, "", "init"):
        inplace_write(SETUP_REQUEST, "init")


def _expected_build_id():
    """The rulebook's own game_build_id WITHOUT json.load()'ing the whole file (it can
    be ~16MB of nested dicts/lists) — a regex over the raw bytes instead, so the
    --companion wait loop's build-mismatch retries stay cheap. None on anything that
    is not a clean single match (unknown profile, unreadable file, missing field); the
    caller then falls through to the real load_rules(), which raises its own clear
    error for that case."""
    try:
        profile = active_profile()
    except RuntimeError:
        return None
    try:
        with open(rules_path(profile), "rb") as f:
            data = f.read()
    except OSError:
        return None
    m = re.search(rb'"game_build_id":"([^"]*)"', data)
    return m.group(1).decode() if m else None


def _startup():
    """Discover the exchange dir, load the rulebook, pre-create exchange files, and
    refuse (SetupError) on anything a player needs to fix before the loop can run.
    The build-id check runs BEFORE load_rules() on a cheap expected-value read, so a
    stale companion sitting on a patched game does not re-parse the full rulebook on
    every 30s wait-loop retry."""
    bind_exchange(discover_exchange_dir(required=True))
    write_exchange_hint(EXCHANGE)
    verdict, build_message = build_gate(_expected_build_id())
    if verdict == "refuse":
        raise SetupError(build_message)
    rules = load_rules()
    ensure_exchange_files()
    stamp_legacy_reply()
    _disarm_setup_request()
    verdict, build_message = build_gate(rules["game_build_id"])
    if verdict == "refuse":
        raise SetupError(build_message)
    if verdict == "warn":
        print(f"warning: {build_message}")
    return rules


_WEBUI_STARTED = False


def _start_webui(stop_fn):
    """Box 6: serves the local setup/status page for as long as the companion runs.
    Started once per process, before the wait loop, so the page works even while setup
    is still incomplete. Never lets a webui failure (e.g. no free port) take the
    companion down with it."""
    global _WEBUI_STARTED
    if _WEBUI_STARTED:
        return
    _WEBUI_STARTED = True
    try:
        extra = {"save_reserve_fn": save_reserve}
        # the settings page's save; passed only once the page builder's webui.start takes it
        if "save_prefs_fn" in inspect.signature(webui.start).parameters:
            extra["save_prefs_fn"] = save_prefs_from_page
        webui.start(data_dir(ROOT), save_setup, stop_fn, ready_status,
                    dashboard_snapshot, test_model, forget_api_key, **extra)
    except Exception as e:
        print(f"webui failed to start: {e}")


def _run_companion(sleep=time.sleep, wait_seconds=30, stop_fn=None):
    """A4: background mode waits, never exits. Only the double-click path (Box 3) shows
    a dialog for a SetupError; this one logs the plain message and re-checks every
    `wait_seconds` (injectable `sleep`, so a test proves the loop iterates with no
    SystemExit and no real wait) until setup passes, then runs the normal loop.
    Catches Exception, not just SetupError: with no launchd KeepAlive an uncaught error
    here is a silent death, not a restart. The message is only printed when it changes,
    so a stuck refusal does not spam the log once per 30s forever."""
    global STATUS_FILE
    STATUS_FILE = os.path.join(data_dir(ROOT), "alfred-status.json")
    _start_webui(stop_fn)
    last_message = None
    while True:
        try:
            rules = _startup()
        except SetupError as e:
            message = str(e)
        except Exception as e:
            message = f"companion startup failed ({type(e).__name__}: {e}); retrying"
        else:
            return _run_loop(rules)
        if message != last_message:
            print(message)
            last_message = message
        sleep(wait_seconds)


def main():
    if "--check-model" in sys.argv:
        ok, msg = probe_model()
        if not ok:
            sys.exit(msg)
        print("model check passed")
        return
    if "--companion" in sys.argv:
        return _run_companion()
    if "--probe-report" in sys.argv:  # after he types /probe in game: print the docs-ready summary
        i = sys.argv.index("--probe-report")
        path = sys.argv[i + 1] if len(sys.argv) > i + 1 else _mod_log()
        with open(path, encoding="utf-8", errors="replace") as f:
            print(probe_report(f.read()))
        return
    try:
        rules = _startup()
    except SetupError as e:
        sys.exit(str(e))
    return _run_loop(rules)


def _stdin_watchable(platform=None):
    """False under pythonw (sys.stdin is None), on win32 (select() there only works on
    sockets — a bare TypeError/OSError on a file/pipe/console handle, Windows companion
    blocker found 2026-09-16), or when stdin isn't a readable stream at all. The Mac/dev
    keyboard path (a real tty, or daemon.sh's `</dev/null`) is unchanged — both are
    win32-free and readable, so they still reach select()."""
    plat = platform or sys.platform
    if plat == "win32" or sys.stdin is None:
        return False
    try:
        return sys.stdin.readable()
    except (AttributeError, ValueError):
        return False


def answer_chat(rules, message, token=None):
    """One chat request -> the stamped transcript to write into CHAT_REPLY. Pure extraction
    of what _run_loop did inline, so the crash and timeout paths can be tested."""
    global _CHAT_CID
    _CHAT_CID = None
    try:
        reply = chat(rules, message, token)
    except Exception as e:
        # still go through the transcript, or a crashed turn would blank the panel's whole
        # scrollback with one error line. The campaign is the one chat() established, NEVER
        # read_state(): that file is the previous campaign's dump until a fresh one lands
        # (audit 2026-10-14 #6). None -> shown for this turn, recorded nowhere.
        reply = record_turn(_CHAT_CID, load_history(_CHAT_CID), message, f"chat failed ({e}).")
    # Stamp with the same campaign (lets the mod refuse it at the next boot of a DIFFERENT
    # campaign, alfred-20261014-stale-chat-mod-fix). A timed-out dump established none, so
    # that reply goes out UNSTAMPED rather than wearing the stale campaign's stamp (#11).
    return stamp_reply(reply, _CHAT_CID)


def settle_on_fresh_dump(last):
    """Main loop, once a tick: when the state dump's mtime moved, settle the order rows against
    it (contract 2026-11-30 gap 1). Same thread as chat; never the web thread. A torn read is
    retried next tick (the mtime is not taken as seen). -> the mtime now seen."""
    try:
        m = os.path.getmtime(STATE) if STATE and os.path.exists(STATE) else None
    except OSError:
        return last
    if m is None or m == last:
        return last
    state = read_state()
    if not isinstance(state, dict):
        return last
    try:
        settle_orders(campaign_id(state), state, m)
    except Exception as e:  # a settle bug must never cost a chat or a sweep
        print(f"order settle failed, continuing: {type(e).__name__}: {e}")
    return m


def _run_loop(rules):
    print(f"AI General daemon. Exchange: {EXCHANGE}")
    print("ENTER = admin sweep, or click 'AI Sweep' in-game. Ctrl-C quits.")
    # stale token already on disk at boot is a baseline, not a fresh request (mirrors
    # the mod's own first/baseline handling of TRIGGER in aigen.lua's poll())
    try:
        last_request = open(SWEEP_REQUEST, encoding="utf-8", errors="replace").read() if os.path.exists(SWEEP_REQUEST) else None
    except OSError:
        last_request = None
    try:
        last_chat_request = open(CHAT_REQUEST, encoding="utf-8", errors="replace").read() if os.path.exists(CHAT_REQUEST) else None
    except OSError:
        last_chat_request = None
    stdin_live = _stdin_watchable()  # False once stdin hits EOF (e.g. Ctrl-D, or
    # backgrounded with no tty) — readline() then returns "" forever and select()
    # reports it readable forever too, which would busy-loop firing real sweep() LLM
    # calls. Also False up front whenever stdin can't be select()ed at all (see above).
    last_dump = None  # first tick settles whatever dump is on disk
    while True:
        did_sweep = False
        last_dump = settle_on_fresh_dump(last_dump)
        try:
            poll_executed()  # before any chat/sweep can block the loop
            watch = [sys.stdin] if stdin_live else []
            if watch and select.select(watch, [], [], 1.0)[0]:
                if sys.stdin.readline() == "":
                    stdin_live = False
                    print("stdin closed (EOF) — keyboard sweep trigger disabled, "
                          "file-watch + Ctrl-C still live")
                else:
                    did_sweep = True
            else:
                if not watch:
                    time.sleep(1.0)  # no stdin to select on; keep the 1s poll cadence
                try:
                    cur = open(SWEEP_REQUEST, encoding="utf-8", errors="replace").read() if os.path.exists(SWEEP_REQUEST) else None
                except OSError:
                    continue  # torn read mid-write by the game; retry next tick
                if cur != last_request:
                    last_request = cur
                    print("sweep requested from in-game button")
                    did_sweep = True
                try:
                    chat_cur = (open(CHAT_REQUEST, encoding="utf-8", errors="replace").read()
                                if os.path.exists(CHAT_REQUEST) else None)
                except OSError:
                    chat_cur = None  # torn read; retry next tick (don't touch last_chat_request)
                if chat_cur is not None and chat_cur != last_chat_request:
                    parsed = parse_chat_request(chat_cur)
                    if parsed is None:
                        pass  # empty/no trailing-newline sentinel yet (mid-write or
                        # the "init" default) — leave last_chat_request as-is so a
                        # torn read doesn't get baselined as "seen"; retry next tick
                    else:
                        last_chat_request = chat_cur  # only advance the baseline on a real act
                        token, message = parsed
                        print("chat requested from in-game HUD popup")
                        reply = answer_chat(rules, message, token)
                        inplace_write(CHAT_REPLY, token + "\n" + reply + "\n")
        except KeyboardInterrupt:
            print("bye")
            return
        except Exception:
            # one bad iteration (a decode error, a torn file) must not end the companion
            print("loop iteration failed, continuing:\n" + traceback.format_exc())
            try:
                time.sleep(1.0)  # normal poll interval: no hot crash loop
            except KeyboardInterrupt:
                print("bye")
                return
            continue
        if not did_sweep:
            continue
        try:
            sweep(rules)
        except Exception as e:
            print(f"sweep failed, skipping (manual play unaffected): {e}")


def game_build_id_live():
    return game_build_id(find_game_manifest())


if __name__ == "__main__":
    main()

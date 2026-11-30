"""Local web UI: the Alfred campaign browser, campaign home, campaign settings and app settings,
served by the companion on 127.0.0.1. stdlib only (http.server), one codebase for Mac and Windows,
works offline and with scripts off. Design: docs/plans/2026-11-30-settings-browser-mockup.html;
contract with the daemon: docs/plans/2026-11-30-settings-build-contract.md; rules:
docs/plans/2026-11-30-ui-build-plan.md.

Security: bound to 127.0.0.1 only; every POST needs the token (written 0600 next to the
other daemon data) as a hidden form field, and a Host header of 127.0.0.1/localhost;
that pair is the CSRF + DNS-rebinding guard. The API key never gets echoed back into the
page and is never printed/logged here; it only ever appears in the POST body and the
0600 credential file that apply_setup_request() writes.
"""
import hashlib
import html
import http.server
import json
import os
import secrets
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

INFO_FILE = "webui.json"
PROVIDERS = [("gemini", "Gemini"), ("anthropic", "Claude"), ("ollama", "Ollama")]
PROVIDER_NAMES = dict(PROVIDERS)
DEFAULT_MODELS = {"gemini": "gemini-3.5-flash-lite", "anthropic": "claude-sonnet-5-5", "ollama": "qwen3.5:4b"}
# Claude picker (his word 2026-11-30 00:47). Sonnet is the default: same or better than Opus on the
# 11-29 tests at about half the cost. No effort above high: it tested slower for no gain.
CLAUDE_MODELS = [("claude-haiku-5-5", "Haiku 5.5"), ("claude-sonnet-5-5", "Sonnet 5.5"),
                 ("claude-opus-5-5", "Opus 5.5"), ("claude-fable-5-2", "Fable 5.2")]
CLAUDE_EFFORTS = [("low", "Quick"), ("medium", "Normal"), ("high", "Careful")]
# Chip words and cost per message at Quick thinking time (the 11-29/30 paid test runs).
CLAUDE_NOTES = {"claude-haiku-5-5": ("Haiku", "0.1¢"), "claude-sonnet-5-5": ("Sonnet", "2 to 4¢ · best value"),
                "claude-opus-5-5": ("Opus", "4 to 5¢"), "claude-fable-5-2": ("Fable", "9¢ · best advice")}
EFFORT_NOTES = {"low": "cheapest", "medium": "", "high": "costs more"}
TILE_NOTES = {"gemini": "Free, can be slow", "anthropic": "Paid, best answers", "ollama": "Runs on this computer"}
TILE_ICONS = {"gemini": "cloud", "anthropic": "quill", "ollama": "pc"}  # neutral line icons, no company logos
GEMINI_KEY_URL = "https://aistudio.google.com/"  # confirm before release
CLAUDE_KEY_URL = "https://console.anthropic.com/"  # confirm before release
RELEASES_URL = "https://github.com/Shivansh2703/alfred-companion/releases/latest"  # = src/lua/aigen_companion.lua
MIN_RESERVE = 1500  # = aigen.RESERVE_FLOOR_MIN (webui never imports aigen)
# Per-campaign order types (contract: caps names), shown with their full names everywhere.
CAP_ROWS = [("buildings", "Buildings", "build"), ("skills", "Skill points", "skill"),
            ("taxes", "Tax exemption", "tax"), ("research", "Research", "book"),
            ("stances", "Army stance", "banner"), ("diplomacy", "Diplomacy", "treaty")]
CAP_KEYS = [k for k, _, _ in CAP_ROWS]
DIPLO_ROWS = [("peace", "Peace treaty"), ("trade", "Trade agreement"), ("nap", "Non-aggression pact"),
              ("alliance", "Alliance"), ("war", "Declare war")]
DIPLO_KEYS = [k for k, _ in DIPLO_ROWS]
STEPS = [(1, "Advice only", "Never sends orders."),
         (2, "You confirm", "Offers each order as Yes and No buttons. Nothing runs until you click."),
         (3, "When asked", "Sends orders when you ask."),
         (4, "A little each turn", "Each turn, spends up to a quarter of the gold above your reserve."),
         (5, "Full each turn", "Each turn, spends down to your reserve.")]
NO_ORDERS = "No orders allowed, so Alfred only advises."
STANCES = [("balanced", "Balanced", "sliders"), ("economy", "Economy", "coin"), ("military", "Military", "sword"),
           ("hold", "Save gold", "chest")]
TEST_LINES = {"key": "That key didn't work. Check you copied all of it, then test again.",
              "busy": "{p} is busy right now. Try again in a minute.",
              "net": "Couldn't reach {p}. Check your internet, then try again.",
              "ollama": "Ollama isn't running. Open the Ollama app, then Test Ollama again.",
              "empty": "Paste your key first."}
FORGET_CONFIRM = "Forget the saved {p} key? Alfred stops answering until you paste a new one."
STOP_CONFIRM = "Stop Alfred? The in-game chat stops answering until you open the Alfred app again."
CHEATS_CONFIRM = ("Turn on cheats for {name}? Alfred can then give free gold, finish builds at once, force peace and "
                  "force confederation. He still asks in chat each time.")
UNKNOWN_CAMPAIGN = "That campaign isn't known to Alfred. Load it in the game first."
PAST_SHOWN = 12
PREFS_FIELDS = ("c", "reserve_floor", "stance", "autonomy", "caps_present", "diplo_present", "cheats")
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def info_path(data_dir_path):
    return os.path.join(data_dir_path, INFO_FILE)


def read_info(data_dir_path):
    try:
        with open(info_path(data_dir_path), encoding="utf-8", errors="replace") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or "port" not in data or "token" not in data:
        return None
    return data


def live_info(data_dir_path, timeout=1):
    """Return the recorded server only when it answers Alfred's health endpoint."""
    info = read_info(data_dir_path)
    if not info:
        return None
    try:
        with urllib.request.urlopen(url_for(info["port"], path="/health"), timeout=timeout) as response:
            if response.read() != b"alfred\n":
                return None
    except (OSError, ValueError, urllib.error.URLError):
        return None
    return info


def _write_info(data_dir_path, port, token):
    os.makedirs(data_dir_path, exist_ok=True)
    path = info_path(data_dir_path)
    tmp = path + ".tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump({"port": port, "token": token}, f)
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)
    return path


def _host_ok(host_header):
    host = (host_header or "").split(":")[0]
    return host in ("127.0.0.1", "localhost")


# ------------------------------------------------------------------------- page pieces
# From the confirmed mockup (docs/plans/2026-11-30-settings-browser-mockup.html), less its scaffolding
# (state switcher, intro, notes) and its web font. Rules that need :has() only decorate: every state
# they show is also rendered by the server, so older browsers still get a working page.
CSS = """:root { --bg:#f4f1ea; --panel:#fffdf8; --ink:#25231f; --muted:#6c675d; --line:#ddd6ca; --accent:#27604b;
  --soft:#e9f1ec; --warn:#9b3a2d; --warnsoft:#f6e6e2; --gold:#a8812b; --goldsoft:#f3ead3; --frame:#e8e3d8;
  --hero1:#1b2c47; --hero2:#2a4a7a; --heroink:#f6f1e4;
  --gules:#8a2b22; --azure:#2a4a7a; --vert:#2f6a4a; --purpure:#5a3a6a; --or:#c9a24a; --argent:#efe9dc; --sable:#2b2a27;
  --goldink:#7a5c1a; --field:#8e8678;
  --display:"Cinzel", Georgia, "Times New Roman", serif; --body:-apple-system, system-ui, "Segoe UI", sans-serif; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { --bg:#171815; --panel:#26271f; --ink:#f3efe6;
  --muted:#aaa59a; --line:#3f3f38; --accent:#8ec9ab; --soft:#2b3a31; --warn:#f0a092; --warnsoft:#3d2823; --gold:#d9b260;
  --goldsoft:#3b3423; --frame:#0e0f0d; --heroink:#f3efe6; --goldink:#d9b260; --field:#807d72; color-scheme:dark } }
:root[data-theme="dark"] { --bg:#171815; --panel:#26271f; --ink:#f3efe6; --muted:#aaa59a; --line:#3f3f38;
  --accent:#8ec9ab; --soft:#2b3a31; --warn:#f0a092; --warnsoft:#3d2823; --gold:#d9b260; --goldsoft:#3b3423; --frame:#0e0f0d;
  --heroink:#f3efe6; --goldink:#d9b260; --field:#807d72; color-scheme:dark }
* { box-sizing:border-box }
body { background:var(--frame); color:var(--ink); font:14px/1.5 var(--body); margin:0;
  padding-left:max(16px, env(safe-area-inset-left, 0px)); padding-right:max(16px, env(safe-area-inset-right, 0px)); padding-block:24px 48px }
h1,h2,h3,h4,p { margin:0 } ul,ol { margin:0; padding:0; list-style:none }
svg { display:block } [hidden] { display:none !important }
a { color:inherit }
:focus-visible { outline:2px solid var(--accent); outline-offset:2px }
.sr-only { position:absolute; width:1px; height:1px; padding:0; margin:-1px; overflow:hidden; clip:rect(0 0 0 0); white-space:nowrap; border:0 }
fieldset { border:0; margin:0; padding:0; min-width:0 } legend { padding:0 }
.wrap { max-width:900px; margin:0 auto; display:grid; gap:16px }
.muted { color:var(--muted); font-size:12px } .none { color:var(--muted) }
.ico { width:16px; height:16px; fill:none; stroke:currentColor; stroke-width:1.5; stroke-linecap:round; stroke-linejoin:round; flex:none }
.ico.l { width:20px; height:20px } .ico.xl { width:24px; height:24px }
.badge { width:32px; height:32px; border-radius:8px; display:grid; place-items:center; background:var(--soft); color:var(--accent); flex:none }
.badge.gold { background:var(--goldsoft); color:var(--goldink) } .badge.warn { background:var(--warnsoft); color:var(--warn) }

.app { background:var(--bg); border:1px solid var(--line); border-radius:16px; overflow:hidden; min-width:0 }
.bar { display:flex; align-items:center; gap:8px; padding:12px 24px; border-bottom:1px solid var(--line); flex-wrap:wrap }
.logo { display:flex; align-items:center; gap:12px; margin-right:8px } .logo > svg { width:32px; height:32px }
.logo b { font:700 20px/1.1 var(--display); letter-spacing:.04em }
.status { display:inline-flex; align-items:center; gap:6px; font-size:12px; font-weight:600; color:var(--accent); background:var(--soft); border-radius:999px; padding:4px 12px }
.status::before { content:""; width:8px; height:8px; border-radius:50%; background:currentColor }
.status.bad { color:var(--warn); background:var(--warnsoft) } .status.off { color:var(--muted); background:var(--line) }
.navbtns { margin-left:auto; display:flex; gap:8px }
.iconbtn { text-decoration:none; display:inline-flex; align-items:center; gap:6px; border:1px solid var(--line); background:var(--panel); color:var(--ink); border-radius:8px; padding:6px 12px; font:inherit; font-size:12px; font-weight:600; cursor:pointer; min-height:32px }
.iconbtn[aria-current="page"] { border-color:var(--accent); color:var(--accent); box-shadow:inset 0 0 0 1px var(--accent) }

.body { padding:24px; display:grid; gap:16px }
h2[tabindex="-1"]:focus:not(:focus-visible) { outline:none }

.hero { border-radius:14px; color:var(--heroink); padding:24px; display:grid; grid-template-columns:auto minmax(0,1fr) auto; gap:16px; align-items:center;
  background:radial-gradient(120% 140% at 100% 0%, var(--hero2), var(--hero1)); box-shadow:inset 0 0 0 1px rgba(201,162,74,.55) }
.crest { width:60px; height:72px; flex:none }
.hero h2 { font:700 clamp(20px,6vw,28px)/1.1 var(--display); letter-spacing:.03em; overflow-wrap:anywhere }
.hero .pills { display:flex; gap:8px; flex-wrap:wrap; margin-top:8px }
.pill { display:inline-flex; align-items:center; gap:6px; font-size:12px; border:1px solid rgba(246,241,228,.3); border-radius:999px; padding:2px 10px }
.hero :focus-visible { outline-color:var(--heroink) }
.band { padding:16px 24px }
.band .crest { width:48px; height:58px }
.band .meta { font-size:12px; margin-top:6px; opacity:.92; display:flex; flex-wrap:wrap; gap:4px 8px; align-items:center }
.band .saved { color:var(--heroink); font-weight:600 }
.band nav { display:flex; flex-direction:column; align-items:flex-end; gap:8px }
.back { display:inline-flex; align-items:center; gap:4px; font-size:12px; font-weight:600; color:var(--heroink); opacity:.9 }
.tabs { display:flex; gap:4px }
.tab { display:inline-flex; align-items:center; justify-content:center; gap:6px; text-decoration:none; font-size:14px; font-weight:600; color:var(--heroink); padding:6px 12px; border-radius:8px; min-height:32px; border:1px solid rgba(246,241,228,.3) }
.tab[aria-current="page"] { background:var(--heroink); color:var(--hero1); border-color:var(--heroink) }
.empty { grid-template-columns:auto minmax(0,1fr); align-items:center; gap:16px }
.empty h2 { font:700 20px/1.2 var(--display); letter-spacing:.03em }
.empty p { color:var(--muted); margin-top:4px }
.btn { display:inline-flex; gap:8px; align-items:center; justify-content:center; border:0; border-radius:8px; background:var(--accent); color:var(--panel); padding:8px 16px; font:inherit; font-weight:600; font-size:14px; text-decoration:none; cursor:pointer; min-height:36px }
.btn.big { font-size:16px; padding:12px 24px; background:var(--heroink); color:var(--hero1) }
.card { background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:16px; display:grid; gap:12px; min-width:0; align-content:start }
.ch { font:700 12px/1 var(--display); letter-spacing:.1em; text-transform:uppercase; color:var(--muted); display:flex; align-items:center; gap:8px; flex-wrap:wrap; white-space:nowrap }
.ch .ico { color:var(--accent) } .ch .end { margin-left:auto; display:flex; flex-wrap:wrap; gap:4px; font:500 12px var(--body); letter-spacing:0; text-transform:none }

.chip { display:inline-flex; align-items:center; gap:4px; font-size:12px; font-weight:600; border-radius:999px; padding:2px 8px; white-space:nowrap }
.chip .ico { width:12px; height:12px; stroke-width:2 }
.chip.ok { background:var(--soft); color:var(--accent) } .chip.no { background:var(--warnsoft); color:var(--warn) }
.chip.wait { background:var(--line); color:var(--ink) } .chip.gold { background:var(--goldsoft); color:var(--goldink) }
.chip.ghost { border:1px solid var(--line); color:var(--muted) }

.recent { grid-template-columns:auto minmax(0,1fr) auto }
.kicker { font-size:12px; letter-spacing:.08em; text-transform:uppercase; opacity:.85; margin-bottom:4px }
.find { display:flex; align-items:center; gap:12px; flex-wrap:wrap }
.find h3 { font:700 16px/1 var(--display); letter-spacing:.03em; margin-right:auto }
.search { display:flex; align-items:center; gap:8px; border:1px solid var(--field); border-radius:8px; padding:0 12px; background:var(--panel); flex:0 1 260px; min-width:0 }
.search input { border:0; background:none; color:var(--ink); font:inherit; padding:8px 0; width:100%; min-width:0 }
.search input:focus { outline:none } .search:focus-within { outline:2px solid var(--accent); outline-offset:2px }
.cgrid { display:grid; grid-template-columns:repeat(auto-fill, minmax(200px,1fr)); gap:8px }
.ccard { display:grid; grid-template-columns:auto minmax(0,1fr); gap:12px; align-items:center; padding:12px; border:1px solid var(--line); border-radius:12px; background:var(--panel); text-decoration:none }
.ccard:hover { border-color:var(--gold) } .ccard svg.cr { width:36px; height:44px }
.ccard b { font:700 16px/1.2 var(--display); letter-spacing:.02em; display:block; overflow-wrap:anywhere }
.ccard .facts { display:flex; gap:8px; flex-wrap:wrap; margin-top:4px; align-items:center }
.when { display:inline-flex; align-items:center; gap:4px; font-size:12px; color:var(--muted) }

.stats { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:8px }
.stat .calc { display:block; font-variant-numeric:tabular-nums }
.stat { background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:12px; display:grid; grid-template-columns:auto minmax(0,1fr); gap:4px 12px; align-items:center }
.stat b { font:700 20px/1 var(--display); font-variant-numeric:tabular-nums; overflow-wrap:anywhere } .stat small { grid-column:2; color:var(--muted); font-size:12px }
.stat .badge { grid-row:span 2 } .stat.main { border-color:var(--gold); background:var(--goldsoft) } .stat.main b { font-size:28px }
.pos { color:var(--accent) } .neg { color:var(--warn) }
.warnline { font-size:12px; color:var(--warn) }
.grid2 { display:grid; grid-template-columns:minmax(0,1fr) minmax(0,1.35fr); gap:16px; align-items:start }
.rows { display:grid; gap:4px }
.row { display:grid; grid-template-columns:auto minmax(0,1fr) auto; gap:12px; align-items:center; padding:8px 0; border-top:1px solid var(--line) }
.rows .row:first-child { border-top:0 }
.row b { font-weight:600 } .row small { display:block; color:var(--muted); font-size:12px }
.more summary { cursor:pointer; color:var(--accent); font-size:12px }
.card > a.more { justify-self:end; color:var(--accent); font-weight:600; font-size:14px; display:inline-flex; gap:4px; align-items:center }
.setup { display:flex; gap:8px; flex-wrap:wrap; align-items:center; padding:12px 16px; border:1px dashed var(--field); border-radius:12px; font-size:12px }
.setup .lab { color:var(--muted); font-weight:600 } .setup a.more { margin-left:auto; color:var(--accent); font-weight:600; display:inline-flex; gap:4px; align-items:center }
.chatline { display:grid; grid-template-columns:auto minmax(0,1fr); gap:4px 12px; font-size:14px; padding:0 4px; margin:0 }
.chatline dt { font-size:12px; font-weight:700; color:var(--muted) } .chatline dd { margin:0 } .chatline dd.alf { color:var(--accent) }
.askbtn { display:inline-flex; align-items:center; gap:4px; color:var(--goldink); font-weight:700 }
.askhint { font-size:12px; color:var(--muted); display:flex; gap:4px; align-items:center; flex-wrap:wrap; padding:0 4px }

.alert { display:grid; grid-template-columns:auto minmax(0,1fr); gap:12px; align-items:start; background:var(--warnsoft); border-radius:12px; padding:16px; font-size:14px }
.alert .ico { width:20px; height:20px; color:var(--warn) } .alert b { color:var(--warn) }
.note-bar { display:flex; gap:8px; align-items:center; font-size:14px; background:var(--line); border-radius:12px; padding:12px 16px }
.done-card { display:grid; grid-template-columns:auto minmax(0,1fr); gap:16px; align-items:center; background:var(--soft); border-radius:14px; padding:24px }
.done-card .dot { width:40px; height:40px } .done-card b { font:700 20px/1.2 var(--display); color:var(--accent); display:block; margin-bottom:4px }

.pagehead { display:flex; align-items:center; gap:12px; flex-wrap:wrap }
.pagehead h2 { font:700 20px/1.2 var(--display); letter-spacing:.03em; margin-right:auto }
.sgrid { display:grid; grid-template-columns:minmax(0,1fr) minmax(0,1fr); gap:16px; align-items:start }
.span2 { grid-column:1 / -1 }
.dial { position:relative; display:grid; grid-template-columns:repeat(5,minmax(0,1fr)); --p:50% }
.dial::before, .dial::after { content:""; position:absolute; top:15px; left:10%; height:2px; border-radius:2px }
.dial::before { right:10%; background:var(--line) } .dial::after { width:calc(var(--p) * .8); background:var(--accent) }
.stop { position:relative; display:grid; justify-items:center; gap:6px; cursor:pointer; text-align:center; z-index:1 }
.stop input { position:absolute; opacity:0; width:32px; height:32px; margin:0; cursor:pointer }
.stop .dot { width:32px; height:32px; border-radius:50%; display:grid; place-items:center; border:2px solid var(--field); background:var(--panel); font:700 14px var(--display); color:var(--muted) }
.stop span.nm { font-size:12px; font-weight:600; line-height:1.25 }
.stop input:checked + .dot { background:var(--accent); border-color:var(--accent); color:var(--panel); box-shadow:0 0 0 4px var(--soft) }
.stop input:focus-visible + .dot { outline:2px solid var(--accent); outline-offset:3px }
.mean { display:none; gap:12px; align-items:center; background:var(--soft); border-radius:8px; padding:8px 12px; font-size:14px }
.mean.on { display:flex }
.dialbox:has(input:checked) .mean { display:none }
.dialbox:has([value="1"]:checked) .m1, .dialbox:has([value="2"]:checked) .m2, .dialbox:has([value="3"]:checked) .m3,
.dialbox:has([value="4"]:checked) .m4, .dialbox:has([value="5"]:checked) .m5 { display:flex }
.numrow { display:flex; align-items:center; gap:8px; flex-wrap:wrap }
.keyin { border:1px solid var(--field); border-radius:8px; padding:8px 12px; background:var(--panel); color:var(--ink); font:inherit; font-size:16px; font-variant-numeric:tabular-nums; min-width:0 }
.unitlab { color:var(--muted) }
.after { font-size:12px; color:var(--muted) } .after b { color:var(--goldink); font-size:14px }
.choices { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:8px }
.choice { position:relative; cursor:pointer }
.choice input { position:absolute; opacity:0; inset:0; margin:0; cursor:pointer }
.choice-body { display:flex; align-items:center; gap:8px; border:1px solid var(--field); border-radius:8px; padding:8px 12px; background:var(--panel); font-weight:600; height:100% }
.choice input:checked + .choice-body { border-color:var(--accent); box-shadow:inset 0 0 0 1px var(--accent); color:var(--accent) }
.choice input:focus-visible + .choice-body { outline:2px solid var(--accent); outline-offset:2px }

.sw { appearance:none; -webkit-appearance:none; width:36px; height:20px; border-radius:999px; background:var(--field); position:relative; cursor:pointer; flex:none; margin:0; transition:background .15s }
.sw::before { content:""; position:absolute; top:2px; left:2px; width:16px; height:16px; border-radius:50%; background:var(--panel); transition:left .15s }
.sw:checked { background:var(--accent) } .sw:checked::before { left:18px } .sw:disabled { opacity:.45; cursor:not-allowed }
.onoff { font-size:12px; font-weight:600; color:var(--muted); width:24px } .onoff::after { content:"Off" }
.sw:checked + .onoff { color:var(--accent) } .sw:checked + .onoff::after { content:"On" }
.types summary { list-style:none; cursor:pointer; display:flex; align-items:center; gap:8px }
.types summary::-webkit-details-marker { display:none }
.types summary .chev { margin-left:auto; transition:transform .15s; color:var(--muted) } .types[open] summary .chev { transform:rotate(90deg) }
.types .sumline { display:flex; gap:4px; flex-wrap:wrap; min-width:0 } .types summary > b { white-space:nowrap }
.typescard.dim { opacity:.55 }
.opts { display:grid; margin-top:12px }
.opt { display:grid; grid-template-columns:auto minmax(0,1fr) auto auto auto; gap:12px; align-items:center; padding:10px 0; border-top:1px solid var(--line); cursor:pointer }
.opt b { font-weight:600 }
.opt.dis { cursor:not-allowed } .opt.dis b, .opt.dis .badge { opacity:.55 }
.subopts { display:grid; grid-template-columns:repeat(auto-fill, minmax(170px,1fr)); gap:4px 12px; padding:0 0 12px 44px }
.subopts label { display:flex; align-items:center; gap:8px; font-size:14px; cursor:pointer; min-height:28px }
.subopts input { accent-color:var(--accent); width:16px; height:16px; margin:0 }
.subopts input:disabled + span, .subopts input:disabled ~ * { opacity:.5 }
.subopts .risky { color:var(--warn); font-weight:600 }
.subopts .note { grid-column:1 / -1; font-size:12px; color:var(--muted); display:flex; gap:4px; align-items:center }
.cheats { border:2px dashed var(--warn); background:repeating-linear-gradient(135deg, var(--warnsoft) 0 12px, var(--panel) 12px 24px) }
.cheats .ch, .cheats .ch .ico { color:var(--warn) }
.cheatrow { display:grid; grid-template-columns:auto minmax(0,1fr) auto auto; gap:12px; align-items:center; background:var(--panel); border-radius:8px; padding:12px; cursor:pointer }
.cheatrow b { font-weight:700 } .cheatrow small { display:block; font-size:12px; color:var(--muted) }
.cheats .sw:checked { background:var(--warn) } .cheats .sw:checked + .onoff { color:var(--warn) }
.unlocks { display:none; grid-template-columns:repeat(auto-fill, minmax(170px,1fr)); gap:8px; background:var(--panel); border-radius:8px; padding:12px }
.cheats.on .unlocks { display:grid } .cheats:has(.sw:checked) .unlocks { display:grid } .cheats:has(.sw:not(:checked)) .unlocks { display:none }
.unlocks li { display:flex; gap:8px; align-items:center; font-size:14px; font-weight:600; color:var(--warn) }
.saverow { display:flex; align-items:center; gap:12px; flex-wrap:wrap }
.saved { font-size:12px; color:var(--accent); display:inline-flex; gap:4px; align-items:center }
.saved:empty { display:none }

.tiles { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:8px }
.tile, .chipr { position:relative; cursor:pointer }
.tile input, .chipr input { position:absolute; opacity:0; inset:0; margin:0; cursor:pointer }
.tile-body { border:1px solid var(--field); border-radius:12px; padding:12px; display:grid; grid-template-columns:auto minmax(0,1fr); gap:12px; align-items:center; background:var(--panel); font-size:12px; color:var(--muted); height:100% }
.tile .mono { width:32px; height:32px; border-radius:8px; background:var(--soft); color:var(--accent); display:grid; place-items:center }
.tile b { display:block; color:var(--ink); font-size:14px }
.tile input:checked + .tile-body { border-color:var(--accent); box-shadow:inset 0 0 0 1px var(--accent) }
.tile .tick { position:absolute; top:8px; right:8px; width:16px; height:16px; border-radius:50%; background:var(--accent); color:var(--panel); display:none; place-items:center }
.tile input:checked + .tile-body .tick { display:grid } .tick svg { width:10px; height:10px; stroke:currentColor; stroke-width:3; fill:none; stroke-linecap:round; stroke-linejoin:round }
.chips { display:flex; flex-wrap:wrap; gap:8px }
.chipr-body { display:block; border:1px solid var(--field); border-radius:8px; padding:4px 12px; font-size:14px; background:var(--panel) }
.chipr small { display:block; color:var(--muted); font-size:12px }
.chipr input:checked + .chipr-body { border-color:var(--accent); box-shadow:inset 0 0 0 1px var(--accent); color:var(--accent); font-weight:600 }
.tile input:focus-visible + .tile-body, .chipr input:focus-visible + .chipr-body { outline:2px solid var(--accent); outline-offset:2px }
.keyrow { display:flex; gap:8px; align-items:center; flex-wrap:wrap; border:1px solid var(--line); border-radius:8px; padding:8px 12px; font-size:14px }
.keyrow .ico { color:var(--accent) } .keyrow .sp { margin-left:auto }
.small { border:1px solid var(--line); background:var(--panel); color:var(--ink); border-radius:8px; padding:4px 12px; font:inherit; font-size:12px; cursor:pointer; min-height:28px; display:inline-flex; gap:4px; align-items:center; text-decoration:none }
.small.danger { color:var(--warn) }
.inline-key { display:flex; gap:8px; flex-wrap:wrap } .inline-key .keyin { flex:1 1 220px; font-size:14px }
.getkey { display:inline-flex; align-items:center; gap:8px; border:1px solid var(--accent); color:var(--accent); background:var(--panel); border-radius:8px; padding:8px 12px; font-weight:600; text-decoration:none; white-space:nowrap }
.replace summary { cursor:pointer; color:var(--accent); font-size:12px; margin-top:8px }
.danger-zone { border-top:1px solid var(--line); padding-top:16px; display:flex; gap:12px; align-items:center; flex-wrap:wrap; font-size:12px; color:var(--muted) }
.danger-zone .small { margin-left:auto }
form:has(input[name=provider]:checked:not([value=gemini])) .only-gemini, form:has(input[name=provider]:checked:not([value=anthropic])) .only-anthropic, form:has(input[name=provider]:checked:not([value=ollama])) .only-ollama { display:none }
.stack { display:grid; gap:8px }
.steps { display:grid; gap:16px }
.step { display:grid; grid-template-columns:24px minmax(0,1fr); gap:12px }
.num { width:24px; height:24px; border-radius:50%; display:grid; place-items:center; font:700 12px var(--display); background:var(--soft); color:var(--accent) }
fieldset.step1 { display:grid; gap:8px } .steplegend { display:flex; gap:12px; align-items:center; font-size:16px } .step1 .tiles { margin-left:36px }
.step > div > b { font-size:16px }
dialog.confirm { border:1px solid var(--field); border-radius:12px; background:var(--panel); color:var(--ink); padding:16px; max-width:360px }

@media (max-width:720px) { .grid2, .sgrid { grid-template-columns:1fr }
  .hero, .recent { grid-template-columns:auto minmax(0,1fr) } .hero > .act, .band > nav { grid-column:1 / -1 } .hero > .act .btn { width:100% }
  .band > nav { flex-direction:row-reverse; justify-content:space-between; align-items:center; flex-wrap:wrap } }
@media (max-width:560px) { .tiles { grid-template-columns:1fr } .step1 .tiles { margin-left:0 } .tabs { width:100% } .tab { flex:1 }
  .subopts { padding-left:0 } .opt { grid-template-columns:auto minmax(0,1fr) auto auto } .opt > .chip { grid-column:2; grid-row:2; justify-self:start }
  .opt > .sw { grid-column:3; grid-row:1 } .opt > .onoff { grid-column:4; grid-row:1 } .opt > span:empty:not(.onoff) { display:none } }
@media (max-width:480px) { .body, .hero { padding:16px } .bar { padding-inline:16px } .stop span.nm { font-size:11px } .choices { grid-template-columns:1fr } .navbtns .gearlbl { display:none } }
@media (forced-colors: active) { .stop input:checked + .dot, .tile input:checked + .tile-body, .chipr input:checked + .chipr-body, .choice input:checked + .choice-body { outline:2px solid Highlight } }
@media (forced-colors:active) { .sw { border:1px solid CanvasText } .sw::before { background:CanvasText } }
"""

# Original artwork. Icons: 24px grid, 1.5 stroke, round caps (the mockup's set).
ICONS = """<svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs>
<clipPath id="shield"><path d="M32 2l28 9v22c0 20-12 34-28 41C16 67 4 53 4 33V11z"/></clipPath>
<symbol id="d-done" viewBox="0 0 20 20"><circle cx="10" cy="10" r="9" fill="var(--soft)"/><path d="M6 10.5l2.7 2.6L14 7.6" fill="none" stroke="var(--accent)" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></symbol>
<symbol id="i-home" viewBox="0 0 24 24"><path d="M4 11l8-7 8 7v9h-5v-6H9v6H4z"/></symbol>
<symbol id="i-grid" viewBox="0 0 24 24"><rect x="4" y="4" width="7" height="7" rx="1.5"/><rect x="13" y="4" width="7" height="7" rx="1.5"/><rect x="4" y="13" width="7" height="7" rx="1.5"/><rect x="13" y="13" width="7" height="7" rx="1.5"/></symbol>
<symbol id="i-gear" viewBox="0 0 24 24"><circle cx="12" cy="12" r="3"/><path d="M12 3v2.5M12 18.5V21M3 12h2.5M18.5 12H21M5.6 5.6l1.8 1.8M16.6 16.6l1.8 1.8M5.6 18.4l1.8-1.8M16.6 7.4l1.8-1.8"/><circle cx="12" cy="12" r="6.5"/></symbol>
<symbol id="i-sliders" viewBox="0 0 24 24"><path d="M4 7h9M17 7h3M4 17h3M11 17h9"/><circle cx="15" cy="7" r="2"/><circle cx="9" cy="17" r="2"/></symbol>
<symbol id="i-search" viewBox="0 0 24 24"><circle cx="10.5" cy="10.5" r="6"/><path d="M15 15l5 5"/></symbol>
<symbol id="i-play" viewBox="0 0 24 24"><path d="M8 5.5v13l10-6.5z"/></symbol>
<symbol id="i-chev" viewBox="0 0 24 24"><path d="M9 6l6 6-6 6"/></symbol>
<symbol id="i-clock" viewBox="0 0 24 24"><circle cx="12" cy="12" r="8.5"/><path d="M12 7.5V12l3 2"/></symbol>
<symbol id="i-bubble" viewBox="0 0 24 24"><path d="M4 6a2 2 0 0 1 2-2h12a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2h-7l-4.5 3.5V16H6a2 2 0 0 1-2-2z"/></symbol>
<symbol id="i-key" viewBox="0 0 24 24"><circle cx="8" cy="12" r="4"/><path d="M12 12h9M18 12v3M21 12v2.5"/></symbol>
<symbol id="i-warn" viewBox="0 0 24 24"><path d="M12 3.5l9.5 16.5h-19z"/><path d="M12 10v4.5M12 17.3v.2"/></symbol>
<symbol id="i-coin" viewBox="0 0 24 24"><ellipse cx="12" cy="7" rx="7" ry="3"/><path d="M5 7v5c0 1.7 3.1 3 7 3s7-1.3 7-3V7M5 12v5c0 1.7 3.1 3 7 3s7-1.3 7-3v-5"/></symbol>
<symbol id="i-chest" viewBox="0 0 24 24"><rect x="3.5" y="10" width="17" height="9.5" rx="1.5"/><path d="M3.5 10V8.5a4 4 0 0 1 4-4h9a4 4 0 0 1 4 4V10"/><path d="M10.5 10v3.5h3V10"/></symbol>
<symbol id="i-banner" viewBox="0 0 24 24"><path d="M5 4h14"/><path d="M7 4v15l5-3.5 5 3.5V4"/><path d="M12 8v4"/></symbol>
<symbol id="i-shields" viewBox="0 0 24 24"><path d="M3.5 7l4.5-2 4.5 2v4.5c0 3.6-2 6-4.5 7-2.5-1-4.5-3.4-4.5-7z"/><path d="M12.5 7.4L16 6l4.5 2v4.5c0 3.6-2 6-4.5 7-1.3-.5-2.4-1.4-3.2-2.6"/><path d="M10.5 12h4"/></symbol>
<symbol id="i-branch" viewBox="0 0 24 24"><path d="M5 20c3.5-3 8-8 14-15"/><path d="M8.6 16.3C6.4 16.6 5 15.7 4.3 13.8c2.2-.3 3.6.6 4.3 2.5zM8.6 16.3c-.2-2.2.8-3.6 2.8-4.2.2 2.2-.8 3.6-2.8 4.2zM12.6 11.9c-2.2.3-3.6-.6-4.3-2.5 2.2-.3 3.6.6 4.3 2.5zM12.6 11.9c-.2-2.2.8-3.6 2.8-4.2.2 2.2-.8 3.6-2.8 4.2zM16.3 7.6c-2 .2-3.3-.7-3.9-2.5 2-.2 3.3.7 3.9 2.5z"/></symbol>
<symbol id="i-scroll" viewBox="0 0 24 24"><path d="M8 4h10a2 2 0 0 1 2 2v1.5h-4"/><path d="M8 4a2 2 0 0 0-2 2v11.5"/><path d="M16 6v12a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2v-.5h10"/><path d="M9.5 9h3.5M9.5 12.5h3.5"/></symbol>
<symbol id="i-cloud" viewBox="0 0 24 24"><path d="M7.5 18.5h9.5a3.75 3.75 0 0 0 .4-7.48A5.5 5.5 0 0 0 6.9 11.1a3.7 3.7 0 0 0 .6 7.4z"/></symbol>
<symbol id="i-quill" viewBox="0 0 24 24"><path d="M19.5 4c-7 .5-11.5 5.5-12 12.5"/><path d="M19.5 4c-.5 7-5.5 11.5-12 12.5"/><path d="M7.5 16.5L4.5 20M11 13l-2.5 1"/></symbol>
<symbol id="i-pc" viewBox="0 0 24 24"><rect x="3.5" y="4.5" width="17" height="11" rx="1.5"/><path d="M12 15.5V19.5M8.5 19.5h7"/></symbol>
<symbol id="i-trend" viewBox="0 0 24 24"><path d="M4 17l5-5 4 3 7-8"/><path d="M15 7h5v5"/></symbol>
<symbol id="i-build" viewBox="0 0 24 24"><path d="M4 20h16M6 20V10l2-2V4h2v2h4V4h2v4l2 2v10M10 20v-4h4v4"/></symbol>
<symbol id="i-slot" viewBox="0 0 24 24"><rect x="4" y="5" width="16" height="15" rx="2" stroke-dasharray="3 2.4"/><path d="M12 9v7M8.5 12.5h7"/></symbol>
<symbol id="i-skill" viewBox="0 0 24 24"><path d="M12 3.5l2.6 5.3 5.8.8-4.2 4.1 1 5.8L12 16.8l-5.2 2.7 1-5.8-4.2-4.1 5.8-.8z"/></symbol>
<symbol id="i-tax" viewBox="0 0 24 24"><rect x="4" y="4" width="16" height="16" rx="3"/><path d="M15.5 8.5l-7 7"/><circle cx="9" cy="9" r="1.3"/><circle cx="15" cy="15" r="1.3"/></symbol>
<symbol id="i-book" viewBox="0 0 24 24"><path d="M4 5.5C6 4.5 9 4.5 12 6c3-1.5 6-1.5 8-.5V19c-2-1-5-1-8 .5C9 18 6 18 4 19zM12 6v13.5"/></symbol>
<symbol id="i-flag" viewBox="0 0 24 24"><path d="M6 21V4M6 4h11l-2.5 4L17 12H6"/></symbol>
<symbol id="i-treaty" viewBox="0 0 24 24"><path d="M6 3.5h9l3 3v14H6z"/><path d="M9 8.5h6M9 11.5h6M9 14.5h2.5"/><circle cx="15" cy="16.5" r="1.8"/></symbol>
<symbol id="i-sword" viewBox="0 0 24 24"><path d="M19 5l-9.5 9.5M19 5h-3.5M19 5v3.5M7 12.5l4.5 4.5M8.5 15.5L5 19"/></symbol>
<symbol id="i-helm" viewBox="0 0 24 24"><path d="M5 13a7 7 0 0 1 14 0v6h-4.5v-4h-5v4H5z"/><path d="M12 6v5"/></symbol>
<symbol id="i-dial" viewBox="0 0 24 24"><path d="M4.5 17a8 8 0 1 1 15 0"/><path d="M12 14l3.5-4"/><circle cx="12" cy="14" r="1.2"/></symbol>
<symbol id="i-check" viewBox="0 0 24 24"><path d="M5 12.5l4.5 4.5L19 7.5"/></symbol>
<symbol id="i-x" viewBox="0 0 24 24"><path d="M6.5 6.5l11 11M17.5 6.5l-11 11"/></symbol>
<symbol id="i-hour" viewBox="0 0 24 24"><path d="M7 4h10M7 20h10M8 4c0 4.5 8 3.5 8 8s-8 3.5-8 8M16 4c0 4.5-8 3.5-8 8s8 3.5 8 8"/></symbol>
<symbol id="i-bolt" viewBox="0 0 24 24"><path d="M13 3L5 14h6l-1 7 8-11h-6z"/></symbol>
<symbol id="i-game" viewBox="0 0 24 24"><rect x="3" y="7.5" width="18" height="10" rx="5"/><path d="M7.5 12.5h3M9 11v3"/><circle cx="15.5" cy="11.5" r=".6"/><circle cx="17" cy="13.5" r=".6"/></symbol>
<symbol id="i-power" viewBox="0 0 24 24"><path d="M12 4v8M7.2 6.8a7 7 0 1 0 9.6 0"/></symbol>
<symbol id="i-lock" viewBox="0 0 24 24"><rect x="5" y="11" width="14" height="9" rx="2"/><path d="M8 11V8a4 4 0 0 1 8 0v3"/></symbol>
<symbol id="i-bulb" viewBox="0 0 24 24"><path d="M9 17h6M10 20h4M8.5 14.5a6 6 0 1 1 7 0c-.8.6-1 1.3-1 2.5h-5c0-1.2-.2-1.9-1-2.5z"/></symbol>
</defs></svg>"""

LOGO = ('<svg viewBox="0 0 34 34" aria-hidden="true"><path d="M17 2l13 5v9c0 8-5.5 13.5-13 16C9.5 29.5 4 24 4 16V7z" '
        'fill="#1f4a3a"/><path d="M17 5l10 3.9V16c0 6.3-4.2 10.6-10 12.8C11.2 26.6 7 22.3 7 16V8.9z" fill="none" '
        'stroke="var(--gold)" stroke-width="1.2"/><path d="M12 23l5-13 5 13M13.8 18.5h6.4" fill="none" stroke="#f6f1e4" '
        'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg>')
WELCOME_CREST = ('<svg class="crest" viewBox="0 0 34 34" aria-hidden="true" style="width:56px;height:56px"><path d="M17 2l13 5v9c0 '
                 '8-5.5 13.5-13 16C9.5 29.5 4 24 4 16V7z" fill="var(--hero1)" stroke="var(--gold)" stroke-width=".8"/><path '
                 'd="M12 23l5-13 5 13M13.8 18.5h6.4" fill="none" stroke="var(--heroink)" stroke-width="2.2" '
                 'stroke-linecap="round" stroke-linejoin="round"/></svg>')
TICK = '<span class="tick" aria-hidden="true"><svg viewBox="0 0 10 10"><path d="M2 5.2l2 2 4-4.2"/></svg></span>'


def ico(name, cls="ico"):
    return f'<svg class="{cls}" aria-hidden="true" focusable="false"><use href="#i-{name}"/></svg>'


ASK = f'<span class="askbtn">{ico("bubble")}Ask Alfred</span>'
ASKHINT = f'Talk to Alfred in the game with {ASK} at the top left.'
DIALOG = ('<dialog class="confirm" id="confirm" aria-labelledby="confirm-text"><p id="confirm-text"></p><div style="display:flex;'
          'gap:8px;justify-content:flex-end;margin-top:12px"><button class="small" id="confirm-cancel" type="button" autofocus>'
          'Cancel</button><button class="small danger" id="confirm-ok" type="button">Yes</button></div></dialog>')

# Scripts add the confirm dialog, the campaign filter, autosave on the campaign settings and the 5 s
# refresh of a campaign home. Every control also works without them.
JS = """(function(){
var dlg=document.getElementById('confirm'),onOk=null,onCancel=null;
function ask(text,okLabel,cancelFn,okFn){if(!dlg||!dlg.showModal)return false;
  document.getElementById('confirm-text').textContent=text;document.getElementById('confirm-ok').textContent=okLabel;
  onCancel=cancelFn;onOk=okFn;dlg.showModal();return true;}
function done(ok){var fn=ok?onOk:onCancel;onOk=null;onCancel=null;if(dlg.open)dlg.close();if(fn)fn();}
if(dlg){document.getElementById('confirm-ok').onclick=function(){done(true);};
  document.getElementById('confirm-cancel').onclick=function(){done(false);};
  dlg.addEventListener('close',function(){done(false);});}
document.addEventListener('click',function(e){
  var b=e.target.closest&&e.target.closest('button[data-confirm]');
  if(!b||!dlg||!dlg.showModal)return;
  e.preventDefault();
  ask(b.dataset.confirm,b.dataset.ok,null,function(){var f=b.form,h=document.createElement('input');
    h.type='hidden';h.name='confirmed';h.value='1';f.appendChild(h);
    if(f.requestSubmit){f.requestSubmit(b);}else{f.action=b.formAction;f.submit();}});
});

var flt=document.getElementById('filter');
if(flt){
  var items=[].slice.call(document.querySelectorAll('#cgrid li')),more=document.getElementById('showall'),
      st=document.getElementById('nomatch'),cnt=document.getElementById('count'),all=false,N=__SHOWN__;
  flt.closest('.search').hidden=false;
  var list=function(){var q=flt.value.trim().toLowerCase(),n=0,i=0;
    items.forEach(function(li){var ok=li.dataset.name.indexOf(q)>=0;n+=ok?1:0;li.hidden=!ok||(!q&&!all&&i++>=N);});
    more.hidden=all||!!q||items.length<=N;cnt.textContent='('+n+')';
    st.textContent=q?(n?n+(n===1?' campaign':' campaigns'):'No campaign by that name'):'';};
  flt.addEventListener('input',list);
  more.addEventListener('click',function(){all=true;list();var a=items[N]&&items[N].querySelector('a');if(a)a.focus();});
  list();
}

var ofil=document.getElementById('ofilter');
if(ofil){
  var ocount=document.getElementById('ocount'),turns=[].slice.call(document.querySelectorAll('#oturns details'));
  turns.forEach(function(d){d.dataset.open=d.open?'1':'';});
  ofil.hidden=false;
  ofil.addEventListener('change',function(){var k=ofil.querySelector('input:checked').value,n=0;
    turns.forEach(function(d){var m=0;[].forEach.call(d.querySelectorAll('li.row'),function(li){
      var ok=k==='all'||li.dataset.k===k;li.hidden=!ok;m+=ok?1:0;});
      n+=m;d.hidden=!m;d.open=k==='all'?!!d.dataset.open:m>0;});
    ocount.textContent=n+(n===1?' order':' orders');});
}

var cf=document.getElementById('cform');
if(cf){
  var saved=document.getElementById('saved'),tm,diplo=document.getElementById('diplo'),
      sum=document.getElementById('sumline'),card=document.getElementById('typescard'),
      res=document.getElementById('reserve'),spend=document.getElementById('spendable'),ch=document.getElementById('cheats');
  var WARN='<svg class="ico" aria-hidden="true" focusable="false"><use href="#i-warn"/></svg>';
  var esc=function(s){var d=document.createElement('span');d.textContent=s;return d.innerHTML;};
  var flash=function(ok){saved.innerHTML=ok?'<svg class="ico" aria-hidden="true" focusable="false"><use href="#i-check"/></svg>Saved':'Not saved. Try again.';
    clearTimeout(tm);tm=setTimeout(function(){saved.textContent='';},ok?2000:6000);};
  var sync=function(){
    var stepEl=cf.querySelector('[name=autonomy]:checked'),step=stepEl?+stepEl.value:3,advice=step===1;
    var sws=[].slice.call(cf.querySelectorAll('.opt .sw[name^="cap_"]'));
    var dipOn=!!cf.querySelector('#diplo-sub input[type=checkbox]:checked');
    var on=sws.filter(function(s){return s.checked&&!(s===diplo&&!dipOn);});
    sws.forEach(function(s){s.disabled=advice;});
    var cp=cf.querySelector('[name=caps_present]');if(cp)cp.disabled=advice;
    var dOff=advice||!(diplo&&diplo.checked);
    [].forEach.call(cf.querySelectorAll('#diplo-sub input'),function(i){i.disabled=dOff;});
    if(card)card.classList.toggle('dim',advice);
    if(sum)sum.innerHTML=advice?'<span class="chip ghost">Advice only</span>':on.length?on.map(function(s){
      return s.hasAttribute('data-off')?'<span class="chip no">'+WARN+esc(s.dataset.n)+'</span>':'<span class="chip ok">'+esc(s.dataset.n)+'</span>';}).join(''):'<span class="chip ghost">None</span>';
    ['m4','m5'].forEach(function(id){var p=document.getElementById(id);p.textContent=on.length?p.dataset.text:'__NOORD__';});
    [].forEach.call(cf.querySelectorAll('.mean'),function(p){p.classList.toggle('on',p.id==='m'+step);});
    var dial=cf.querySelector('.dial');if(dial)dial.style.setProperty('--p',((step-1)*25)+'%');
    var cc=document.getElementById('cheatcard');if(cc&&ch)cc.classList.toggle('on',ch.checked);
  };
  var post=function(pairs){var b=new URLSearchParams();b.append('token',cf.elements.token.value);b.append('c',cf.elements.c.value);
    pairs.forEach(function(p){b.append(p[0],p[1]);});
    fetch('/prefs',{method:'POST',headers:{'X-Alfred-Autosave':'1','Content-Type':'application/x-www-form-urlencoded'},body:b.toString()})
      .then(function(r){flash(r.status===204);}).catch(function(){flash(false);});};
  var ticked=function(prefix,marker){var p=[[marker,'1']];
    [].forEach.call(cf.querySelectorAll('input[type=checkbox][name^="'+prefix+'"]'),function(i){if(i.checked)p.push([i.name,'on']);});return p;};
  var group=function(t){var n=t.name||'';
    if(n==='autonomy'||n==='stance')return [[n,t.value]];
    if(n==='reserve_floor'){var v=Math.max(__MIN__,Math.round(+t.value)||__MIN__);t.value=v;return [[n,String(v)]];}
    if(n.indexOf('cap_')===0)return ticked('cap_','caps_present');
    if(n.indexOf('diplo_')===0)return ticked('diplo_','diplo_present');
    return null;};
  ['m4','m5'].forEach(function(id){var p=document.getElementById(id);p.dataset.text=p.dataset.full;});
  cf.addEventListener('change',function(e){var t=e.target;sync();
    if(t===ch){if(t.checked){if(!ask(t.dataset.ask,'Turn on',function(){t.checked=false;sync();},function(){post([['cheats','on'],['cheats_confirmed','1']]);})){t.checked=false;sync();}}
      else post([['cheats','off']]);return;}
    var g=group(t);if(g)post(g);});
  cf.addEventListener('submit',function(e){e.preventDefault();if(res)res.dispatchEvent(new Event('change',{bubbles:true}));});
  if(res&&spend)res.addEventListener('input',function(){var v=Math.max(__MIN__,+res.value||0),t=+res.dataset.treasury;
    spend.textContent=Math.max(0,t-v).toLocaleString('en-US');});
  sync();
}

var live=document.getElementById('live');
if(!live||!live.dataset.poll)return;
var last=live.innerHTML,down=false;
setInterval(function(){
  if(!live.dataset.poll||live.querySelector('form'))return;
  fetch(location.href,{cache:'no-store'}).then(function(r){if(!r.ok)throw 0;return r.text();}).then(function(t){
    var n=new DOMParser().parseFromString(t,'text/html').getElementById('live');
    if(!n)return;
    if(n.innerHTML===last&&!down)return;
    var open=[].map.call(live.querySelectorAll('details'),function(d){return d.open;});
    live.innerHTML=n.innerHTML;last=n.innerHTML;down=false;
    [].forEach.call(live.querySelectorAll('details'),function(d,i){if(open[i])d.open=true;});
    if(!n.dataset.poll)delete live.dataset.poll;
  }).catch(function(){
    if(down)return;down=true;
    var a=document.createElement('div');a.className='alert';a.setAttribute('role','alert');
    a.innerHTML='<svg class="ico" aria-hidden="true" focusable="false"><use href="#i-warn"/></svg><div><b>Alfred\\'s app has stopped.</b> Open Alfred to reconnect.</div>';
    var body=live.querySelector('.body');if(body)body.insertBefore(a,body.firstChild);
    var pill=live.querySelector('.status');if(pill){pill.className='status bad';pill.textContent='Needs attention';}
    [].forEach.call(live.querySelectorAll('a,button,input'),function(x){x.setAttribute('aria-disabled','true');x.style.pointerEvents='none';x.tabIndex=-1;});
  });
},5000);
})();""".replace("__SHOWN__", str(PAST_SHOWN)).replace("__MIN__", str(MIN_RESERVE)).replace("__NOORD__", NO_ORDERS)


def e(text):
    """Escape for text nodes: quotes stay as typed, so "won't" reads as written."""
    return html.escape(str(text), quote=False)


def a(text):
    """Escape for attribute values."""
    return html.escape(str(text), quote=True)


def _isnum(n):
    return isinstance(n, (int, float)) and not isinstance(n, bool)


def _num(n):
    return f"{int(n):,}" if _isnum(n) else "?"


def _plural(n, one, many):
    return f"{n} {one if n == 1 else many}"


def _month_day(ts, with_time=False):
    lt = time.localtime(ts)
    out = f"{MONTHS[lt.tm_mon - 1]} {lt.tm_mday}"
    return out + (f", {lt.tm_hour:02d}:{lt.tm_min:02d}" if with_time else "")


def _ago(ts, now=None):
    """One form everywhere (mockup copy table): "just now", "2 min ago", "3 hours ago",
    "Yesterday", "5 days ago", then the date ("Nov 21")."""
    if not _isnum(ts):
        return None
    s = max(0, (time.time() if now is None else now) - ts)
    if s < 60:
        return "just now"
    if s < 3600:
        return f"{int(s // 60)} min ago"
    if s < 86400:
        return _plural(int(s // 3600), "hour", "hours") + " ago"
    if s < 2 * 86400:
        return "Yesterday"
    if s < 7 * 86400:
        return f"{int(s // 86400)} days ago"
    return _month_day(ts)


def _qs(cid, view=None):
    if not cid:
        return "?view=app" if view == "app" else ""
    return f"?c={urllib.parse.quote(str(cid))}" + (f"&amp;view={view}" if view else "")


def _hidden(name, value, disabled=False):
    return f'<input type="hidden" name="{a(name)}" value="{a(value)}"{" disabled" if disabled else ""}>'


# --- heraldry: original artwork. Same rule as the in-game window (tools/make_crests.py,
# src/lua/aigen_chat_panel.lua CREST_COUNT): i = int(sha256(faction_key)) % 18, tincture
# TINCTURES[i // 3], ordinary ORDINARIES[i % 3], so one faction wears one shield in both places.
# Never Python hash(): it changes per process.
TINCTURES = [  # name, charge colour, band colours (hero1, hero2)
    ("gules", "argent", "#3a1713", "#8a2b22"), ("azure", "argent", "#1b2c47", "#2a4a7a"),
    ("vert", "or", "#16332a", "#2c6a52"), ("purpure", "or", "#2e1f3a", "#5a3a6a"),
    ("or", "gules", "#3d3014", "#7a5c1a"), ("argent", "azure", "#2f3236", "#5c626a")]
ORDINARIES = {  # name: shape on the 64x76 shield; {c} is the charge colour
    "chevron": '<path d="M4 58L32 34 60 58" fill="none" stroke="var(--{c})" stroke-width="9"/>',
    "bend": '<path d="M0 8L64 72" stroke="var(--{c})" stroke-width="12"/>',
    "chief": '<rect width="64" height="23" fill="var(--{c})"/>',
}
_ORD_NAMES = list(ORDINARIES)
CREST_COUNT = len(TINCTURES) * len(_ORD_NAMES)  # = 18, the in-game set


def crest_index(key):
    return int(hashlib.sha256(str(key or "").encode("utf-8")).hexdigest(), 16) % CREST_COUNT


def crest_for(key):
    """{index, field, charge, ordinary, hero1, hero2} from the faction key, stable across runs."""
    i = crest_index(key)
    field, charge, hero1, hero2 = TINCTURES[i // len(_ORD_NAMES)]
    return {"index": i, "field": field, "charge": charge, "ordinary": _ORD_NAMES[i % len(_ORD_NAMES)],
            "hero1": hero1, "hero2": hero2}


def crest_svg(crest, cls="crest"):
    """One shield drawing, used at every size (the class sets the size)."""
    shape = ORDINARIES[crest["ordinary"]].format(c=crest["charge"])
    return (f'<svg class="{cls}" viewBox="0 0 64 76" aria-hidden="true"><g clip-path="url(#shield)"><rect width="64" '
            f'height="76" fill="var(--{crest["field"]})"/>{shape}</g><path d="M32 2l28 9v22c0 20-12 34-28 41C16 67 4 53 4 '
            f'33V11z" fill="none" stroke="var(--gold)" stroke-width="3"/></svg>')


def _crest_key(campaign):
    return campaign.get("faction") or campaign.get("id") or ""


def _band_style(crest):
    return f'--hero1:{crest["hero1"]};--hero2:{crest["hero2"]}'


def _name(c):
    return c.get("name") or c.get("label") or "Campaign"


def _ids(snap):
    return {str(c.get("id")) for c in snap.get("campaigns") or [] if isinstance(c, dict) and c.get("id")}


# --- per-campaign settings, read from the snapshot (contract fields), junk read as the defaults
def _autonomy(sel):
    v = sel.get("autonomy")
    return v if isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= 5 else 3


def _coming(sel):
    """Order types the companion says are not built yet: shown disabled as "Coming soon"."""
    return sel.get("coming") if isinstance(sel.get("coming"), list) else ["recruit"]


def _caps(sel):
    caps = sel.get("caps") if isinstance(sel.get("caps"), dict) else {}
    return {k: caps.get(k) is True and k not in _coming(sel) for k in CAP_KEYS}


def _diplo(sel):
    d = sel.get("diplomacy_orders") if isinstance(sel.get("diplomacy_orders"), dict) else {}
    return {k: d.get(k, True) is not False for k in DIPLO_KEYS}  # contract default: all true


def _game_off(sel, key):
    caps = sel.get("game_caps") if isinstance(sel.get("game_caps"), dict) else {}
    return caps.get(key) is False


def types_on(sel):
    """The order types switched on, as (key, full name). Diplomacy with none of its orders ticked
    counts as off everywhere (settings page rule)."""
    caps, dip = _caps(sel), _diplo(sel)
    return [(k, n) for k, n, _ in CAP_ROWS if caps[k] and (k != "diplomacy" or any(dip.values()))]


# --- what the page is showing
def problem(snap, status_ok=True, status_message=""):
    """The one alert slot: (kind, provider, text) or None. last_error (chat time) first, then a
    failed test, then a companion older than the game, then any other setup refusal."""
    provider = snap.get("provider") if snap.get("provider") in PROVIDER_NAMES else None
    err = snap.get("last_error") or {}
    if err.get("kind") in ("key", "busy", "ollama"):
        return err["kind"], err.get("provider") or provider, ""
    probe = snap.get("probe") or {}
    if probe and not probe.get("ok") and probe.get("kind") in ("key", "busy", "ollama"):
        return probe["kind"], provider, ""
    if snap.get("old_app"):
        return "old_app", provider, ""
    if not status_ok and provider and status_message:
        return "other", provider, status_message
    return None


def view_for(snap):
    """new (first run), browse (the campaign browser) or home. No config loads as the old
    "claude" CLI path, which no player can pick, so anything outside PROVIDERS is not set up."""
    if snap.get("provider") not in PROVIDER_NAMES:
        return "new"
    if snap.get("start") == "browse" or not snap.get("selected"):
        return "browse"
    return "home"


def _alert(prob, token, cid, result=None):
    kind, provider, text = prob
    p = PROVIDER_NAMES.get(provider, "Gemini")
    form = ""
    if kind == "key":
        lead, rest = f"{p} stopped answering.", f" Paste a new {p} key below."
        field = "claude_key" if provider == "anthropic" else "gemini_key"
        form = (f'<form method="post" action="/setup" class="inline-key" style="margin-top:8px">{_hidden("token", token)}'
                f'{_hidden("c", cid or "")}{_hidden("from", "alert")}{_hidden("provider", provider or "gemini")}'
                f'<input class="keyin" name="{field}" aria-label="New {p} key" placeholder="Paste key" type="password" '
                f'autocomplete="off" spellcheck="false"><button class="btn" type="submit">Test key</button></form>'
                f'<p class="result" role="status" aria-live="polite">{e(result or "")}</p>')
    elif kind == "busy":
        lead, rest = f"{p} is busy right now.", " Alfred will try again on your next message."
    elif kind == "ollama":
        lead, rest = "Ollama isn't running.", " Open the Ollama app, then ask again."
    elif kind == "old_app":
        lead, rest = "This Alfred is older than your game.", (
            f' <a href="{a(RELEASES_URL)}" target="_blank" rel="noopener">Download the newest Alfred.</a>')
        return f'<div class="alert" role="alert">{ico("warn")}<div><b>{e(lead)}</b>{rest}</div></div>'
    else:
        lead, rest = str(text).replace(" \u2014 ", ", ").replace("\u2014", ","), ""
    return f'<div class="alert" role="alert">{ico("warn")}<div><b>{e(lead)}</b>{e(rest)}{form}</div></div>'


def _bar(pill, current=None, nav=True):
    pills = {"ready": '<span class="status">Ready</span>', "closed": '<span class="status off">Game closed</span>',
             "bad": '<span class="status bad">Needs attention</span>'}
    links = ""
    if nav:
        cur = {k: ' aria-current="page"' if current == k else "" for k in ("browse", "app")}
        links = (f'<nav class="navbtns" aria-label="Main"><a class="iconbtn" href="/" aria-label="Campaigns"{cur["browse"]}>'
                 f'{ico("grid")}<span class="lbl">Campaigns</span></a><a class="iconbtn" href="/?view=app" '
                 f'aria-label="App settings"{cur["app"]}>{ico("gear")}<span class="lbl gearlbl">App settings</span></a></nav>')
    return f'<div class="bar"><div class="logo">{LOGO}<b>Alfred</b></div>{pills.get(pill, "")}{links}</div>'


def _wars_short(wars):
    wars = [str(w) for w in (wars or []) if w]
    if not wars:
        return None
    return f"At war: {wars[0]}" + (f" and {len(wars) - 1} more" if len(wars) > 1 else "")


# ---------------------------------------------------------------- the campaign browser
def _card_when(c, campaigns, now):
    """Last played. Two saves of one faction at the same turn that would read the same are told
    apart by the exact date and time (11-30: his two Eataine turn 1 saves)."""
    w = _ago(c.get("last_seen"), now)
    twins = [x for x in campaigns if x is not c and x.get("id") != c.get("id") and _name(x) == _name(c)
             and x.get("turn") == c.get("turn") and _ago(x.get("last_seen"), now) == w]
    if twins:
        w = _month_day(c["last_seen"], with_time=True) if _isnum(c.get("last_seen")) else \
            f"Save …{str(c.get('id'))[-6:]}"
    return w


def _browse(snap, now):
    camps = sorted((c for c in snap.get("campaigns") or [] if isinstance(c, dict) and c.get("id")),
                   key=lambda c: -(c.get("last_seen") or 0))
    if not camps:
        return (f'<section class="card empty" aria-labelledby="empty-h"><span class="badge">{ico("grid", "ico l")}</span>'
                '<div><h2 id="empty-h" tabindex="-1">No campaigns yet.</h2><p>Start or load one in the game and it shows up '
                'here.</p></div></section>')
    r, past = camps[0], camps[1:]
    crest = crest_for(_crest_key(r))
    turn = f"Turn {r['turn']}" if r.get("turn") is not None else "Turn unknown"
    pills = f'<span class="pill">{e(turn)}</span>'
    when = _card_when(r, camps, now)
    if when:
        pills += f'<span class="pill">{ico("clock")}{e(when)}</span>'
    war = _wars_short(r.get("wars"))
    if war:
        pills += f'<span class="pill">{ico("sword")}{e(war)}</span>'
    out = (f'<section class="hero recent" style="{_band_style(crest)}" aria-labelledby="recent-name">{crest_svg(crest)}'
           f'<div><p class="kicker">Most recent</p><h2 id="recent-name" tabindex="-1">{e(_name(r))}</h2>'
           f'<div class="pills">{pills}</div></div><div class="act"><a class="btn big" href="/{_qs(r["id"])}">'
           f'{ico("play", "ico l")}Open<span class="sr-only"> {e(_name(r))}, {e(turn.lower())}</span></a></div></section>')
    if past:
        cards = ""
        for c in past:
            t = f"Turn {c['turn']}" if c.get("turn") is not None else "Turn unknown"
            w = _card_when(c, camps, now)
            whenspan = f'<span class="when">{ico("clock")}{e(w)}</span>' if w else ""
            cards += (f'<li data-name="{a(_name(c).lower())}"><a class="ccard" href="/{_qs(c["id"])}">'
                      f'{crest_svg(crest_for(_crest_key(c)), "cr")}<span><b>{e(_name(c))}</b><span class="facts">'
                      f'<span class="chip ghost">{e(t)}</span>{whenspan}</span></span></a></li>')
        # The filter and Show all need scripts: rendered hidden, the script shows them. Without
        # scripts every campaign is listed.
        out += (f'<section class="card" aria-labelledby="past-h"><div class="find"><h3 id="past-h">Past campaigns '
                f'<span class="muted" id="count">({len(past)})</span></h3><label class="search" hidden>{ico("search")}'
                '<span class="sr-only">Filter campaigns</span><input type="search" id="filter" placeholder="Filter by name">'
                f'</label></div><ul class="cgrid" id="cgrid">{cards}</ul><div class="find"><p class="muted" id="nomatch" '
                f'role="status"></p><button class="small" type="button" id="showall" hidden>Show all ({len(past)})</button>'
                '</div></section>')
    return out


# ---------------------------------------------------------------- the campaign band and home
def _band(sel, current, closed, now, saved=""):
    crest = crest_for(_crest_key(sel))
    meta = [f"Turn {sel['turn']}" if sel.get("turn") is not None else "Turn unknown",
            _wars_short(sel.get("wars")) or "At peace"]
    when = _ago(sel.get("last_seen"), now)
    if when:
        meta.append(("Last seen " if closed else "Updated ") + when)
    cid = sel.get("id")
    cur = {k: ' aria-current="page"' if current == k else "" for k in ("home", "log", "settings")}
    return (f'<header class="hero band" style="{_band_style(crest)}">{crest_svg(crest)}<div><h2 id="camp-h" tabindex="-1">'
            f'{e(_name(sel))}</h2><p class="meta"><span>{e(" · ".join(meta))}</span><span class="saved" id="saved" '
            f'role="status">{e(saved)}</span></p></div><nav aria-label="Campaign"><a class="back" href="/">{ico("grid")}'
            f'All campaigns</a><div class="tabs"><a class="tab" href="/{_qs(cid)}"{cur["home"]}>{ico("home")}Home</a>'
            f'<a class="tab" href="/{_qs(cid, "log")}"{cur["log"]}>{ico("scroll")}Orders</a>'
            f'<a class="tab" href="/{_qs(cid, "settings")}"{cur["settings"]}>{ico("sliders")}Settings</a></div></nav></header>')


def warnline(treasury, reserve, net):
    """The budget warnline, four cases (plan table)."""
    if not _isnum(treasury) or not _isnum(reserve):
        return ""
    losing = _isnum(net) and net < 0
    if treasury < reserve and losing:
        return (f"Treasury is {_num(reserve - treasury)} below your reserve and losing {_num(-net)} a turn. "
                "Alfred won't spend until it recovers.")
    if treasury < reserve:
        return f"Treasury is {_num(reserve - treasury)} below your reserve. Alfred won't spend until it recovers."
    if losing:
        return f"Losing {_num(-net)} a turn. Alfred keeps to your reserve."
    return ""


def _stats(sel):
    t, r, n = sel.get("treasury"), sel.get("reserve"), sel.get("net_income")
    calc = (f'<span class="calc">{_num(t)} treasury − {_num(r)} reserve</span>' if _isnum(t) and _isnum(r) else "")
    if _isnum(n):
        net = (f'<b class="pos">+{_num(n)}</b>' if n > 0 else f'<b class="neg">−{_num(-n)}</b>' if n < 0 else "<b>0</b>")
    else:
        net = "<b>?</b>"
    warn = warnline(t, r, n)
    return (f'<div class="stats" role="list" aria-label="Gold"><div class="stat main" role="listitem"><span class="badge gold">'
            f'{ico("coin", "ico l")}</span><b>{_num(sel.get("spendable"))}</b><small>Alfred may spend{calc}</small></div>'
            f'<div class="stat" role="listitem"><span class="badge">{ico("trend", "ico l")}</span>{net}<small>Income per turn'
            '</small></div></div>' + (f'<p class="warnline">{e(warn)}</p>' if warn else ""))


def _sentence(text):
    text = str(text or "").strip().rstrip(".")
    return (text[:1].upper() + text[1:] + ".") if text else ""


def _need_row(n):
    """aigen needs() says "has an empty building slot"; the row says "Empty building slot"."""
    text = str(n.get("text") or "")
    small = text[4:] if text.startswith("has ") else text
    small = small.replace(" to spend", "").replace("a skill point", "1 skill point").replace("an empty", "empty")
    small = small[:1].upper() + small[1:]
    icon, badge = ("warn", "badge warn") if n.get("warn") else ("skill", "badge gold") if "skill" in text \
        else ("slot", "badge gold")
    return (f'<li class="row"><span class="{badge}">{ico(icon, "ico l")}</span><span><b>{e(n.get("who") or "")}</b>'
            f'<small>{e(small)}</small></span><span></span></li>')


def _needs_card(sel, closed):
    found = [n for n in sel.get("needs") or [] if isinstance(n, dict)]
    more = [n for n in sel.get("needs_more") or [] if isinstance(n, dict)]
    head = f"As of turn {sel.get('turn')}" if closed else "Before End Turn"
    count = len(found) + len(more)
    end = f'<span class="end"><span class="chip gold">{count}</span></span>' if count else ""
    if found:
        rows = f'<ul class="rows">{"".join(_need_row(n) for n in found)}</ul>'
        if more:
            rows += (f'<details class="more"><summary>And {len(more)} more</summary><p class="muted">'
                     f'{e(" ".join(n.get("who", "") + " " + n.get("text", "") + "." for n in more))}</p></details>')
    else:
        rows = '<p class="none">Nothing to check.</p>'
    return f'<section class="card" aria-labelledby="todo-h"><h3 class="ch" id="todo-h">{ico("warn")}{e(head)}{end}</h3>{rows}</section>'


ORDER_ICONS = {"building": "build", "skill": "skill", "tax": "tax", "research": "book", "stance": "banner",
               "diplomacy": "treaty"}
KIND_CAP = {"building": "buildings", "skill": "skills", "tax": "taxes", "research": "research", "stance": "stances",
            "diplomacy": "diplomacy"}


def _effective_orders(orders, sel):
    """Order tags read the same records as Settings: a type switched off here or in the game's
    Mod Settings never shows as pending."""
    caps, names = _caps(sel), {k: n for k, n, _ in CAP_ROWS}
    out = []
    for o in orders:
        cap = KIND_CAP.get(o.get("kind"))
        if o.get("status") == "pending" and cap:
            if _game_off(sel, cap):
                o = {**o, "status": "refused", "why": f"{names[cap]}: Off in Mod Settings"}
            elif isinstance(sel.get("caps"), dict) and not caps.get(cap):
                o = {**o, "status": "refused", "why": f"{names[cap]}: off in Settings"}
        out.append(o)
    return out


def _done_word(o):
    return {"building": "Queued", "skill": "Learned"}.get(o.get("kind"), "Done")


ASK_WHY = "needs your yes"


def _status_key(o):
    """Fail closed: only "done" is applied. "unconfirmed" and any status this page does not know
    read as not confirmed, never green."""
    st = o.get("status")
    if st in ("done", "refused"):
        return st
    if st == "pending":
        return "ask" if str(o.get("why") or "").strip().rstrip(".").lower() == ASK_WHY else "pending"
    return "unconfirmed"


def _order_chip(o):
    k = _status_key(o)
    if k == "refused":
        return f'<span class="chip no">{ico("x")}Refused</span>'
    if k == "ask":
        return f'<span class="chip wait">{ico("bubble")}Needs your yes</span>'
    if k == "pending":
        return f'<span class="chip wait">{ico("hour")}Pending</span>'
    if k == "done":
        return f'<span class="chip ok">{ico("check")}{_done_word(o)}</span>'
    return f'<span class="chip gold">{ico("warn")}Not confirmed</span>'


def _order_small(o, closed, log=False):
    """log: the Orders page also shows cost and turns on a pending building (Home shows the place only)."""
    parts = [str(o["place"])] if o.get("place") else []
    k = _status_key(o)
    if k == "refused":
        parts.append((_sentence(o.get("why")) or "The game said no.").rstrip("."))
    elif k == "pending":
        if o.get("why"):
            parts.append(_sentence(o["why"]).rstrip("."))
        elif closed:
            parts.append("Unverified. The game closed before it answered")
    elif k == "unconfirmed":
        parts.append((_sentence(o.get("why")) or "The game did not show the change.").rstrip("."))
    if (k == "done" or (log and k == "pending" and not o.get("why") and not closed)) \
            and o.get("kind") == "building" and _isnum(o.get("cost")):
        turns = o.get("turns") if isinstance(o.get("turns"), int) else 1
        parts += [f"{_num(o['cost'])} gold", _plural(turns, "turn", "turns")]
    return " · ".join(parts)


def _more_summary(rest):
    groups = {}
    for o in rest:
        noun = {"building": ("building", "buildings"), "skill": ("skill point", "skill points")}.get(
            o.get("kind"), ("order", "orders"))
        k = _status_key(o)
        verb = {"refused": "refused", "pending": "waiting", "ask": "waiting for your yes",
                "unconfirmed": "not confirmed"}.get(k) or _done_word(o).lower()
        groups.setdefault((noun, verb), []).append(o)
    parts = []
    for (noun, verb), items in groups.items():
        whys = {str(i.get("why") or "").strip().rstrip(".").lower() for i in items}
        why = f" ({whys.pop()})" if len(whys) == 1 and "" not in whys and verb != "waiting for your yes" else ""
        parts.append(f"{_plural(len(items), *noun)} {verb}{why}")
    return ", ".join(parts) + "."


COUNT_ORDER = {"ok": 0, "no": 1, "gold": 2, "wait": 3, "ask": 4}
COUNT_ICONS = {"ok": "check", "no": "x", "gold": "warn", "wait": "hour", "ask": "bubble"}


def _count_chips(orders, applied=False, done=None):
    """One chip per status. applied: the Orders page's top row, which says "N applied" for every
    done order and carries icons. done: one word for every done order (past turns say "done");
    otherwise done orders are counted by their own word (queued, learned, done)."""
    counts = {}
    for o in orders:
        k = _status_key(o)
        key = {"refused": ("no", "refused"), "pending": ("wait", "pending"), "ask": ("ask", "needs your yes"),
               "unconfirmed": ("gold", "not confirmed")}.get(k) or ("ok", "applied" if applied else done or _done_word(o).lower())
        counts[key] = counts.get(key, 0) + 1
    out = ""
    for (c, w), n in sorted(counts.items(), key=lambda kv: COUNT_ORDER[kv[0][0]]):
        icon = ico(COUNT_ICONS[c]) if applied else ""
        out += f'<span class="chip {"wait" if c == "ask" else c}">{icon}{n} {w}</span>'
    return out


def _order_row(o, closed, log=False):
    """The confirmed order row. log: the Orders page, which adds the filter key and the time sent."""
    k = _status_key(o)
    small = _order_small(o, closed, log)
    if log and _isnum(o.get("at")):
        try:
            small = " · ".join(x for x in (small, time.strftime("%H:%M", time.localtime(o["at"]))) if x)
        except (ValueError, OverflowError, OSError):
            pass  # a nonsense time stamp: the row still shows, without a time
    auto = ' <span class="chip ghost">Auto</span>' if o.get("auto") is True else ""
    badge = "badge gold" if k == "ask" else "badge"
    dk = f' data-k="{k}"' if log else ""
    return (f'<li class="row"{dk}><span class="{badge}">{ico(ORDER_ICONS.get(o.get("kind"), "scroll"), "ico l")}</span>'
            f'<span><b>{e(o.get("what") or "Order")}</b>{auto}<small>{e(small)}</small></span>{_order_chip(o)}</li>')


def _orders_card(sel, closed):
    orders = _effective_orders([o for o in (sel.get("orders") or []) if isinstance(o, dict)], sel)
    orders.sort(key=lambda o: o.get("status") != "refused")  # refused first, otherwise as sent
    end = ""
    if orders:
        end = f'<span class="end">{_count_chips(orders)}</span>'
        body = f'<ul class="rows">{"".join(_order_row(o, closed) for o in orders[:5])}</ul>'
        if len(orders) > 5:
            body += (f'<details class="more"><summary>And {len(orders) - 5} more</summary>'
                     f'<p class="muted">{e(_more_summary(orders[5:]))}</p></details>')
    else:
        body = '<p class="none">No orders yet this turn. Ask Alfred in the game.</p>'
    return (f'<section class="card" aria-labelledby="ord-h"><h3 class="ch" id="ord-h">{ico("scroll")}Since your last End '
            f'Turn{end}</h3>{body}<a class="more" href="/{_qs(sel.get("id"), "log")}">All orders{ico("chev")}</a></section>')


def _order_log(sel):
    """The selected campaign's turns, newest first. An older daemon sends no order_log: one group
    from this turn's orders. A switched-off type turns pending into refused on the current turn
    only; past turns show what happened then."""
    log = sel.get("order_log")
    if not isinstance(log, list):
        log = [{"turn": sel.get("turn"), "orders": sel.get("orders") or []}]
    groups = []
    for g in log:
        if not isinstance(g, dict):
            continue
        rows = [o for o in (g.get("orders") or []) if isinstance(o, dict)]
        if not rows:
            continue
        if g.get("turn") == sel.get("turn"):
            rows = _effective_orders(rows, sel)
        groups.append((g.get("turn"), rows))
    groups.sort(key=lambda g: -g[0] if isinstance(g[0], int) else float("inf"))
    return groups


def _orders_page(sel, closed):
    groups = _order_log(sel)
    head = ('<div><div class="pagehead"><h2 id="olog-h" tabindex="-1">Orders</h2></div>'
            '<p class="muted" style="margin-top:4px">Every order is checked in the game after it runs.</p></div>')
    if not groups:
        return (f'<div class="stack" style="gap:16px"><section class="card" aria-labelledby="olog-h">{head}</section>'
                f'<div class="card empty"><span class="badge">{ico("scroll", "ico l")}</span><p><b>No orders yet.</b> '
                'Ask Alfred in the game.</p></div></div>')
    every = [o for _, rows in groups for o in rows]
    # The filter needs scripts: rendered hidden, the script shows it. Without scripts every turn
    # and row shows.
    opts = "".join(f'<label class="chipr"><input type="radio" name="ofilter" value="{v}"{" checked" if v == "all" else ""}>'
                   f'<span class="chipr-body">{n}</span></label>'
                   for v, n in (("all", "All"), ("refused", "Refused"), ("unconfirmed", "Not confirmed")))
    out = (f'<div class="stack" style="gap:16px"><section class="card" aria-labelledby="olog-h">{head}'
           f'<p class="chips">{_count_chips(every, applied=True)}</p><div class="find"><fieldset class="chips" '
           f'id="ofilter" hidden><legend class="sr-only">Show orders</legend>{opts}</fieldset><p class="muted" id="ocount" '
           f'role="status">{_plural(len(every), "order", "orders")}</p></div></section><div class="stack" id="oturns">')
    for i, (turn, rows) in enumerate(groups):
        t = f"Turn {turn}" if turn is not None else "Turn unknown"
        out += (f'<details class="card types"{" open" if i < 2 else ""}><summary><b>{e(t)}</b><span class="sumline">'
                f'{_count_chips(rows, done=None if turn == sel.get("turn") else "done")}</span>{ico("chev", "ico chev")}</summary><ul class="rows">'
                f'{"".join(_order_row(o, closed, log=True) for o in rows)}</ul></details>')
    return out + "</div></div>"


def _setup_line(sel):
    step = _autonomy(sel)
    on = types_on(sel)
    caps = _caps(sel)
    out = (f'<div class="setup"><span class="lab">Setup:</span><span class="chip ok">{ico("dial")}{e(STEPS[step - 1][1])}'
           '</span>')
    if step != 1:
        out += (f'<span class="chip ok">{ico("check")}'
                f'{e(_plural(len(on), "order type on", "order types on") if on else "No order types on")}</span>')
    for k, n, _ in CAP_ROWS:
        if caps[k] and _game_off(sel, k):
            out += f'<span class="chip no">{ico("warn")}{e(n)}: Off in Mod Settings</span>'
    if sel.get("cheats") is True:
        out += f'<span class="chip no">{ico("bolt")}Cheats on</span>'
    return out + f'<a class="more" href="/{_qs(sel.get("id"), "settings")}">Change{ico("chev")}</a></div>'


def _chat(sel):
    hist = [h for h in (sel.get("history") or []) if isinstance(h, dict)]
    if not hist:
        return f'<p class="askhint">{ASKHINT}</p>'
    last = hist[-1]
    rows = ""
    if last.get("you"):
        rows += f'<dt>You</dt><dd>{e(last["you"])}</dd>'
    if last.get("alfred"):
        rows += f'<dt>Alfred</dt><dd class="alf">{e(last["alfred"])}</dd>'
    return (f'<section aria-labelledby="chat-h" style="display:grid;gap:8px"><h3 class="ch" id="chat-h" style="padding:0 4px">'
            f'{ico("bubble")}Last chat</h3><dl class="chatline">{rows}</dl></section>')


def _home(sel, closed, now, result=None):
    out = ""
    if closed:
        out += (f'<div class="note-bar">{ico("clock")}Warhammer III is closed. Figures update next time you play.</div>')
    out += _band(sel, "home", closed, now) + _stats(sel)
    orders = _orders_card(sel, closed)
    # needs None: not the campaign in the live dump, so nothing is known (no Before End Turn card)
    out += f'<div class="grid2">{_needs_card(sel, closed)}{orders}</div>' if sel.get("needs") is not None else orders
    out += _setup_line(sel) + _chat(sel)
    if result:
        out += f'<p class="result" role="status" aria-live="polite">{e(result)}</p>'
    return out


def _done_card():
    return (f'<div class="done-card"><svg class="dot" aria-hidden="true" focusable="false"><use href="#d-done"/></svg>'
            f'<div><b>Alfred answered. You\'re all set.</b>Start Warhammer III, load a campaign and click {ASK} at the top '
            'left.<span class="muted" style="display:block;margin-top:8px">No Ask Alfred button? Tick Alfred and Mod '
            "Configuration Tool in the launcher's mod list.</span></div></div>")


# ---------------------------------------------------------------- campaign settings
def _sumline(sel, step):
    if step == 1:
        return '<span class="chip ghost">Advice only</span>'
    on = types_on(sel)
    if not on:
        return '<span class="chip ghost">None</span>'
    return "".join(f'<span class="chip no">{ico("warn")}{e(n)}</span>' if _game_off(sel, k) else
                   f'<span class="chip ok">{e(n)}</span>' for k, n in on)


def _campaign_settings(sel, token):
    cid = sel.get("id")
    name = _name(sel)
    step = _autonomy(sel)
    advice = step == 1
    caps, dip = _caps(sel), _diplo(sel)
    any_on = bool(types_on(sel))
    dis = " disabled" if advice else ""
    stops = "".join(
        f'<label class="stop"><input type="radio" name="autonomy" value="{n}" aria-describedby="m{n}"'
        f'{" checked" if n == step else ""}><span class="dot">{n}</span><span class="nm">{e(nm)}</span></label>'
        for n, nm, _ in STEPS)
    means = "".join(
        f'<p class="mean m{n}{" on" if n == step else ""}" id="m{n}"' + (f' data-full="{a(text)}"' if n >= 4 else "") + '>'
        + e(NO_ORDERS if n >= 4 and not any_on else text) + '</p>' for n, _, text in STEPS)
    dial = (f'<fieldset class="card dialbox span2"><legend class="sr-only">How much Alfred does</legend><h3 class="ch" '
            f'aria-hidden="true">{ico("dial")}How much Alfred does</h3><div class="dial" style="--p:{(step - 1) * 25}%">'
            f'{stops}</div>{means}</fieldset>')
    reserve = sel.get("reserve") if _isnum(sel.get("reserve")) else (sel.get("prefs") or {}).get("reserve_floor")
    reserve = max(int(reserve), MIN_RESERVE) if _isnum(reserve) else MIN_RESERVE
    treasury = sel.get("treasury")
    spend_line = (f'<br>Alfred may spend <b id="spendable">{_num(max(0, treasury - reserve))}</b> now.'
                  if _isnum(treasury) else "")
    res = (f'<section class="card" aria-labelledby="res-h"><h3 class="ch" id="res-h">{ico("lock")}Reserve</h3>'
           f'<div class="numrow"><input class="keyin" id="reserve" type="number" name="reserve_floor" min="{MIN_RESERVE}" '
           f'step="100" value="{reserve}" style="width:130px" aria-labelledby="res-h" aria-describedby="res-note"'
           + (f' data-treasury="{int(treasury)}"' if _isnum(treasury) else "") +
           f'><span class="unitlab">gold</span></div><p class="after" id="res-note">Never spent. Lowest 1,500.{spend_line}'
           '</p></section>')
    stance = sel.get("stance") if sel.get("stance") in dict((v, n) for v, n, _ in STANCES) else "balanced"
    choices = "".join(
        f'<label class="choice"><input type="radio" name="stance" value="{v}"{" checked" if v == stance else ""}>'
        f'<span class="choice-body">{ico(i, "ico l")}{e(n)}</span></label>' for v, n, i in STANCES)
    prio = (f'<fieldset class="card"><legend class="sr-only">Priority</legend><h3 class="ch" aria-hidden="true">{ico("flag")}'
            f'Priority</h3><div class="choices">{choices}</div></fieldset>')

    rows = ""
    for k, n, icon in CAP_ROWS:
        if k in _coming(sel):  # a switch with nothing behind it would be a promise: show it as coming
            rows += (f'<label class="opt dis"><span class="badge">{ico(icon, "ico l")}</span><span><b id="t-{k}">{e(n)}'
                     f'</b></span><span class="chip ghost" id="{k}-soon">Coming soon</span><input class="sw" '
                     f'type="checkbox" role="switch" aria-labelledby="t-{k}" aria-describedby="{k}-soon" disabled>'
                     '<span class="onoff" aria-hidden="true"></span></label>')
            continue
        chip_id = ""
        if k in ("buildings", "skills") and _game_off(sel, k):
            chip_id = f"off-{k}"
            chip = f'<span class="chip no" id="{chip_id}">{ico("warn")}Off in Mod Settings</span>'
        elif k in ("buildings", "skills") and (sel.get("game_caps") or {}).get(k) is True:
            chip = f'<span class="chip ghost">{ico("game")}Mod Settings: on</span>'
        else:
            chip = "<span></span>"
        extra = ' id="diplo" aria-controls="diplo-sub"' if k == "diplomacy" else ""
        rows += (f'<label class="opt"><span class="badge">{ico(icon, "ico l")}</span><span><b id="t-{k}">{e(n)}</b></span>'
                 f'{chip}<input class="sw" type="checkbox" role="switch" name="cap_{k}" value="on" data-n="{a(n)}"'
                 f'{" data-off" if chip_id else ""} aria-labelledby="t-{k}"'
                 + (f' aria-describedby="{chip_id}"' if chip_id else "")
                 + f'{extra}{" checked" if caps[k] else ""}{dis}><span class="onoff" aria-hidden="true"></span></label>')
        if k == "diplomacy":
            # Disabled inputs never post, so the presence marker is disabled with its boxes: a plain
            # Save can then never read "every order off" from boxes it could not send.
            ddis = " disabled" if advice or not caps["diplomacy"] else ""
            subs = "".join(
                f'<label><input type="checkbox" name="diplo_{dk}" value="on"{" checked" if dip[dk] else ""}{ddis}>{e(dn)}'
                '</label>' for dk, dn in DIPLO_ROWS if dk != "war")
            subs += (f'<label class="risky"><input type="checkbox" name="diplo_war" value="on" aria-describedby="war-risk"'
                     f'{" checked" if dip["war"] else ""}{ddis}>{ico("sword")}Declare war<span class="chip no" id="war-risk" '
                     f'style="margin-left:4px">{ico("warn")}Risky</span></label>')
            rows += (f'<fieldset class="subopts" id="diplo-sub"><legend class="sr-only">Diplomacy orders</legend>'
                     f'{_hidden("diplo_present", "1", disabled=bool(ddis))}{subs}<p class="note">{ico("bubble")}Asks you first. '
                     'They can refuse.</p></fieldset>')
    if "recruit" in _coming(sel):
        rows += (f'<label class="opt dis"><span class="badge">{ico("helm", "ico l")}</span><span><b id="t-recruit">Recruiting'
                 '</b></span><span class="chip ghost" id="recruit-soon">Coming soon</span><input class="sw" type="checkbox" '
                 'role="switch" aria-labelledby="t-recruit" aria-describedby="recruit-soon" disabled>'
                 '<span class="onoff" aria-hidden="true"></span></label>')
    conflict = any(caps[k] and _game_off(sel, k) for k in CAP_KEYS)
    types = (f'<section class="card span2 typescard{" dim" if advice else ""}" id="typescard" aria-labelledby="types-h">'
             f'<h3 class="ch" id="types-h">{ico("check")}Allowed orders</h3><details class="types" id="types"'
             f'{" open" if conflict else ""}><summary><span class="sumline" id="sumline">{_sumline(sel, step)}</span>'
             f'{ico("chev", "ico chev")}</summary><div class="opts">{_hidden("caps_present", "1", disabled=advice)}{rows}'
             '</div></details></section>')
    cheats_on = sel.get("cheats") is True
    cheats = (f'<section class="card cheats span2{" on" if cheats_on else ""}" id="cheatcard" aria-labelledby="cheat-h">'
              f'<h3 class="ch" id="cheat-h">{ico("bolt")}Cheats</h3><label class="cheatrow"><span class="badge warn">'
              f'{ico("bolt", "ico l")}</span><span><b id="t-cheats">Cheats</b><small id="cheat-note">Asks in chat each time.'
              f'</small></span>{_hidden("cheats", "off")}<input class="sw" type="checkbox" role="switch" name="cheats" '
              f'value="on" id="cheats" aria-labelledby="t-cheats" aria-describedby="cheat-note" '
              f'data-ask="{a(CHEATS_CONFIRM.format(name=name))}"{" checked" if cheats_on else ""}>'
              '<span class="onoff" aria-hidden="true"></span></label><ul class="unlocks" aria-label="Cheats unlock">'
              f'<li>{ico("coin")}Free gold</li><li>{ico("build")}Instant builds</li><li>{ico("branch")}Forced peace</li>'
              f'<li>{ico("shields")}Forced confederation</li></ul></section>')
    return (f'<form class="sgrid" method="post" action="/prefs" id="cform">{_hidden("token", token)}{_hidden("c", cid)}'
            f'{dial}{res}{prio}{types}{cheats}<noscript><div class="span2"><button class="btn" type="submit" formnovalidate>Save</button>'
            '</div></noscript></form>')


# ---------------------------------------------------------------- app settings and first run
def _tiles(checked):
    return "".join(
        f'<label class="tile"><input type="radio" name="provider" value="{v}"{" checked" if v == checked else ""}>'
        f'<span class="tile-body">{TICK}<span class="mono" aria-hidden="true">{ico(TILE_ICONS[v], "ico l")}</span><span>'
        f'<b>{label}</b>{TILE_NOTES[v]}</span></span></label>' for v, label in PROVIDERS)


def _new_form(token, checked, result):
    return (f'<div class="hero" style="grid-template-columns:auto minmax(0,1fr)">{WELCOME_CREST}<div><h2 tabindex="-1">'
            'Welcome</h2><div class="pills"><span class="pill">Two steps to set up.</span></div></div></div>'
            f'<div class="card"><form method="post" action="/setup" class="steps">{_hidden("token", token)}'
            f'{_hidden("from", "new")}<fieldset class="step1"><legend class="steplegend"><span class="num">1</span><b>Pick who '
            f'answers in the game</b></legend><div class="tiles">{_tiles(checked)}</div></fieldset>'
            '<div class="step only-gemini"><span class="num">2</span><div><b>Add your Gemini key</b><div class="inline-key" '
            f'style="margin-top:8px"><a class="getkey" href="{a(GEMINI_KEY_URL)}" target="_blank" rel="noopener">Get a free '
            'key</a><input class="keyin" name="gemini_key" aria-label="Gemini key" placeholder="Then paste it here" '
            'type="password" autocomplete="off" spellcheck="false"><button class="btn" type="submit">Test key</button></div>'
            '<p class="muted" style="margin-top:8px">Paste your key, then Test key. Stays on this computer.</p></div></div>'
            '<div class="step only-anthropic"><span class="num">2</span><div><b>Add your Claude key</b><div class="inline-key" '
            f'style="margin-top:8px"><a class="getkey" href="{a(CLAUDE_KEY_URL)}" target="_blank" rel="noopener">Get a Claude '
            'key</a><input class="keyin" name="claude_key" aria-label="Claude key" placeholder="Then paste it here" '
            'type="password" autocomplete="off" spellcheck="false"><button class="btn" type="submit">Test key</button></div>'
            '<p class="muted" style="margin-top:8px">Paste your key, then Test key. Stays on this computer.</p></div></div>'
            '<div class="step only-ollama"><span class="num">2</span><div><b>Check Ollama</b><div class="inline-key" '
            'style="margin-top:8px"><button class="btn" type="submit">Test Ollama</button></div><p class="muted" '
            'style="margin-top:8px">No key needed. Failed? Open Ollama, retry.</p></div></div>'
            f'<p class="result" role="status" aria-live="polite">{e(result or "")}</p></form>'
            f'<p class="muted">Chat in the game: {ASK}, top left.</p></div>')


def _key_block(provider, saved):
    p = PROVIDER_NAMES[provider]
    field = "claude_key" if provider == "anthropic" else "gemini_key"
    head = f'<h3 class="ch">{ico("key")}{p} key</h3>'
    if saved:
        return (f'<div class="only-{provider} stack">{head}<div class="keyrow">{ico("check")}Saved on this computer<span '
                f'class="sp"><button class="small danger" type="submit" formaction="/forget_key" formmethod="post" '
                f'formnovalidate name="forget" value="{provider}" data-ok="Forget key" '
                f'data-confirm="{a(FORGET_CONFIRM.format(p=p))}">Forget key</button></span></div><details class="replace">'
                f'<summary>Replace key</summary><div class="inline-key" style="margin-top:8px"><input class="keyin" '
                f'name="{field}" aria-label="New {p} key" placeholder="Paste key" type="password" autocomplete="off" '
                'spellcheck="false"></div></details></div>')
    url, words = (CLAUDE_KEY_URL, "Get a Claude key") if provider == "anthropic" else (GEMINI_KEY_URL, "Get a free key")
    return (f'<div class="only-{provider} stack">{head}<div class="inline-key"><a class="getkey" href="{a(url)}" '
            f'target="_blank" rel="noopener">{words}</a><input class="keyin" name="{field}" aria-label="{p} key" '
            'placeholder="Paste key" type="password" autocomplete="off" spellcheck="false"></div></div>')


def _app_settings(snap, token, checked, result, stop_available):
    saved_provider = snap.get("provider")
    model = snap.get("model") if saved_provider == "anthropic" and snap.get("model") in CLAUDE_NOTES \
        else DEFAULT_MODELS["anthropic"]
    effort = snap.get("effort") if saved_provider == "anthropic" and snap.get("effort") in EFFORT_NOTES else "low"
    keys = snap.get("keys_saved") or {}
    if not keys and saved_provider in ("gemini", "anthropic"):
        keys = {saved_provider: bool(snap.get("key_saved"))}
    chips = "".join(
        f'<label class="chipr"><input type="radio" name="claude_model" value="{v}"{" checked" if v == model else ""}>'
        f'<span class="chipr-body">{CLAUDE_NOTES[v][0]}<small>{e(CLAUDE_NOTES[v][1])}</small></span></label>'
        for v, _ in CLAUDE_MODELS)
    efforts = "".join(
        f'<label class="chipr"><input type="radio" name="claude_effort" value="{v}"{" checked" if v == effort else ""}>'
        f'<span class="chipr-body">{label}' + (f'<small>{EFFORT_NOTES[v]}</small>' if EFFORT_NOTES[v] else "")
        + '</span></label>' for v, label in CLAUDE_EFFORTS)
    legend_note = '<span class="muted" style="font:12px var(--body);letter-spacing:0;text-transform:none">· cost per message</span>'
    out = (f'<form class="card" method="post" action="/setup" style="gap:24px">{_hidden("token", token)}{_hidden("from", "app")}'
           # Enter in a field submits the first submit button: make that Save, never Forget key
           '<button type="submit" class="sr-only" tabindex="-1" aria-hidden="true">Save and test</button>'
           '<div class="pagehead"><h2 tabindex="-1">App settings</h2><span class="muted">All campaigns</span></div>'
           f'<fieldset class="stack"><legend class="ch" style="margin-bottom:8px">{ico("bulb")}Who answers</legend>'
           f'<div class="tiles">{_tiles(checked)}</div></fieldset>'
           f'<fieldset class="only-anthropic stack"><legend class="ch" style="margin-bottom:8px">{ico("bulb")}Claude model '
           f'{legend_note}</legend><div class="chips">{chips}</div></fieldset>'
           f'<fieldset class="only-anthropic stack"><legend class="ch" style="margin-bottom:8px">{ico("clock")}Thinking time'
           f'</legend><div class="chips">{efforts}</div></fieldset>'
           f'{_key_block("gemini", keys.get("gemini"))}'
           f'<div class="only-ollama"><h3 class="ch">{ico("key")}Ollama</h3><p style="margin-top:8px">No key needed.</p></div>'
           f'{_key_block("anthropic", keys.get("anthropic"))}')
    probe = snap.get("probe") or {}
    if result:
        status = f'<span class="saved" role="status" style="color:var(--ink)">{e(result)}</span>'
    elif probe.get("ok") and saved_provider in PROVIDER_NAMES:  # only for the saved provider; :has hides it on a switch
        status = f'<span class="saved only-{saved_provider}" role="status">{ico("check")}Last test passed</span>'
    else:
        status = '<span class="saved" role="status"></span>'
    out += f'<div class="saverow"><button class="btn" type="submit">Save and test</button>{status}</div>'
    if stop_available:
        out += ('<div class="danger-zone">Stopping keeps campaigns and keys.<button class="small danger" type="submit" '
                'formaction="/stop" formmethod="post" formnovalidate data-ok="Stop Alfred" '
                f'data-confirm="{a(STOP_CONFIRM)}">{ico("power")}Stop Alfred</button></div>')
    return out + "</form>"


def _doc(inner, poll=False, refresh=False):
    meta = '<noscript><meta http-equiv="refresh" content="30"></noscript>' if refresh else ""
    poll_attr = ' data-poll="1"' if poll else ""
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, '
            f'initial-scale=1"><title>Alfred</title>{meta}<style>{CSS}</style></head><body>{ICONS}<div class="wrap">'
            f'<div class="app"><div id="live"{poll_attr}>{inner}</div>{DIALOG}</div></div>'
            f'<script>{JS}</script></body></html>')


def _main(body):
    return f'<main class="body">{body}</main>'


def _page(status_ok, status_message, token, *, view=None, dashboard=None, result=None, provider=None,
          alert_result=None, stop_available=True, now=None):
    """The whole page for one snapshot. view: None (chosen from the snapshot), "browse", "home",
    "settings" (the campaign's settings), "app", "new" or "done". provider: the tile to pre-check
    (a posted one after a failed test)."""
    snap = dashboard or {}
    if snap.get("provider") not in PROVIDER_NAMES:
        view = "new"
    view = view or view_for(snap)
    sel = snap.get("selected") or {}
    cid = sel.get("id")
    if view == "settings" and not cid:  # no campaign to show: the settings that apply to all campaigns
        view = "app"
    if view in ("home", "log") and not cid:
        view = "browse"
    checked = provider if provider in PROVIDER_NAMES else (snap.get("provider") if snap.get("provider") in PROVIDER_NAMES
                                                           else "gemini")
    if view == "new":
        return _doc(_bar(None, nav=False) + _main(_new_form(token, checked, result)))
    prob = problem(snap, status_ok, status_message)
    closed = snap.get("game_running") is False
    pill = "bad" if prob else "closed" if closed else "ready"
    if view == "app":
        return _doc(_bar(pill, "app") + _main(_app_settings(snap, token, checked, result, stop_available)))
    if view == "settings":
        return _doc(_bar(pill) + _main(_band(sel, "settings", closed, now, saved=result or "")
                                       + _campaign_settings(sel, token)))
    if view == "log":  # never polled: a re-render would reset the filter
        return _doc(_bar(pill) + _main(_band(sel, "log", closed, now) + _orders_page(sel, closed)))
    body = _alert(prob, token, cid, alert_result) if prob else ""
    if view == "done":
        return _doc(_bar(pill, "browse") + _main(body + _done_card()))
    if view == "browse":
        # never polled: a re-render would wipe the filter text and Show all
        return _doc(_bar(pill, "browse") + _main(body + _browse(snap, now)
                                                 + (f'<p class="result" role="status">{e(result)}</p>' if result else "")))
    body += _home(sel, closed, now, result)
    has_form = prob is not None and prob[0] == "key"  # never refresh over a half-pasted key
    return _doc(_bar(pill) + _main(body), poll=not has_form, refresh=not has_form)


def confirm_page(token, path, text, ok_label, fields, back):
    """The one-line confirm page a dangerous button gets when scripts are off. fields: a dict or
    (name, value) pairs, carried forward as hidden fields."""
    pairs = fields.items() if isinstance(fields, dict) else fields
    hidden = "".join(_hidden(k, v) for k, v in pairs)
    return _doc(f'{_bar(None, nav=False)}<main class="body"><div class="card"><h2 class="sr-only" tabindex="-1">Confirm</h2>'
                f'<p>{e(text)}</p><form method="post" action="{a(path)}" class="saverow">{_hidden("token", token)}{hidden}'
                f'{_hidden("confirmed", "1")}<button class="small danger" type="submit">{e(ok_label)}</button>'
                f'<a class="small" href="{a(back)}">Cancel</a></form></div></main>')


def test_line(kind, provider, message=""):
    if kind in TEST_LINES:
        return TEST_LINES[kind].format(p=PROVIDER_NAMES.get(provider, "Gemini"))
    return str(message or "The test failed.").replace("\u2014", ",")


class Handler(http.server.BaseHTTPRequestHandler):
    server_version = "Alfred/1"
    protocol_version = "HTTP/1.1"

    def log_message(self, *a, **kw):
        pass  # ponytail: quiet by default; swap for real logging if debugging needs it

    def _reject(self, code, text=None):
        body = text.encode("utf-8") if text else \
            {403: b"forbidden", 400: b"bad request", 413: b"too large"}.get(code, b"not found")
        self.send_response(code)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _no_content(self):
        self.send_response(204)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _send_html(self, body_str, code=200):
        body = body_str.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _status(self):
        try:
            return self.server.check_setup_fn()
        except Exception as e:  # never let a status probe crash the page
            return False, f"status check failed: {e}"

    def _dashboard(self, selected=None):
        if self.server.dashboard_fn is None:
            return {}
        try:
            return self.server.dashboard_fn(selected) or {}
        except Exception:
            return {"config_error": "Dashboard data is temporarily unavailable."}

    def _render(self, *, selected=None, view=None, code=200, **kw):
        """view None: the campaign's home when `selected` is a campaign Alfred knows, else the browser."""
        ok, message = self._status()
        snap = self._dashboard(selected)
        known = bool(selected) and str(selected) in _ids(snap)
        if view in (None, "home", "settings", "log"):
            view = (view or "home") if known else "browse"
        self._send_html(_page(ok, message, self.server.token, view=view, dashboard=snap,
                              stop_available=self.server.stop_fn is not None, **kw), code=code)

    def do_GET(self):
        if not _host_ok(self.headers.get("Host")):
            return self._reject(403)
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/health":
            body = b"alfred\n"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if parsed.path not in ("/", "/settings"):
            return self._reject(404)
        q = urllib.parse.parse_qs(parsed.query)
        selected = (q.get("c") or q.get("campaign") or [None])[0]
        view = (q.get("view") or [None])[0]
        if parsed.path == "/settings" or view == "app":  # /settings: the old address of the setup page
            return self._render(view="app")
        self._render(selected=selected, view=view if view in ("settings", "log") else None)

    # ponytail: 64KB is generous for a form post of provider/model/key; nothing this page
    # collects needs more, so a bigger claim is refused before it's read.
    MAX_BODY = 64 * 1024

    def _read_body(self):
        """Parses Content-Length defensively, before any token/setup work. Returns the raw
        body bytes, or None after already sending an error response."""
        raw_length = self.headers.get("Content-Length")
        try:
            length = int(raw_length) if raw_length is not None else 0
        except ValueError:
            self._reject(400)
            return None
        if length < 0 or length > self.MAX_BODY:
            self._reject(413)
            return None
        return self.rfile.read(length) if length else b""

    def do_POST(self):
        if not _host_ok(self.headers.get("Host")):
            return self._reject(403)
        raw = self._read_body()
        if raw is None:
            return
        fields = urllib.parse.parse_qs(raw.decode("utf-8", errors="replace"), keep_blank_values=True)
        # cheats posts a hidden "off" then the switch's "on": the last value is the switch
        f = {k: v[-1] if k == "cheats" else v[0] for k, v in fields.items()}
        if not secrets.compare_digest(f.get("token", ""), self.server.token):
            return self._reject(403)
        path = urllib.parse.urlparse(self.path).path
        handler = {"/setup": self._handle_setup, "/prefs": self._handle_prefs, "/test-model": self._handle_test_model,
                   "/forget_key": self._handle_forget_key, "/stop": self._handle_stop}.get(path)
        if handler is None:
            return self._reject(404)
        return handler(f)

    def _reserve(self, f, snap):
        """(value, None) or (None, error). The campaign must be one Alfred knows, so the reserve
        can never land on the wrong campaign."""
        cid = f.get("c") or ""
        if not cid or cid not in _ids(snap):
            return None, UNKNOWN_CAMPAIGN
        try:
            value = int(float(f.get("reserve_floor", "")))
        except (ValueError, OverflowError):  # OverflowError: "inf"
            return None, "The reserve must be a number of gold."
        return max(value, MIN_RESERVE), None

    def _save_changes(self, cid, changes):
        """-> (ok, message). save_prefs_fn when the daemon gives one; else the reserve-only path."""
        try:
            if self.server.save_prefs_fn is not None:
                res = self.server.save_prefs_fn(cid, changes)
                return res if isinstance(res, tuple) and len(res) == 2 else (True, "")
            if self.server.save_reserve_fn is not None and set(changes) == {"reserve_floor"}:
                self.server.save_reserve_fn(cid, changes["reserve_floor"])
                return True, ""
        except Exception:
            return False, "Couldn't save. Try again."
        return False, "Saving settings is unavailable."

    def _handle_prefs(self, f):
        """Contract: POST /prefs. Only the fields present change. 204 for an autosave fetch, else
        the campaign's settings page."""
        autosave = self.headers.get("X-Alfred-Autosave") == "1"
        cid = f.get("c") or ""
        snap = self._dashboard(cid or None)
        camps = {str(c.get("id")): c for c in snap.get("campaigns") or [] if isinstance(c, dict) and c.get("id")}

        def fail(msg):
            if autosave:
                return self._reject(400, msg)
            return self._render(selected=cid if cid in camps else None, view="settings" if cid in camps else "browse",
                                result=msg, code=400)

        if not cid or cid not in camps:
            return fail(UNKNOWN_CAMPAIGN)
        changes = {}
        if "reserve_floor" in f:
            value, err = self._reserve(f, snap)
            if err:
                return fail(err)
            changes["reserve_floor"] = value
        if f.get("stance") in dict((v, n) for v, n, _ in STANCES):
            changes["stance"] = f["stance"]
        if "autonomy" in f:
            try:
                step = int(f["autonomy"])
            except ValueError:
                step = 0
            if 1 <= step <= 5:
                changes["autonomy"] = step
        if f.get("caps_present") == "1":  # an absent cap_<name> with caps_present means off
            changes["capabilities"] = {k: f.get(f"cap_{k}") == "on" for k in CAP_KEYS}
        if f.get("diplo_present") == "1":
            changes["diplomacy_orders"] = {k: f.get(f"diplo_{k}") == "on" for k in DIPLO_KEYS}
        if "cheats" in f:
            want = f["cheats"] == "on"
            if want and f.get("cheats_confirmed") != "1":
                if camps[cid].get("cheats") is not True:  # turning on needs a confirm first
                    if autosave:
                        return fail("Cheats need a confirm first.")
                    carry = [(k, v) for k, v in f.items() if k in PREFS_FIELDS or k.startswith(("cap_", "diplo_"))]
                    return self._send_html(confirm_page(
                        self.server.token, "/prefs", CHEATS_CONFIRM.format(name=_name(camps[cid])), "Turn on",
                        carry + [("cheats_confirmed", "1")], f"/?c={urllib.parse.quote(cid)}&view=settings"))
                # already on: nothing to change (sending it unconfirmed would switch it off)
            else:
                changes["cheats"] = want
                if want:
                    changes["cheats_confirmed"] = True
        if changes:
            ok, msg = self._save_changes(cid, changes)
            if not ok:
                return fail(msg or "Couldn't save. Try again.")
        if autosave:
            return self._no_content()
        self._render(selected=cid, view="settings", result="Saved.")

    def _handle_setup(self, f):
        cid = f.get("c") or None
        origin = f.get("from") if f.get("from") in ("new", "settings", "app", "alert") else "app"
        snap = self._dashboard(cid)
        provider = f.get("provider", "")

        def back(msg, posted=None, ok=False):
            if origin == "alert":
                return self._render(selected=cid, alert_result=None if ok else msg, result=msg if ok else None)
            if origin == "new":
                return self._render(view="done") if ok else self._render(view="new", result=msg, provider=posted)
            return self._render(view="app", result=msg, provider=posted)

        saved_note = ""
        if "reserve_floor" in f:  # the reserve always saves; it never needs a test
            value, err = self._reserve(f, snap)
            if err:
                return self._render(view="app", result=err, code=400)
            ok, _ = self._save_changes(cid, {"reserve_floor": value})
            if ok:
                saved_note = "Saved."
        model = DEFAULT_MODELS.get(provider)
        if not model:
            return back("Choose Gemini, Claude or Ollama.")
        payload = {"provider": provider, "model": model}
        if provider == "anthropic":  # absent or unknown values keep the saved pick, else the defaults
            saved_model = snap.get("model") if snap.get("provider") == "anthropic" else None
            saved_effort = snap.get("effort") if snap.get("provider") == "anthropic" else None
            picked, effort = f.get("claude_model", ""), f.get("claude_effort", "")
            payload["model"] = picked if picked in dict(CLAUDE_MODELS) else (
                saved_model if saved_model in dict(CLAUDE_MODELS) else model)
            payload["effort"] = effort if effort in dict(CLAUDE_EFFORTS) else (
                saved_effort if saved_effort in dict(CLAUDE_EFFORTS) else "low")
        key = (f.get("claude_key") if provider == "anthropic" else f.get("gemini_key") if provider == "gemini" else "") \
            or (f.get("api_key", "") if provider != "ollama" else "")
        if key:
            payload["api_key"] = key
        probe = snap.get("probe") or {}
        same = (provider == snap.get("provider") and payload["model"] == snap.get("model")
                and (provider != "anthropic" or payload["effort"] == (snap.get("effort") or "low")) and not key)
        if same and (probe.get("ok") or saved_note):  # nothing changed: no call, so no paid message
            return back(saved_note or "Saved.", ok=True)
        keys = snap.get("keys_saved") or {}
        has_key = keys.get(provider) or (provider == snap.get("provider") and snap.get("key_saved"))
        if provider != "ollama" and not key and not has_key:
            return back(TEST_LINES["empty"], posted=provider)
        try:
            res = self.server.apply_setup_request(payload)
        except ValueError as err:
            return back(str(err), posted=provider)
        ok, kind, message = res if isinstance(res, tuple) else (True, None, "")
        if ok:
            return back("Test passed.", ok=True)
        line = test_line(kind, provider, message)
        if snap.get("provider") in PROVIDER_NAMES:
            line += " Your old setup is still on."
        return back(line, posted=provider)

    def _handle_test_model(self, f):
        if self.server.test_model_fn is None:
            return self._render(view="app", result="Model testing is unavailable.")
        ok, message = self.server.test_model_fn()
        self._render(view="app", result="Test passed." if ok else message)

    def _handle_forget_key(self, f):
        provider = f.get("forget") if f.get("forget") in ("gemini", "anthropic") else None
        if provider is None or self.server.forget_api_key_fn is None:
            return self._render(view="app", result="Forgetting the key is unavailable.", code=400)
        if f.get("confirmed") != "1":
            p = PROVIDER_NAMES[provider]
            return self._send_html(confirm_page(self.server.token, "/forget_key", FORGET_CONFIRM.format(p=p), "Yes",
                                                {"forget": provider}, "/?view=app"))
        self.server.forget_api_key_fn(provider)  # every other Settings field is ignored here
        self._render(view="app", result=f"{PROVIDER_NAMES[provider]} key forgotten.")

    def _handle_stop(self, f):
        if self.server.stop_fn is None:
            return self._send_html("Stopping is not available in this mode.", code=404)
        if f.get("confirmed") != "1":
            return self._send_html(confirm_page(self.server.token, "/stop", STOP_CONFIRM, "Yes", {}, "/?view=app"))
        self.server.stop_fn()
        self._send_html(_doc(f'<div class="bar"><div class="logo">{LOGO}<b>Alfred</b></div>'
                             '<span class="status off">Stopped</span></div><main class="body"><div class="note-bar">'
                             'Alfred is stopped. Open the Alfred app to start it again.</div></main>'))


class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def start(data_dir_path, apply_setup_request, stop_fn, check_setup_fn,
          dashboard_fn=None, test_model_fn=None, forget_api_key_fn=None,
          host="127.0.0.1", save_reserve_fn=None, save_prefs_fn=None):
    """Starts the web UI on an ephemeral 127.0.0.1 port in a background thread and
    records port+token at <data_dir_path>/webui.json (0600). Returns (server, thread,
    port, token); server.shutdown() stops it. apply_setup_request may return
    (ok, kind, message): the setup is then kept only on ok (aigen.save_setup).
    save_prefs_fn(campaign_id, changes) -> (ok, message) saves a campaign's settings (contract:
    docs/plans/2026-11-30-settings-build-contract.md); without it only the reserve saves, through
    save_reserve_fn(campaign_id, value)."""
    server = Server((host, 0), Handler)
    server.token = secrets.token_urlsafe(24)
    server.apply_setup_request = apply_setup_request
    server.stop_fn = stop_fn
    server.check_setup_fn = check_setup_fn
    server.dashboard_fn = dashboard_fn
    server.test_model_fn = test_model_fn
    server.forget_api_key_fn = forget_api_key_fn
    server.save_reserve_fn = save_reserve_fn
    server.save_prefs_fn = save_prefs_fn
    port = server.server_address[1]
    _write_info(data_dir_path, port, server.token)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, port, server.token


def url_for(port, token=None, path="/"):
    """token is unused (kept for call-site compatibility): the page never needs it in the
    URL, since GET / requires no token and the token reaches the POST routes only through
    the hidden field the page itself renders."""
    return f"http://127.0.0.1:{port}{path}"

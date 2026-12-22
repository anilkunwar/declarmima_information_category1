"""
Qwen-Only Two-Stage Refactor: Qwen4 Plans -> Qwen4 Patches
==========================================================
Pipeline (ONE resident model - no VRAM thrashing on a single 48 GB GPU):
  1. Qwen4 (thinking=high) analyzes code + request -> REASONING + CHANGE PLAN
  2. The SAME warm Qwen4 (keep_alive=-1) converts the plan -> SEARCH/REPLACE patches
  3. Patches applied cumulatively with full verbosity + syntax gate
  4. Backup created before first disk write; deleted ONLY on explicit confirmation

Fixes vs the dual-model version:
  * One model for both stages, keep_alive=-1 -> weights never evicted between stages
  * Excerpts are CLEAN source (no "L123:" prefixes) -> SEARCH matches verbatim
  * Tolerant SEARCH/REPLACE regex (CRLF / trailing spaces) + line-prefix stripping
  * Backup deleted ONLY via explicit "Confirm & delete" button (or Clear all)
  * Per-file disk paths & backups; atomic writes; Undo/Revert sync to disk

Auto-discovers ANY .py file in ./basefile/ (no filename needed).
Requires: ollama serve && ollama pull qwen4:35b-a3b
"""
import streamlit as st
import ollama
import difflib
import ast
import json
import os
import re
import time
import tempfile
import subprocess
import shutil
from datetime import datetime
from typing import Optional, Tuple, List

st.set_page_config(page_title="Qwen-Only Refactor", page_icon="🧠", layout="wide")

# ============================================================================
# CONSTANTS
# ============================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASEFILE_DIR = os.path.join(SCRIPT_DIR, "basefile")

QWEN_MODEL = "qwen4:35b-a3b"      # single model for BOTH stages
KEEP_ALIVE = -1                   # weights stay resident in VRAM indefinitely
PATCH_TEMPERATURE = 0.2           # low temp for verbatim transcription
THINK_LEVELS = ["off", "low", "high", "xhigh"]
NUM_CTX_CHOICES = [8192, 16384, 32768, 65536]

VERBOSITY_LEVELS = ["silent", "normal", "verbose", "debug"]
LARGE_FILE_THRESHOLD = 2000
CONTEXT_WINDOW_LINES = 300
MAX_EXCERPT_CHARS = 40_000
FILE_MAP_MAX_LINES = 500
DISPLAY_PAGE_LINES = 4000

EXT_LANG = {
    "py": "python", "js": "javascript", "ts": "typescript", "tsx": "typescript",
    "jsx": "javascript", "sh": "bash", "md": "markdown", "yml": "yaml",
    "yaml": "yaml", "json": "json", "html": "html", "css": "css", "sql": "sql",
    "rs": "rust", "go": "go", "java": "java", "c": "c", "cpp": "cpp",
    "h": "c", "hpp": "cpp", "rb": "ruby", "txt": "text", "diff": "diff",
}

# Tolerant: CRLF, trailing spaces on marker lines, 7+ marker characters
AIDER_PATTERN = re.compile(
    r"<<<<<<<+[ \t]*SEARCH[ \t]*\r?\n(.*?)\r?\n[ \t]*=======[ \t]*\r?\n(.*?)\r?\n[ \t]*>>>>>>>+[ \t]*REPLACE",
    re.DOTALL,
)
JSON_MOD_PATTERN = re.compile(r"<!--\s*MODIFICATION\s*\n(.*?)\n\s*-->", re.DOTALL)
DIFF_FENCE_PATTERN = re.compile(r"```diff\s*\n(.*?)```", re.DOTALL)
LINE_PREFIX_RE = re.compile(r"^\s*L\d+:\s?")


# ============================================================================
# INLINE PROGRESS RENDERER
# ============================================================================
class InlineProgress:
    COLORS = {"info": "#1565c0", "success": "#2e7d32", "warning": "#ef6c00",
              "error": "#c62828", "debug": "#6a1b9a", "stage": "#00695c",
              "plan": "#e65100", "patch": "#1a237e"}
    ICONS = {"info": "ℹ️", "success": "✅", "warning": "⚠️", "error": "❌",
             "debug": "🔬", "stage": "🔄", "plan": "🧠", "patch": "🔧"}

    def __init__(self, container, verbosity: str = "verbose"):
        self.container = container
        self.verbosity = verbosity
        self._ph = container.empty()
        self._msgs: List[str] = []
        self._t0 = time.perf_counter()

    def _show(self, level: str) -> bool:
        order = {"silent": 0, "normal": 1, "verbose": 2, "debug": 3}
        return order.get(level, 1) <= order.get(self.verbosity, 2)

    def emit(self, msg: str, level: str = "info"):
        if not self._show(level):
            return
        ts = f"{time.perf_counter() - self._t0:7.3f}s"
        icon = self.ICONS.get(level, "•")
        color = self.COLORS.get(level, "#333")
        html = (f"<div style='padding:3px 8px;margin:1px 0;border-left:3px solid {color};"
                f"font-family:'JetBrains Mono',monospace;font-size:12px;line-height:1.4;'>"
                f"<span style='color:#888;min-width:70px;display:inline-block'>[{ts}]</span> "
                f"{icon} {msg}</div>")
        self._msgs.append(html)
        self._ph.markdown("\n".join(self._msgs), unsafe_allow_html=True)

    def stage(self, m): self.emit(f"<b>{m}</b>", "stage")
    def debug(self, m): self.emit(m, "debug")
    def ok(self, m): self.emit(m, "success")
    def warn(self, m): self.emit(m, "warning")
    def err(self, m): self.emit(m, "error")
    def plan(self, m): self.emit(m, "plan")
    def patch(self, m): self.emit(m, "patch")
    def finalize(self, m): self.emit(f"<b>{m}</b> ({time.perf_counter()-self._t0:.2f}s)", "success")


# ============================================================================
# SESSION STATE
# ============================================================================
def _init_state():
    defaults = {
        "files": {}, "original_content": {}, "active_file": None,
        "history": {}, "messages": [], "last_change": None,
        "temperature": 0.3, "uploader_key": 0, "auto_save_disk": True,
        "require_syntax": True, "verbosity": "verbose",
        "plan_think": "high", "patch_think": "off", "num_ctx": 16384,
        "disk_paths": {},    # per-file disk location
        "backup_paths": {},  # per-file backup, kept until explicitly confirmed
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v
_init_state()


# ============================================================================
# FILE I/O & AUTO-DISCOVERY
# ============================================================================
def ext_of(n: str) -> str:
    return n.rsplit(".", 1)[-1].lower() if "." in n else ""

def lang_of(n: str) -> str:
    return EXT_LANG.get(ext_of(n), "text")

def load_from_disk(path: str) -> Tuple[Optional[str], Optional[str]]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read(), None
    except Exception as e:
        return None, str(e)

def save_to_disk(name: str, path: str, content: str) -> Tuple[bool, Optional[str], Optional[str]]:
    """Atomic write. Backup created on FIRST write only; NEVER auto-deleted here."""
    try:
        backup = st.session_state.backup_paths.get(name)
        if os.path.exists(path) and not backup:
            backup = f"{path}.backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            shutil.copy2(path, backup)
            st.session_state.backup_paths[name] = backup
        tmp = f"{path}.tmp"
        with open(tmp, "w", encoding="utf-8", newline="") as f:
            f.write(content)
        os.replace(tmp, path)  # atomic: no half-written files on crash
        return True, backup, None
    except Exception as e:
        return False, None, str(e)

def cleanup_backup(name: str):
    """Explicit confirmation only - called from sidebar button or Clear all."""
    bp = st.session_state.backup_paths.get(name)
    if bp and os.path.exists(bp):
        try:
            os.unlink(bp)
            st.session_state.backup_paths.pop(name, None)
            return True, bp
        except Exception as e:
            return False, str(e)
    st.session_state.backup_paths.pop(name, None)
    return False, None

def restore_backup(name: str):
    """Roll session + disk back to the pre-refactor backup (backup file kept)."""
    bp = st.session_state.backup_paths.get(name)
    dp = st.session_state.disk_paths.get(name)
    if not bp or not os.path.exists(bp):
        return False, "backup file missing"
    c, e = load_from_disk(bp)
    if e:
        return False, e
    if dp:
        ok, _, err = save_to_disk(name, dp, c)
        if not ok:
            return False, err
    st.session_state.files[name] = c
    st.session_state.history[name] = []
    st.session_state.last_change = None
    return True, bp

def persist_to_disk(name: str, content: str):
    """Best-effort disk sync for Undo / Revert / history restore (backup kept)."""
    dp = st.session_state.disk_paths.get(name)
    if st.session_state.auto_save_disk and dp:
        ok, _, err = save_to_disk(name, dp, content)
        if not ok:
            st.toast(f"⚠️ Disk sync failed: {err}", icon="⚠️")

def add_file(name: str, content: str, disk_path: Optional[str] = None):
    st.session_state.files[name] = content
    st.session_state.original_content.setdefault(name, content)
    if st.session_state.active_file is None:
        st.session_state.active_file = name
    if disk_path:
        st.session_state.disk_paths[name] = disk_path

def discover_basefile_py() -> List[str]:
    if not os.path.isdir(BASEFILE_DIR):
        return []
    return sorted([f for f in os.listdir(BASEFILE_DIR)
                   if f.endswith(".py") and os.path.isfile(os.path.join(BASEFILE_DIR, f))])


# ============================================================================
# CONTEXT EXTRACTION  (excerpt lines are CLEAN - line numbers live ONLY in map)
# ============================================================================
def build_file_map(source: str) -> str:
    lines = source.splitlines()
    out = []
    for i, line in enumerate(lines, 1):
        s = line.lstrip()
        indent = len(line) - len(s)
        if re.match(r"^(class|def|async\s+def|function|export\s+(default\s+)?(class|function))\b", s):
            out.append(f"L{i:>6}: {'  '*(indent//4)}{s[:110]}")
            if len(out) >= FILE_MAP_MAX_LINES:
                out.append(f"... (truncated; {len(lines)} total)")
                break
    return "\n".join(out) if out else "(no definitions)"

def extract_keywords(query: str) -> List[str]:
    kws = set()
    kws.update(re.findall(r"[A-Z][a-z]+(?:[A-Z][a-z]+)*", query))
    kws.update(re.findall(r"\b[A-Z_]{3,}\b", query))
    kws.update(re.findall(r"\b[a-z_][a-z0-9_]{3,}\b", query))
    kws.update(re.findall(r'"([^"]+)"', query))
    kws.update(re.findall(r"`([^`]+)`", query))
    stop = {"the","and","for","with","that","this","from","have","make","when",
            "into","will","should","would","could","please","using","there",
            "their","these","those","also","kimi","qwen","apply","patch","each"}
    return sorted(w for w in kws if w.lower() not in stop and len(w) >= 3)

def extract_relevant_context(source: str, query: str, window: int = CONTEXT_WINDOW_LINES):
    lines = source.splitlines()
    n = len(lines)
    kws = extract_keywords(query)
    def head_tail():
        h = min(300, n); t = min(100, n-h) if n > h else 0
        p = ["\n".join(lines[:h])]
        if n > h+t: p.append(f"\n... [{n-h-t:,} omitted] ...\n")
        if t: p.append("\n".join(lines[-t:]))
        return "\n".join(p)[:MAX_EXCERPT_CHARS], h+t, 0
    if not kws: return head_tail()
    matched = set()
    for i, line in enumerate(lines):
        if any(kw.lower() in line.lower() for kw in kws):
            lo, hi = max(0, i-window//2), min(n, i+window//2)
            matched.update(range(lo, hi))
    if not matched: return head_tail()
    idxs = sorted(matched); parts, prev = [], -2
    for idx in idxs:
        if idx > prev+1: parts.append(f"\n... [lines {prev+2}–{idx} omitted] ...\n")
        parts.append(lines[idx])   # CLEAN source - no "L123:" prefixes (Bug #2 fix)
        prev = idx
    return "\n".join(parts)[:MAX_EXCERPT_CHARS], len(idxs), len(kws)

def build_llm_context(src: str, query: str, fname: str):
    n = len(src.splitlines())
    if n <= LARGE_FILE_THRESHOLD:
        return src, False, f"small ({n} lines) → full"
    fmap = build_file_map(src)
    exc, ni, nk = extract_relevant_context(src, query)
    return (f"### FILE MAP (navigation only - never copy from here)\n```text\n{fmap}\n```\n\n"
            f"### CODE EXCERPT (verbatim source)\n```{ext_of(fname)}\n{exc}\n```",
            True, f"large ({n:,}) → map + {ni:,}-line excerpt ({nk} kw)")


# ============================================================================
# PATCH ENGINE
# ============================================================================
def strip_line_prefixes(block: str) -> str:
    """Safety net: strip 'L123: ' prefixes ONLY if every non-blank line has one
    (i.e. the model copied a numbered listing). Mixed blocks are left intact."""
    lines = block.split("\n")
    nonblank = [l for l in lines if l.strip()]
    if nonblank and all(LINE_PREFIX_RE.match(l) for l in nonblank):
        return "\n".join(LINE_PREFIX_RE.sub("", l, count=1) if l.strip() else l
                         for l in lines)
    return block

def parse_modifications(text: str) -> List[dict]:
    text = text.replace("\r\n", "\n").replace("\r", "\n")  # normalize CRLF
    mods = []
    for m in AIDER_PATTERN.finditer(text):
        mods.append({"type": "search_replace",
                     "search": strip_line_prefixes(m.group(1)),
                     "replace": strip_line_prefixes(m.group(2)),
                     "source": "aider"})
    for m in JSON_MOD_PATTERN.finditer(text):
        try: data = json.loads(m.group(1).strip())
        except Exception: continue
        for it in (data if isinstance(data, list) else [data]):
            if isinstance(it, dict) and "type" in it:
                it["source"] = "json"; mods.append(it)
    for m in DIFF_FENCE_PATTERN.finditer(text):
        if m.group(1).strip():
            mods.append({"type": "unified_diff", "diff": m.group(1), "source": "diff"})
    return mods

def _snip(s: str, ml=60) -> str:
    f = next((l.strip() for l in s.splitlines() if l.strip()), "")
    return (f[:ml-1]+"…") if len(f) > ml else (f or "(empty)")

def apply_one_patch(content: str, mod: dict, idx: int):
    mt = mod.get("type")
    rec = {"index": idx, "type": mt, "source": mod.get("source"),
           "status": "ok", "note": "", "preview": ""}
    if mt == "search_replace":
        c = content.count(mod["search"])
        if c == 0:
            sim = difflib.get_close_matches(
                next((l for l in mod["search"].splitlines() if l.strip()), ""),
                content.splitlines(), n=3, cutoff=0.6)
            rec["status"] = "not_found"
            rec["note"] = f"not found; similar: {sim}" if sim else "not found"
            return content, rec
        if c > 1:
            rec["status"] = "ambiguous"; rec["note"] = f"{c} matches"
            return content, rec
        rec["preview"] = f"{_snip(mod['search'])} → {_snip(mod['replace'])}"
        return content.replace(mod["search"], mod["replace"], 1), rec
    if mt == "full_block":
        lines = content.splitlines(keepends=True)
        s, e = int(mod["start_line"]), int(mod["end_line"])
        if s < 1 or e > len(lines) or s > e:
            rec["status"] = "error"; rec["note"] = f"range {s}-{e} invalid"
            return content, rec
        b = mod["content"] if mod["content"].endswith("\n") else mod["content"]+"\n"
        rec["preview"] = f"lines {s}-{e}"
        return "".join(lines[:s-1])+b+"".join(lines[e:]), rec
    if mt == "unified_diff":
        try:
            with tempfile.NamedTemporaryFile(mode="w", suffix=".orig", delete=False,
                                             encoding="utf-8") as f:
                f.write(content); op = f.name
            r = subprocess.run(["patch", "-p0", "--no-backup-if-mismatch", "-o", "-", op],
                               input=mod["diff"], capture_output=True, text=True, timeout=30)
            os.unlink(op)
            if r.returncode == 0:
                rec["preview"] = "diff applied"; return r.stdout, rec
            rec["status"] = "error"; rec["note"] = (r.stderr or "failed").strip()
            return content, rec
        except Exception as e:
            rec["status"] = "error"; rec["note"] = str(e); return content, rec
    rec["status"] = "error"; rec["note"] = f"unknown: {mt}"
    return content, rec

def validate_syntax(name: str, content: str):
    if ext_of(name) == "py":
        try: ast.parse(content); return True, None
        except SyntaxError as e: return False, f"line {e.lineno}: {e.msg}"
    if ext_of(name) == "json":
        try: json.loads(content); return True, None
        except json.JSONDecodeError as e: return False, f"line {e.lineno}: {e.msg}"
    return True, None

def unified_diff(b: str, a: str, n: str, ctx=3):
    return "".join(difflib.unified_diff(b.splitlines(keepends=True), a.splitlines(keepends=True),
                                         fromfile=f"a/{n}", tofile=f"b/{n}", n=ctx))

def diff_stats(b: str, a: str):
    d = unified_diff(b, a, "x")
    return (sum(1 for l in d.splitlines() if l.startswith("+") and not l.startswith("+++")),
            sum(1 for l in d.splitlines() if l.startswith("-") and not l.startswith("---")))

def display_code_paged(content: str, lang: str, key: str, ps=DISPLAY_PAGE_LINES):
    lines = content.splitlines(); n = len(lines)
    if n <= ps:
        st.code(content, language=lang); return
    pages = (n+ps-1)//ps
    c1, c2 = st.columns([1, 4])
    with c1: page = st.number_input("Page", 1, pages, 1, key=f"pg_{key}", label_visibility="collapsed")
    with c2: st.caption(f"Lines {(page-1)*ps+1:,}–{min(n,page*ps):,} of {n:,}")
    s = (page-1)*ps
    st.code("\n".join(lines[s:s+ps]), language=lang)


# ============================================================================
# OLLAMA - ONE RESIDENT MODEL FOR BOTH STAGES
# ============================================================================
def _ollama_stream(messages: List[dict], temperature: float, think_level: Optional[str]):
    """keep_alive=-1 on EVERY call: Stage 3 reuses the weights Stage 2 loaded,
    so a 48 GB card never pays a cold-load penalty mid-pipeline.
    Graceful fallback chain if server/model rejects the think parameter:
    requested level -> think=True -> omit think entirely."""
    base = dict(model=QWEN_MODEL, messages=messages, stream=True,
                keep_alive=KEEP_ALIVE,
                options={"temperature": temperature,
                         "num_ctx": st.session_state.num_ctx})
    attempts: List[dict] = []
    if think_level and think_level != "off":
        attempts.append({**base, "think": think_level})
        attempts.append({**base, "think": True})
    elif think_level == "off":
        attempts.append({**base, "think": False})
    attempts.append(dict(base))

    def gen():
        last_err = None
        for kw in attempts:
            yielded = False
            try:
                for chunk in ollama.chat(**kw):
                    yielded = True
                    yield chunk
                return
            except Exception as e:
                last_err = e
                s = str(e).lower()
                think_related = any(t in s for t in ("think", "support", "invalid", "unknown"))
                if yielded or "think" not in kw or not think_related:
                    raise
        raise last_err
    return gen()

def preload_model():
    ollama.chat(model=QWEN_MODEL, messages=[], keep_alive=KEEP_ALIVE)

def unload_model():
    ollama.chat(model=QWEN_MODEL, messages=[], keep_alive=0)

def model_status() -> List[str]:
    try:
        ps = ollama.ps()
        models = getattr(ps, "models", None)
        if models is None and isinstance(ps, dict):
            models = ps.get("models", [])
        out = []
        for m in models or []:
            g = (lambda k: m.get(k)) if isinstance(m, dict) else (lambda k: getattr(m, k, None))
            name = g("name") or g("model") or "?"
            vram = g("size_vram") or 0
            total = g("size") or 0
            pct = (vram/total*100) if total else 0
            out.append(f"`{name}` · {vram/1e9:.1f} GB VRAM ({pct:.0f}% resident)")
        return out or ["(no models loaded)"]
    except Exception as e:
        return [f"(ollama unreachable: {e})"]


# ============================================================================
# SIDEBAR
# ============================================================================
with st.sidebar:
    st.header("📁 Auto-Discover")
    py_files = discover_basefile_py()
    if py_files:
        st.success(f"📂 Found {len(py_files)} .py in `{os.path.basename(BASEFILE_DIR)}/`")
        sel = st.selectbox("Select base file", py_files, key="bf_sel")
        sp = os.path.join(BASEFILE_DIR, sel)
        if st.button("📥 Load", use_container_width=True):
            c, e = load_from_disk(sp)
            if e: st.error(e)
            else:
                add_file(sel, c, disk_path=sp)
                st.success(f"Loaded `{sel}` — {len(c.splitlines()):,}L")
                st.rerun()
    elif os.path.isdir(BASEFILE_DIR):
        st.warning(f"⚠️ No .py files in `{os.path.basename(BASEFILE_DIR)}/`")
    else:
        st.info(f"ℹ️ Create `{os.path.basename(BASEFILE_DIR)}/` next to this app and place a .py file inside.")

    st.divider()
    with st.expander("🔧 Manual / Upload"):
        dp = st.text_input("Custom path",
                           value=st.session_state.disk_paths.get(st.session_state.active_file or "", ""),
                           key="custom_dp")
        if st.button("📥 Load custom", disabled=not dp.strip(), use_container_width=True):
            c, e = load_from_disk(dp.strip())
            if e: st.error(e)
            else:
                add_file(os.path.basename(dp.strip()), c, disk_path=dp.strip())
                st.rerun()
        up = st.file_uploader("Or upload", accept_multiple_files=True,
                              key=f"up_{st.session_state.uploader_key}")
        if up:
            for f in up:
                add_file(f.name, f.getvalue().decode("utf-8", "replace"))
            st.session_state.uploader_key += 1
            st.rerun()

    if st.session_state.files:
        st.divider()
        for nm in sorted(st.session_state.files):
            c = st.session_state.files[nm]
            act = nm == st.session_state.active_file
            chg = c != st.session_state.original_content.get(nm, c)
            if st.button(f"{'▶' if act else ' '} {'🟢 ' if chg else ''}`{nm}` · {len(c.splitlines())}L",
                         key=f"s_{nm}", use_container_width=True):
                st.session_state.active_file = nm
                st.rerun()

    st.divider()
    st.header("⚙️ Settings")
    st.session_state.temperature = st.slider("Plan temperature", 0.0, 1.5,
                                             st.session_state.temperature, 0.05)
    st.session_state.plan_think = st.select_slider("Plan thinking", THINK_LEVELS,
                                                   value=st.session_state.plan_think)
    st.session_state.patch_think = st.select_slider(
        "Patch thinking", THINK_LEVELS, value=st.session_state.patch_think,
        help="Patching is transcription of the plan — 'off' is fastest. Raise if SEARCH blocks miss.")
    st.session_state.num_ctx = st.select_slider(
        "Context (num_ctx)", NUM_CTX_CHOICES, value=st.session_state.num_ctx,
        format_func=lambda v: f"{v//1024}k tokens",
        help="KV-cache budget. 16k fits comfortably beside ~36 GB of weights on a 48 GB card.")
    st.session_state.verbosity = st.select_slider("Verbosity", VERBOSITY_LEVELS,
                                                  value=st.session_state.verbosity)
    st.session_state.require_syntax = st.checkbox("Refuse syntax-broken",
                                                  st.session_state.require_syntax)
    st.session_state.auto_save_disk = st.checkbox(
        "Auto-save to disk", st.session_state.auto_save_disk,
        help="Backup is created on first write and KEPT until you confirm below.")

    with st.expander("🖥️ Model / VRAM"):
        b1, b2 = st.columns(2)
        with b1:
            if st.button("🔥 Preload", use_container_width=True,
                         help="Load Qwen weights now (keep_alive=-1)"):
                try:
                    t0 = time.perf_counter(); preload_model()
                    st.toast(f"Qwen resident in {time.perf_counter()-t0:.1f}s", icon="🔥")
                except Exception as e:
                    st.error(e)
        with b2:
            if st.button("💤 Unload", use_container_width=True,
                         help="Free VRAM (keep_alive=0)"):
                try:
                    unload_model(); st.toast("Qwen unloaded", icon="💤")
                except Exception as e:
                    st.error(e)
        for line in model_status():
            st.caption(line)

    if st.session_state.backup_paths:
        st.divider()
        st.subheader("💾 Backups — kept until confirmed")
        for nm, bp in list(st.session_state.backup_paths.items()):
            st.caption(f"`{os.path.basename(bp)}`")
            k1, k2 = st.columns(2)
            with k1:
                if st.button("✅ Confirm & delete", key=f"cf_{nm}", use_container_width=True,
                             help="You verified the refactor — delete this backup."):
                    ok, info = cleanup_backup(nm)
                    if ok: st.toast(f"Backup removed: {os.path.basename(info)}", icon="🗑️")
                    elif info: st.error(info)
                    st.rerun()
            with k2:
                if st.button("↩️ Restore", key=f"rs_{nm}", use_container_width=True,
                             help="Roll session + disk back to this backup."):
                    ok, info = restore_backup(nm)
                    if ok: st.toast("Backup restored to session + disk", icon="↩️")
                    else: st.error(info)
                    st.rerun()

    st.divider()
    if st.button("🧹 Clear all", use_container_width=True):
        for nm in list(st.session_state.backup_paths):
            cleanup_backup(nm)
        for k in ["files", "original_content", "history", "disk_paths", "backup_paths"]:
            st.session_state[k] = {}
        st.session_state.messages = []
        st.session_state.active_file = None
        st.session_state.last_change = None
        st.rerun()


# ============================================================================
# MAIN
# ============================================================================
st.title("🧠 Qwen-Only Two-Stage Refactor")
st.caption(f"**{QWEN_MODEL}** plans → **{QWEN_MODEL}** patches · one resident model "
           f"(`keep_alive={KEEP_ALIVE}`) · backup kept until confirmed")

if not st.session_state.files:
    st.info(f"👈 Place a `.py` file in `{os.path.basename(BASEFILE_DIR)}/` or use sidebar options.")
    st.stop()

active = st.session_state.active_file
content = st.session_state.files[active]
n_lines = len(content.splitlines())

hc1, hc2, hc3 = st.columns([4, 1, 1])
with hc1: st.subheader(f"📄 `{active}` ({n_lines:,} lines)")
with hc2: st.metric("Size", f"{len(content)/1024:.0f} KB")
with hc3: st.metric("≈Tokens", f"{len(content)//4:,}")

tv, tc, th, tm = st.tabs(["📄 Current", "💬 Chat", "📜 History", "🗺️ Map"])

# === TAB: CURRENT ===
with tv:
    c1, c2, c3 = st.columns([1, 1, 3])
    with c1:
        if st.button("↩️ Undo", disabled=not st.session_state.history.get(active),
                     use_container_width=True):
            last = st.session_state.history[active].pop()
            st.session_state.files[active] = last["before"]
            persist_to_disk(active, last["before"])
            st.session_state.last_change = None
            st.rerun()
    with c2:
        if st.button("🔄 Revert", disabled=content == st.session_state.original_content.get(active),
                     use_container_width=True):
            orig_c = st.session_state.original_content[active]
            st.session_state.files[active] = orig_c
            st.session_state.history[active] = []
            persist_to_disk(active, orig_c)
            st.session_state.last_change = None
            st.rerun()
    with c3:
        nc = len(st.session_state.history.get(active, []))
        if nc: st.caption(f"💡 {nc} cumulative change(s)")
    st.divider()
    display_code_paged(content, lang_of(active), key=f"cur_{active}")
    lc = st.session_state.last_change
    if lc and lc["file"] == active:
        st.divider()
        st.markdown(f"### 📋 Last — {lc['ts']} · *{lc['request']}*")
        for r in lc["log"]:
            if r["status"] == "ok":
                st.markdown(f"✅ #{r['index']} `{r['type']}`" +
                            (f" · {r['preview']}" if r.get("preview") else ""))
            else:
                st.markdown(f"⚠️ #{r['index']} `{r['type']}` — **{r['status']}**: {r['note']}")
        with st.expander("🔀 Diff"): st.code(lc["diff"], language="diff")
        if lc.get("plan_thinking"):
            with st.expander("🧠 Qwen Plan Thinking"): st.markdown(lc["plan_thinking"])
        if lc.get("qwen_reasoning"):
            with st.expander("🧠 Qwen Change Plan"): st.markdown(lc["qwen_reasoning"])
        if lc.get("thinking"):
            with st.expander("🔧 Qwen Patch Thinking"): st.markdown(lc["thinking"])
    st.divider()
    d1, d2, d3 = st.columns(3)
    orig = st.session_state.original_content.get(active, content)
    with d1: st.download_button("⬇️ Current", content, os.path.basename(active),
                                use_container_width=True, type="primary", key=f"dc_{active}")
    with d2: st.download_button("⬇️ Original", orig, os.path.basename(active)+".original",
                                use_container_width=True, key=f"do_{active}")
    with d3: st.download_button("⬇️ Diff", unified_diff(orig, content, active),
                                os.path.basename(active)+".diff", mime="text/x-diff",
                                use_container_width=True, key=f"dd_{active}")


# === TAB: CHAT — SINGLE-MODEL TWO-STAGE PIPELINE ===
with tc:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg.get("plan_thinking"):
                with st.expander("🧠 Qwen Plan Thinking", expanded=False):
                    st.markdown(msg["plan_thinking"])
            if msg.get("qwen_reasoning"):
                with st.expander("🧠 Qwen Change Plan", expanded=False):
                    st.markdown(msg["qwen_reasoning"])
            if msg.get("thinking"):
                with st.expander("🔧 Qwen Patch Thinking", expanded=False):
                    st.markdown(msg["thinking"])
            st.markdown(msg["content"])
            if msg.get("ctx_summary"): st.caption(f"📊 {msg['ctx_summary']}")

    st.caption(f"**{QWEN_MODEL}** plans → patches · one resident model · "
               f"Verbosity: **{st.session_state.verbosity}**")
    request = st.chat_input(f"Describe refactoring for `{active}`…")

    if request:
        st.session_state.messages.append({"role": "user", "content": request})
        with st.chat_message("user"): st.markdown(request)

        with st.chat_message("assistant"):
            pc = st.container()
            prog = InlineProgress(pc, st.session_state.verbosity)
            prog.stage("QWEN-ONLY PIPELINE START")
            prog.emit("Request: " + request[:120] + ("…" if len(request) > 120 else ""))
            prog.emit(f"File: `{active}` · {n_lines:,} lines · {len(content)/1024:.0f} KB")

            # ── STAGE 1: CONTEXT ──
            prog.stage("STAGE 1/6 · Context Extraction")
            t0 = time.perf_counter()
            ctx_block, is_large, ctx_sum = build_llm_context(content, request, active)
            prog.ok(f"{ctx_sum} ({time.perf_counter()-t0:.3f}s)")

            # ── STAGE 2: QWEN REASONING & CHANGE PLAN ──
            prog.stage("STAGE 2/6 · 🧠 QWEN REASONING & CHANGE PLAN")
            prog.plan(f"Model: `{QWEN_MODEL}` · think={st.session_state.plan_think} · "
                      f"keep_alive={KEEP_ALIVE} (weights stay resident)")

            qwen_prompt = f"""You are a senior software architect performing code review.

FILE: `{active}` ({n_lines:,} lines, {lang_of(active)})
USER REQUEST: {request}

{ctx_block}

Provide:
1. **ANALYSIS**: What does the current code do? What are its structural weaknesses relative to the request?
2. **CHANGE PLAN**: Numbered list of specific, ordered changes needed. For each:
   - WHAT to change (exact function/class/variable names and line ranges if visible)
   - WHY (design rationale, performance, correctness, maintainability)
   - HOW (approach, algorithm, pattern)
3. **RISKS**: What could break? Dependencies affected? Edge cases?
4. **PATCH INSTRUCTIONS**: Precise instructions for the patching step (performed next by YOU, the same model). Include exact identifiers, surrounding context lines, and expected replacements.

Be specific. Reference actual names from the code. Do NOT write code yourself — only plan."""

            qwen_response = ""
            plan_thinking = ""
            try:
                t0 = time.perf_counter()
                pthink_exp = st.expander("🧠 Qwen Plan Thinking (live)", expanded=False)
                pthink_ph = pthink_exp.empty()
                plan_ph = st.empty()
                qc = 0
                for chunk in _ollama_stream([{"role": "user", "content": qwen_prompt}],
                                            st.session_state.temperature,
                                            st.session_state.plan_think):
                    m = chunk.get("message", {})
                    if m.get("thinking"):
                        plan_thinking += m["thinking"]
                        pthink_ph.markdown(plan_thinking + "▌")
                    c = m.get("content", "")
                    if c:
                        qwen_response += c; qc += 1
                        plan_ph.markdown(qwen_response + "▌")
                        if qc % 80 == 0:
                            prog.debug(f"Plan: {len(qwen_response):,} chars · {qc} chunks")
                if plan_thinking: pthink_ph.markdown(plan_thinking)
                plan_ph.markdown(qwen_response or "_(empty)_")
                elapsed = time.perf_counter() - t0
                prog.plan(f"Plan complete: {len(qwen_response):,} chars · {elapsed:.2f}s · "
                          f"≈{len(qwen_response)/max(elapsed,0.001)/4:.0f} tok/s")
            except Exception as e:
                prog.err(f"Qwen plan error: {e}")
                st.session_state.messages.append({"role": "assistant",
                                                  "content": f"Qwen plan failed: {e}"})
                st.stop()

            # ── STAGE 3: QWEN PATCH GENERATION (SAME WARM MODEL — NO RELOAD) ──
            prog.stage("STAGE 3/6 · 🔧 QWEN PATCH GENERATION (same resident model)")
            prog.patch(f"Model: `{QWEN_MODEL}` · temp={PATCH_TEMPERATURE} · "
                       f"think={st.session_state.patch_think} · no model swap, no cold load")

            patch_prompt = f"""You are a precise code patcher. The CHANGE PLAN below was produced by YOU in the previous step.

YOUR JOB: Convert the plan into surgical SEARCH/REPLACE patch blocks. NOTHING ELSE.

=== CHANGE PLAN ===
{qwen_response}
=== END PLAN ===

=== CURRENT CODE (verbatim source, no line numbers) ===
{ctx_block}
=== END CODE ===

OUTPUT FORMAT — use ONLY this:
<<<<<<< SEARCH
exact original code including whitespace
=======
replacement code
>>>>>>> REPLACE

RULES:
- Each SEARCH must be UNIQUE and match the code character-for-character.
- Copy code ONLY from the verbatim excerpt above — never from the FILE MAP.
- NEVER include line-number prefixes (e.g. "L123:") or "... omitted ..." markers.
- Include 2–4 surrounding context lines for uniqueness.
- One block per logical change, in the plan's order.
- After the last REPLACE, STOP. No explanation. No restating code.
- If the plan references code not visible in the excerpt, skip that patch."""

            patch_response = ""
            patch_thinking = ""
            try:
                t0 = time.perf_counter()
                think_exp = st.expander("🔧 Qwen Patch Thinking (live)", expanded=True)
                think_ph = think_exp.empty()
                think_ph.markdown("_patch thinking: off_"
                                  if st.session_state.patch_think == "off" else "_thinking…_")
                resp_ph = st.empty()
                resp_started = False
                kc = 0; ft = None
                for chunk in _ollama_stream([{"role": "user", "content": patch_prompt}],
                                            PATCH_TEMPERATURE,
                                            st.session_state.patch_think):
                    m = chunk.get("message", {})
                    kc += 1
                    if m.get("thinking"):
                        patch_thinking += m["thinking"]
                        think_ph.markdown(patch_thinking + "▌")
                    if m.get("content"):
                        if ft is None: ft = time.perf_counter() - t0
                        if not resp_started:
                            resp_started = True
                            think_ph.markdown(patch_thinking or "_patch thinking: off_")
                        patch_response += m["content"]
                        resp_ph.markdown(patch_response + "▌")
                        if kc % 100 == 0:
                            prog.debug(f"Patches: {len(patch_response):,} chars · {kc} chunks")
                elapsed = time.perf_counter() - t0
                if patch_thinking: think_ph.markdown(patch_thinking)
                resp_ph.markdown(patch_response or "_(empty)_")
                if ft: prog.ok(f"First token: {ft:.3f}s")
                prog.patch(f"Patches generated: {len(patch_response):,} chars · {elapsed:.2f}s · "
                           f"≈{len(patch_response)/max(elapsed,0.001)/4:.0f} tok/s")
            except Exception as e:
                prog.err(f"Qwen patch error: {e}")
                st.session_state.messages.append({"role": "assistant",
                                                  "content": f"Qwen patch stage failed: {e}",
                                                  "qwen_reasoning": qwen_response,
                                                  "plan_thinking": plan_thinking})
                st.stop()

            # ── STAGE 4: PARSE ──
            prog.stage("STAGE 4/6 · Patch Parsing")
            t0 = time.perf_counter()
            mods = parse_modifications(patch_response)
            prog.ok(f"{len(mods)} block(s) parsed ({time.perf_counter()-t0:.3f}s)")
            for i, m in enumerate(mods):
                prog.debug(f"  #{i+1}: {m['type']} ({m.get('source','?')}) {len(json.dumps(m)):,} chars")
            if not mods:
                prog.warn("No patches found")
                st.session_state.messages.append({
                    "role": "assistant", "content": patch_response,
                    "qwen_reasoning": qwen_response, "plan_thinking": plan_thinking,
                    "thinking": patch_thinking, "ctx_summary": ctx_sum})
                st.stop()

            # ── STAGE 5: APPLY ──
            prog.stage(f"STAGE 5/6 · Applying {len(mods)} Patches")
            working = content; results = []
            for i, mod in enumerate(mods, 1):
                tp = time.perf_counter()
                prog.emit(f"Patch {i}/{len(mods)}: `{mod['type']}`")
                if mod["type"] == "search_replace":
                    prog.debug(f"  S: {_snip(mod['search'],80)}")
                    prog.debug(f"  R: {_snip(mod['replace'],80)}")
                working, rec = apply_one_patch(working, mod, i)
                pe = time.perf_counter() - tp; results.append(rec)
                if rec["status"] == "ok":
                    prog.ok(f"  ✅ ({pe:.3f}s)" + (f" · {rec['preview']}" if rec.get("preview") else ""))
                else:
                    prog.err(f"  ❌ {rec['status']}: {rec['note']} ({pe:.3f}s)")

            nok = sum(1 for r in results if r["status"] == "ok")
            nf = len(results) - nok
            prog.emit("Syntax validation…")
            sok, serr = validate_syntax(active, working)
            if sok: prog.ok("Syntax OK")
            else: prog.err(f"Syntax FAILED: {serr}")

            commit = True
            if working == content:
                commit = False; prog.err(f"No changes ({nf} failed)")
            elif st.session_state.require_syntax and not sok:
                commit = False; prog.err(f"Rolled back — syntax ({nok}/{len(results)} ok)")
            else:
                a, r = diff_stats(content, working)
                prog.finalize(f"Committed {nok}/{len(results)} · +{a}/−{r}")

            # ── STAGE 6: SAVE (BACKUP RETAINED UNTIL EXPLICIT CONFIRMATION) ──
            if commit:
                prog.stage("STAGE 6/6 · Save (backup retained)")
                cd = unified_diff(content, working, active)
                ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                entry = {"ts": ts, "request": request, "before": content, "after": working,
                         "diff": cd, "log": results, "thinking": patch_thinking,
                         "qwen_reasoning": qwen_response, "plan_thinking": plan_thinking}
                st.session_state.history.setdefault(active, []).append(entry)
                st.session_state.files[active] = working
                st.session_state.last_change = {"file": active, **entry}

                dp = st.session_state.disk_paths.get(active)
                if st.session_state.auto_save_disk and dp:
                    prog.emit("Saving to disk…")
                    ok, bp, err = save_to_disk(active, dp, working)
                    if ok:
                        prog.ok("Saved to disk (atomic replace)")
                        if bp:
                            prog.ok(f"Backup: `{os.path.basename(bp)}` — kept until you click "
                                    f"✅ Confirm & delete in the sidebar")
                    else:
                        prog.err(f"Save failed: {err}")
                else:
                    prog.emit("Disk auto-save off — session only")

                st.session_state.messages.append({
                    "role": "assistant", "content": patch_response,
                    "qwen_reasoning": qwen_response, "plan_thinking": plan_thinking,
                    "thinking": patch_thinking, "ctx_summary": ctx_sum})
                st.rerun()
            else:
                st.session_state.messages.append({
                    "role": "assistant", "content": patch_response,
                    "qwen_reasoning": qwen_response, "plan_thinking": plan_thinking,
                    "thinking": patch_thinking, "ctx_summary": ctx_sum})


# === TAB: HISTORY ===
with th:
    hist = st.session_state.history.get(active, [])
    if not hist:
        st.info("No changes yet.")
    else:
        st.markdown(f"**{len(hist)} change(s)** — newest first")
        orig = st.session_state.original_content.get(active, content)
        ca, cr = diff_stats(orig, content)
        st.markdown(f"**Cumulative:** +{ca}/−{cr} "
                    f"({len(orig.splitlines()):,}→{len(content.splitlines()):,})")
        for i in range(len(hist)-1, -1, -1):
            h = hist[i]; nok = sum(1 for r in h["log"] if r["status"] == "ok")
            with st.expander(f"v{i+1} — {h['ts']} — {nok}/{len(h['log'])} — {h['request'][:60]}"):
                st.markdown(f"**Request:** {h['request']}")
                for r in h["log"]:
                    if r["status"] == "ok":
                        st.markdown(f"✅ #{r['index']} `{r['type']}`" +
                                    (f" · {r['preview']}" if r.get("preview") else ""))
                    else:
                        st.markdown(f"⚠️ #{r['index']} `{r['type']}` — **{r['status']}**: {r['note']}")
                with st.expander("🔀 Diff"): st.code(h["diff"], language="diff")
                if h.get("plan_thinking"):
                    with st.expander("🧠 Qwen Plan Thinking"): st.markdown(h["plan_thinking"])
                if h.get("qwen_reasoning"):
                    with st.expander("🧠 Qwen Change Plan"): st.markdown(h["qwen_reasoning"])
                if h.get("thinking"):
                    with st.expander("🔧 Qwen Patch Thinking"): st.markdown(h["thinking"])
                rc1, rc2 = st.columns(2)
                with rc1:
                    if st.button(f"↩️ Before v{i+1}", key=f"rb_{i}", use_container_width=True):
                        st.session_state.files[active] = h["before"]
                        st.session_state.history[active] = hist[:i]
                        persist_to_disk(active, h["before"])
                        st.session_state.last_change = None
                        st.rerun()
                with rc2:
                    st.download_button(f"⬇️ v{i+1}", h["after"], os.path.basename(active),
                                       use_container_width=True, key=f"dv_{i}")


# === TAB: MAP ===
with tm:
    st.markdown("**Structural outline** — navigation aid only; the patcher copies from the clean excerpt, never from this map.")
    st.code(build_file_map(content) or "(none)", language="text")
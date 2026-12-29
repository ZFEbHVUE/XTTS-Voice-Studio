#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
XTTS Voice Studio - Tkinter GUI
Graphical interface for all XTTS-Voice-Studio scripts.
"""

import tkinter as tk
from tkinter import ttk, filedialog, scrolledtext, simpledialog, messagebox
import re
import json
from xtts_settings import parse_block
# Budget and length arithmetic shared with xtts_optimize.py ([Auto] auto buttons).
import search_plan as SP
import subprocess
import threading
import sys
import os
import math

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
_root = None
_voice_lab = None

# ── Cross-tab hand-off ───────────────────────────────────────────────────────
# HANDOFF holds the latest result blocks captured from a tool's stdout; TARGETS
# maps names to the destination StringVars (registered by each tab as it builds).
# A hand-off button copies HANDOFF -> the target field, so results flow
# Analyser -> Validator -> Comparator without copy/paste.
HANDOFF = {'xtts': '', 'audio': '', 'win_xtts': ''}
TARGETS = {}

def _handoff_set(target_name, value):
    sv = TARGETS.get(target_name)
    if sv is not None and value:
        sv.set(value.strip())
        return True
    return False


# Default directories

XTTS_ROOT     = os.path.dirname(SCRIPTS_DIR)  # parent of Python_Scripting/
DIR_PROMPTS   = os.path.join(XTTS_ROOT, "Prompts")
LOGS_DIR      = os.path.join(XTTS_ROOT, "Logs")
DIR_OUTPUT    = os.path.join(XTTS_ROOT, "Output_Song_files")
DIR_VOICES    = os.path.join(XTTS_ROOT, "Voices_Cloning")
DIR_AMBIENT   = os.path.join(XTTS_ROOT, "Ambient_Musics")
DIR_PUNCTUAL  = os.path.join(XTTS_ROOT, "Punctual_sounds")
DIR_MP3       = os.path.join(XTTS_ROOT, "MP3toTXT")
DIR_TXT       = os.path.join(XTTS_ROOT, "Song_to_TXT_with_Pauses")
# .med projects: the script plus everything it depends on. Its own folder,
# because a project is not a prompt -- Prompts/ holds the text alone.
DIR_PROJECTS  = os.path.join(XTTS_ROOT, "Meditation_Projects")

def _ensure_dir(d):
    """Return the directory, creating it when it is one of ours.

    Every DIR_* below XTTS_ROOT belongs to the app and is meant to be filled --
    Voice_Presets is already created on its first save, and there is no reason
    for Meditation_Projects or any other to behave differently. A folder that
    does not exist yet used to send the dialog to HOME, so the first save landed
    anywhere. Anything outside XTTS_ROOT is left alone and still falls back.
    """
    if os.path.isdir(d):
        return d
    try:
        if os.path.abspath(d).startswith(os.path.abspath(XTTS_ROOT) + os.sep):
            os.makedirs(d, exist_ok=True)
            return d
    except Exception:
        pass
    return os.path.expanduser("~")

# ── File chooser ─────────────────────────────────────────────────────────────
# One Tk/ttk child dialog, sharing this application's theme and event loop.
# The module-level replacement also covers the embedded Brainwave editors.
import studio_file_dialog as _studio_dialog

_studio_dialog.configure(
    parent=lambda: _root,
    shortcuts=lambda: [
        ('Projet XTTS', XTTS_ROOT), ('Voix de référence', DIR_VOICES),
        ('Audio généré', DIR_OUTPUT), ('Ambiances', DIR_AMBIENT),
        ('Prompts', DIR_PROMPTS),
        ('Brainwave Presets', os.path.join(XTTS_ROOT, 'Brainwave_Presets')),
    ],
    before_preview=lambda: _stop_player(),
)
_ask_open = _studio_dialog.askopenfilename
_ask_multi = _studio_dialog.askopenfilenames
_ask_save = _studio_dialog.asksaveasfilename
filedialog.askopenfilename = _ask_open
filedialog.askopenfilenames = _ask_multi
filedialog.asksaveasfilename = _ask_save
filedialog.askdirectory = _studio_dialog.askdirectory


GEN_FORMATS = ('mp3', 'wav', 'flac', 'ogg')     # what guided_meditation_generator_v23 writes


def output_with_extension(path, fmt):
    """(path, None) with '.fmt' added when the name has no extension, or
    (path, message) when its extension is not one the generator writes."""
    path = path.strip()
    ext = os.path.splitext(path)[1].lower()
    if not ext:
        return path + '.' + fmt, None
    if ext[1:] not in GEN_FORMATS:
        return path, (f"Unsupported output extension {ext!r}: use "
                      + ", ".join('.' + e for e in GEN_FORMATS))
    return path, None


def _single_extension(filetypes):
    """'.wav' for [("WAV", "*.wav"), ("All", "*.*")]: the one extension a save
    field accepts, or None when it accepts several (then the choice is made
    elsewhere -- the Meditation tab has a Format list)."""
    exts = [pat[1:] for _label, pats in (filetypes or []) for pat in pats.split()
            if pat.startswith('*.') and pat != '*.*']
    return exts[0] if len(set(exts)) == 1 else None


def browse_file(var, filetypes=None, save=False, initialdir=None, defaultextension=None):
    """defaultextension: '.mp3', or a function returning one (read at click
    time, so it follows a Format list). A save dialog adds it to a name typed
    without an extension; zenity does not do it by itself, and it cannot tell
    which of its filters was selected."""
    if filetypes is None:
        filetypes = [("All", "*.*")]
    d = _ensure_dir(initialdir) if initialdir else None
    if save:
        ext = defaultextension() if callable(defaultextension) else defaultextension
        ext = ext or _single_extension(filetypes)
        kw = {'defaultextension': ext} if ext else {}
        path = filedialog.asksaveasfilename(filetypes=filetypes, initialdir=d, **kw)
    else:
        path = filedialog.askopenfilename(filetypes=filetypes, initialdir=d)
    if path:
        var.set(path)


def browse_files(var, filetypes=None, initialdir=None):
    if filetypes is None:
        filetypes = [("All", "*.*")]
    d = _ensure_dir(initialdir) if initialdir else None
    paths = list(filedialog.askopenfilenames(filetypes=filetypes, initialdir=d))
    if paths:
        # Semicolon, not space: a path can contain spaces, a semicolon cannot.
        var.set(" ; ".join(paths))


# Global audio player (one at a time)
_player_state = {'proc': None, 'btn': None}

def _stop_player():
    """Stop current player and reset button."""
    if _player_state['proc'] is not None:
        try:
            _player_state['proc'].terminate()
            _player_state['proc'].kill()
        except Exception:
            pass
        _player_state['proc'] = None
    if _player_state['btn'] is not None:
        try:
            _player_state['btn'].config(text="> Play", bg='#1a6b9e')
        except Exception:
            pass
        _player_state['btn'] = None

def play_toggle(path, btn=None):
    """Toggle Play/Stop for audio file."""
    # If active button → stop
    if _player_state['btn'] is btn and btn is not None:
        _stop_player()
        return
    # Otherwise stop current and start new
    _stop_player()

    if not path:
        return
    p = path.strip()
    if not p or not os.path.exists(p):
        return

    try:
        proc = subprocess.Popen(
            ['ffplay', '-nodisp', '-autoexit', '-loglevel', 'quiet', p],
            **_no_window(),
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except FileNotFoundError:
        try:
            proc = subprocess.Popen(['aplay', p],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except FileNotFoundError:
            return

    _player_state['proc'] = proc
    _player_state['btn']  = btn
    if btn:
        btn.config(text="[] Stop", bg='#c0392b')

    def _watch():
        proc.wait()
        if _player_state['proc'] is proc:
            _player_state['proc'] = None
            _player_state['btn']  = None
            if btn:
                try:
                    btn.config(text="> Play", bg='#1a6b9e')
                except Exception:
                    pass
    threading.Thread(target=_watch, daemon=True).start()


def play_file(path):
    play_toggle(path, None)



def split_paths(text):
    """Split a multi-file field into paths, tolerating spaces in names.

    Splitting on whitespace alone was wrong: half the sound libraries ship files
    called "Chant du coq (ID 0283).wav", and each word became a missing file.
    Splitting never is wrong too: voice rows have always held several references
    separated by spaces, and that is the main quality lever in XTTS.

    So: semicolons and newlines win, since neither can appear in a path. Failing
    that, whitespace is tried and kept only when the pieces look like real
    paths -- every one of them exists, or every one of them ends in an audio or
    text extension. Anything else is one path with spaces in it.
    """
    if not text or not text.strip():
        return []
    out = []
    # Each ';'-separated piece still goes through the whitespace rule, so a
    # field holding old space-separated paths with a new ' ; '-joined one
    # appended after it is still read correctly.
    for piece in text.replace("\n", ";").split(";"):
        piece = piece.strip()
        if not piece:
            continue
        parts = piece.split()
        if len(parts) > 1:
            exts = ('.wav', '.mp3', '.flac', '.ogg', '.aiff', '.aif', '.m4a', '.txt')
            if (all(os.path.exists(p) for p in parts)
                    or all(p.lower().endswith(exts) for p in parts)):
                out += parts
                continue
        out.append(piece)
    return out


def add_row(parent, label, var, row, filetypes=None, save=False, multi=False, initialdir=None,
            defaultextension=None):
    parent.grid_columnconfigure(1, weight=1)
    tk.Label(parent, text=label, anchor='w', width=20).grid(
        row=row, column=0, sticky='w', padx=6, pady=3)
    tk.Entry(parent, textvariable=var).grid(
        row=row, column=1, sticky='ew', padx=4, pady=3)
    col = 2
    if multi:
        tk.Button(parent, text="Browse", width=9,
            command=lambda: browse_files(var, filetypes, initialdir)).grid(
            row=row, column=col, padx=4, pady=3)
    else:
        tk.Button(parent, text="Browse", width=9,
            command=lambda: browse_file(var, filetypes, save, initialdir, defaultextension)).grid(
            row=row, column=col, padx=4, pady=3)



# On Windows every subprocess.Popen opens its own console window. During an
# optimisation run that spawns hundreds of renders, they flash on screen
# constantly. This flag hides them; it is ignored on Linux and macOS.
def _no_window():
    import subprocess as _sp
    if os.name == 'nt':
        try:
            si = _sp.STARTUPINFO()
            si.dwFlags |= _sp.STARTF_USESHOWWINDOW
            return {'startupinfo': si,
                    'creationflags': getattr(_sp, 'CREATE_NO_WINDOW', 0)}
        except Exception:
            pass
    return {}



def save_console(widget, what="log"):
    """Write the console to a file.

    Selecting and copying depends on the window manager, the keyboard layout
    and which widget owns the X selection -- it fails often enough that a long
    run's output could not be kept at all. Writing to a file depends on none of
    that.
    """
    txt = widget.get('1.0', 'end-1c')
    if not txt.strip():
        return
    import datetime as _dt
    stamp = _dt.datetime.now().strftime('%Y%m%d_%H%M%S')
    path = filedialog.asksaveasfilename(
        title="Save console output", defaultextension=".txt",
        filetypes=[("Text", "*.txt"), ("All files", "*.*")],
        initialfile=f"{what}_{stamp}.txt",
        initialdir=_ensure_dir(LOGS_DIR))
    if not path:
        return
    try:
        with open(path, 'w', encoding='utf-8') as fh:
            fh.write(txt)
        widget.config(state='normal')
        widget.insert('end', f"\n[OK] Console saved to {path}\n")
        widget.see('end')
    except Exception as e:
        widget.config(state='normal')
        widget.insert('end', f"\n[ERR] Could not save: {e}\n")
        widget.see('end')


def copy_console(widget):
    """Copy everything to the clipboard, without relying on a selection."""
    txt = widget.get('1.0', 'end-1c')
    if not txt.strip():
        return
    try:
        widget.clipboard_clear()
        widget.clipboard_append(txt)
        widget.update()          # keep it after the window closes
    except Exception:
        pass


def add_console(parent, start_row):
    """Console plus its own Save/Copy/Clear bar, in one grid cell.

    The bar cannot go on the next grid row: in every tab that row already holds
    the Run/Stop buttons. So console and bar share a container, which occupies
    the single cell the caller asked for.
    """
    parent.grid_rowconfigure(start_row, weight=1)
    parent.grid_columnconfigure(1, weight=1)

    box = tk.Frame(parent)
    box.grid(row=start_row, column=0, columnspan=3, sticky='nsew', padx=8, pady=4)
    box.grid_rowconfigure(0, weight=1)
    box.grid_columnconfigure(0, weight=1)

    console = scrolledtext.ScrolledText(
        box, height=18, bg='#1e1e1e', fg='#d4d4d4',
        font=('Courier', 9), state='normal')
    console.grid(row=0, column=0, sticky='nsew')
    _make_readonly(console)

    bar = tk.Frame(box)
    bar.grid(row=1, column=0, sticky='w', pady=(2, 0))
    tk.Button(bar, text="Save log...", width=12,
              command=lambda: save_console(console)).pack(side='left', padx=(0, 3))
    tk.Button(bar, text="Copy all", width=9,
              command=lambda: copy_console(console)).pack(side='left', padx=3)
    tk.Button(bar, text="Clear", width=7,
              command=lambda: (console.config(state='normal'),
                               console.delete('1.0', 'end'))).pack(side='left',
                                                                   padx=3)
    return console


_TK_SAFE = {0x2014: '-', 0x2013: '-', 0x2212: '-', 0x2192: '->', 0x2190: '<-', 0x2191: '^', 0x2193: 'v',
            0x2026: '...', 0x2022: '*', 0x2248: '~', 0x2265: '>=', 0x2264: '<=', 0x2260: '!=', 0x0394: 'd',
            0x2713: 'OK', 0x2714: 'OK', 0x2717: 'X', 0x2715: 'X', 0x2500: '-', 0x2502: '|', 0x2550: '=',
            0x2018: "'", 0x2019: "'", 0x201c: '"', 0x201d: '"', 0x0153: 'oe', 0x0152: 'OE'}


def _tk_safe(text):
    """Text a Tk without Xft can draw: common symbols spelled in ASCII,
    anything else beyond Latin-1 (emoji...) shown as '?'."""
    text = str(text).translate(_TK_SAFE)
    return ''.join(c if ord(c) < 256 else '?' for c in text)


def log(console, text):
    if _root:
        _root.after(0, lambda c=console, t=_tk_safe(text): (c.config(state='normal'), c.insert('end', t + '\n'), c.see('end')))
    # On laisse state='normal' pour permettre la sélection/copie
    # On bloque juste les touches qui modifient le texte via binding

def _make_readonly(widget):
    """
    Read-only but selectable/copyable console widget.
    Supported shortcuts:
      Ctrl+C       -> copy selection
      Ctrl+Insert  -> copy selection
      Ctrl+A       -> select all
      Ctrl+V       -> no effect (read-only)
      Shift+Insert -> no effect (read-only)
      Shift+Delete -> no effect (read-only)
    """
    def block_edit(e):
        ctrl  = e.state & 0x4
        shift = e.state & 0x1

        # Ctrl+C ou Ctrl+Insert → copier
        if ctrl and e.keysym in ('c', 'C', 'Insert'):
            return
        # Ctrl+A → tout sélectionner
        if ctrl and e.keysym in ('a', 'A'):
            widget.tag_add('sel', '1.0', 'end')
            return 'break'
        # Navigation et sélection clavier
        if e.keysym in ('Left','Right','Up','Down','Home','End',
                        'Prior','Next','Shift_L','Shift_R',
                        'Control_L','Control_R','Alt_L','Alt_R'):
            return
        # Bloquer tout le reste (pas d'édition)
        return 'break'

    widget.bind('<Key>', block_edit)
    widget.config(cursor='xterm')

    # Menu clic droit
    menu = tk.Menu(widget, tearoff=0)
    menu.add_command(label="Copy",             command=lambda: widget.event_generate('<<Copy>>'))
    menu.add_command(label="Select all",       command=lambda: widget.tag_add('sel','1.0','end'))
    menu.add_separator()
    menu.add_command(label="Clear console",    command=lambda: [widget.config(state='normal'),
                                                                 widget.delete('1.0','end')])

    def show_menu(e):
        menu.tk_popup(e.x_root, e.y_root)

    widget.bind('<Button-3>', show_menu)

    # Copie auto dans clipboard X11 sur sélection souris
    def on_select(e):
        try:
            sel = widget.get('sel.first', 'sel.last')
            if sel:
                widget.clipboard_clear()
                widget.clipboard_append(sel)
        except tk.TclError:
            pass
    widget.bind('<ButtonRelease-1>', on_select)

def run_cmd(cmd, console, btn, stop_btn=None, line_callback=None):
    # Capture Tk variables on the main thread. A job keeps its own model and metrics.
    session = {}
    if globals().get('_voice_lab') and len(cmd) >= 2 and os.path.basename(cmd[1]) in (
        'xtts_pipeline.py', 'xtts_optimize.py', 'voice_comparator.py', 'voice_validator.py',
        'guided_meditation_generator_v23.py'):
        session = _voice_lab.environment()
    import time as _t, re as _re
    proc_holder = [None]
    timer_on = [False]
    stopped = [False]

    def _setinfo(s):
        if _root and hasattr(btn, '_info_var'):
            _root.after(0, lambda: btn._info_var.set(s))

    def _tick(t0, prog):
        if not timer_on[0]: return
        e = int(_t.time()-t0); h,m,s = e//3600,(e%3600)//60,e%60
        _setinfo(f"[{h:02d}:{m:02d}:{s:02d}]  {prog[0]}")
        if timer_on[0] and _root: _root.after(1000, lambda: _tick(t0, prog))

    def _run():
        btn.config(state='disabled', text='... Running...')
        if stop_btn: stop_btn.config(state='normal')
        log(console, ">  " + " ".join(str(c) for c in cmd) + "\n")
        t0 = _t.time(); prog = [""]
        timer_on[0] = True
        if _root: _root.after(1000, lambda: _tick(t0, prog))
        try:
            env = os.environ.copy()
            env.update(session)
            env['PYTHONUNBUFFERED'] = '1'
            proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1, env=env,
                start_new_session=False, **_no_window())  # keep in same session for killpg
            proc_holder[0] = proc
            for line in proc.stdout:
                txt = line.rstrip()
                import re as _rf
                txt = _rf.sub(r'<[^>]+_reminder>.*?</[^>]+_reminder>', '', txt, flags=_rf.DOTALL).strip()
                # Hidden progress marker [PROGRESS=n/N] is consumed by the
                # GUI label and NOT echoed to the console.
                m = _re.search(r'\[PROGRESS=(\d+)/(\d+)\]', txt)
                if m:
                    cur, tot = int(m.group(1)), int(m.group(2))
                    pct = int(cur * 100 / tot) if tot else 0
                    prog[0] = f"[{cur}/{tot}] [{pct}%]"
                    # Strip the marker from the line; if nothing else remains,
                    # don't print an empty line.
                    txt = _rf.sub(r'\[PROGRESS=\d+/\d+\]', '', txt).strip()
                if txt:
                    log(console, txt)
                    if line_callback:
                        _root.after(0, lambda t=txt: line_callback(t))
            proc.wait()
            # Stop kills the child (SIGKILL: code -9 on Linux, 1 on Windows),
            # which used to be reported as an error.
            if proc.returncode == 0:   log(console, "\n[OK] Done.")
            elif stopped[0] or proc.returncode == -15:
                log(console, "\n[STOP] Stopped.")
            else:                      log(console, f"\n[ERR] Error (code {proc.returncode})")
        except Exception as e:
            log(console, f"\n[ERR] {e}")
        finally:
            timer_on[0] = False
            # Freeze the final elapsed time + last progress in the info label
            # so it stays visible until the next run.
            final_e = int(_t.time() - t0)
            fh, fm, fs = final_e // 3600, (final_e % 3600) // 60, final_e % 60
            tail = f"  {prog[0]}  done" if prog[0] else "  done"
            _setinfo(f"[{fh:02d}:{fm:02d}:{fs:02d}]{tail}")
            btn.config(state='normal', text=btn._orig_text)
            if stop_btn: stop_btn.config(state='disabled')
            proc_holder[0] = None

    def stop():
        if proc_holder[0]:
            stopped[0] = True
            import signal as _sig, os as _os
            try:
                # Kill only the child process and its children, NOT the GUI process
                proc_holder[0].kill()   # SIGKILL directly on child
            except Exception:
                pass
            try:
                # Also kill grandchildren (e.g. whisper spawned by video2txt)
                pgid = _os.getpgid(proc_holder[0].pid)
                gui_pgid = _os.getpgid(_os.getpid())
                if pgid != gui_pgid:   # safety: never kill our own process group
                    _os.killpg(pgid, _sig.SIGKILL)
            except Exception:
                pass
            log(console, "\n[STOP] Stop requested...")

    if stop_btn:
        stop_btn._stop_fn = stop

    threading.Thread(target=_run, daemon=True).start()

def make_btn(parent, text, cmd_fn, row):
    frame = tk.Frame(parent)
    frame.grid(row=row, column=0, columnspan=3, pady=(8,0))
    btn = tk.Button(frame, text=text, command=lambda: cmd_fn(btn, stop_btn),
                    bg='#2d7d46', fg='white', font=('Arial', 10, 'bold'), width=22)
    btn._orig_text = text
    btn.pack(side='left', padx=4)
    stop_btn = tk.Button(frame, text="Stop", state='disabled',
                         command=lambda: stop_btn._stop_fn() if hasattr(stop_btn, '_stop_fn') else None,
                         bg='#c0392b', fg='white', font=('Arial', 10, 'bold'), width=8)
    stop_btn.pack(side='left', padx=4)
    info_var = tk.StringVar(value="")
    tk.Label(frame, textvariable=info_var, font=('Courier', 9), fg='#222222', anchor='w').pack(side='left', padx=8)
    btn._info_var = info_var
    stop_btn._info_var = info_var
    return btn, stop_btn


# ── Tab: Generator ─────────────────────────────────────────────────────────


# ── Language-aware default sentences ─────────────────────────────────────────
# The scoring tools transcribe the clone against the sentence they asked for,
# so the sentence must be in the target language. These fields follow the
# language combobox — but only while they still hold a built-in default, so a
# sentence you typed is never overwritten.
try:
    from probe_texts import (default_text as _language_default_text,
                             supported as _langs_ok,
                             default_lang as _default_lang)
except Exception:                                    # keep the GUI usable
    def _language_default_text(lang): return ""
    def _langs_ok(): return ['en']
    def _default_lang(): return 'EN'

def _default_text(lang):
    try:
        return _language_default_text(lang)
    except ValueError:
        return ""  # unsupported default: user must enter language-specific prose


# Start on the user's own language rather than imposing one: an explicit
# XTTS_STUDIO_LANG wins, else the system locale when we have sentences for it,
# else English. No configuration needed for anybody.
DEFAULT_LANG = _default_lang()

_BUILTIN_TEXTS = set()


def _bind_default_text(v_lang, v_text, extra=''):
    """Keep v_text in sync with v_lang unless the user edited it."""
    def _apply(*_):
        cur = v_text.get().strip()
        if cur and cur not in _BUILTIN_TEXTS:
            return                                   # user text: leave it alone
        new = _default_text(v_lang.get()) + extra
        _BUILTIN_TEXTS.add(new)
        v_text.set(new)
    _BUILTIN_TEXTS.add(v_text.get().strip())
    v_lang.trace_add('write', _apply)
    _apply()


def scrollable_tab(nb, title):
    """Add a notebook tab whose content scrolls vertically.

    The Generator tab grows with every voice and every punctual sound added, so
    on a laptop screen the lower rows and the Generate button end up out of
    reach. The tab itself cannot be resized, hence the canvas.

    Returns (scrolling_frame, fixed_footer). The console and the Run/Stop row
    belong in the footer: putting them inside the scroll meant they slid out of
    sight as soon as a voice or a sound was added, and the window opened with
    neither of them visible.
    """
    outer = ttk.Frame(nb)
    nb.add(outer, text=title)
    outer.grid_rowconfigure(0, weight=1)
    outer.grid_columnconfigure(0, weight=1)

    canvas = tk.Canvas(outer, highlightthickness=0)
    vsb = ttk.Scrollbar(outer, orient='vertical', command=canvas.yview)
    canvas.configure(yscrollcommand=vsb.set)
    canvas.grid(row=0, column=0, sticky='nsew')
    vsb.grid(row=0, column=1, sticky='ns')

    inner = ttk.Frame(canvas)
    win = canvas.create_window((0, 0), window=inner, anchor='nw')

    def _on_inner(_e=None):
        canvas.configure(scrollregion=canvas.bbox('all'))
    def _on_canvas(e):
        # Keep the content as wide as the visible area, so entries stretch
        # instead of leaving a dead strip on the right.
        canvas.itemconfigure(win, width=e.width)
    inner.bind('<Configure>', _on_inner)
    canvas.bind('<Configure>', _on_canvas)

    def _wheel(e):
        if str(canvas) not in str(e.widget) and e.widget is not canvas:
            pass
        canvas.yview_scroll(-1 if getattr(e, 'num', 0) == 4 or getattr(e, 'delta', 0) > 0 else 1,
                            'units')
    for seq in ('<MouseWheel>', '<Button-4>', '<Button-5>'):
        canvas.bind_all(seq, _wheel, add='+')

    footer = ttk.Frame(outer)
    footer.grid(row=1, column=0, columnspan=2, sticky='ew')
    footer.grid_columnconfigure(1, weight=1)
    return inner, footer

def tab_generator(nb):
    f, foot = scrollable_tab(nb, "[Gen] Generator")
    f.grid_columnconfigure(1, weight=1)
    f.grid_rowconfigure(7, weight=1)

    v_script  = tk.StringVar()
    v_output  = tk.StringVar()
    v_ambient = tk.StringVar()
    v_music   = tk.StringVar()

    add_row(f, "Script (.txt)",  v_script,  1, [("Text","*.txt"),("All","*.*")], initialdir=DIR_PROMPTS)
    add_row(f, "Output (wav/mp3)", v_output, 2, [("WAV","*.wav"),("MP3","*.mp3"),("FLAC","*.flac"),("OGG","*.ogg"),("All","*.*")], save=True, initialdir=DIR_OUTPUT,
            defaultextension=lambda: '.' + v_gen_format.get())

    # ── Voices — one row per voice, each with multi-ref support ──────────────
    voices_frame = tk.LabelFrame(f, text="Voices", padx=4, pady=2)
    voices_frame.grid(row=3, column=0, columnspan=3, sticky='ew', padx=6, pady=3)
    voices_frame.grid_columnconfigure(1, weight=1)
    voice_rows_gen = []

    btn_add_voice = tk.Button(voices_frame, text="+ Add voice",
                              bg='#2d6a2d', fg='white')
    btn_add_voice.pack(anchor='w', padx=4, pady=2)

    def add_gen_voice_row(num, path=""):
        v_num  = tk.StringVar(value=f"Voice [{num}]")
        v_refs = tk.StringVar(value=path)
        row_f  = tk.Frame(voices_frame)
        row_f.pack(fill='x', padx=2, pady=1, before=btn_add_voice)
        row_f.grid_columnconfigure(1, weight=1)

        tk.Label(row_f, textvariable=v_num, width=9, anchor='w').pack(side='left')

        entry = tk.Entry(row_f, textvariable=v_refs)
        entry.pack(side='left', fill='x', expand=True, padx=3)

        def browse_refs(v=v_refs):
            files = filedialog.askopenfilenames(
                filetypes=[("Audio","*.wav *.mp3 *.flac *.ogg"),("All","*.*")],
                initialdir=DIR_VOICES)
            if files:
                existing = v.get().strip()
                new_files = " ; ".join(files)
                v.set((existing + " ; " + new_files).strip() if existing else new_files)

        tk.Button(row_f, text="Browse", width=8, command=browse_refs).pack(side='left', padx=2)

        entry_tuple = (v_num, v_refs, row_f)

        def remove(e=entry_tuple):
            e[2].destroy()
            voice_rows_gen.remove(e)
            for slot, (label, _, _) in enumerate(voice_rows_gen, 1):
                label.set(f"Voice [{slot}]")

        tk.Button(row_f, text="X", width=2, fg='red', command=remove).pack(side='left', padx=1)
        voice_rows_gen.append(entry_tuple)

    add_gen_voice_row(1)

    def add_gen_voice():
        add_gen_voice_row(len(voice_rows_gen) + 1)

    btn_add_voice.config(command=add_gen_voice)

    v_voice_takes = tk.StringVar(value='1')
    v_gen_match = tk.BooleanVar(value=False)
    take_bar = tk.Frame(voices_frame)
    take_bar.pack(anchor='w', padx=4, pady=2)
    tk.Label(take_bar, text="Takes per phrase").pack(side='left')
    ttk.Combobox(take_bar, textvariable=v_voice_takes, width=3, state='readonly',
                 values=['1', '2', '3', '4', '5']).pack(side='left', padx=4)
    tk.Label(take_bar, text="Use 2-5 sampled takes to rank each sentence with the selected voice metrics.",
             fg='grey').pack(side='left')
    v_gen_strength = tk.StringVar(value='100')
    match_bar = tk.Frame(voices_frame)
    match_bar.pack(anchor='w', padx=4)
    tk.Checkbutton(match_bar, text="Match prosody per voice", variable=v_gen_match).pack(side='left')
    tk.Label(match_bar, text="Strength (%)").pack(side='left', padx=(6, 0))
    ttk.Combobox(match_bar, textvariable=v_gen_strength, width=5, state='readonly',
                 values=['25', '50', '75', '100']).pack(side='left', padx=4)
    tk.Label(match_bar, text="Brings the voice to its references' pitch and range. Pauses are not changed.",
             fg='grey').pack(side='left')

    add_row(f, "Ambient",       v_ambient, 4, [("Audio","*.wav *.mp3 *.flac *.ogg"),("All","*.*")], initialdir=DIR_AMBIENT)
    # ── Punctual sounds — one row per sound, numbered like the voices ────────
    # A single field separated by spaces broke on every library file called
    # "Chant du coq (ID 0283).wav"; one row per sound removes the question of
    # separators entirely, and the number shown is the one to use in [music=N].
    music_frame = tk.LabelFrame(f, text="Punctual sounds", padx=4, pady=2)
    music_frame.grid(row=5, column=0, columnspan=3, sticky='ew', padx=6, pady=3)
    music_frame.grid_columnconfigure(1, weight=1)
    music_rows_gen = []

    btn_add_music = tk.Button(music_frame, text="+ Add sound",
                              bg='#2d6a2d', fg='white')
    btn_add_music.pack(anchor='w', padx=4, pady=2)

    def _renumber_music():
        for i, (lbl, _v, _rf) in enumerate(music_rows_gen, start=1):
            lbl.config(text=f"music_{i}")

    def add_music_row(path=""):
        v_path = tk.StringVar(value=path)
        row_f = tk.Frame(music_frame)
        row_f.pack(fill='x', padx=2, pady=1, before=btn_add_music)
        lbl = tk.Label(row_f, text=f"music_{len(music_rows_gen) + 1}",
                       width=9, anchor='w')
        lbl.pack(side='left')
        tk.Entry(row_f, textvariable=v_path).pack(side='left', fill='x',
                                                  expand=True, padx=3)

        def browse_one(v=v_path):
            p = filedialog.askopenfilename(
                filetypes=[("Audio", "*.wav *.mp3 *.flac *.ogg"), ("All", "*.*")],
                initialdir=_ensure_dir(DIR_PUNCTUAL))
            if p:
                v.set(p)
        tk.Button(row_f, text="Browse", width=8,
                  command=browse_one).pack(side='left', padx=2)

        entry = (lbl, v_path, row_f)

        def remove(e=entry):
            e[2].destroy()
            if e in music_rows_gen:
                music_rows_gen.remove(e)
            _renumber_music()
        tk.Button(row_f, text="X", width=2, fg='red',
                  command=remove).pack(side='left', padx=1)
        music_rows_gen.append(entry)

    add_music_row()
    btn_add_music.config(command=lambda: add_music_row())

    # Kept so the rest of the code (and older saved settings) still see one
    # field: it mirrors the rows, joined with the separator that cannot appear
    # in a path.
    def _sync_music_var(*_a):
        v_music.set(" ; ".join(v.get().strip()
                               for _l, v, _r in music_rows_gen if v.get().strip()))

    # ── MP3 output options ────────────────────────────────────────────────────
    # The Format list gives the extension of an output named without one (Browse
    # and Run); an extension typed in the name wins.
    v_gen_format      = tk.StringVar(value='mp3')
    v_gen_mp3_bitrate = tk.StringVar(value='192')
    v_gen_mp3_mode    = tk.StringVar(value='cbr')
    tk.Label(f, text="Format / MP3 (kbps)", anchor='w', width=20).grid(row=6, column=0, sticky='w', padx=6, pady=3)
    frm_gen_mp3 = tk.Frame(f)
    frm_gen_mp3.grid(row=6, column=1, sticky='w', padx=4)
    ttk.Combobox(frm_gen_mp3, textvariable=v_gen_format, width=5, state='readonly',
        values=list(GEN_FORMATS)).pack(side='left', padx=(0, 10))
    ttk.Combobox(frm_gen_mp3, textvariable=v_gen_mp3_bitrate, width=6, state='readonly',
        values=['128','160','192','256','320']).pack(side='left')
    ttk.Combobox(frm_gen_mp3, textvariable=v_gen_mp3_mode, width=5, state='readonly',
        values=['cbr','vbr']).pack(side='left', padx=6)
    tk.Label(frm_gen_mp3, text="(bit rate and mode: .mp3 only)", fg='grey').pack(side='left')

    def _format_follows_output(*_):
        # The type chosen in the file chooser, or an extension typed in the
        # field, is the one written: the Format list shows it instead of
        # disagreeing with the name.
        ext = os.path.splitext(v_output.get().strip())[1].lower().lstrip('.')
        if ext in GEN_FORMATS and ext != v_gen_format.get():
            v_gen_format.set(ext)
    v_output.trace_add('write', _format_follows_output)

    # Project files, on the right of the MP3 row: a prompt on its own says
    # nothing about which voices and which sounds went with it, so reopening a
    # session meant remembering. A .med carries the lot, the script text
    # included, and is therefore worth sharing as a single file.
    proj_frame = tk.LabelFrame(f, text="Project", padx=4, pady=2)
    proj_frame.grid(row=0, column=0, columnspan=3, sticky='ew', padx=6, pady=(4, 3))
    proj_bar = tk.Frame(proj_frame)
    proj_bar.pack(anchor='w')

    def save_project():
        path = filedialog.asksaveasfilename(
            title="Save project", defaultextension=".med",
            filetypes=[("Meditation project", "*.med"), ("All", "*.*")],
            initialdir=_ensure_dir(DIR_PROJECTS))
        if not path:
            return
        sounds = [v.get().strip() for _l, v, _r in music_rows_gen if v.get().strip()]
        voices = [v.get().strip() for _n, v, _f in voice_rows_gen]
        # Build the whole text before touching the file: opening it truncates
        # at once, so a failure here would leave an empty project behind.
        try:
            # One line per voice. A single voice row can hold SEVERAL reference
            # files -- XTTS averages their speaker embeddings, which is the main
            # quality lever -- so writing every row into one "voices =" line
            # would have made it impossible to tell where voice 1 ended and
            # voice 2 began, since both use the same separator.
            voice_block = "".join(f"voice       = {v}\n" for v in voices)
            body = (
                "# XTTS Voice Studio project\n"
                f"script_path = {v_script.get().strip()}\n"
                f"output      = {v_output.get().strip()}\n"
                + voice_block
                + f"ambient     = {v_ambient.get().strip()}\n"
                + f"sounds      = {' ; '.join(sounds)}\n"
                + f"format      = {v_gen_format.get()}\n"
                + f"mp3_bitrate = {v_gen_mp3_bitrate.get()}\n"
                + f"mp3_mode    = {v_gen_mp3_mode.get()}\n"
                + f"voice_takes = {v_voice_takes.get()}\n"
                + f"match_prosody = {int(v_gen_match.get())}\n"
                + f"prosody_strength = {v_gen_strength.get()}\n"
                + (_voice_lab.project_options() if globals().get('_voice_lab') else "")
                + "--- script ---\n"
                + editor.get('1.0', 'end-1c'))
        except Exception as e:
            log(console, f"[ERR] Could not build the project: {e}")
            return
        try:
            with open(path, 'w', encoding='utf-8') as fh:
                fh.write(body)
            log(console, f"[OK] Project saved: {os.path.basename(path)} "
                         f"({len(voices)} voice(s), {len(sounds)} sound(s))")
        except Exception as e:
            log(console, f"[ERR] Could not save: {e}")

    def load_project():
        path = filedialog.askopenfilename(
            title="Load project",
            filetypes=[("Meditation project", "*.med"), ("All", "*.*")],
            initialdir=_ensure_dir(DIR_PROJECTS))
        if not path:
            return
        try:
            raw = open(path, encoding='utf-8').read().replace('\r', '')
        except Exception as e:
            log(console, f"[ERR] Could not read: {e}")
            return
        head, sep, script = raw.partition("--- script ---\n")
        if not sep:
            log(console, "[ERR] Not a project file (no script section).")
            return
        cfg = {}
        voice_lines = []
        for line in head.splitlines():
            if line.startswith('#') or '=' not in line:
                continue
            k, _, v = line.partition('=')
            k, v = k.strip(), v.strip()
            if k == 'voice':
                voice_lines.append(v)       # one per row, refs kept together
            elif k == 'voices' and v:
                # Older projects wrote every voice on one line; recover what we
                # can, one reference per row.
                voice_lines.extend(split_paths(v))
            else:
                cfg[k] = v

        if globals().get('_voice_lab'):
            try:
                _voice_lab.restore(cfg)
            except (OSError, ValueError) as exc:
                log(console, f"[ERR] Project model unavailable: {exc}")
                return

        # Format first: an extension in the output name then sets the list too,
        # as it is the one written at Run.
        if cfg.get('format') in GEN_FORMATS:
            v_gen_format.set(cfg['format'])
        v_script.set(cfg.get('script_path', ''))
        v_output.set(cfg.get('output', ''))
        v_ambient.set(cfg.get('ambient', ''))
        if cfg.get('mp3_bitrate'):
            v_gen_mp3_bitrate.set(cfg['mp3_bitrate'])
        if cfg.get('mp3_mode'):
            v_gen_mp3_mode.set(cfg['mp3_mode'])
        takes = cfg.get('voice_takes', '1')
        v_voice_takes.set(takes if takes in ('1', '2', '3', '4', '5') else '1')
        v_gen_match.set(str(cfg.get('match_prosody', '0')) == '1')
        strength = str(cfg.get('prosody_strength', '100'))
        v_gen_strength.set(strength if strength in ('25', '50', '75', '100') else '100')

        # Rebuild the rows rather than filling the existing ones: the project
        # may hold more or fewer than are on screen.
        for _n, _v, rf in list(voice_rows_gen):
            rf.destroy()
        voice_rows_gen.clear()
        for p in voice_lines:
            add_gen_voice_row(len(voice_rows_gen) + 1, p)
        if not voice_rows_gen:
            add_gen_voice_row(1)

        for _l, _v, rf in list(music_rows_gen):
            rf.destroy()
        music_rows_gen.clear()
        for p in split_paths(cfg.get('sounds', '')):
            add_music_row(p)
        if not music_rows_gen:
            add_music_row()

        editor.delete('1.0', 'end')
        editor.insert('1.0', script)
        update_line_numbers()
        log(console, f"[OK] Project loaded: {os.path.basename(path)} "
                     f"({len(voice_rows_gen)} voice(s), "
                     f"{len(music_rows_gen)} sound(s))")

    tk.Button(proj_bar, text="Save project...", width=13,
              command=save_project).pack(side='left', padx=2)
    tk.Button(proj_bar, text="Load project...", width=13,
              command=load_project).pack(side='left', padx=2)
    tk.Label(proj_bar, text="a .med holds the script, the voices, the sounds "
                            "and the output path", fg='grey').pack(side='left',
                                                                   padx=(10, 0))

    # ── Éditeur de prompt ────────────────────────────────────────────────────
    editor_frame = ttk.LabelFrame(f, text="Prompt Editor")
    editor_frame.grid(row=7, column=0, columnspan=3, sticky='nsew', padx=6, pady=4)
    editor_frame.grid_columnconfigure(0, weight=1)
    editor_frame.grid_rowconfigure(4, weight=1)   # editor row expands

    # Editor toolbar
    btn_bar = tk.Frame(editor_frame)
    btn_bar.grid(row=0, column=0, sticky='ew', padx=4, pady=2)

    def nouveau_prompt():
        editor.delete('1.0', 'end')
        v_script.set('')

    def _prompt_dir():
        """The folder of the prompt being edited, else Prompts/. Without it the
        chooser opened in the last folder used for any .txt (or HOME)."""
        cur = v_script.get().strip()
        d = os.path.dirname(cur) if cur else ''
        return d if d and os.path.isdir(d) else _ensure_dir(DIR_PROMPTS)

    def ouvrir_prompt():
        path = filedialog.askopenfilename(title="Open prompt", initialdir=_prompt_dir(),
                                          filetypes=[('Text','*.txt'),('All','*.*')])
        if path:
            v_script.set(path)
            with open(path, encoding='utf-8') as fh:
                editor.delete('1.0', 'end')
                editor.insert('1.0', fh.read().replace('\r', ''))

    def sauvegarder_prompt():
        path = v_script.get()
        if not path:
            path = filedialog.asksaveasfilename(
                title="Save prompt", initialdir=_prompt_dir(),
                filetypes=[('Text','*.txt'),('All','*.*')], defaultextension='.txt')
            if not path: return
            v_script.set(path)
        with open(path, 'w', encoding='utf-8') as fh:
            fh.write(editor.get('1.0', 'end-1c'))
        log_editor(f"Saved: {path}")

    def sauvegarder_sous():
        cur = v_script.get().strip()
        path = filedialog.asksaveasfilename(
            title="Save prompt as", initialdir=_prompt_dir(),
            initialfile=os.path.basename(cur) if cur else '',
            filetypes=[('Text','*.txt'),('All','*.*')], defaultextension='.txt')
        if path:
            v_script.set(path)
            with open(path, 'w', encoding='utf-8') as fh:
                fh.write(editor.get('1.0', 'end-1c'))
            log_editor(f"Saved as: {path}")

    tk.Button(btn_bar, text="New",       command=nouveau_prompt,    width=8).pack(side='left', padx=2)
    tk.Button(btn_bar, text="Open",      command=ouvrir_prompt,     width=8).pack(side='left', padx=2)
    tk.Button(btn_bar, text="Save",      command=sauvegarder_prompt,width=8).pack(side='left', padx=2)
    tk.Button(btn_bar, text="Save as",   command=sauvegarder_sous,  width=8).pack(side='left', padx=2)
    ttk.Separator(btn_bar, orient='vertical').pack(side='left', fill='y', padx=6, pady=2)
    tk.Button(btn_bar, text="Find/Replace (Ctrl+H)", width=20,
              command=lambda: open_find_replace()).pack(side='left', padx=2)
    tk.Button(btn_bar, text="Go to line (Ctrl+G)", width=18,
              command=lambda: open_goto_line()).pack(side='left', padx=2)

    # ── Insert bar: pauses, ambient and punctual music ────────────────────
    # Inserts the exact tag syntax at the caret so it never has to be
    # memorised or mistyped.
    # Two rows, not one: the bar grew with every insert button added and ran
    # off the right edge, so Declare, Trigger, offset and Parallel could only
    # be reached by widening the window. Pauses and ambient on the first row,
    # music and the parallel block on the second.
    ins_bar = tk.Frame(editor_frame)
    ins_bar.grid(row=1, column=0, columnspan=2, sticky='w', padx=4, pady=(0, 1))
    ins_bar2 = tk.Frame(editor_frame)
    ins_bar2.grid(row=2, column=0, columnspan=2, sticky='w', padx=4, pady=(0, 2))

    v_pause_dur = tk.StringVar(value='2')
    v_music_num = tk.StringVar(value='1')
    v_music_dur = tk.StringVar(value='16')
    v_music_vol = tk.StringVar(value='-15')
    v_amb_vol   = tk.StringVar(value='-12')
    v_preset    = tk.StringVar()

    def _insert(tag, newline=True, inline=False):
        """Insert at the CARET.

        Two kinds of tag, two behaviours:
        - inline=True  -> dropped exactly where the caret sits. A pause belongs
          in the middle of a sentence, so it must not jump to the end of the
          line (which is what this did before: it inserted at 'insert lineend'
          whenever the line had text, so a pause placed mid-sentence landed
          after the full stop).
        - inline=False -> the tag gets a line of its own. If the caret is
          mid-line the line is split there, because a directive such as
          ambient_volume= takes effect from that point onwards.
        """
        try:
            if inline:
                editor.insert('insert', tag)
            else:
                pos      = editor.index('insert')
                at_start = pos == editor.index('insert linestart')
                at_end   = pos == editor.index('insert lineend')
                before = '' if at_start else '\n'
                after  = '\n' if (newline or not at_end) else ''
                editor.insert('insert', before + tag + after)
            editor.focus_set()
            update_line_numbers()
        except Exception as e:
            print(f"[!] insert failed: {e}")

    def _num(var, default, keep_int=True):
        """Accept a French decimal comma; emit a clean number."""
        d = var.get().strip().replace(',', '.')
        try:
            f = float(d)
        except ValueError:
            return default
        return str(int(f)) if (keep_int and abs(f - round(f)) < 1e-9) else f"{f:g}"

    def _signed(var, default):
        s = _num(var, default, keep_int=True)
        return s if s.startswith(('-', '+')) else '+' + s

    tk.Label(ins_bar, text="Insert:", fg='#444').pack(side='left', padx=(0, 4))
    tk.Label(ins_bar, text="s").pack(side='left')
    tk.Entry(ins_bar, textvariable=v_pause_dur, width=4).pack(side='left', padx=(0, 4))
    tk.Button(ins_bar, text="Pause",
              command=lambda: _insert(f"[pause={_num(v_pause_dur, '2')}s]",
                                      inline=True),
              width=7).pack(side='left', padx=2)
    tk.Button(ins_bar, text="Paced pause",
              command=lambda: _insert(f"[pause={_num(v_pause_dur, '2')}s,start]",
                                      inline=True),
              width=12).pack(side='left', padx=2)

    ttk.Separator(ins_bar, orient='vertical').pack(side='left', fill='y', padx=6, pady=2)

    # Ambient bed: the parser accepts 'ambient_volume' ONLY — 'ambient_vol' is
    # silently treated as plain text and the bed never plays.
    tk.Label(ins_bar, text="dB").pack(side='left')
    tk.Entry(ins_bar, textvariable=v_amb_vol, width=4).pack(side='left', padx=(0, 4))
    tk.Button(ins_bar, text="Ambient",
              command=lambda: _insert(f"ambient_volume={_num(v_amb_vol, '-12')}"),
              width=8).pack(side='left', padx=2)

    tk.Label(ins_bar2, text="Music:", fg='#444').pack(side='left', padx=(0, 4))
    tk.Label(ins_bar2, text="music #").pack(side='left')
    tk.Entry(ins_bar2, textvariable=v_music_num, width=3).pack(side='left')
    tk.Label(ins_bar2, text="s").pack(side='left', padx=(4, 0))
    tk.Entry(ins_bar2, textvariable=v_music_dur, width=4).pack(side='left')
    tk.Label(ins_bar2, text="dB").pack(side='left', padx=(4, 0))
    tk.Entry(ins_bar2, textvariable=v_music_vol, width=4).pack(side='left', padx=(0, 4))
    tk.Button(ins_bar2, text="Declare",
              command=lambda: _insert(
                  f"music_{v_music_num.get().strip() or '1'}="
                  f"{_num(v_music_dur, '16')}s,{_signed(v_music_vol, '-15')}"),
              width=8).pack(side='left', padx=2)
    tk.Button(ins_bar2, text="Trigger",
              command=lambda: _insert(f"[music={v_music_num.get().strip() or '1'}]",
                                      inline=True),
              width=8).pack(side='left', padx=2)

    ttk.Separator(ins_bar2, orient='vertical').pack(side='left', fill='y', padx=6, pady=2)

    # Parallel block: two or more voices speaking at once. offset= takes ONE
    # value (every non-first voice shifted by it) or a comma-separated list,
    # one absolute start time per voice from the second on -- "1s,5s" puts
    # voice 2 at 1s and voice 3 at 5s. Left empty, all voices start together.
    v_par_off = tk.StringVar(value="")
    tk.Label(ins_bar2, text="offset").pack(side='left')
    tk.Entry(ins_bar2, textvariable=v_par_off, width=12).pack(side='left', padx=(0, 2))
    tk.Label(ins_bar2, text="s, any separator", fg='#777',
             font=("Arial", 8)).pack(side='left', padx=(0, 4))

    def _insert_parallel():
        # Accept whatever separator comes to hand -- "1 2 5", "1,2,5", "1; 2; 5"
        # or "1s 5s 4s" -- and always emit commas, because that is the only
        # thing the generator's parser splits on: spaces gave it a single
        # unreadable run and the offsets silently came out empty. Stripping
        # spaces without treating them as separators is what produced
        # "offset=1s5s4s".
        raw = v_par_off.get().strip()
        nums = re.findall(r'[\d.]+', raw)
        if nums:
            head = "[parallel, offset=" + ",".join(f"{n}s" for n in nums) + "]"
        else:
            head = "[parallel]"
        try:
            # Wrap the selection when there is one -- writing the voice lines
            # first and bracketing them afterwards is the natural order.
            if editor.tag_ranges('sel'):
                body = editor.get('sel.first', 'sel.last').rstrip('\n')
                editor.delete('sel.first', 'sel.last')
                editor.insert('insert', f"{head}\n{body}\n[/parallel]\n")
            else:
                pos = editor.index('insert')
                at_start = pos == editor.index('insert linestart')
                before = '' if at_start else '\n'
                editor.insert('insert', f"{before}{head}\n")
                mark = editor.index('insert')
                editor.insert('insert', "\n[/parallel]\n")
                editor.mark_set('insert', mark)   # caret inside the block
            editor.focus_set()
            update_line_numbers()
        except Exception as e:
            print(f"[!] parallel insert failed: {e}")

    tk.Button(ins_bar2, text="Parallel", command=_insert_parallel,
              width=8).pack(side='left', padx=2)

    # ── Voice presets: save the {} / [] pair once, paste it into any script ──
    preset_bar = tk.Frame(editor_frame)
    preset_bar.grid(row=3, column=0, columnspan=2, sticky='w', padx=4, pady=(0, 2))

    # Shared with the tools: the pipeline writes here automatically, so a run
    # finished in the console shows up in this list without any copy-paste.
    try:
        import voice_presets as VP
    except Exception:
        VP = None

    def _status(msg):
        """Write to the status bar if it exists yet. The preset bar is created
        before it, so its callbacks must not assume it is there."""
        try:
            status_var.set(msg)
        except NameError:
            pass

    def _refresh_presets():
        names = sorted(VP.load().keys()) if VP else []
        cb_preset['values'] = names
        if names and v_preset.get() not in names:
            v_preset.set(names[0])
        _show_preset_info()

    def _show_preset_info(*_):
        """Show provenance and scores: several runs of the same voice differ,
        and two lines of text alone would not say which is which."""
        if not VP or not v_preset.get():
            return
        d = VP.describe(v_preset.get())
        if d:
            _status(f"{v_preset.get()} -- {d}")

    def _save_preset():
        """Store the {} and [] currently selected, or the first pair found."""
        if not VP:
            _status("voice_presets.py not importable"); return
        import re as _re
        try:
            txt = editor.get('sel.first', 'sel.last')
        except Exception:
            txt = editor.get('1.0', 'end')
        mx = _re.search(r'\{[^}\n]+\}', txt)
        ma = _re.search(r'\[\s*\d+\s*,\s*[A-Za-z]{2}[^\]\n]*\]', txt)
        if not mx or not ma:
            _status("No {} / [] pair found -- select the two lines first")
            return
        name = simpledialog.askstring("Save voice preset",
                                      "Name for this voice:", parent=f)
        if not name:
            return
        try:
            n = int(mx.group(0).strip()[1:].split(',')[0])
            refs = split_paths(voice_rows_gen[n-1][1].get()) if 0 < n <= len(voice_rows_gen) else []
            saved = VP.save(name.strip(), mx.group(0), ma.group(0), source='gui', references=refs,
                            model_dir=_voice_lab.current() if globals().get('_voice_lab') else None)
            _refresh_presets(); v_preset.set(saved)
            _status(f"Preset '{saved}' saved")
        except Exception as e:
            _status(f"Save failed: {e}")

    def _restore_preset_refs(d):
        refs = d.get('references')
        if not refs:
            return True  # older presets carry only their two blocks
        n = int(d['xtts'].strip()[1:].split(',')[0])
        current = split_paths(voice_rows_gen[n - 1][1].get()) if n <= len(voice_rows_gen) else []
        if current and current != refs:
            choice = messagebox.askyesnocancel('Voice references',
                f'Use the saved references for voice {n}?\n'
                'Yes: use the preset references.\nNo: apply these settings to the current voice.\n'
                'Cancel: leave the script as it is.', parent=f)
            if choice is None:
                return False
            if not choice:
                return True

        located = []
        for path in refs:
            if not os.path.isfile(path):
                # Locate each clip in order. A basename such as speaker_1.wav
                # can belong to different people in different recordings.
                path = filedialog.askopenfilename(
                    parent=f, title=f'Locate reference {len(located) + 1} for voice {n}: {path}',
                    initialdir=_ensure_dir(DIR_VOICES), initialfile=os.path.basename(path),
                    filetypes=[('Audio', '*.wav *.mp3 *.flac *.ogg'), ('All', '*.*')])
                if not path or not os.path.isfile(path):
                    _status('Preset insertion cancelled. A voice reference is missing.')
                    return False
            located.append(path)
        while len(voice_rows_gen) < n:
            add_gen_voice_row(len(voice_rows_gen) + 1)
        voice_rows_gen[n - 1][1].set(' ; '.join(located))
        return True

    def _insert_preset():
        d = VP.get(v_preset.get()) if VP else None
        if not d:
            _status("No preset selected")
            return
        if not _restore_preset_refs(d):
            return
        if globals().get('_voice_lab') and 'model_dir' in d:
            try:
                _voice_lab.restore(d)
            except (OSError, ValueError) as exc:
                _status(f"Preset model unavailable: {exc}")
                return
        # A comment line (ignored by the generator) names the voice above the blocks.
        _insert(VP.insert_text(d))

    def _delete_preset():
        if not VP or v_preset.get() not in VP.load():
            return
        if not messagebox.askyesno("Delete preset", f"Delete '{v_preset.get()}'?",
                                   parent=f):
            return
        n = v_preset.get()
        VP.delete(n); _refresh_presets()
        _status(f"Preset '{n}' deleted")

    tk.Label(preset_bar, text="Voice preset:", fg='#444').pack(side='left', padx=(0, 4))
    cb_preset = ttk.Combobox(preset_bar, textvariable=v_preset, width=22, state='readonly')
    cb_preset.pack(side='left', padx=2)
    tk.Button(preset_bar, text="Insert", command=_insert_preset,
              width=7).pack(side='left', padx=2)
    tk.Button(preset_bar, text="Save current", command=_save_preset,
              width=12).pack(side='left', padx=2)
    def _preset_details():
        """The whole commentary of the selected preset: the blocks in words and
        how the run that produced them went."""
        if not VP or not v_preset.get():
            return
        text = VP.info_text(v_preset.get())
        if not text:
            _status("No preset selected")
            return
        messagebox.showinfo(f"Voice preset: {v_preset.get()}", text, parent=f)

    tk.Button(preset_bar, text="Info", command=_preset_details,
              width=6).pack(side='left', padx=2)
    tk.Button(preset_bar, text="Delete", command=_delete_preset,
              width=7).pack(side='left', padx=2)
    def _browse_preset():
        """Open any preset file, from Voice_Presets/ or anywhere else - presets
        are plain files, so one received by mail or kept in another folder
        inserts just the same."""
        if not VP:
            return
        init = VP.PRESET_DIR if os.path.isdir(VP.PRESET_DIR) else XTTS_ROOT
        p = filedialog.askopenfilename(
            title="Open a voice preset",
            filetypes=[("Voice preset", "*.txt"), ("All", "*.*")],
            initialdir=init)
        if not p:
            return
        e = VP.read_file(p)
        if not e:
            _status(f"No {{}} / [] pair in {os.path.basename(p)}")
            return
        if not _restore_preset_refs(e):
            return
        if globals().get('_voice_lab') and 'model_dir' in e:
            try:
                _voice_lab.restore(e)
            except (OSError, ValueError) as exc:
                _status(f"Preset model unavailable: {exc}")
                return
        _insert(VP.insert_text(e))
        bits = [e.get('source', ''), e.get('date', ''), e.get('scores_text', '')]
        _status(f"{e.get('name', os.path.basename(p))} - "
                + '  |  '.join(b for b in bits if b))

    tk.Button(preset_bar, text="Browse...", command=_browse_preset,
              width=9).pack(side='left', padx=2)
    tk.Button(preset_bar, text="Refresh", command=lambda: _refresh_presets(),
              width=8).pack(side='left', padx=2)
    tk.Label(preset_bar, text="(saved in Voice_Presets/ - the pipeline writes "
                            "there; Refresh after a run)",
             fg='grey', font=("Arial", 8)).pack(side='left', padx=(8, 0))
    cb_preset.bind('<<ComboboxSelected>>', _show_preset_info)

    # ── Editor area with line numbers ─────────────────────────────────────
    editor_container = tk.Frame(editor_frame)
    editor_container.grid(row=4, column=0, sticky='nsew', padx=4, pady=2)
    editor_container.grid_columnconfigure(1, weight=1)
    editor_container.grid_rowconfigure(0, weight=1)

    line_nums = tk.Text(editor_container, width=4, font=('Courier', 9),
                        bg='#e8e8e8', fg='#888', state='disabled',
                        cursor='arrow', takefocus=False)
    line_nums.grid(row=0, column=0, sticky='ns')

    editor = tk.Text(editor_container, height=20, font=('Courier', 9),
                     wrap='word', undo=True)
    editor.grid(row=0, column=1, sticky='nsew')

    scroll_e = ttk.Scrollbar(editor_frame, orient='vertical')
    scroll_e.grid(row=4, column=1, sticky='ns')

    def sync_scroll(*args):
        editor.yview(*args)
        line_nums.yview(*args)

    scroll_e.config(command=sync_scroll)

    def _on_editor_yscroll(*args):
        scroll_e.set(*args)
        line_nums.yview_moveto(args[0])

    editor.config(yscrollcommand=_on_editor_yscroll)
    line_nums.config(yscrollcommand=scroll_e.set)

    def update_line_numbers(event=None):
        line_nums.config(state='normal')
        line_nums.delete('1.0', 'end')
        n_lines = int(editor.index('end-1c').split('.')[0])
        line_nums.insert('1.0', '\n'.join(str(i) for i in range(1, n_lines + 1)))
        line_nums.config(state='disabled')

    editor.bind('<KeyRelease>', update_line_numbers)
    editor.bind('<Button-1>',   lambda e: editor.focus_set())
    editor.bind('<Button-2>',   lambda e: editor.focus_set())  # X11 middle-click

    # Sync mousewheel scroll between editor and line numbers
    def _on_mousewheel(event):
        editor.yview_scroll(int(-1 * (event.delta / 120)), "units")
        line_nums.yview_scroll(int(-1 * (event.delta / 120)), "units")
        return "break"

    def _on_scroll_up(event):   # Linux Button-4
        editor.yview_scroll(-1, "units")
        line_nums.yview_scroll(-1, "units")
        return "break"

    def _on_scroll_down(event):  # Linux Button-5
        editor.yview_scroll(1, "units")
        line_nums.yview_scroll(1, "units")
        return "break"

    editor.bind("<MouseWheel>", _on_mousewheel)   # Windows/macOS
    editor.bind("<Button-4>",   _on_scroll_up)    # Linux scroll up
    editor.bind("<Button-5>",   _on_scroll_down)  # Linux scroll down

    # Also block line_nums from scrolling independently
    line_nums.bind("<MouseWheel>", _on_mousewheel)
    line_nums.bind("<Button-4>",   _on_scroll_up)
    line_nums.bind("<Button-5>",   _on_scroll_down)

    # ── Right-click context menu ──────────────────────────────────────────
    ctx_menu = tk.Menu(editor, tearoff=0)
    ctx_menu.add_command(label="Cut",        command=lambda: editor.event_generate('<<Cut>>'))
    ctx_menu.add_command(label="Copy",       command=lambda: editor.event_generate('<<Copy>>'))
    ctx_menu.add_command(label="Paste",      command=lambda: editor.event_generate('<<Paste>>'))
    ctx_menu.add_separator()
    ctx_menu.add_command(label="Select All", command=lambda: editor.tag_add('sel','1.0','end'))
    ctx_menu.add_separator()
    ctx_menu.add_command(label="Find/Replace...", command=lambda: open_find_replace())
    ctx_menu.add_command(label="Go to line...",   command=lambda: open_goto_line())

    def show_ctx_menu(event):
        try:
            ctx_menu.tk_popup(event.x_root, event.y_root)
        finally:
            ctx_menu.grab_release()

    editor.bind('<Button-3>', show_ctx_menu)

    # ── Keyboard shortcuts ────────────────────────────────────────────────
    editor.bind('<Control-h>', lambda e: (open_find_replace(), 'break'))
    editor.bind('<Control-H>', lambda e: (open_find_replace(), 'break'))
    editor.bind('<Control-g>', lambda e: (open_goto_line(),    'break'))
    editor.bind('<Control-G>', lambda e: (open_goto_line(),    'break'))
    editor.bind('<Control-s>', lambda e: (sauvegarder_prompt(),'break'))
    editor.bind('<Control-S>', lambda e: (sauvegarder_prompt(),'break'))

    # ── Find & Replace dialog ─────────────────────────────────────────────
    _fr_win = [None]

    def open_find_replace():
        if _fr_win[0] and _fr_win[0].winfo_exists():
            _fr_win[0].lift(); return

        win = tk.Toplevel(editor_frame)
        win.title("Find & Replace")
        win.resizable(False, False)
        win.transient(editor_frame)
        _fr_win[0] = win

        tk.Label(win, text="Find:",    width=8, anchor='e').grid(row=0, column=0, padx=4, pady=4)
        tk.Label(win, text="Replace:", width=8, anchor='e').grid(row=1, column=0, padx=4, pady=4)

        v_find    = tk.StringVar()
        v_replace = tk.StringVar()
        e_find    = tk.Entry(win, textvariable=v_find,    width=32)
        e_replace = tk.Entry(win, textvariable=v_replace, width=32)
        e_find.grid(   row=0, column=1, columnspan=2, padx=4, pady=4, sticky='ew')
        e_replace.grid(row=1, column=1, columnspan=2, padx=4, pady=4, sticky='ew')
        e_find.focus_set()

        v_case = tk.BooleanVar(value=False)
        tk.Checkbutton(win, text="Match case", variable=v_case).grid(
            row=2, column=1, sticky='w', padx=4)

        status_fr = tk.StringVar(value="")
        tk.Label(win, textvariable=status_fr, fg='gray', width=30, anchor='w').grid(
            row=3, column=1, columnspan=2, padx=4)

        def find_next(start='insert'):
            editor.tag_remove('found', '1.0', 'end')
            needle = v_find.get()
            if not needle: return
            nocase = not v_case.get()
            pos = editor.search(needle, start, stopindex='end', nocase=nocase)
            if pos:
                end = f"{pos}+{len(needle)}c"
                editor.tag_add('found', pos, end)
                editor.tag_config('found', background='#ffff00', foreground='#000')
                editor.mark_set('insert', end)
                editor.see(pos)
                status_fr.set(f"Found at line {pos.split('.')[0]}")
            else:
                status_fr.set("Not found - wrapping...")
                pos2 = editor.search(needle, '1.0', stopindex='end', nocase=nocase)
                if pos2:
                    end2 = f"{pos2}+{len(needle)}c"
                    editor.tag_add('found', pos2, end2)
                    editor.tag_config('found', background='#ffff00', foreground='#000')
                    editor.mark_set('insert', end2)
                    editor.see(pos2)
                    status_fr.set(f"Wrapped - found at line {pos2.split('.')[0]}")
                else:
                    status_fr.set("Not found.")

        def replace_one():
            needle  = v_find.get()
            rep     = v_replace.get()
            nocase  = not v_case.get()
            if editor.tag_ranges('found'):
                start, end = str(editor.tag_ranges('found')[0]), str(editor.tag_ranges('found')[1])
                editor.delete(start, end)
                editor.insert(start, rep)
                editor.tag_remove('found', '1.0', 'end')
                find_next(start)
            else:
                find_next()

        def replace_all():
            needle = v_find.get()
            rep    = v_replace.get()
            nocase = not v_case.get()
            if not needle: return
            count = 0
            pos = '1.0'
            while True:
                pos = editor.search(needle, pos, stopindex='end', nocase=nocase)
                if not pos: break
                end = f"{pos}+{len(needle)}c"
                editor.delete(pos, end)
                editor.insert(pos, rep)
                pos = f"{pos}+{len(rep)}c"
                count += 1
            status_fr.set(f"Replaced {count} occurrence(s).")

        btn_frame = tk.Frame(win)
        btn_frame.grid(row=4, column=0, columnspan=3, pady=6)
        tk.Button(btn_frame, text="Find Next",    width=12, command=find_next).pack(side='left', padx=4)
        tk.Button(btn_frame, text="Replace",      width=12, command=replace_one).pack(side='left', padx=4)
        tk.Button(btn_frame, text="Replace All",  width=12, command=replace_all).pack(side='left', padx=4)
        tk.Button(btn_frame, text="Close",        width=8,  command=win.destroy).pack(side='left', padx=4)

        e_find.bind('<Return>',   lambda e: find_next())
        e_find.bind('<KP_Enter>', lambda e: find_next())
        win.bind('<Escape>',      lambda e: win.destroy())

    # ── Go to line dialog ─────────────────────────────────────────────────
    def open_goto_line():
        win = tk.Toplevel(editor_frame)
        win.title("Go to line")
        win.resizable(False, False)
        win.transient(editor_frame)

        n_lines = int(editor.index('end-1c').split('.')[0])
        tk.Label(win, text=f"Line (1-{n_lines}):").grid(row=0, column=0, padx=8, pady=8)
        v_line = tk.StringVar()
        e_line = tk.Entry(win, textvariable=v_line, width=8)
        e_line.grid(row=0, column=1, padx=4)
        e_line.focus_set()

        def go():
            try:
                n = int(v_line.get())
                n = max(1, min(n, n_lines))
                editor.mark_set('insert', f'{n}.0')
                editor.see(f'{n}.0')
                editor.focus_set()
                win.destroy()
            except ValueError:
                pass

        tk.Button(win, text="Go", command=go, width=6).grid(row=0, column=2, padx=4)
        e_line.bind('<Return>',   lambda e: go())
        e_line.bind('<KP_Enter>', lambda e: go())
        win.bind('<Escape>',      lambda e: win.destroy())

    # ── Status bar ────────────────────────────────────────────────────────
    status_var = tk.StringVar(value="Ready  |  Ctrl+S: Save  |  Ctrl+H: Find/Replace  |  Ctrl+G: Go to line  |  Right-click: menu")
    status_lbl = tk.Label(editor_frame, textvariable=status_var,
                          anchor='w', font=('Arial', 8), fg='gray')
    status_lbl.grid(row=5, column=0, columnspan=2, sticky='ew', padx=4)

    _refresh_presets()          # now that the status bar can receive messages

    def update_cursor_pos(event=None):
        pos  = editor.index('insert')
        line, col = pos.split('.')
        status_var.set(f"Line {line}, Col {int(col)+1}  |  Ctrl+S: Save  |  Ctrl+H: Find/Replace  |  Ctrl+G: Go to line")
        update_line_numbers()

    editor.bind('<KeyRelease>',   update_cursor_pos)
    editor.bind('<ButtonRelease>', update_cursor_pos)

    def log_editor(msg):
        status_var.set(msg)

    def on_script_change(*args):
        path = v_script.get()
        if path and os.path.exists(path):
            try:
                with open(path, encoding='utf-8') as fh:
                    content = fh.read().replace('\r', '')
                if editor.get('1.0', 'end-1c') != content:
                    editor.delete('1.0', 'end')
                    editor.insert('1.0', content)
                    log_editor(f"Loaded: {os.path.basename(path)}")
            except Exception:
                pass

    v_script.trace_add('write', on_script_change)

    # Console output
    console_frame = ttk.LabelFrame(foot, text="Console")
    console_frame.grid(row=0, column=0, columnspan=3, sticky='ew', padx=6, pady=4)
    # Row 7 (the editor) is the only one that grows when the window is resized:
    # the two toolbars above it are fixed height, and log reading needs less
    # room than writing a meditation script.
    f.grid_rowconfigure(7, weight=1)
    f.grid_rowconfigure(8, weight=0)
    console_frame.grid_columnconfigure(0, weight=1)
    console = scrolledtext.ScrolledText(console_frame, height=6, bg='#1e1e1e',
                                         fg='#d4d4d4', font=('Courier', 9), state='normal')
    console.grid(row=0, column=0, sticky='ew', padx=4, pady=4)
    _make_readonly(console)

    # This tab builds its console by hand rather than through add_console, so
    # it needs the same bar explicitly.
    _gen_bar = tk.Frame(console_frame)
    _gen_bar.grid(row=1, column=0, sticky='w', padx=4, pady=(0, 4))
    tk.Button(_gen_bar, text="Save log...", width=12,
              command=lambda: save_console(console, "generator")).pack(
                  side='left', padx=(0, 3))
    tk.Button(_gen_bar, text="Copy all", width=9,
              command=lambda: copy_console(console)).pack(side='left', padx=3)
    tk.Button(_gen_bar, text="Clear", width=7,
              command=lambda: (console.config(state='normal'),
                               console.delete('1.0', 'end'))).pack(side='left',
                                                                   padx=3)

    def lancer(btn, stop_btn=None):
        # Sauvegarder automatiquement avant de lancer
        if editor.get('1.0', 'end-1c').strip():
            sauvegarder_prompt()

        voice_args = []
        for slot, (_, field, _) in enumerate(voice_rows_gen, 1):
            paths = [p for p in split_paths(field.get()) if p != '+']
            if paths:
                voice_args += ['--voice', str(slot), *paths]

        if not v_script.get() or not v_output.get() or not voice_args:
            log(console, "[ERR] Script, output and at least one voice required."); return
        out, problem = output_with_extension(v_output.get(), v_gen_format.get())
        if problem:
            log(console, f"[ERR] {problem}"); return
        if out != v_output.get().strip():
            v_output.set(out)
            log(console, f"[*] Output without extension: {os.path.basename(out)} ({v_gen_format.get()})")
        cmd = [sys.executable,
               os.path.join(SCRIPTS_DIR, 'guided_meditation_generator_v23.py'),
               v_script.get(), v_output.get()]
        cmd += voice_args
        if v_ambient.get().strip():
            cmd += ['--ambient', v_ambient.get().strip()]
        for _, field, _ in music_rows_gen:
            if field.get().strip():
                cmd += ['--sound', field.get().strip()]
        cmd += ['--voice-takes', v_voice_takes.get()]
        if v_gen_match.get():
            cmd += ['--match-prosody', '--prosody-strength', v_gen_strength.get()]
        cmd += ['--mp3-bitrate', v_gen_mp3_bitrate.get(), '--mp3-mode', v_gen_mp3_mode.get()]
        run_cmd(cmd, console, btn, stop_btn)

    make_btn(foot, ">  Run", lancer, 1)


LANGS = ['FR','EN','ES','DE','IT','PT','PL','TR','RU','NL','CS','AR','ZH-CN','HU','KO','JA','HI']

# ── Tab: Analyser ───────────────────────────────────────────────────────────

# ── Tab: Auto pipeline ────────────────────────────────────────────────────────

def tab_auto(nb):
    f, foot = scrollable_tab(nb, "[Auto] Pipeline")
    f.grid_columnconfigure(0, weight=1)

    voices_frame = tk.LabelFrame(f, text="Voices (reference or clips of one speaker + language)")
    voices_frame.grid(row=0, column=0, columnspan=3, sticky='ew', padx=6, pady=4)
    auto_rows = []
    row_probes = []      # each row's readout, re-run when curation settings change

    def add_auto_row():
        v_path = tk.StringVar()
        v_lang = tk.StringVar(value=DEFAULT_LANG)
        v_pname = tk.StringVar()        # empty = do not save this voice
        row_f = tk.Frame(voices_frame)
        row_f.pack(fill='x', padx=4, pady=2)
        tk.Label(row_f, text=f"V{len(auto_rows)+1}", width=3).pack(side='left')
        tk.Entry(row_f, textvariable=v_path).pack(side='left', fill='x', expand=True, padx=3)
        def browse():
            # Several files are several clips of the SAME speaker (XTTS takes a
            # list). A second Browse adds to the row; another speaker needs
            # '+ Add voice'.
            files = filedialog.askopenfilenames(
                filetypes=[("Audio", "*.wav *.mp3 *.flac *.ogg"), ("All", "*.*")],
                initialdir=DIR_VOICES)
            if files:
                existing = v_path.get().strip()
                new = " ; ".join(files)
                v_path.set(f"{existing} ; {new}" if existing else new)
        tk.Button(row_f, text="...", command=browse).pack(side='left', padx=1)
        tk.Label(row_f, text="save as").pack(side='left', padx=(6, 1))
        tk.Entry(row_f, textvariable=v_pname, width=14).pack(side='left', padx=1)
        ttk.Combobox(row_f, textvariable=v_lang, values=LANGS, width=7,
                     state='readonly').pack(side='left', padx=2)
        def remove():
            row_f.destroy(); auto_rows.remove(entry)
            if _probe in row_probes:
                row_probes.remove(_probe)
        tk.Button(row_f, text="X", command=remove).pack(side='left', padx=1)

        # What the reference actually contains, measured as soon as a path is
        # entered. "Not enough voiced material to curate" is a late and opaque
        # way to learn that a file is 6 s long or nearly silent; the numbers
        # that decide it are cheap to read here.
        info = tk.StringVar(value="")
        row_suggest = [None]          # what curation could keep from this file
        tk.Label(voices_frame, textvariable=info, fg='#555', font=("Arial", 8),
                 anchor='w', justify='left').pack(fill='x', padx=(28, 4))

        def _probe_clips(paths):
            """The same readout for several clips of one speaker, in one line."""
            missing = [x for x in paths if not os.path.isfile(x)]
            if missing:
                row_suggest[0] = None
                info.set("not found: " + ", ".join(os.path.basename(x) for x in missing))
                return
            info.set("reading...")
            def work():
                try:
                    import soundfile as _sf
                    import numpy as _np
                    durations, usable, quiet = [], 0.0, []
                    for x in paths:
                        d = _sf.info(x)
                        y, sr = _sf.read(x, dtype='float32', always_2d=False)
                        if getattr(y, 'ndim', 1) > 1:
                            y = y.mean(axis=1)
                        hop = max(1, int(0.02 * sr))
                        fr = _np.array([_np.sqrt(_np.mean(y[i:i + hop] ** 2))
                                        for i in range(0, max(len(y) - hop, 1), hop)])
                        if len(fr):
                            db = 20 * _np.log10(fr + 1e-10)
                            voiced = float(_np.mean(db > _np.percentile(db, 90) - 30))
                        else:
                            voiced = 0.0
                        durations.append(d.duration)
                        usable += d.duration * voiced
                        peak = float(_np.max(_np.abs(y))) if len(y) else 0.0
                        if 20 * _np.log10(peak + 1e-12) < -20:
                            quiet.append(os.path.basename(x))
                    total = sum(durations)
                    sugg = max(5.0, round(usable * 0.8))
                    row_suggest[0] = sugg
                    txt = (f"{len(paths)} clips of one speaker, {total:.1f}s in all "
                           f"(shortest {min(durations):.1f}s, longest {max(durations):.1f}s)  |  "
                           f"voiced {100 * usable / max(total, 1e-9):.0f}%  |  usable ~{usable:.0f}s"
                           f"  |  XTTS gets them as separate references")
                    warn = []
                    if v_a_curate.get():
                        short = [os.path.basename(x) for x, s in zip(paths, durations) if s < 4.0]
                        if short:
                            warn.append("shorter than the 4 s curation window, dropped by "
                                        "the curation: " + ", ".join(short))
                        try:
                            keep = float(v_a_keep.get())
                        except Exception:
                            keep = 45.0
                        if usable < keep:
                            warn.append(f"Keep s is {keep:g} for all the clips - use {sugg:g} or less")
                    if quiet:
                        warn.append("very quiet: " + ", ".join(quiet))
                    if warn:
                        txt += "   [!] " + "; ".join(warn)
                    curated = [os.path.splitext(x)[0] + '_curated.wav' for x in paths]
                    if v_a_curate.get() and all(os.path.isfile(c) for c in curated):
                        txt += ("\ncurated clips exist: "
                                + ("Re-curate will curate the clips again to Keep s"
                                   if v_a_recur.get() else
                                   "reused as they are unless Re-curate is ticked"))
                    info.set(txt)
                except Exception as e:
                    info.set(f"could not read: {e}")
            threading.Thread(target=work, daemon=True).start()

        def _probe(*_a):
            paths = split_paths(v_path.get())
            if len(paths) > 1:
                _probe_clips(paths)
                return
            p = paths[0] if paths else ''
            if not p or not os.path.isfile(p):
                info.set("")
                return
            info.set("reading...")
            def work():
                try:
                    import soundfile as _sf
                    import numpy as _np
                    d = _sf.info(p)
                    y, sr = _sf.read(p, dtype='float32', always_2d=False)
                    if getattr(y, 'ndim', 1) > 1:
                        y = y.mean(axis=1)
                    rms = float(_np.sqrt(_np.mean(y ** 2))) or 1e-12
                    peak = float(_np.max(_np.abs(y))) or 1e-12
                    # Voiced share from a relative threshold, as everywhere else:
                    # 30 dB below the loud level, so a quiet take is not called
                    # silent.
                    hop = max(1, int(0.02 * sr))
                    fr = _np.array([_np.sqrt(_np.mean(y[i:i + hop] ** 2))
                                    for i in range(0, max(len(y) - hop, 1), hop)])
                    if len(fr):
                        db = 20 * _np.log10(fr + 1e-10)
                        voiced = float(_np.mean(db > _np.percentile(db, 90) - 30))
                    else:
                        voiced = 0.0
                    txt = (f"{d.duration:.1f}s  {d.samplerate} Hz  "
                           f"{'mono' if d.channels == 1 else f'{d.channels}ch'}  |  "
                           f"RMS {20 * _np.log10(rms):.1f} dBFS  "
                           f"peak {20 * _np.log10(peak):.1f}  "
                           f"voiced {voiced * 100:.0f}%")
                    # What curation can actually work with, and a value that
                    # leaves it something to choose from. Asking for more than
                    # the file holds is the "Not enough voiced material" error,
                    # which only appears after the model has loaded.
                    usable = d.duration * voiced
                    sugg = max(5.0, round(usable * 0.8))
                    row_suggest[0] = sugg
                    txt += f"  |  usable ~{usable:.0f}s"
                    warn = []
                    try:
                        keep = float(v_a_keep.get())
                    except Exception:
                        keep = 45.0
                    if usable < keep:
                        warn.append(f"Keep s is {keep:g} - use {sugg:g} or less")
                    if 20 * _np.log10(peak) < -20:
                        warn.append("very quiet")
                    if warn:
                        txt += "   [!] " + "; ".join(warn)
                    # The pipeline REUSES an existing curated file unless told
                    # to re-curate: a new Keep s would then change nothing.
                    cur = os.path.splitext(p)[0] + '_curated.wav'
                    if os.path.isfile(cur) and v_a_curate.get():
                        try:
                            txt += (f"\n{os.path.basename(cur)} exists "
                                    f"({_sf.info(cur).duration:.1f}s): ")
                            txt += ("Re-curate will curate the reference again to Keep s"
                                    if v_a_recur.get() else
                                    "reused as it is, Keep s does not apply unless "
                                    "Re-curate is ticked")
                        except Exception:
                            pass
                    info.set(txt)
                except Exception as e:
                    info.set(f"could not read: {e}")
            threading.Thread(target=work, daemon=True).start()

        v_path.trace_add('write', _probe)
        row_probes.append(_probe)

        entry = (v_path, v_lang, row_f, v_pname, row_suggest)
        auto_rows.append(entry)

    add_auto_row()
    add_f = tk.Frame(f)
    add_f.grid(row=1, column=0, sticky='w', padx=8, pady=2)
    tk.Button(add_f, text="+ Add voice", command=add_auto_row).pack(side='left')
    tk.Label(add_f, text="one row per speaker; several files on a row are clips of that "
                         "speaker, handed to XTTS together ('...' adds files to the row)",
             fg='grey', font=("Arial", 8)).pack(side='left', padx=(8, 0))

    v_a_seeds  = tk.StringVar(value='0 42 100 180 200')
    v_a_budget = tk.StringVar(value='60')
    v_a_keep   = tk.StringVar(value='45')
    v_a_wacc   = tk.StringVar(value='0.3')
    v_a_wid    = tk.StringVar(value='0.7')
    # What an empty field means. lancer() passes these fallbacks; for gcl s it
    # passes nothing and xtts_pipeline.py's own --gpt-cond-lens default applies.
    # The auto buttons and the budget check read the fields the same way, or
    # an emptied field would get a budget computed for another search.
    FALLBACK = {'seeds': '0 42 100 180 200', 'budget': '60', 'keep': '45',
                'cond': '34', 'chunks': '4 6 8 10', 'maxref': '30', 'gcl': '20 30'}

    def _field(var, key):
        return var.get().strip() or FALLBACK[key]
    # What the optimiser's second term measures. ECAPA is robust to pitch
    # shifts by design -- it has to recognise someone who speaks higher today
    # -- so a clone 33 Hz off with a much brighter spectrum can score ABOVE one
    # that sits right on the reference. Measured on this project: 0.6465 vs
    # 0.6039, and the ear ranked them the other way round. 'timbre' scores the
    # distance in pitch, brightness and HNR instead.
    v_a_obj    = tk.StringVar(value='both')
    # What the optimiser maximises is a choice, not a measurement: no score can
    # say whether resemblance matters more than intelligibility. The Priority
    # menu fills the three fields that define it, and shows Custom as soon as
    # one of them is edited by hand.
    PRIORITY = {'Resemblance': ('0.3', '0.7', 'both'),
                'Balanced': ('0.6', '0.4', 'identity')}
    v_a_prio   = tk.StringVar(value='Resemblance')
    _syncing = [False]

    def _apply_priority(*_a):
        if _syncing[0] or v_a_prio.get() not in PRIORITY:
            return
        _syncing[0] = True
        try:
            w_acc, w_id, objective = PRIORITY[v_a_prio.get()]
            v_a_wacc.set(w_acc)
            v_a_wid.set(w_id)
            v_a_obj.set(objective)
        finally:
            _syncing[0] = False

    def _match_priority(*_a):
        if _syncing[0]:
            return

        def same(a, b):
            try:
                return abs(float(a) - float(b)) < 1e-9
            except ValueError:
                return False
        found = next((name for name, (w_acc, w_id, objective) in PRIORITY.items()
                      if same(v_a_wacc.get(), w_acc) and same(v_a_wid.get(), w_id)
                      and v_a_obj.get() == objective), 'Custom')
        if v_a_prio.get() != found:
            _syncing[0] = True
            try:
                v_a_prio.set(found)
            finally:
                _syncing[0] = False

    v_a_prio.trace_add('write', _apply_priority)
    for _var in (v_a_wacc, v_a_wid, v_a_obj):
        _var.trace_add('write', _match_priority)
    # Candidate gpt_cond_len values for the optimiser. Floor of 20 s on
    # purpose: the GPT conditioning carries the accent, and no score in the
    # loop hears a regional accent -- free down to 6 s, a Paris-French voice
    # came out Canadian. One voice, not a general threshold: lower it for
    # references shorter than that, or to compare by ear.
    v_a_gcl    = tk.StringVar(value='20 30')
    v_a_curate = tk.BooleanVar(value=True)
    # The CLI's --recurate. Without it an existing <ref>_curated.wav is reused,
    # whatever Keep s says now.
    v_a_recur  = tk.BooleanVar(value=False)

    def _refresh_rows(*_a):
        for probe in list(row_probes):
            probe()
    v_a_curate.trace_add('write', _refresh_rows)
    v_a_recur.trace_add('write', _refresh_rows)
    v_a_autotx = tk.BooleanVar(value=True)
    v_a_beams  = tk.BooleanVar(value=False)
    v_a_screen = tk.BooleanVar(value=False)
    # A production level by default: matching each reference gives every voice
    # of a meditation its own level, and drives a loud reference into the limiter.
    v_a_target = tk.StringVar(value='-20')       # empty = match each reference
    # Opt-in: the ECAPA search of [] is a long run whose result has to be heard.
    v_a_optaud = tk.StringVar(value='none')
    v_a_audbudget = tk.StringVar(value='400')
    v_a_audio_objective = tk.StringVar(value='fidelity')
    v_a_advanced_conditioning = tk.BooleanVar(value=False)
    v_a_passages = tk.BooleanVar(value=False)
    v_a_match = tk.BooleanVar(value=False)
    v_a_joint_sampling = tk.BooleanVar(value=False)
    v_a_eq_limit = tk.StringVar(value='4')
    v_a_beam_width = tk.StringVar(value='3')
    v_a_all_fields = tk.BooleanVar(value=False)
    def _enable_full_audio_search(*_):
        if v_a_all_fields.get() and v_a_optaud.get() == 'none':
            v_a_optaud.set('nelder')
    v_a_all_fields.trace_add('write', _enable_full_audio_search)
    try:
        import torch as _t_auto
        _auto_dev = 'cuda' if _t_auto.cuda.is_available() else 'cpu'
    except Exception:
        _auto_dev = 'cpu'
    v_a_device = tk.StringVar(value=_auto_dev)

    frm_a = tk.Frame(f); frm_a.grid(row=2, column=0, columnspan=3, sticky='w', padx=6, pady=3)
    tk.Label(frm_a, text="Seeds").pack(side='left', padx=(6, 2))
    tk.Entry(frm_a, textvariable=v_a_seeds, width=20).pack(side='left')
    def _auto_keep():
        """Lower Keep s to what the shortest reference on screen can give.

        --keep-seconds is ONE value for every voice in the pipeline run, so the
        shortest file decides: asking for more than it holds fails the whole
        run, and the error only surfaces after the model has loaded. It only
        ever LOWERS the value: raised to what a long file holds (100 s and
        more), curation would keep almost everything, and XTTS still reads
        only the first Max reference s of it.
        """
        vals = [s[0] for _v, _l, _f, _p, s in auto_rows if s[0]]
        if not vals:
            log(console, "[*] Nothing measured yet - pick a reference first.")
            return
        try:
            current = float(_field(v_a_keep, 'keep'))
        except ValueError:
            current = float(FALLBACK['keep'])
        if min(vals) < current:
            v_a_keep.set(f"{min(vals):g}")
            log(console, f"[*] Keep s lowered to {min(vals):g}: what the shortest of "
                         f"{len(vals)} reference(s) can give")
        else:
            v_a_keep.set(f"{current:g}")
            log(console, f"[*] Keep s stays at {current:g}: every reference holds enough "
                         f"voiced audio for it")

    def _seeds():
        try:
            seeds = SP.parse_ints(_field(v_a_seeds, 'seeds'))
        except ValueError:
            log(console, "[ERR] Seeds must be whole numbers separated by spaces.")
            return None
        if not seeds:
            log(console, "[ERR] At least one seed is required.")
        return seeds or None

    def _auto_budget():
        """Budget that runs the whole sampling plan: a larger one is never used."""
        seeds = _seeds()
        if seeds is None:
            return
        need = SP.pipeline_sampling_budget(seeds, v_a_beams.get())
        need += SP.joint_sampling_plan(12, 2) if v_a_joint_sampling.get() else 0
        v_a_budget.set(str(need))
        log(console, f"[*] Budget set to {need}: the whole sampling plan for "
                     f"{len(set(seeds))} seed(s)"
                     f"{', beam/greedy probe included' if v_a_beams.get() else ''}. The "
                     f"starting temperature comes from the analysis, so the longest case "
                     f"is counted; a larger budget is never used.")

    for lbl, var, w in [("Budget", v_a_budget, 4), ("Keep s", v_a_keep, 4),
                        ("w_acc", v_a_wacc, 4), ("w_id", v_a_wid, 4)]:
        if lbl == "w_acc":
            tk.Label(frm_a, text="Priority").pack(side='left', padx=(8, 2))
            ttk.Combobox(frm_a, textvariable=v_a_prio, width=12, state='readonly',
                         values=['Resemblance', 'Balanced', 'Custom']).pack(side='left')
        tk.Label(frm_a, text=lbl).pack(side='left', padx=(8, 2))
        tk.Entry(frm_a, textvariable=var, width=w).pack(side='left')
        if lbl == "Keep s":
            tk.Button(frm_a, text="auto", width=4, command=_auto_keep).pack(
                side='left', padx=(2, 0))
        elif lbl == "Budget":
            tk.Button(frm_a, text="auto", width=4, command=_auto_budget,
                      name='auto_budget').pack(side='left', padx=(2, 0))
    tk.Label(frm_a, text="Objective").pack(side='left', padx=(8, 2))
    ttk.Combobox(frm_a, textvariable=v_a_obj, width=9, state='readonly',
                 values=['identity', 'timbre', 'both']).pack(side='left')
    tk.Label(frm_a, text="Device").pack(side='left', padx=(8, 2))
    ttk.Combobox(frm_a, textvariable=v_a_device, values=['cpu', 'cuda'],
                 width=6, state='readonly').pack(side='left')

    frm_b = tk.Frame(f); frm_b.grid(row=3, column=0, columnspan=3, sticky='w', padx=6)
    tk.Checkbutton(frm_b, text="Curate reference", variable=v_a_curate).pack(side='left', padx=6)
    tk.Checkbutton(frm_b, text="Re-curate", variable=v_a_recur).pack(side='left', padx=(0, 6))
    tk.Checkbutton(frm_b, text="Fit on reference's own words (auto-text)",
                   variable=v_a_autotx).pack(side='left', padx=6)
    tk.Checkbutton(frm_b, text="Probe beam/greedy decoding",
                   variable=v_a_beams).pack(side='left', padx=6)
    # Same analyser controls as the [Ana] tab: the pipeline used to hardcode
    # precise+pyin+Praat, so a voice analysed one way here and another there.
    v_a_prec = tk.BooleanVar(value=True)
    v_a_f0   = tk.StringVar(value='pyin')
    v_a_ana  = tk.StringVar(value='Praat')
    tk.Checkbutton(frm_b, text="Precise", variable=v_a_prec).pack(side='left', padx=(12, 2))
    tk.Label(frm_b, text="F0").pack(side='left')
    ttk.Combobox(frm_b, textvariable=v_a_f0, values=['auto', 'crepe', 'pyin'],
                 width=6, state='readonly').pack(side='left', padx=2)
    tk.Label(frm_b, text="Analysis").pack(side='left', padx=(8, 2))
    ttk.Combobox(frm_b, textvariable=v_a_ana, values=['Praat', 'Librosa'],
                 width=8, state='readonly').pack(side='left')

    frm_c = tk.Frame(f); frm_c.grid(row=4, column=0, columnspan=3, sticky='w', padx=6, pady=2)
    tk.Checkbutton(frm_c, text="Screen audio params (which knobs move identity)",
                   variable=v_a_screen).pack(side='left', padx=6)
    tk.Label(frm_c, text="EQ weighting").pack(side='left', padx=(10, 2))
    # a+blend: the same clone fitted twice, written side by side for a blind
    # A/B. No rule says which suits a voice: 'a' already gives everything below
    # ~180 Hz a floor weight, low voice or not.
    v_a_eqw = tk.StringVar(value='a+blend')
    ttk.Combobox(frm_c, textvariable=v_a_eqw, values=['a', 'voice', 'blend', 'a+blend'],
                 width=8, state='readonly').pack(side='left')
    tk.Label(frm_c, text="Audio search").pack(side='left', padx=(10, 2))
    ttk.Combobox(frm_c, textvariable=v_a_optaud, values=['none', 'nelder', 'de'],
                 width=7, state='readonly').pack(side='left')
    tk.Label(frm_c, text="Target dBFS").pack(side='left', padx=(10, 2))
    tk.Entry(frm_c, textvariable=v_a_target, width=6).pack(side='left')
    tk.Label(frm_c, text="(-20 = production level; empty = match each reference)",
             fg='grey', font=("Arial", 8)).pack(side='left', padx=(4, 0))

    frm_d = tk.Frame(f)
    frm_d.grid(row=5, column=0, columnspan=3, sticky='w', padx=6, pady=2)
    # No global save switch: the per-row 'save as' field already carries the
    # intent — a named row is stored, an empty one is not. A second control
    # could only contradict it.
    v_a_hist = tk.BooleanVar(value=False)
    # Covers the clone and the curated reference too, not just the preset:
    # comparing two runs by ear is the only way to judge them, and the clone
    # was being overwritten every time.
    tk.Checkbutton(frm_d, text="Never overwrite: keep the previous preset, "
                               "curated reference and clone (_2, _3...)",
                   variable=v_a_hist).pack(side='left', padx=6)
    tk.Label(frm_d, text="(fill 'save as' on a voice row to store it; empty rows "
                         "are processed but not saved)",
             fg='grey', font=("Arial", 8)).pack(side='left', padx=(8, 0))

    match_row = tk.Frame(f)
    match_row.grid(row=6, column=0, columnspan=3, sticky='w', padx=6)
    tk.Checkbutton(match_row, text="Match prosody (extra WAV + F1/F2/F3 report)",
                   variable=v_a_match).pack(anchor='w')
    tk.Label(match_row, text="Runs curate -> analyse -> optimise -> tone-fit for each voice and"
                     " prints the final {} / [] blocks to paste. LISTEN to each"
                     " *_pipeline_clone.wav before generating - scores don't hear"
                     " naturalness.",
             fg='gray', font=("Arial", 8), justify='left', wraplength=560,
             anchor='w').pack(anchor='w', padx=2)

    v_a_cond = tk.StringVar(value='34')
    v_a_chunks = tk.StringVar(value='4 6 8 10')
    v_a_maxref = tk.StringVar(value='30')
    v_a_mrls = tk.StringVar(value='')
    # Sentence files for the search and the hold-out: sentences from the real
    # script make both speak like the production text.
    v_a_probe_file = tk.StringVar(value='')
    v_a_hold_file = tk.StringVar(value='')
    v_a_audio_hold_file = tk.StringVar(value='')
    # Set while 'auto all' chains the autos: each one's "then press auto
    # next to ..." hint is noise when the next one runs by itself.
    _chain = [False]

    def _then(hint):
        return '' if _chain[0] else ' ' + hint

    def _voice_seconds(quiet=False):
        """What each voice will hand XTTS: one dict per voice, see
        search_plan.pipeline_voice_audio (several clips per voice included)."""
        voices, missing = [], []
        for v, _l, _f, _p, _s in auto_rows:
            paths = split_paths(v.get())
            missing += [x for x in paths if not os.path.isfile(x)]
            files = [x for x in paths if os.path.isfile(x)]
            if files:
                voices.append(files)
        if missing:
            # Computed without them, every auto would plan for other audio
            # than the run gets (and the run refuses a missing file anyway).
            if not quiet:
                log(console, "[ERR] Not found: " + "; ".join(missing)
                    + ("  (several clips on one row: separate them with ' ; ')"
                       if any(' ' in x for x in missing) else ''))
            return None
        if not voices:
            if not quiet:
                log(console, "[*] Pick a reference first.")
            return None
        keep = 0.0
        if v_a_curate.get():
            try:
                keep = float(_field(v_a_keep, 'keep'))
            except ValueError:
                if not quiet:
                    log(console, "[ERR] Keep s must be a number.")
                return None
        try:
            import soundfile as _sf
            return SP.pipeline_voice_audio(
                voices, v_a_curate.get(), v_a_recur.get(), keep,
                lambda path: _sf.info(path).duration)
        except Exception as e:
            if not quiet:
                log(console, f"[ERR] Cannot read a reference: {e}")
            return None

    def _int_field(var, key, name):
        try:
            value = int(float(_field(var, key)))
        except ValueError:
            value = 0
        if value < 1:
            log(console, f"[ERR] {name} must be a whole number of seconds.")
            return None
        return value

    def _auto_maxref():
        """Max reference s = the audio XTTS actually gets, so all of it is read."""
        secs = _voice_seconds()
        if not secs:
            return
        # XTTS cuts EACH file to max_ref_len: the longest file decides.
        files = [(path, s, v['what']) for v in secs for path, s in zip(v['files'], v['seconds'])]
        value = SP.max_reference_for([s for _p, s, _w in files])
        v_a_maxref.set(str(value))
        path, seconds, what = max(files, key=lambda t: t[1])
        whose = ("the audio" if len(files) == 1 else
                 "every clip in full; longest" if len(secs) == 1 else
                 "all the audio of every voice; longest")
        log(console, f"[*] Max reference s set to {value}: XTTS reads {whose} "
                     f"({os.path.basename(path)}, {seconds:.1f}s, {what})"
                     f"{', capped at 60 s' if value < SP.whole_file_seconds(seconds) else ''}.")
        gcl = SP.find_ints(_field(v_a_gcl, 'gcl'))
        ignored = [g for g in gcl if g > value]
        if ignored:
            log(console, f"[!] gcl s {' '.join(map(str, ignored))} is longer than {value} s: "
                         f"ignored by the search.")
        # The search starts from the analyser's gpt_cond_len, which follows the
        # length of each voice's file, and tests gcl s against it.
        starts = sorted({min(SP.analyser_gcl_prior(v['joined']), value * len(v['seconds']))
                         for v in secs})
        if any(g not in gcl for g in starts):
            log(console, f"[*] The search starts from gpt_cond_len "
                         f"{' / '.join(map(str, starts))}, the analysis value for this "
                         f"length, and tests gcl s against it.")

    def _auto_reflens():
        """Every reference length worth testing: none longer than the audio."""
        secs = _voice_seconds()
        if not secs:
            return
        # Per file, as XTTS cuts: the voice whose longest file is shortest decides.
        shortest = min(max(v['seconds']) for v in secs)
        values = ' '.join(map(str, SP.reference_lengths_for(shortest)))
        v_a_mrls.set(values)
        log(console, f"[*] Reference lengths to test set to {values}: none longer than the "
                     f"shortest audio XTTS gets ({shortest:.1f}s), which a longer value would "
                     f"only read again. Each one is judged on one sentence and one seed, so "
                     f"only a large effect can win."
                     f"{_then('Then press auto next to Conditioning budget.')}")

    def _auto_gcl():
        """gcl s: GPT lengths up to what XTTS reads of the shortest file."""
        secs = _voice_seconds()
        if not secs:
            return
        max_ref = _int_field(v_a_maxref, 'maxref', "Max reference s")
        if max_ref is None:
            return
        # GPT conditioning reads the clips of a voice end to end, each cut to
        # max_ref_len, and curated together they hold Keep s in all: a longer
        # gpt_cond_len would read the same audio again (3.10.7).
        values = SP.gcl_candidates([SP.gpt_readable_seconds(v, max_ref) for v in secs],
                                   max_ref, n_refs=max(len(v['seconds']) for v in secs))
        text = ' '.join(map(str, values))
        v_a_gcl.set(text)
        start = (f"from {SP.GCL_FLOOR} s, the floor kept for the accent" if values[0] >= SP.GCL_FLOOR
                 else f"from {values[0]} s, the file being shorter than {SP.GCL_FLOOR} s")
        of_what = ("of the shortest file" if all(len(v['seconds']) == 1 for v in secs)
                   else "of the voice with the least audio, its clips together")
        log(console, f"[*] gcl s set to {text}: {start}, up to the {values[-1]} s XTTS reads "
                     f"{of_what}; none is ignored or reads the same audio twice."
                     f"{_then('Then press auto next to Chunk lengths and Conditioning budget.')}")

    def _auto_chunks():
        """Chunk lengths that fit every usable gpt_cond_len."""
        max_ref = _int_field(v_a_maxref, 'maxref', "Max reference s")
        if max_ref is None:
            return
        secs = _voice_seconds(quiet=True)
        n_refs = max((len(v['seconds']) for v in secs), default=1) if secs else 1
        values = ' '.join(map(str, SP.chunk_candidates(SP.find_ints(_field(v_a_gcl, 'gcl')),
                                                       max_ref, n_refs=n_refs)))
        v_a_chunks.set(values)
        log(console, f"[*] Chunk lengths set to {values}: each one fits the shortest usable "
                     f"gcl s, so it can pair with every gpt_cond_len."
                     f"{_then('Then press auto next to Conditioning budget.')}")

    def _cond_need(secs):
        max_ref = _int_field(v_a_maxref, 'maxref', "Max reference s")
        if max_ref is None:
            return None
        try:
            ref_lengths = SP.parse_ints(v_a_mrls.get())
        except ValueError:
            log(console, "[ERR] Reference lengths to test must be whole numbers.")
            return None
        return SP.pipeline_conditioning_budget(
            SP.find_ints(_field(v_a_gcl, 'gcl')), SP.find_ints(_field(v_a_chunks, 'chunks')),
            ref_lengths, max_ref, [v['joined'] for v in secs],
            extension_trials=SP.conditioning_extension_trials() if v_a_advanced_conditioning.get() else 0,
            n_refs=[len(v['seconds']) for v in secs])

    def _auto_cond():
        """Conditioning budget that runs every stage in full, for every voice."""
        secs = _voice_seconds()
        if not secs:
            return
        need = _cond_need(secs)
        if need is None:
            return
        v_a_cond.set(str(need))
        log(console, f"[*] Conditioning budget set to {need}: every conditioning stage runs "
                     f"in full for every voice, whichever candidates win; a larger budget "
                     f"is never used.")

    def _auto_all():
        """Every auto, in the order they depend on each other.

        The curated length decides the audio XTTS reads (Max reference s),
        which bounds the reference lengths and gcl s, which bound the chunks,
        which size the conditioning budget. Pressed one by one in another
        order, the conditioning budget was computed before the fields it
        counts (21 instead of 53 on a real run). An empty Reference lengths
        stays empty: it is optional, and empty skips that stage.
        """
        if not _voice_seconds():
            return
        steps = ([_auto_keep] if v_a_curate.get() else []) + [_auto_maxref]
        if v_a_mrls.get().strip():
            steps.append(_auto_reflens)
        steps += [_auto_gcl, _auto_chunks, _auto_cond, _auto_budget]
        _chain[0] = True
        try:
            for step in steps:
                step()
        finally:
            _chain[0] = False
        log(console, "[*] auto all: " + " -> ".join(
            {_auto_keep: 'Keep s', _auto_maxref: 'Max reference s',
             _auto_reflens: 'Reference lengths', _auto_gcl: 'gcl s',
             _auto_chunks: 'Chunk lengths', _auto_cond: 'Conditioning budget',
             _auto_budget: 'Budget'}[st] for st in steps) + ", in that order.")

    extra = tk.Frame(f)
    extra.grid(row=7, column=0, columnspan=3, sticky='w', padx=6, pady=4)
    for i, (label, var, name, command) in enumerate((
            ('Conditioning budget', v_a_cond, 'auto_cond', _auto_cond),
            ('Chunk lengths', v_a_chunks, 'auto_chunks', _auto_chunks),
            ('gcl s', v_a_gcl, 'auto_gcl', _auto_gcl),
            ('Max reference s', v_a_maxref, 'auto_maxref', _auto_maxref),
            ('Reference lengths to test (optional)', v_a_mrls, 'auto_reflens',
             _auto_reflens))):
        tk.Label(extra, text=label).grid(row=i, column=0, sticky='w')
        tk.Entry(extra, textvariable=var, width=24).grid(row=i, column=1, sticky='w', padx=4)
        tk.Button(extra, text="auto", width=4, command=command, name=name).grid(
            row=i, column=2, sticky='w')
    tk.Label(extra, text="every auto, Keep s and Budget included, in the order they "
                         "depend on each other", fg='grey', font=("Arial", 8)).grid(
        row=5, column=1, sticky='e', padx=4, pady=(4, 0))
    tk.Button(extra, text="auto all", width=8, command=_auto_all, name='auto_all').grid(
        row=5, column=2, sticky='w', pady=(4, 0))
    tk.Label(extra, text="Audio search budget (per EQ fit)").grid(row=6, column=0, sticky='w')
    tk.Entry(extra, textvariable=v_a_audbudget, width=8).grid(row=6, column=1, sticky='w', padx=4)
    tk.Checkbutton(extra, text="Include speed, pan and limiter", variable=v_a_all_fields).grid(
        row=7, column=0, columnspan=3, sticky='w')
    tk.Label(extra, text="Checking includes every numeric [] field and enables nelder if needed. "
                         "Changes below the tolerance are pruned.", fg='grey', wraplength=580,
             justify='left', font=("Arial", 8)).grid(row=8, column=0, columnspan=3, sticky='w')
    tk.Label(extra, text='Audio objective').grid(row=9, column=0, sticky='w')
    ttk.Combobox(extra, textvariable=v_a_audio_objective, values=['fidelity', 'identity'],
                 width=12, state='readonly').grid(row=9, column=1, sticky='w', padx=4)
    tk.Label(extra, text='fidelity: ECAPA + acoustic profile, finalists checked on three other '
                         'sentences. identity: the Objective menu above decides (ECAPA, timbre or both).',
             fg='grey', wraplength=580, justify='left', font=('Arial', 8)).grid(
        row=15, column=0, columnspan=3, sticky='w')
    tk.Checkbutton(extra, text='Advanced XTTS conditioning (speaker cap, silence trim)',
                   variable=v_a_advanced_conditioning).grid(row=10, column=0, columnspan=3, sticky='w')
    tk.Checkbutton(extra, text='Joint XTTS sampling (12 Sobol candidates, paired seeds)',
                   variable=v_a_joint_sampling).grid(row=11, column=0, columnspan=3, sticky='w')
    tk.Checkbutton(extra, text='Compare passages from one file (up to 30 extra XTTS renders)',
                   name='compare_passages', variable=v_a_passages).grid(
                       row=16, column=0, columnspan=3, sticky='w')
    def _fidelity_setup():
        v_a_prio.set('Resemblance')
        v_a_obj.set('both')
        v_a_audio_objective.set('fidelity')
        v_a_optaud.set('de')
        v_a_advanced_conditioning.set(True)
        v_a_joint_sampling.set(True)
        v_a_eq_limit.set('8')
        v_a_beams.set(True)
        v_a_beam_width.set('2')
        _auto_all()
        log(console, '[*] Fidelity setup: identity+timbre {}, advanced conditioning, joint sampling, '
                     'acoustic [] search and paired multi-text validation. Speed, pan and limiter '
                     'keep following "Include speed, pan and limiter" (not ticked by this button).')
    tk.Button(extra, text='Fidelity setup + auto budgets', command=_fidelity_setup, name='fidelity_setup').grid(
        row=12, column=0, columnspan=3, sticky='w', pady=4)
    def _voice_match_setup():
        _fidelity_setup()
        v_a_eq_limit.set('3')
        v_a_passages.set(True)
        v_a_match.set(True)
        lab = globals().get('_voice_lab')
        if lab:
            lab.prosody.set(True)
            lab.second.set(True)
        log(console, '[*] Voice match: 3 dB EQ limit, single-file passages, prosody, '
                     'acoustic detail and WeSpeaker alongside ECAPA. The first run may download weights.')
    tk.Button(extra, text='Voice match + auto budgets', name='voice_match_setup',
              command=_voice_match_setup).grid(row=17, column=0, columnspan=3, sticky='w', pady=4)
    tk.Label(extra, text='EQ limit (dB)').grid(row=13, column=0, sticky='w')
    tk.Entry(extra, textvariable=v_a_eq_limit, width=8).grid(row=13, column=1, sticky='w', padx=4)
    tk.Label(extra, text='Beam width (when enabled)').grid(row=14, column=0, sticky='w')
    tk.Entry(extra, textvariable=v_a_beam_width, width=8).grid(row=14, column=1, sticky='w', padx=4)

    sent = tk.Frame(f)
    sent.grid(row=8, column=0, columnspan=3, sticky='w', padx=6, pady=(0, 4))
    for i, (label, var) in enumerate((("Search sentences file", v_a_probe_file),
                                      ("XTTS validation sentences", v_a_hold_file),
                                      ("Audio selection sentences", v_a_audio_hold_file))):
        tk.Label(sent, text=label).grid(row=i, column=0, sticky='w')
        tk.Entry(sent, textvariable=var, width=46).grid(row=i, column=1, sticky='w', padx=4)
        tk.Button(sent, text="Browse", width=8,
                  command=lambda v=var: browse_file(v, [("Text", "*.txt"), ("All", "*.*")])
                  ).grid(row=i, column=2, sticky='w')
    tk.Label(sent, text="Optional, one sentence per line. Fidelity uses three separate sentences "
                        "to select audio effects and reserves another for the final check.",
             fg='grey', font=("Arial", 8), justify='left', wraplength=560).grid(
        row=3, column=0, columnspan=3, sticky='w')
    console = add_console(foot, 0)

    def _check_budgets():
        """Warn before the long run when a budget would cut its own plan."""
        try:
            seeds = SP.parse_ints(_field(v_a_seeds, 'seeds'))
            odd = SP.joined_seeds(seeds)
            if odd:
                log(console, f"[!] Seed {' '.join(map(str, odd))} is far above the others: "
                             f"a missing space? It runs as one seed.")
            need = SP.pipeline_sampling_budget(seeds, v_a_beams.get())
            need += SP.joint_sampling_plan(12, 2) if v_a_joint_sampling.get() else 0
            have = int(_field(v_a_budget, 'budget'))
            if have < need:
                log(console, f"[!] Budget {have} is below the whole sampling plan ({need}): "
                             f"its last stages will be cut. auto next to Budget sets {need}.")
        except ValueError:
            pass
        secs = _voice_seconds(quiet=True)
        if not secs:
            return
        try:
            have = int(_field(v_a_cond, 'cond'))
            need = SP.pipeline_conditioning_budget(
                SP.find_ints(_field(v_a_gcl, 'gcl')), SP.find_ints(_field(v_a_chunks, 'chunks')),
                SP.parse_ints(v_a_mrls.get()), int(float(_field(v_a_maxref, 'maxref'))),
                [v['joined'] for v in secs],
                extension_trials=SP.conditioning_extension_trials() if v_a_advanced_conditioning.get() else 0,
                n_refs=[len(v['seconds']) for v in secs])
            if have < need:
                log(console, f"[!] Conditioning budget {have} is below the whole "
                             f"conditioning plan ({need}): its last stages will try fewer "
                             f"candidates. auto next to it sets {need}.")
        except ValueError:
            pass

    def lancer(btn, stop_btn=None):
        voices = [(split_paths(v.get()), l.get(), p.get().strip())
                  for v, l, _, p, _s in auto_rows if v.get().strip()]
        if not voices:
            log(console, "[ERR] At least one voice required."); return
        cmd = [sys.executable, os.path.join(SCRIPTS_DIR, 'xtts_pipeline.py')]
        for paths, lg, _pn in voices:
            missing = [x for x in paths if not os.path.isfile(x)]
            if missing:
                log(console, "[ERR] Not found: " + "; ".join(missing)); return
            if len({os.path.abspath(x) for x in paths}) != len(paths):
                log(console, "[ERR] The same file is twice on one voice row: "
                             + " ; ".join(paths)); return
            # Several files on one row: clips of one speaker, then the language.
            cmd += ['--voice', *paths, lg]
        cmd += ['--seeds', _field(v_a_seeds, 'seeds')]
        cmd += ['--budget', _field(v_a_budget, 'budget')]
        cmd += ['--cond-budget', _field(v_a_cond, 'cond')]
        cmd += ['--gpt-chunks', _field(v_a_chunks, 'chunks')]
        try:
            eq_limit = float(v_a_eq_limit.get())
            if not math.isfinite(eq_limit) or eq_limit <= 0:
                raise ValueError
        except ValueError:
            log(console, '[ERR] EQ limit must be finite and positive.'); return
        cmd += ['--eq-limit', str(eq_limit)]
        if v_a_advanced_conditioning.get():
            cmd += ['--advanced-conditioning']
        if v_a_passages.get():
            cmd += ['--compare-passages']
        if v_a_match.get():
            cmd += ['--match-prosody']
        if v_a_joint_sampling.get():
            cmd += ['--joint-sampling', '12']
        cmd += ['--max-ref-len', _field(v_a_maxref, 'maxref')]
        if v_a_mrls.get().strip():
            cmd += ['--max-ref-lens', v_a_mrls.get().strip()]
        cmd += ['--keep-seconds', _field(v_a_keep, 'keep')]
        cmd += ['--w-accent', v_a_wacc.get().strip() or '0.6']
        cmd += ['--w-identity', v_a_wid.get().strip() or '0.4']
        if v_a_obj.get() != 'identity':
            cmd += ['--objective', v_a_obj.get()]
        if v_a_gcl.get().strip():
            cmd += ['--gpt-cond-lens', v_a_gcl.get().strip()]
        cmd += ['--device', v_a_device.get()]
        if not v_a_curate.get():
            cmd += ['--no-curate']
        elif v_a_recur.get():
            cmd += ['--recurate']
        if not v_a_autotx.get():
            cmd += ['--no-auto-text']
        if v_a_beams.get():
            try:
                beam_width = int(v_a_beam_width.get())
                if beam_width < 2:
                    raise ValueError
            except ValueError:
                log(console, '[ERR] Beam width must be an integer >= 2.'); return
            cmd += ['--probe-beams', '--beam-width', str(beam_width)]
        if not v_a_prec.get():
            cmd += ['--fast']
        if v_a_f0.get() != 'pyin':
            cmd += ['--f0-engine', v_a_f0.get()]
        if v_a_ana.get() == 'Librosa':
            cmd += ['--analysis', 'librosa']
        if v_a_eqw.get() != 'a':
            cmd += ['--eq-weighting', v_a_eqw.get()]
        if v_a_screen.get():
            cmd += ['--screen-audio']
        cmd += ['--optimise-audio', v_a_optaud.get()]
        if v_a_optaud.get() != 'none':
            from audio_parameter_search import EDITORIAL_FIELDS, worst_case_budget
            held = {} if v_a_all_fields.get() else EDITORIAL_FIELDS
            minimum = max(64, worst_case_budget(eq_limit, bool(v_a_target.get().strip()), held))
            try:
                audio_budget = int(v_a_audbudget.get().strip() or '400')
                if audio_budget < minimum:
                    raise ValueError
            except ValueError:
                log(console, f"[ERR] Audio search budget must be an integer >= {minimum}."); return
            cmd += ['--optimise-budget', str(audio_budget),
                    '--audio-objective', v_a_audio_objective.get()]
            if v_a_all_fields.get():
                cmd += ['--search-all-fields']
        if v_a_target.get().strip():
            cmd += ['--target-dbfs', v_a_target.get().strip()]
        if not any(pn for _, _, pn in voices):
            cmd += ['--no-save-preset']
        else:
            for _p, _l, pn in voices:
                cmd += ['--preset-name', pn or '-']
        if v_a_hist.get():
            cmd += ['--keep-preset-history']
        for option, var in (('--probe-text-file', v_a_probe_file),
                            ('--holdout-text-file', v_a_hold_file),
                            ('--audio-holdout-file', v_a_audio_hold_file)):
            path = var.get().strip()
            if path:
                if not os.path.isfile(path):
                    log(console, f"[ERR] Sentence file not found: {path}"); return
                cmd += [option, path]
        _check_budgets()
        run_cmd(cmd, console, btn, stop_btn)

    make_btn(foot, ">  Run full pipeline", lancer, 1)


# ── Tab: Curation ─────────────────────────────────────────────────────────────

def tab_curate(nb):
    f, foot = scrollable_tab(nb, "[Cur] Curation")
    f.grid_columnconfigure(1, weight=1)

    v_cur_input   = tk.StringVar()
    v_cur_output  = tk.StringVar()
    v_cur_keep    = tk.StringVar(value='45')
    v_cur_window  = tk.StringVar(value='4')
    v_cur_hop     = tk.StringVar(value='2')
    v_cur_minsc   = tk.StringVar(value='auto')
    try:
        import torch as _t_cur
        _cur_dev = 'cuda' if _t_cur.cuda.is_available() else 'cpu'
    except Exception:
        _cur_dev = 'cpu'
    v_cur_device  = tk.StringVar(value=_cur_dev)

    add_row(f, "Voice ref(s)", v_cur_input, 0,
            [("Audio", "*.wav *.mp3 *.flac *.ogg"), ("All", "*.*")],
            multi=True, initialdir=DIR_VOICES)
    add_row(f, "Curated output", v_cur_output, 1,
            [("WAV", "*.wav")], save=True, initialdir=DIR_VOICES)

    # Same readout as the pipeline: what the references hold, and how much
    # curation can keep. Asking for more fails only once the model has loaded.
    cur_info = tk.StringVar(value="")
    tk.Label(f, textvariable=cur_info, fg='#555', font=("Arial", 8),
             anchor='w', justify='left').grid(row=5, column=0, columnspan=3,
                                              sticky='w', padx=10)

    def _probe_cur(*_a):
        paths = [p for p in split_paths(v_cur_input.get()) if os.path.isfile(p)]
        if not paths:
            cur_info.set("")
            return
        cur_info.set("reading...")

        def work():
            try:
                import soundfile as _sf
                import numpy as _np
                total = 0.0
                lines = []
                for p in paths:
                    d = _sf.info(p)
                    y, sr = _sf.read(p, dtype='float32', always_2d=False)
                    if getattr(y, 'ndim', 1) > 1:
                        y = y.mean(axis=1)
                    hop = max(1, int(0.02 * sr))
                    fr = _np.array([_np.sqrt(_np.mean(y[i:i + hop] ** 2))
                                    for i in range(0, max(len(y) - hop, 1), hop)])
                    voiced = 0.0
                    if len(fr):
                        db = 20 * _np.log10(fr + 1e-10)
                        voiced = float(_np.mean(db > _np.percentile(db, 90) - 30))
                    total += d.duration * voiced
                    lines.append(f"{os.path.basename(p)}: {d.duration:.1f}s "
                                 f"voiced {voiced * 100:.0f}%")
                sugg = max(5.0, round(total * 0.8))
                txt = "  |  ".join(lines) + f"\nusable ~{total:.0f}s across "
                txt += f"{len(paths)} file(s) - suggest Keep s {sugg:g}"
                try:
                    if total < float(v_cur_keep.get()):
                        txt += f"   [!] Keep s is {v_cur_keep.get()}, too high"
                except Exception:
                    pass
                cur_info.set(txt)
            except Exception as e:
                cur_info.set(f"could not read: {e}")
        threading.Thread(target=work, daemon=True).start()

    v_cur_input.trace_add('write', _probe_cur)

    def _suggest_out(*_):
        # Auto-fill "<first_ref>_curated.wav" when output is empty
        if v_cur_input.get().strip() and not v_cur_output.get().strip():
            first = (split_paths(v_cur_input.get()) or [''])[0]
            base, _ext = os.path.splitext(first)
            v_cur_output.set(base + "_curated.wav")
    v_cur_input.trace_add('write', _suggest_out)

    frm_c = tk.Frame(f); frm_c.grid(row=2, column=0, columnspan=3, sticky='w', padx=6, pady=3)
    for lbl, var, w in [("Keep seconds", v_cur_keep, 5), ("Window s", v_cur_window, 4),
                        ("Hop s", v_cur_hop, 4), ("Min score", v_cur_minsc, 6)]:
        tk.Label(frm_c, text=lbl).pack(side='left', padx=(6, 2))
        tk.Entry(frm_c, textvariable=var, width=w).pack(side='left')
    tk.Label(frm_c, text="Device").pack(side='left', padx=(10, 2))
    ttk.Combobox(frm_c, textvariable=v_cur_device, values=['cpu', 'cuda'],
                 width=6, state='readonly').pack(side='left')

    tk.Label(f, text="Keeps only the most speaker-coherent windows (ECAPA) - breaths,"
                     " noise, off-voice segments are dropped. Run everything downstream"
                     " (Analyser/Optimiser/Comparator) on the curated file.",
             fg='gray', font=("Arial", 8), justify='left', wraplength=560,
             anchor='w').grid(row=3, column=0, columnspan=3, sticky='w', padx=8)

    console = add_console(foot, 0)

    def lancer(btn, stop_btn=None):
        refs = split_paths(v_cur_input.get())
        if not refs:
            log(console, "[ERR] At least one voice reference required."); return
        if not v_cur_output.get().strip():
            log(console, "[ERR] Output file required."); return
        cmd = [sys.executable, os.path.join(SCRIPTS_DIR, 'curate_reference.py')]
        cmd += refs
        cmd += ['-o', v_cur_output.get().strip()]
        cmd += ['--keep-seconds', v_cur_keep.get().strip() or '45']
        cmd += ['--window', v_cur_window.get().strip() or '4']
        cmd += ['--hop', v_cur_hop.get().strip() or '2']
        cmd += ['--min-score', v_cur_minsc.get().strip() or 'auto']
        cmd += ['--device', v_cur_device.get()]
        run_cmd(cmd, console, btn, stop_btn)

    make_btn(foot, ">  Curate", lancer, 1)

    frm_cho = tk.Frame(f)
    frm_cho.grid(row=6, column=0, columnspan=3, sticky='w', padx=6, pady=(0, 4))
    tk.Label(frm_cho, text="Use curated file ->", fg="gray",
             font=("Arial", 8)).pack(side='left', padx=(0, 4))
    def _cur_to(target, name):
        out = v_cur_output.get().strip()
        if not out or not os.path.exists(out):
            log(console, "[!] Run the curation first."); return
        ok = _handoff_set(target, out)
        log(console, f"[->] Sent curated file to {name}" if ok else f"[!] {name} tab not ready.")
    tk.Button(frm_cho, text="-> Analyser",
              command=lambda: _cur_to('ana_voice1', 'Analyser')).pack(side='left', padx=2)
    tk.Button(frm_cho, text="-> Optimiser",
              command=lambda: _cur_to('opt_voices', 'Optimiser')).pack(side='left', padx=2)


def tab_analyser(nb):
    f, foot = scrollable_tab(nb, "[Ana] Analyser")
    f.grid_columnconfigure(0, weight=1)
    f.grid_rowconfigure(2, weight=1)

    voice_rows = []

    # Voice list frame
    voices_frame = tk.LabelFrame(f, text="Voices to analyse")
    voices_frame.grid(row=0, column=0, columnspan=3, sticky='ew', padx=6, pady=4)

    def add_voice_row(num=None):
        if num is None:
            num = len(voice_rows) + 1
        v_path    = tk.StringVar()
        v_lang    = tk.StringVar(value=DEFAULT_LANG)
        v_num     = tk.IntVar(value=num)
        v_seed    = tk.IntVar(value=0)
        v_precise  = tk.BooleanVar(value=False)
        v_f0       = tk.StringVar(value='auto')
        v_analysis = tk.StringVar(value='Praat')
        v_pname    = tk.StringVar()      # empty = do not save this voice

        row_f = tk.Frame(voices_frame)
        row_f.pack(fill='x', padx=4, pady=2)

        tk.Label(row_f, text="V", width=2).pack(side='left')
        tk.Spinbox(row_f, from_=1, to=20, textvariable=v_num, width=3).pack(side='left', padx=1)
        tk.Entry(row_f, textvariable=v_path).pack(side='left', fill='x', expand=True, padx=3)

        def browse_multi_refs(vp=v_path):
            files = filedialog.askopenfilenames(
                filetypes=[("Audio","*.wav *.mp3 *.flac *.ogg"),("All","*.*")],
                initialdir=DIR_VOICES)
            if files:
                existing = vp.get().strip()
                new_files = " ; ".join(files)
                vp.set((existing + " ; " + new_files).strip() if existing else new_files)

        tk.Button(row_f, text="Browse", width=8,
            command=browse_multi_refs).pack(side='left', padx=1)

        # Preset name for THIS voice. Empty means: analyse but save nothing —
        # so a multi-voice run saves exactly the voices you named, no more.
        tk.Label(row_f, text="save as").pack(side='left', padx=(6, 1))
        tk.Entry(row_f, textvariable=v_pname, width=14).pack(side='left', padx=1)

        ttk.Combobox(row_f, textvariable=v_lang, values=LANGS,
                     width=6, state='readonly').pack(side='left', padx=1)
        tk.Label(row_f, text="Seed:").pack(side='left', padx=(4,0))
        tk.Spinbox(row_f, from_=0, to=99999, textvariable=v_seed, width=6).pack(side='left', padx=1)

        tk.Checkbutton(row_f, text="Prec", variable=v_precise,
                       command=lambda: _on_prec_toggle()).pack(side='left', padx=1)

        cb_f0 = ttk.Combobox(row_f, textvariable=v_f0, values=['auto','crepe','pyin'],
                              width=6, state='readonly')
        lbl_none = tk.Label(row_f, text='none', relief='sunken',
                            bg='#d9d9d9', fg='#888')

        cb_analysis = ttk.Combobox(row_f, textvariable=v_analysis,
                                   values=['Praat', 'Librosa'],
                                   width=7, state='readonly')
        cb_analysis.pack(side='left', padx=2)

        entry = (v_path, v_lang, v_num, v_seed, v_precise, row_f, v_f0, v_analysis, v_pname)

        def remove(e=entry):
            e[5].destroy()
            voice_rows.remove(e)

        btn_x = tk.Button(row_f, text="X", width=2, fg='red', command=remove)

        lbl_none.pack(side='left', padx=2, ipadx=16)  # shown by default
        btn_x.pack(side='left', padx=1)

        def _on_prec_toggle(var=v_precise, cb=cb_f0, lbl=lbl_none, bx=btn_x):
            if var.get():
                lbl.pack_forget()
                v_f0.set('auto')
                cb.pack(side='left', padx=2, before=bx)
            else:
                cb.pack_forget()
                lbl.pack(side='left', padx=2, ipadx=16, before=bx)

        voice_rows.append(entry)

    add_voice_row(1)
    add_voice_row(2)
    TARGETS['ana_voice1'] = voice_rows[0][0]   # Curation -> Analyser hand-off

    v_emit_sugg = tk.BooleanVar(value=False)

    # Add button + precise option
    ctrl_frame = tk.Frame(f)
    ctrl_frame.grid(row=1, column=0, columnspan=3, sticky='w', padx=6, pady=2)
    tk.Button(ctrl_frame, text="+ Add voice",
        command=lambda: add_voice_row(),
        bg='#444', fg='white', width=14).pack(side='left', padx=4)
    tk.Checkbutton(ctrl_frame, text="Emit NR/comp/de-ess suggestions",
                   variable=v_emit_sugg).pack(side='left', padx=6)
    tk.Label(ctrl_frame, text="|  'save as' per voice: fill it to store that "
                              "voice as a preset, leave empty to skip",
             fg='grey', font=('Arial', 8)).pack(side='left', padx=(10, 0))
    tk.Label(ctrl_frame, text="Prec = precise mode  |  F0: auto/crepe/pyin  |  Analysis: Praat / Librosa",
             fg='gray', font=('Arial',8)).pack(side='left', padx=6)

    console = add_console(foot, 0)

    def lancer(btn, stop_btn=None):
        valids = [(vp.get(), vl.get(), vn.get(), vs.get(), vpr.get(), vf0.get(),
                   van.get(), vpn.get().strip())
                  for vp, vl, vn, vs, vpr, _, vf0, van, vpn in voice_rows
                  if vp.get().strip()]
        if not valids:
            log(console, "[ERR] Add at least one voice."); return

        cmds = []
        for vpath, vlang, vnum, vseed, vprec, vf0eng, vanalysis, vpname in valids:
            cmd = [sys.executable, os.path.join(SCRIPTS_DIR, 'voice_analyser.py')]
            if vprec:
                cmd.append('--precise')
                cmd += ['--f0-engine', vf0eng]
            if vanalysis == 'Librosa':
                cmd.append('--no-praat')
            if v_emit_sugg.get():
                cmd.append('--emit-suggestions')
            if vpname:
                cmd += ['--save-preset', '--preset-name', vpname]
            cmd += ['--start-num', str(vnum)]
            if vseed != 0:
                cmd += ['--seed', str(vseed)]
            # Several reference files per voice, split tolerantly so a name
            # containing a space is not cut into pieces.
            cmd += split_paths(vpath)
            cmd += [vlang]
            cmds.append(cmd)

        # Run commands sequentially in a thread
        import subprocess, threading
        proc_holder = [None]
        stopped = [False]

        def _run_all():
            import time as _t2
            btn.config(state='disabled', text='... Running')
            if stop_btn: stop_btn.config(state='normal')
            t0 = _t2.time(); ta = [True]
            def _tick2():
                if not ta[0]: return
                e=int(_t2.time()-t0); h,m,s=e//3600,(e%3600)//60,e%60
                if _root and hasattr(btn,'_info_var'):
                    _root.after(0, lambda: btn._info_var.set(f"[{h:02d}:{m:02d}:{s:02d}]"))
                if ta[0] and _root: _root.after(1000, _tick2)
            if _root: _root.after(1000, _tick2)
            summary_lines = []
            completed = True
            try:
                for cmd in cmds:
                    log(console, "\n> " + " ".join(str(c) for c in cmd))
                    proc = subprocess.Popen(
                        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                        text=True, bufsize=1, **_no_window())
                    proc_holder[0] = proc
                    voice_lines = []
                    for line in proc.stdout:
                        log(console, line.rstrip())
                        voice_lines.append(line.rstrip())
                    proc.wait()
                    if proc.returncode != 0:
                        # Stop terminates the child (code -15): not an error.
                        log(console, "\n[STOP] Stopped." if stopped[0]
                            else f"[ERR] code {proc.returncode}")
                        completed = False
                        break
                    # Extract bracket blocks from output
                    block = []
                    for line in voice_lines:
                        s = line.strip()
                        if s.startswith('# Voice') or s.startswith('# voice'):
                            block = [s]
                        elif block and (s.startswith('{') or s.startswith('[')):
                            block.append(s)
                            if s.startswith('{'):
                                HANDOFF['xtts'] = s
                            elif s.startswith('[1'):
                                HANDOFF['audio'] = s
                    if block:
                        summary_lines.append('\n'.join(block))

                # Show final summary if multiple voices
                if len(summary_lines) > 1:
                    log(console, "\n" + "="*62)
                    log(console, "  FINAL SUMMARY - ready to paste")
                    log(console, "="*62)
                    for block in summary_lines:
                        log(console, "\n" + block)
                    log(console, "")

                if completed:
                    log(console, "\n[OK] Analysis complete.")
            except Exception as e:
                log(console, f"\n[ERR] {e}")
            finally:
                ta[0] = False
                # Freeze final elapsed time in the info label so it stays
                # visible until the next run.
                final_e = int(_t2.time() - t0)
                fh, fm, fs = final_e // 3600, (final_e % 3600) // 60, final_e % 60
                if _root and hasattr(btn, '_info_var'):
                    _root.after(0, lambda: btn._info_var.set(
                        f"[{fh:02d}:{fm:02d}:{fs:02d}] done"))
                btn.config(state='normal', text='> Analyse')
                if stop_btn: stop_btn.config(state='disabled')
                proc_holder[0] = None

        if stop_btn:
            def stop():
                if proc_holder[0]:
                    stopped[0] = True
                    proc_holder[0].terminate()
                    log(console, "\n[STOP] Stop requested...")
            stop_btn._stop_fn = stop

        threading.Thread(target=_run_all, daemon=True).start()

    make_btn(foot, "> Analyse", lancer, 1)

    # Hand-off: push the analysed {} / [] into the Validator or Comparator fields
    frm_ho = tk.Frame(f)
    frm_ho.grid(row=4, column=0, columnspan=2, sticky='w', padx=6, pady=(0, 4))
    tk.Label(frm_ho, text="Send result ->", fg="gray", font=("Arial", 8)).pack(side='left', padx=(0, 4))
    def _to_validator():
        ok = _handoff_set('val_xtts', HANDOFF['xtts']) | _handoff_set('val_audio', HANDOFF['audio'])
        log(console, "[->] Sent {}/[] to Validator" if ok else "[!] Run the analysis first.")
    def _to_comparator():
        ok = _handoff_set('cmp_xtts', HANDOFF['xtts']) | _handoff_set('cmp_audio', HANDOFF['audio'])
        log(console, "[->] Sent {}/[] to Comparator" if ok else "[!] Run the analysis first.")
    tk.Button(frm_ho, text="-> Validator", command=_to_validator).pack(side='left', padx=2)
    def _to_optimize():
        ok = _handoff_set('opt_xtts', HANDOFF['xtts'])
        log(console, "[->] Sent {} to Optimiser" if ok else "[!] Run the analysis first.")
    tk.Button(frm_ho, text="-> Optimise", command=_to_optimize).pack(side='left', padx=2)
    tk.Button(frm_ho, text="-> Comparator", command=_to_comparator).pack(side='left', padx=2)


# ── Tab: Transcription ──────────────────────────────────────────────────────

def tab_transcribe(nb):
    f, foot = scrollable_tab(nb, "[Txt] Transcription")
    f.grid_columnconfigure(1, weight=1)

    v_input  = tk.StringVar()
    v_output = tk.StringVar()
    v_model  = tk.StringVar(value='medium')
    v_pause  = tk.StringVar(value='0.7')
    v_lang   = tk.StringVar(value='fr')
    v_pitch  = tk.StringVar(value='none')
    v_glide  = tk.BooleanVar(value=True)
    v_mfa    = tk.StringVar(value='conda run -n mfa mfa')

    add_row(f, "Video/Audio", v_input,  0,
            [("Video","*.mp4 *.mkv *.avi *.mov *.flv *.webm *.wmv *.m4v *.ts *.mpg"),
             ("Audio","*.mp3 *.wav *.flac *.ogg"),
             ("All","*.*")], initialdir=DIR_MP3)
    add_row(f, "Output (.txt)", v_output, 1, [("Text","*.txt")], save=True, initialdir=DIR_TXT)

    tk.Label(f, text="Whisper model", anchor='w', width=20).grid(row=2, column=0, sticky='w', padx=6, pady=3)
    ttk.Combobox(f, textvariable=v_model, width=12, state='readonly',
        values=['tiny','base','small','medium','large','large-v3','turbo']
    ).grid(row=2, column=1, sticky='w', padx=4)

    tk.Label(f, text="Language", anchor='w', width=20).grid(row=3, column=0, sticky='w', padx=6, pady=3)
    ttk.Combobox(f, textvariable=v_lang, width=8, state='readonly',
        values=['fr','en','es','de','it','pt','pl','tr','ru','nl','cs','ar','zh','hu','ko','ja','hi']
    ).grid(row=3, column=1, sticky='w', padx=4)

    try:
        import torch as _torch_txt
        _txt_dev = "cuda" if _torch_txt.cuda.is_available() else "cpu"
    except Exception:
        _txt_dev = "cpu"
    v_device = tk.StringVar(value=_txt_dev)
    tk.Label(f, text="Device", anchor='w', width=20).grid(row=4, column=0, sticky='w', padx=6, pady=3)
    ttk.Combobox(f, textvariable=v_device, width=8, state='readonly',
        values=['cpu','cuda']).grid(row=4, column=1, sticky='w', padx=4)

    tk.Label(f, text="Min pause (s)", anchor='w', width=20).grid(row=5, column=0, sticky='w', padx=6, pady=3)
    tk.Entry(f, textvariable=v_pause, width=8).grid(row=5, column=1, sticky='w', padx=4)

    # Pitch annotation: per word with Whisper timestamps ([p:+2]), or per vowel
    # with a forced alignment ({+2}, {0>-3}) -- the melody of a song or of a
    # voice, written into the prompt, applied later in the [Pit] tab.
    tk.Label(f, text="Pitch annotation", anchor='w', width=20).grid(row=6, column=0, sticky='w', padx=6, pady=3)
    fp = tk.Frame(f); fp.grid(row=6, column=1, sticky='w', padx=4)
    ttk.Combobox(fp, textvariable=v_pitch, width=24, state='readonly',
        values=['none', 'per word [p:N]', 'per vowel {N} (MFA)']).pack(side='left')
    tk.Checkbutton(fp, text="glides {a>b}", variable=v_glide).pack(side='left', padx=(8, 0))
    tk.Label(f, text="MFA command", anchor='w', width=20).grid(row=7, column=0, sticky='w', padx=6, pady=3)
    tk.Entry(f, textvariable=v_mfa, width=30).grid(row=7, column=1, sticky='w', padx=4)

    console = add_console(foot, 0)

    def lancer(btn, stop_btn=None):
        if not v_input.get() or not v_output.get():
            log(console, "[ERR] Source and output required."); return
        ext = os.path.splitext(v_input.get())[1].lower()
        video_exts = {'.mp4','.mkv','.avi','.mov','.flv','.webm','.wmv','.m4v','.ts','.mpg'}
        mode = v_pitch.get()
        per_word, per_vowel = mode.startswith('per word'), mode.startswith('per vowel')
        if ext in video_exts:
            cmd = [sys.executable, os.path.join(SCRIPTS_DIR, 'video2txt.py'),
                   v_input.get(), v_output.get(),
                   '--model', v_model.get(), '--lang', v_lang.get(),
                   '--pause', v_pause.get(), '--device', v_device.get()]
            if per_word: cmd.append('--pitch')
            if per_vowel:
                log(console, "[!] Per-vowel pitch needs an audio file: convert the video first ([Vid] tab).")
                return
        else:
            cmd = [sys.executable, os.path.join(SCRIPTS_DIR, 'transcribeSong2txt_with_pause.py'),
                   v_input.get(), v_output.get(),
                   v_model.get(), v_pause.get(), v_lang.get(), '--device', v_device.get()]
            if per_word: cmd.append('--pitch')
        if per_vowel:
            # Transcribe first, then read the pitch of every vowel of the same
            # audio and write the marks back into the transcript.
            import shlex as _sh
            ext_cmd = [sys.executable, os.path.join(SCRIPTS_DIR, 'vowel_pitch.py'), v_input.get(),
                       '--script', v_output.get(), '--extract', v_output.get(),
                       '--mfa', v_mfa.get(), '--lang', v_lang.get()]
            if v_glide.get(): ext_cmd.append('--glide')
            cmd = ['bash', '-c', ' '.join(_sh.quote(c) for c in cmd) + ' && ' + ' '.join(_sh.quote(c) for c in ext_cmd)]
        run_cmd(cmd, console, btn, stop_btn)

    make_btn(foot, ">  Transcribe", lancer, 1)


# ── Tab: Voice Separation ───────────────────────────────────────────────────

def tab_extract(nb):
    f, foot = scrollable_tab(nb, "[Vox] Voice sep.")
    f.grid_columnconfigure(1, weight=1)

    v_input      = tk.StringVar()
    v_output     = tk.StringVar()
    v_keep       = tk.StringVar(value='female')
    v_silence    = tk.StringVar(value='auto')
    v_thr        = tk.StringVar(value='165')
    v_deverb     = tk.StringVar(value='none')
    v_debug      = tk.BooleanVar(value=False)
    v_split      = tk.BooleanVar(value=False)
    v_ovrange    = tk.StringVar(value='200')
    v_minsilence = tk.StringVar(value='0.15')
    v_mindur     = tk.StringVar(value='0.2')
    v_remove_music = tk.BooleanVar(value=False)
    v_demucs_model = tk.StringVar(value='htdemucs_ft')
    v_mp3_bitrate  = tk.StringVar(value='192')
    v_mp3_mode     = tk.StringVar(value='cbr')
    v_method       = tk.StringVar(value='f0')
    v_female_ref   = tk.StringVar()
    v_male_ref     = tk.StringVar()
    v_match_min    = tk.StringVar(value='0.35')
    v_match_margin = tk.StringVar(value='0.08')

    # row 0 : source
    add_row(f, "Audio/Video source", v_input, 0,
            [("Audio/Video","*.wav *.mp3 *.flac *.ogg *.mp4 *.mkv *.avi *.mov *.webm *.m4a"),("All","*.*")],
            initialdir=DIR_VOICES)
    # row 1 : output
    add_row(f, "Output (wav/mp3)", v_output, 1,
            [("WAV","*.wav"),("MP3","*.mp3"),("FLAC","*.flac"),("OGG","*.ogg"),("All","*.*")],
            save=True, initialdir=DIR_OUTPUT)

    # row 2 : Keep + Split
    tk.Label(f, text="Keep", anchor='w', width=20).grid(row=2, column=0, sticky='w', padx=6, pady=3)
    frm_keep = tk.Frame(f)
    frm_keep.grid(row=2, column=1, sticky='w', padx=4)
    ttk.Combobox(frm_keep, textvariable=v_keep, width=14, state='readonly',
        values=['female','male','overlap','all','female,male','vocals only']).pack(side='left')
    tk.Checkbutton(frm_keep, text="Split F+M  (writes _female + _male)",
                   variable=v_split).pack(side='left', padx=10)

    # row 3 : Silence
    tk.Label(f, text="Silence (s/auto/0)", anchor='w', width=20).grid(row=3, column=0, sticky='w', padx=6, pady=3)
    tk.Entry(f, textvariable=v_silence, width=8).grid(row=3, column=1, sticky='w', padx=4)

    # row 4 : F0 threshold
    tk.Label(f, text="F0 threshold (Hz)", anchor='w', width=20).grid(row=4, column=0, sticky='w', padx=6, pady=3)
    frm_thr = tk.Frame(f)
    frm_thr.grid(row=4, column=1, sticky='w', padx=4)
    tk.Entry(frm_thr, textvariable=v_thr, width=8).pack(side='left')
    tk.Label(frm_thr, text="  (F0 heuristic only; ignored when matching solo references)", fg='grey').pack(side='left')

    # row 5 : Overlap range
    tk.Label(f, text="Pitch alone cannot identify a speaker. Ambiguous audio is saved to _review.wav.",
             fg='grey').grid(row=5, column=0, columnspan=2, sticky='w', padx=6, pady=3)

    # row 6 : Min silence  +  Shorten silences (a different mode entirely)
    tk.Label(f, text="Min silence (s)", anchor='w', width=20).grid(row=6, column=0, sticky='w', padx=6, pady=3)
    frm_sil6 = tk.Frame(f)
    frm_sil6.grid(row=6, column=1, sticky='w', padx=4)
    tk.Entry(frm_sil6, textvariable=v_minsilence, width=8).pack(side='left')
    # Shortening does NOT split the file: every voiced sample is kept and only
    # the gaps are compressed, so no speech can be cut. Segmenting sorts
    # speakers; shortening cleans up a source with long pauses.
    v_shorten = tk.StringVar(value='')
    v_shorten_gap = tk.StringVar(value='600')
    tk.Label(frm_sil6, text="   Shorten silences to (ms)").pack(side='left')
    tk.Entry(frm_sil6, textvariable=v_shorten, width=6).pack(side='left', padx=2)
    tk.Label(frm_sil6, text="min gap (ms)").pack(side='left', padx=(6, 2))
    tk.Entry(frm_sil6, textvariable=v_shorten_gap, width=6).pack(side='left')
    tk.Label(frm_sil6, text="  (fill to shorten instead of splitting -- nothing is cut)",
             fg='grey', font=('Arial', 8)).pack(side='left', padx=(6, 0))

    # row 7 : Min dur segment
    tk.Label(f, text="Min dur segment (s)", anchor='w', width=20).grid(row=7, column=0, sticky='w', padx=6, pady=3)
    frm_mindur = tk.Frame(f)
    frm_mindur.grid(row=7, column=1, sticky='w', padx=4)
    tk.Entry(frm_mindur, textvariable=v_mindur, width=8).pack(side='left')
    tk.Label(frm_mindur, text="  (0.5-1.0 to drop fragments)", fg='grey').pack(side='left')

    # row 8 : Dereverberation
    tk.Label(f, text="Dereverberation", anchor='w', width=20).grid(row=8, column=0, sticky='w', padx=6, pady=3)
    ttk.Combobox(f, textvariable=v_deverb, width=14, state='readonly',
        values=['none','noisereduce','wpe','deepfilter']).grid(row=8, column=1, sticky='w', padx=4)

    # row 9 : Debug
    frm_checks = tk.Frame(f)
    frm_checks.grid(row=9, column=0, columnspan=3, sticky='w', padx=6, pady=2)
    tk.Checkbutton(frm_checks, text="Debug mode", variable=v_debug).pack(side='left', padx=6)

    # row 10 : Device
    try:
        import torch as _torch_vox
        _vox_default = "cuda" if _torch_vox.cuda.is_available() else "cpu"
    except Exception:
        _vox_default = "cpu"
    v_vox_device = tk.StringVar(value=_vox_default)
    tk.Label(f, text="Device", anchor='w', width=20).grid(row=10, column=0, sticky='w', padx=6, pady=3)
    ttk.Combobox(f, textvariable=v_vox_device, width=8, state='readonly',
        values=['cpu', 'cuda']).grid(row=10, column=1, sticky='w', padx=4)

    v_vox_tempo = tk.StringVar(value='1.0')
    tk.Label(f, text="Tempo × (pitch kept)", anchor='w', width=20).grid(row=15, column=0, sticky='w', padx=6, pady=3)
    frm_tempo = tk.Frame(f)
    frm_tempo.grid(row=15, column=1, sticky='w', padx=4)
    ttk.Combobox(frm_tempo, textvariable=v_vox_tempo, width=8,
        values=['0.70','0.80','0.85','0.90','1.0','1.10','1.25','1.5']).pack(side='left')

    # Age shift. Pitch alone gives the chipmunk effect: what reads as age is the
    # FORMANT position, i.e. vocal-tract length. rubberband moves the two
    # independently, so the presets set both. Female and male need different
    # amounts because their starting F0 and tract length differ.
    v_vox_age = tk.StringVar(value='none')
    v_vox_agesex = tk.StringVar(value='F')
    tk.Label(frm_tempo, text="   Age").pack(side='left')
    ttk.Combobox(frm_tempo, textvariable=v_vox_age, width=11, state='readonly',
                 values=['none', 'child', 'teen', 'younger',
                         'older', 'mature', 'much_older',
                         'elderly']).pack(side='left', padx=2)
    ttk.Combobox(frm_tempo, textvariable=v_vox_agesex, width=3, state='readonly',
                 values=['F', 'M']).pack(side='left', padx=2)
    # Free semitone value next to the presets, same idea as the tempo box.
    # It OVERRIDES the preset when set, so the two never fight.
    v_vox_pitch = tk.StringVar(value='')
    tk.Label(frm_tempo, text="  or st").pack(side='left')
    ttk.Combobox(frm_tempo, textvariable=v_vox_pitch, width=6,
                 values=['', '-4', '-3', '-2.5', '-2', '-1.5', '-1', '-0.5',
                         '+0.5', '+1', '+1.5', '+2', '+2.5', '+3', '+4',
                         '+5']).pack(side='left', padx=2)
    tk.Label(frm_tempo, text="  (semitones -- overrides the preset; formants "
                             "follow, which is what reads as age)",
             fg='grey', font=('Arial', 8)).pack(side='left', padx=(4, 0))

    # row 11 : Remove music
    # Removing music must preserve the user's selected target voices.
    tk.Checkbutton(f, text="Remove background music (demucs)",
                   variable=v_remove_music).grid(row=11, column=0, columnspan=2, sticky='w', padx=6, pady=2)

    # row 12 : Demucs model + shifts (quality passes)
    tk.Label(f, text="Demucs model", anchor='w', width=20).grid(row=12, column=0, sticky='w', padx=6, pady=3)
    frm_dm = tk.Frame(f)
    frm_dm.grid(row=12, column=1, sticky='w', padx=4)
    ttk.Combobox(frm_dm, textvariable=v_demucs_model, width=16, state='readonly',
        values=['htdemucs', 'htdemucs_ft', 'mdx_extra']).pack(side='left')
    v_demucs_shifts = tk.StringVar(value='2')
    tk.Label(frm_dm, text="Shifts").pack(side='left', padx=(10, 2))
    ttk.Combobox(frm_dm, textvariable=v_demucs_shifts, width=4, state='readonly',
        values=['1', '2', '5']).pack(side='left')
    tk.Label(frm_dm, text="(1=fast, 5=best)", fg='grey').pack(side='left', padx=(4, 0))

    # row 13 : MP3 bitrate
    tk.Label(f, text="MP3 bitrate (kbps)", anchor='w', width=20).grid(row=13, column=0, sticky='w', padx=6, pady=3)
    frm_mp3 = tk.Frame(f)
    frm_mp3.grid(row=13, column=1, sticky='w', padx=4)
    ttk.Combobox(frm_mp3, textvariable=v_mp3_bitrate, width=6, state='readonly',
        values=['128','160','192','256','320']).pack(side='left')
    ttk.Combobox(frm_mp3, textvariable=v_mp3_mode, width=5, state='readonly',
        values=['cbr','vbr']).pack(side='left', padx=6)
    tk.Label(frm_mp3, text="(only used if output is .mp3)", fg='grey').pack(side='left')

    # row 14 : Methode
    tk.Label(f, text="Method", anchor='w', width=20).grid(row=14, column=0, sticky='w', padx=6, pady=3)
    frm_method = tk.Frame(f)
    frm_method.grid(row=14, column=1, sticky='w', padx=4)
    ttk.Combobox(frm_method, textvariable=v_method, width=12, state='readonly',
        values=['f0', 'ecapa', 'sepformer', 'pyannote']).pack(side='left')
    tk.Label(frm_method, text="(ecapa = by speaker, not pitch)", fg='grey').pack(side='left', padx=(6, 0))
    tk.Label(frm_method,
             text="  f0=fast  |  ecapa=by speaker  |  sepformer=unmix overlapping voices  |  pyannote=diarisation",
             fg='grey').pack(side='left')

    add_row(f, "Female solo reference", v_female_ref, 16,
            [("Audio", "*.wav *.mp3 *.flac *.ogg"), ("All", "*.*")], initialdir=DIR_VOICES)
    add_row(f, "Male solo reference", v_male_ref, 17,
            [("Audio", "*.wav *.mp3 *.flac *.ogg"), ("All", "*.*")], initialdir=DIR_VOICES)
    matching = tk.Frame(f)
    matching.grid(row=18, column=1, sticky='w', padx=4)
    tk.Label(f, text="Reference matching", width=20, anchor='w').grid(row=18, column=0, sticky='w', padx=6)
    tk.Label(matching, text="Min cosine").pack(side='left')
    tk.Entry(matching, textvariable=v_match_min, width=6).pack(side='left', padx=4)
    tk.Label(matching, text="Margin").pack(side='left')
    tk.Entry(matching, textvariable=v_match_margin, width=6).pack(side='left', padx=4)
    tk.Label(f, text="Optional: examples where each target speaks alone. References select ECAPA automatically.\n"
                     "If voices speak together, choose SepFormer; its model limits the upper audio band.\n"
                     "Pyannote needs HF_TOKEN and model access. F0/ECAPA route turns; they do not unmix voices.",
             fg='grey', justify='left', anchor='w').grid(row=19, column=0, columnspan=3, sticky='w', padx=6, pady=4)

    def choose_reference_matching(*_):
        if (v_female_ref.get().strip() or v_male_ref.get().strip()) and v_method.get() == 'f0':
            v_method.set('ecapa')
    v_female_ref.trace_add('write', choose_reference_matching)
    v_male_ref.trace_add('write', choose_reference_matching)

    # rows 20-21 : Who speaks? -> one voice, whole phrases (3.11.0)
    v_speaker = tk.StringVar(value='')
    v_profile = tk.StringVar(value='')
    tk.Label(f, text="Voice to keep", anchor='w', width=20).grid(row=20, column=0, sticky='w', padx=6, pady=3)
    frm_voice = tk.Frame(f)
    frm_voice.grid(row=20, column=1, sticky='w', padx=4)
    cb_speaker = ttk.Combobox(frm_voice, textvariable=v_speaker, width=34, values=[])
    cb_speaker.pack(side='left')

    def _speaker_numbers():
        return ','.join(re.findall(r'\d+', v_speaker.get().split('(')[0]))

    speaker_samples = {}      # voice number -> its listening sample, from speakers.json

    def play_speaker():
        numbers = _speaker_numbers().split(',')
        if not numbers[0] or not v_profile.get():
            log(console, "[INFO] Run Who speaks? first, then choose a voice."); return
        name = speaker_samples.get(int(numbers[0]), f'speaker_{numbers[0]}_listen.wav')
        play_toggle(os.path.join(os.path.dirname(v_profile.get()), name), btn_play_speaker)
    btn_play_speaker = tk.Button(frm_voice, text="> Play", command=play_speaker,
                                 bg='#1a6b9e', fg='white')
    btn_play_speaker.pack(side='left', padx=4)
    tk.Label(f, text="Who speaks? finds the voices and writes a sample of each. Choose one (1,3 when two\n"
                     "samples are the same person): Separate then keeps its whole phrases, doubt goes to\n"
                     "_review.wav. Empty: Keep / F0 / references as above.",
             fg='grey', justify='left', anchor='w').grid(row=21, column=0, columnspan=3, sticky='w', padx=6, pady=4)

    def _forget_voices(*_):
        v_speaker.set(''); v_profile.set(''); cb_speaker['values'] = []
        speaker_samples.clear()
    v_input.trace_add('write', _forget_voices)

    def _on_speakers_line(text):
        text = text.strip()
        if not text.startswith('SPEAKERS_JSON='):
            return
        path = text.split('=', 1)[1]
        try:
            with open(path, encoding='utf-8') as handle:
                voices = json.load(handle)['speakers']
        except (OSError, ValueError, KeyError) as exc:
            log(console, f"[ERR] {path}: {exc}"); return
        v_profile.set(path)
        speaker_samples.clear()
        values = []
        for voice in voices:
            # speakers.json names each sample; profiles before 3.11.1 used speaker_N.wav
            speaker_samples[voice['number']] = voice.get('sample') or f"speaker_{voice['number']}.wav"
            seconds = int(round(voice['seconds']))
            length = f"{seconds // 60}m{seconds % 60:02d}s" if seconds >= 60 else f"{seconds}s"
            f0 = f", {voice['median_f0']:.0f} Hz" if voice.get('median_f0') else ''
            values.append(f"{voice['number']}  ({length}{f0}{', minor' if voice.get('minor') else ''})")
        cb_speaker['values'] = values
        v_speaker.set('')
        log(console, "[*] Listen to each voice with > Play, then choose the one to keep. "
                     "The samples are for listening only: to clone, Separate the voice and curate that.")

    # console
    console = add_console(foot, 0)

    def _build_cmd(with_output=True):
        cmd = [sys.executable, os.path.join(SCRIPTS_DIR, 'extract_voices.py'),
               v_input.get()]
        if with_output:
            cmd.append(v_output.get())
        cmd += ['--keep',          v_keep.get(),
                '--silence',       v_silence.get(),
                '--threshold',     v_thr.get(),
                '--min-silence',   v_minsilence.get(),
                '--min-dur',       v_mindur.get(),
                '--dereverberate', v_deverb.get(),
                '--method',        v_method.get()]
        for option, var in (('--female-ref', v_female_ref), ('--male-ref', v_male_ref)):
            if var.get().strip():
                cmd += [option, var.get().strip()]
        cmd += ['--match-minimum', v_match_min.get().strip().replace(',', '.'),
                '--match-margin', v_match_margin.get().strip().replace(',', '.')]
        if v_debug.get():
            cmd.append('--debug')
        cmd += ['--device', v_vox_device.get()]
        # Shortening replaces the segment pipeline: the other split/keep options
        # do not apply to it, so it is passed on its own.
        if v_shorten.get().strip():
            cmd += ['--shorten-silences', v_shorten.get().strip().replace(',', '.')]
            if v_shorten_gap.get().strip():
                cmd += ['--shorten-min-gap',
                        v_shorten_gap.get().strip().replace(',', '.')]
        # A free semitone value wins over the preset; either one alone works.
        _pitch = v_vox_pitch.get().strip().replace(',', '.').lstrip('+')
        if _pitch:
            cmd += ['--pitch-shift', _pitch]
        elif v_vox_age.get() != 'none':
            cmd += ['--age', v_vox_age.get(), '--age-sex', v_vox_agesex.get()]
        if v_vox_tempo.get().strip() not in ('', '1.0', '1'):
            cmd += ['--tempo', v_vox_tempo.get().strip()]
        cmd += ['--mp3-bitrate', v_mp3_bitrate.get(), '--mp3-mode', v_mp3_mode.get()]
        if v_remove_music.get():
            cmd += ['--remove-music', '--demucs-model', v_demucs_model.get(),
                    '--demucs-shifts', v_demucs_shifts.get()]
        return cmd

    def lancer(btn, stop_btn=None):
        if not v_input.get() or not v_output.get():
            log(console, "[ERR] Source and output required."); return
        if v_speaker.get().strip():
            numbers = _speaker_numbers()
            if not numbers:
                log(console, "[ERR] Voice to keep: a number from Who speaks?, like 2 or 1,3."); return
            if v_female_ref.get().strip() or v_male_ref.get().strip():
                log(console, "[ERR] Choose either a voice from Who speaks? or solo references, not both."); return
            if v_method.get() in ('sepformer', 'pyannote'):
                log(console, "[ERR] A voice from Who speaks? is kept with ECAPA: set Method to f0 or ecapa."); return
            cmd = _build_cmd(with_output=True) + ['--speaker', numbers]
            if v_profile.get():
                cmd += ['--profile', v_profile.get()]
            run_cmd(cmd, console, btn, stop_btn)
            return
        if v_keep.get() == 'overlap' and v_method.get() != 'pyannote' and not v_split.get():
            log(console, "[ERR] Use pyannote for overlap intervals. SepFormer extracts sources; choose female/male or Split."); return
        cmd = _build_cmd(with_output=True)
        if v_split.get():
            cmd.append('--split-output')
        run_cmd(cmd, console, btn, stop_btn)

    def analyser(btn, stop_btn=None):
        if not v_input.get():
            log(console, "[ERR] Source required."); return
        if v_method.get() not in ('f0', 'ecapa'):
            log(console, "[INFO] Analyze previews F0/ECAPA. Use Separate to run SepFormer/Pyannote."); return
        cmd = _build_cmd(with_output=False) + ['--analyze']
        run_cmd(cmd, console, btn, stop_btn)

    def who_speaks(btn, stop_btn=None):
        if not v_input.get():
            log(console, "[ERR] Source required."); return
        cmd = [sys.executable, os.path.join(SCRIPTS_DIR, 'extract_voices.py'), v_input.get()]
        if v_output.get().strip():
            cmd.append(v_output.get().strip())      # the samples go next to the output
        cmd += ['--speakers', '--min-silence', v_minsilence.get(),
                '--dereverberate', v_deverb.get(), '--device', v_vox_device.get()]
        if v_remove_music.get():
            cmd += ['--remove-music', '--demucs-model', v_demucs_model.get(),
                    '--demucs-shifts', v_demucs_shifts.get()]
        run_cmd(cmd, console, btn, stop_btn, _on_speakers_line)

    btn_sep, stop_sep = make_btn(foot, ">  Separate", lancer,   17)
    btn_ana, stop_ana = make_btn(foot, "[?] Analyze", analyser, 1)
    btn_ana.config(bg='#7d5a2d')
    btn_who, stop_who = make_btn(foot, "[?] Who speaks?", who_speaks, 2)
    btn_who.config(bg='#5a2d7d')


# ── Tab: Pitch ──────────────────────────────────────────────────────────────

def tab_pitch(nb):
    """Pitch of the generated audio, vowel by vowel, timbre kept (PSOLA).
    Marks come from the prompt: {+2} / {0>-3} after a vowel, or [p:+2] after a
    word (all its vowels). Shift mode adds them to the voice's own intonation
    (meditation prompts); Target mode places each vowel at that height above or
    below the voice's median -- the melody extracted from a song in [Txt]."""
    f, foot = scrollable_tab(nb, "[Pit] Pitch")
    f.grid_columnconfigure(1, weight=1)

    v_clone  = tk.StringVar()
    v_txt    = tk.StringVar()
    v_output = tk.StringVar()
    v_mode   = tk.StringVar(value='shift (meditation)')
    v_shift  = tk.StringVar(value='0')
    v_contour= tk.BooleanVar(value=False)
    v_decl   = tk.StringVar(value='2')
    v_comp   = tk.StringVar(value='0.8')
    v_lang   = tk.StringVar(value='fr')
    v_mfa    = tk.StringVar(value='conda run -n mfa mfa')
    v_tg     = tk.StringVar()

    v_ref = tk.StringVar()
    v_same = tk.BooleanVar(value=False)
    v_silence = tk.BooleanVar(value=True)
    v_amount = tk.StringVar(value="100")
    v_ready = tk.StringVar()
    add_row(f, "Generated audio (.wav)", v_clone, 0, [("WAV","*.wav")], initialdir=DIR_OUTPUT)
    add_row(f, "Output (.wav)", v_output, 1, [("WAV","*.wav")], save=True,
            initialdir=DIR_OUTPUT, defaultextension=".wav")
    box = ttk.LabelFrame(f, text="Match prosody  |  F0, melodic range, endings, pauses and F1 / F2 / F3", padding=5)
    box.grid(row=2, column=0, columnspan=3, sticky="ew", padx=6, pady=4)
    add_row(box, "Real reference", v_ref, 0, [("Voice","*.wav *.flac")], initialdir=DIR_VOICES)
    opts = tk.Frame(box)
    opts.grid(row=1, column=0, columnspan=3, sticky='w')
    tk.Checkbutton(opts,text="Same words",variable=v_same).pack(side='left')
    tk.Checkbutton(opts,text="Adapt pauses",variable=v_silence).pack(side='left',padx=6)
    tk.Label(opts,text="Strength (%)").pack(side="left")
    ttk.Combobox(opts,textvariable=v_amount,state="readonly",values=["25","50","75","100"],
                 width=5).pack(side="left",padx=4)
    tk.Label(box, text="Use Same words only for the same sentence. Blank output creates a new _prosody.wav.",
             anchor="w",wraplength=630).grid(row=2,column=0,columnspan=3,sticky="w",padx=5)
    players = tk.Frame(box)
    players.grid(row=3, column=0, columnspan=3, sticky='w', padx=4)

    def open_pair():
        from pathlib import Path
        lab = globals().get('_voice_lab')
        model = lab.current() if lab else ""
        start = Path(SCRIPTS_DIR).parent / "Voice_Lab" / "Runs"
        if model:
            run = Path(model).parent
            start = max((d for d in run.glob("references_*") if (d/"R_1.wav").is_file()),
                        key=lambda d: d.stat().st_mtime, default=run)
        active = getattr(lab, "listen_folder", None)
        if active and (not model or Path(active).parent == Path(model).parent) and (Path(active)/"R_1.wav").is_file():
            start = Path(active)
        path = filedialog.askopenfilename(title="Open A, B, C or D from Compare references",
                                          initialdir=str(start) if start.is_dir() else DIR_OUTPUT,
                                          filetypes=[("Voice Lab takes", "*.wav")])
        if not path:
            return
        take = Path(path)
        m = re.fullmatch(r"[ABCD]_(?:raw_)?([0-9]+)\.wav", take.name)
        if not m:
            return log(console, "[!] Choose a Voice Lab take such as A_2.wav or B_2.wav.")
        real = take.with_name("R_"+m.group(1)+".wav")
        if not real.is_file():
            return log(console, f"[!] Missing recording next to this take: {real.name}")
        v_clone.set(str(take))
        v_ref.set(str(real))
        v_same.set(True)
        v_output.set("")
        log(console, f"[Prosody] Loaded {take.name} and {real.name}. Click Match prosody.")
    ttk.Button(players,text="Open Voice Lab pair...",command=open_pair).pack(side="left",padx=2)

    def audition(var):
        path = var.get().strip()
        if os.path.isfile(path):
            play_file(path)
        else:
            log(console,"[!] No audio file available yet.")
    for label, var in (("Reference",v_ref),("Before",v_clone),("After",v_ready)):
        ttk.Button(players,text=label,command=lambda v=var:audition(v)).pack(side="left",padx=2)
    revision = [0]
    def clear_ready(*_):
        revision[0] += 1
        v_ready.set("")
    for var in (v_clone,v_ref,v_same,v_silence,v_amount,v_output):
        var.trace_add("write",clear_ready)
    def match_now(btn, stop_btn=None):
        src, ref = v_clone.get().strip(), v_ref.get().strip()
        if not (os.path.isfile(src) and os.path.isfile(ref)):
            return log(console, "[ERR] Choose the generated WAV and a real reference.")
        if os.path.samefile(src,ref):
            return log(console, "[ERR] Use two different recordings.")
        cmd = [sys.executable, os.path.join(SCRIPTS_DIR,'prosody_match.py'), src, ref,
               '--strength',str(float(v_amount.get())/100.)]
        if v_output.get().strip():
            cmd += ['--output',v_output.get().strip()]
        if v_same.get():
            cmd.append('--same-words')
        if not v_silence.get():
            cmd.append('--keep-pauses')
        v_ready.set("")
        job = revision[0]
        def matched(line):
            if line.startswith("PROSODY_READY: ") and job == revision[0]:
                v_ready.set(line.split(": ",1)[1].strip())
        run_cmd(cmd, console, btn, stop_btn, line_callback=matched)
    make_btn(box, ">  Match prosody", match_now, 4)
    manual = ttk.LabelFrame(f, text="Manual pitch  |  Apply pitch uses these settings only", padding=4)
    manual.grid(row=3, column=0, columnspan=3, sticky="ew", padx=6, pady=4)
    f = manual
    add_row(f, "Annotated prompt (.txt)", v_txt, 1, [("Text","*.txt"),("All","*.*")], initialdir=DIR_PROMPTS)

    tk.Label(f, text="Marks", anchor='w', width=20).grid(row=3, column=0, sticky='w', padx=6, pady=3)
    ttk.Combobox(f, textvariable=v_mode, width=28, state='readonly',
        values=['shift (meditation)', 'target (melody of a song)']).grid(row=3, column=1, sticky='w', padx=4)

    tk.Label(f, text="Global shift (st)", anchor='w', width=20).grid(row=4, column=0, sticky='w', padx=6, pady=3)
    tk.Entry(f, textvariable=v_shift, width=8).grid(row=4, column=1, sticky='w', padx=4)

    tk.Label(f, text="Calm contour", anchor='w', width=20).grid(row=5, column=0, sticky='w', padx=6, pady=3)
    fc = tk.Frame(f); fc.grid(row=5, column=1, sticky='w', padx=4)
    tk.Checkbutton(fc, text="on", variable=v_contour).pack(side='left')
    tk.Label(fc, text="  fall (st)").pack(side='left'); tk.Entry(fc, textvariable=v_decl, width=5).pack(side='left')
    tk.Label(fc, text="  range x").pack(side='left'); tk.Entry(fc, textvariable=v_comp, width=5).pack(side='left')

    tk.Label(f, text="Language", anchor='w', width=20).grid(row=6, column=0, sticky='w', padx=6, pady=3)
    # XTTS v2 languages; vowel marks need vowel letters (not ja, zh, ko, ar, hi)
    ttk.Combobox(f, textvariable=v_lang, width=8, state='readonly',
        values=['fr','en','es','de','it','pt','pl','tr','ru','nl','cs','ar','zh','hu','ko','ja','hi']
    ).grid(row=6, column=1, sticky='w', padx=4)

    tk.Label(f, text="MFA command", anchor='w', width=20).grid(row=7, column=0, sticky='w', padx=6, pady=3)
    tk.Entry(f, textvariable=v_mfa, width=30).grid(row=7, column=1, sticky='w', padx=4)
    add_row(f, "TextGrid (optional)", v_tg, 8, [("TextGrid","*.TextGrid")])
    tk.Label(f, text="A TextGrid already aligned skips MFA: faster when trying other values.",
             fg='#666').grid(row=9, column=1, sticky='w', padx=4)

    console = add_console(foot, 0)

    def lancer(btn, stop_btn=None):
        if not v_clone.get() or not v_output.get():
            log(console, "[ERR] Generated audio and output required."); return
        cmd = [sys.executable, os.path.join(SCRIPTS_DIR, 'vowel_pitch.py'),
               v_clone.get(), v_output.get(), '--lang', v_lang.get()]
        if v_txt.get():
            cmd += ['--script', v_txt.get()]
            cmd += ['--textgrid', v_tg.get()] if v_tg.get() else ['--mfa', v_mfa.get()]
            if v_mode.get().startswith('target'):
                cmd.append('--target')
        if v_contour.get():
            cmd += ['--contour', '--declination', v_decl.get(), '--compress', v_comp.get()]
        try:
            if float(v_shift.get() or 0) != 0:
                cmd += ['--global-shift', v_shift.get()]
        except ValueError:
            log(console, "[ERR] Global shift must be a number."); return
        if not (v_txt.get() or v_contour.get() or '--global-shift' in cmd):
            log(console, "[ERR] Nothing to do: give an annotated prompt, the calm contour or a global shift."); return
        run_cmd(cmd, console, btn, stop_btn)

    make_btn(foot, ">  Apply pitch", lancer, 1)


# ── Tab: Video to MP3 ───────────────────────────────────────────────────────

def tab_convert(nb):
    f, foot = scrollable_tab(nb, "[Vid] Video->MP3")
    f.grid_columnconfigure(1, weight=1)

    v_input  = tk.StringVar()
    v_output = tk.StringVar()

    add_row(f, "Video source",  v_input,  0,
            [("Video","*.mp4 *.mkv *.avi *.mov *.flv *.webm *.wmv"),("All","*.*")])
    add_row(f, "Output (mp3/wav/flac/ogg)", v_output, 1,
            [("MP3","*.mp3"),("WAV","*.wav"),("FLAC","*.flac"),("OGG","*.ogg"),("All","*.*")],
            save=True, initialdir=DIR_OUTPUT)

    # ── Audio options ─────────────────────────────────────────────────────
    v_vid_mp3_bitrate = tk.StringVar(value='192')
    v_vid_mp3_mode    = tk.StringVar(value='cbr')
    v_vid_channels    = tk.StringVar(value='stereo')
    v_vid_samplerate  = tk.StringVar(value='44100')
    v_vid_tempo       = tk.StringVar(value='1.0')

    # Row 2: MP3 bitrate
    tk.Label(f, text="MP3 bitrate (kbps)", anchor='w', width=20).grid(row=2, column=0, sticky='w', padx=6, pady=3)
    frm_vid_mp3 = tk.Frame(f)
    frm_vid_mp3.grid(row=2, column=1, sticky='w', padx=4)
    ttk.Combobox(frm_vid_mp3, textvariable=v_vid_mp3_bitrate, width=6, state='readonly',
        values=['128','160','192','256','320']).pack(side='left')
    ttk.Combobox(frm_vid_mp3, textvariable=v_vid_mp3_mode, width=5, state='readonly',
        values=['cbr','vbr']).pack(side='left', padx=6)
    tk.Label(frm_vid_mp3, text="(only used if output is .mp3)", fg='grey').pack(side='left')

    # Row 3: Channels + Sample rate + XTTS preset
    tk.Label(f, text="Channels", anchor='w', width=20).grid(row=3, column=0, sticky='w', padx=6, pady=3)
    frm_vid_audio = tk.Frame(f)
    frm_vid_audio.grid(row=3, column=1, sticky='w', padx=4)
    ttk.Combobox(frm_vid_audio, textvariable=v_vid_channels, width=8, state='readonly',
        values=['stereo','mono']).pack(side='left')
    tk.Label(frm_vid_audio, text="Sample rate (Hz)").pack(side='left', padx=(12,4))
    ttk.Combobox(frm_vid_audio, textvariable=v_vid_samplerate, width=8, state='readonly',
        values=['16000','22050','44100','48000']).pack(side='left')

    def _xtts_preset():
        # Force WAV output path extension
        p = v_output.get()
        if p:
            base = os.path.splitext(p)[0]
            v_output.set(base + '.wav')
        v_vid_channels.set('mono')
        v_vid_samplerate.set('22050')

    tk.Button(frm_vid_audio, text="XTTS preset", bg='#1a6b9e', fg='white',
              command=_xtts_preset).pack(side='left', padx=10)

    # Row 4: Tempo (pitch preserved) on its own line
    tk.Label(f, text="Tempo ×", anchor='w', width=20).grid(row=4, column=0, sticky='w', padx=6, pady=3)
    frm_vid_tempo = tk.Frame(f)
    frm_vid_tempo.grid(row=4, column=1, sticky='w', padx=4)
    ttk.Combobox(frm_vid_tempo, textvariable=v_vid_tempo, width=6,
        values=['0.70','0.80','0.85','0.90','1.0','1.10','1.25','1.5']).pack(side='left')
    tk.Label(frm_vid_tempo, text="(pitch preserved - slower < 1.0 < faster)", fg='grey').pack(side='left', padx=(6,0))

    console = add_console(foot, 0)

    def lancer(btn, stop_btn=None):
        if not v_input.get() or not v_output.get():
            log(console, "[ERR] Source and output required."); return
        if not os.path.splitext(v_output.get().strip())[1]:
            # ffmpeg cannot choose a format for a name without extension.
            v_output.set(v_output.get().strip() + '.mp3')
            log(console, f"[*] Output without extension: {os.path.basename(v_output.get())}")
        ext = os.path.splitext(v_output.get())[1].lower()
        ch  = '1' if v_vid_channels.get() == 'mono' else '2'
        sr  = v_vid_samplerate.get()

        base_args = ['ffmpeg', '-y', '-i', v_input.get(), '-vn',
                     '-ac', ch, '-ar', sr]

        # Tempo (time-stretch) preserving pitch/timbre, via ffmpeg atempo.
        # atempo is valid for 0.5–2.0, so chain factors for anything outside.
        try:
            tempo = float(v_vid_tempo.get())
        except ValueError:
            tempo = 1.0
        if abs(tempo - 1.0) > 1e-3 and tempo > 0:
            t, parts = tempo, []
            while t < 0.5:
                parts.append(0.5); t /= 0.5
            while t > 2.0:
                parts.append(2.0); t /= 2.0
            parts.append(t)
            chain = ','.join(f'atempo={p:.4f}' for p in parts)
            base_args += ['-filter:a', chain]
            log(console, f"[*] Tempo ×{tempo} (pitch preserved): {chain}")

        if ext == '.mp3':
            br = v_vid_mp3_bitrate.get()
            if v_vid_mp3_mode.get() == 'vbr':
                vbr_map = {'128':'6','160':'5','192':'4','256':'2','320':'0'}
                cmd = base_args + ['-codec:a', 'libmp3lame', '-q:a',
                                   vbr_map.get(br,'4'), v_output.get()]
            else:
                cmd = base_args + ['-codec:a', 'libmp3lame', '-b:a',
                                   f'{br}k', v_output.get()]
        elif ext == '.flac':
            cmd = base_args + ['-codec:a', 'flac', v_output.get()]
        elif ext == '.ogg':
            cmd = base_args + ['-codec:a', 'libvorbis', v_output.get()]
        else:  # .wav
            cmd = base_args + ['-sample_fmt', 's16', v_output.get()]
        run_cmd(cmd, console, btn, stop_btn)

    make_btn(foot, ">  Convert", lancer, 1)



# ── Tab: Validator ──────────────────────────────────────────────────────────

def tab_validator(nb):
    f, foot = scrollable_tab(nb, "[Val] Validator")

    v_val_voices  = tk.StringVar()
    v_val_lang    = tk.StringVar(value=DEFAULT_LANG)
    v_val_param   = tk.StringVar(value='seed')
    v_val_values  = tk.StringVar(value='0 7 13 42 100 200')
    v_val_text    = tk.StringVar(value="")
    v_val_output  = tk.StringVar()
    v_val_xtts    = tk.StringVar()   # {} block from voice_analyser
    v_val_audio   = tk.StringVar()   # [] block from voice_analyser

    row = 0
    # Voice refs
    tk.Label(f, text="Voice ref(s)", anchor='w', width=18).grid(row=row, column=0, sticky='w', padx=6, pady=3)
    frm_v = tk.Frame(f); frm_v.grid(row=row, column=1, sticky='ew', padx=4)
    f.grid_columnconfigure(1, weight=1)
    frm_v.grid_columnconfigure(0, weight=1)
    tk.Entry(frm_v, textvariable=v_val_voices).grid(row=0, column=0, sticky='ew')
    def browse_val_voices():
        files = filedialog.askopenfilenames(
            filetypes=[("Audio","*.wav *.mp3 *.flac *.ogg"),("All","*.*")],
            initialdir=DIR_VOICES)
        if files:
            existing = v_val_voices.get().strip()
            new_files = " ; ".join(files)
            v_val_voices.set((existing + " ; " + new_files).strip() if existing else new_files)
    tk.Button(frm_v, text="Browse", width=8, command=browse_val_voices).grid(row=0, column=1, padx=2)

    row += 1
    tk.Label(f, text="Language", anchor='w', width=18).grid(row=row, column=0, sticky='w', padx=6, pady=3)
    frm_lang = tk.Frame(f)
    frm_lang.grid(row=row, column=1, sticky='w', padx=4)
    ttk.Combobox(frm_lang, textvariable=v_val_lang, values=LANGS, width=8, state='readonly').pack(side='left')
    _bind_default_text(v_val_lang, v_val_text)

    v_fill_mode = tk.StringVar(value='default')
    tk.Radiobutton(frm_lang, text="Default", variable=v_fill_mode, value='default').pack(side='left', padx=(10,2))
    tk.Radiobutton(frm_lang, text="Raw",     variable=v_fill_mode, value='raw').pack(side='left', padx=2)

    def _fill_blocks():
        lang = v_val_lang.get()
        mode = v_fill_mode.get()
        if mode == 'default':
            # Generator defaults
            xtts_str  = "{1, 0, 0, 0, 100, 250, 0.65, 50, 0.85, 5.0, 1.0, 30, 4, 0}"
            audio_str = f"[1, {lang}, 0.9, 3, -2, 3, -4, 90, 8000, 0.5, 0.4, 0.3, 0, 0, 0, 0]"
        else:  # raw - native XTTS defaults, no audio processing
            xtts_str  = "{1, 0, 0, 0, 0, 0, 0.75, 50, 0.85, 10.0, 1.0, 30, 4, 0}"
            audio_str = f"[1, {lang}, 1.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]"
        v_val_xtts.set(xtts_str)
        v_val_audio.set(audio_str)

    tk.Button(frm_lang, text="Fill", width=5, command=_fill_blocks).pack(side='left', padx=6)

    row += 1
    tk.Label(f, text="XTTS params {}", anchor='w', width=18).grid(row=row, column=0, sticky='w', padx=6, pady=3)
    tk.Label(f, text="{N, seed, trim_start, trim_end, fade_in, fade_out, temp, top_k, top_p, rep_pen, len_pen, gpt_cond_len, gpt_cond_chunk_len, sound_norm_refs, num_beams, do_sample, max_ref_len}",
             fg='gray', font=('Arial',8)).grid(row=row, column=1, sticky='w', padx=4)
    row += 1
    tk.Entry(f, textvariable=v_val_xtts).grid(row=row, column=1, sticky='ew', padx=4)

    row += 1
    tk.Label(f, text="Audio params []", anchor='w', width=18).grid(row=row, column=0, sticky='w', padx=6, pady=3)
    tk.Label(f, text="[N, LANG, speed, vol, eq_low, eq_mid, eq_high, hp, lp, NR, comp, de-ess, reverb, noise_gate, pan, limiter]",
             fg='gray', font=('Arial',8)).grid(row=row, column=1, sticky='w', padx=4)
    row += 1
    tk.Entry(f, textvariable=v_val_audio).grid(row=row, column=1, sticky='ew', padx=4)

    ALL_PARAMS = ['speaker_ref_len', 'ref_trim_db', 'typical_p', 'gpt_cond_chunk_len', 'sound_norm_refs', 'num_beams', 'do_sample',
                  'max_ref_len', 'trim_start', 'trim_end', 'fade_in', 'fade_out', 'limiter', 'seed','temp','top_k','top_p','rep_pen','len_pen','gpt_cond_len',
                  'speed','vol','eq_low','eq_mid','eq_high','hp','lp','NR','comp','de-ess','reverb','noise_gate','pan']

    row += 1
    tk.Label(f, text="Parameters", anchor='w', width=18).grid(row=row, column=0, sticky='nw', padx=6, pady=3)
    tk.Label(f, text="XTTS: seed temp top_k top_p rep_pen len_pen  |  Audio: speed vol eq_low eq_mid eq_high hp lp NR comp de-ess reverb noise_gate pan",
             fg='gray', font=('Arial',8)).grid(row=row, column=1, sticky='w', padx=4)

    # Dynamic param rows frame
    params_frame = tk.Frame(f)
    params_frame.grid(row=row, column=1, sticky='ew', padx=4, pady=(18,0))
    params_frame.grid_columnconfigure(1, weight=1)
    param_rows = []  # list of (StringVar_param, StringVar_values, Frame)

    lbl_total = tk.Label(f, text="Total: 1 combination", fg='gray', font=('Arial',8))

    VAL_DEFAULTS = {
        'speaker_ref_len': 0, 'ref_trim_db': 0,
        'typical_p': 1.,
        'gpt_cond_chunk_len': 4, 'sound_norm_refs': 0, 'num_beams': 1,
        'do_sample': 1, 'max_ref_len': 30, 'trim_start': 0, 'trim_end': 0,
        'fade_in': 100, 'fade_out': 250, 'limiter': 1,
        'seed': 42, 'temp': 0.72, 'top_k': 50, 'top_p': 0.85,
        'rep_pen': 5.0, 'len_pen': 1.0, 'gpt_cond_len': 30,
        'speed': 1.0, 'vol': 0, 'eq_low': 0, 'eq_mid': 0, 'eq_high': 0,
        'hp': 0, 'lp': 0, 'NR': 0, 'comp': 0, 'de-ess': 0,
        'reverb': 0, 'noise_gate': 0, 'pan': 0,
    }

    def _parse_blocks():
        import re as _re
        params = VAL_DEFAULTS.copy()
        xtts = v_val_xtts.get().strip()
        audio = v_val_audio.get().strip()
        if xtts:
            try:
                params.update(parse_block(xtts))
            except Exception: pass
        if audio:
            try:
                all_nums = [float(x) for x in _re.findall(r'[-+]?\d+(?:\.\d+)?', audio)]
                numeric_vals = all_nums[1:]  # skip N
                keys = ['speed','vol','eq_low','eq_mid','eq_high',
                        'hp','lp','NR','comp','de-ess','reverb','noise_gate','pan']
                for i, k in enumerate(keys):
                    if i < len(numeric_vals): params[k] = numeric_vals[i]
            except Exception: pass
        return params

    def _update_total():
        total = 1
        for vp, vv, _ in param_rows:
            vals = vv.get().split()   # numeric values, not paths
            if vals:
                total *= len(vals)
        lbl_total.config(text=f"Total: {total} combination{'s' if total>1 else ''}")

    def _refresh_comboboxes():
        """Update each combobox to exclude params used in other rows."""
        for entry in param_rows:
            vp, vv, row_f = entry
            current = vp.get()
            used_elsewhere = [r[0].get() for r in param_rows if r is not entry]
            available = [p for p in ALL_PARAMS if p not in used_elsewhere]
            # Find the combobox widget in this row
            for child in row_f.winfo_children():
                if isinstance(child, ttk.Combobox):
                    child['values'] = available
                    break

    def _add_param_row(param=None, values_str=None):
        # Pick first unused param if none specified
        if param is None:
            used = [r[0].get() for r in param_rows]
            available = [p for p in ALL_PARAMS if p not in used]
            param = available[0] if available else ALL_PARAMS[0]

        vp = tk.StringVar(value=param)
        vv = tk.StringVar(value=values_str or '')

        row_f = tk.Frame(params_frame)
        row_f.pack(fill='x', pady=1, before=btn_add_p)
        row_f.grid_columnconfigure(1, weight=1)

        cb = ttk.Combobox(row_f, textvariable=vp, values=ALL_PARAMS, width=12, state='readonly')
        cb.pack(side='left', padx=2)

        entry = tk.Entry(row_f, textvariable=vv, width=30)
        entry.pack(side='left', fill='x', expand=True, padx=4)
        vv.trace_add('write', lambda *a: _update_total())

        entry_tuple = (vp, vv, row_f)

        def _on_select(event=None, _vp=vp, _vv=vv):
            p = _vp.get()
            params = _parse_blocks()
            val = params.get(p, VAL_DEFAULTS.get(p, 0))
            val_str = str(int(val)) if isinstance(val, float) and val == int(val) else str(val)
            _vv.set(val_str)
            _update_total()
            _refresh_comboboxes()

        cb.bind('<<ComboboxSelected>>', _on_select)

        def remove(e=entry_tuple):
            e[2].destroy()
            param_rows.remove(e)
            _update_total()
            _refresh_comboboxes()

        tk.Button(row_f, text="X", width=2, fg='red', command=remove).pack(side='left', padx=1)
        param_rows.append(entry_tuple)
        _update_total()
        _refresh_comboboxes()

    btn_add_p = tk.Button(params_frame, text="+ Add parameter", command=lambda: _add_param_row(),
                          bg='#2d6a2d', fg='white')
    btn_add_p.pack(anchor='w', pady=2)

    _add_param_row(param='seed')

    lbl_total.grid(row=row, column=2, sticky='w', padx=4)

    row += 1
    tk.Label(f, text="Text", anchor='w', width=18).grid(row=row, column=0, sticky='w', padx=6, pady=3)
    tk.Entry(f, textvariable=v_val_text).grid(row=row, column=1, sticky='ew', padx=4)

    row += 1
    tk.Label(f, text="Output (wav)", anchor='w', width=18).grid(row=row, column=0, sticky='w', padx=6, pady=3)
    frm_o = tk.Frame(f); frm_o.grid(row=row, column=1, sticky='ew', padx=4)
    frm_o.grid_columnconfigure(0, weight=1)
    tk.Entry(frm_o, textvariable=v_val_output).grid(row=0, column=0, sticky='ew')
    tk.Button(frm_o, text="Browse", width=8,
        command=lambda: browse_file(v_val_output, [("WAV","*.wav")], save=True, initialdir=DIR_OUTPUT)
    ).grid(row=0, column=1, padx=2)

    row += 1
    v_val_blind = tk.BooleanVar(value=False)
    v_val_priority = tk.StringVar(value='accent')
    options = tk.Frame(f)
    options.grid(row=row, column=0, columnspan=3, sticky='w', padx=6)
    tk.Checkbutton(options, text='Blind listening (random order)', variable=v_val_blind).pack(side='left')
    tk.Label(options, text='Rank by').pack(side='left', padx=(12, 2))
    ttk.Combobox(options, textvariable=v_val_priority,
                 values=['accent', 'identity', 'balanced'], width=9,
                 state='readonly').pack(side='left')
    row += 1
    console = add_console(foot, 0)

    def lancer(btn, stop_btn=None):
        refs = split_paths(v_val_voices.get())
        if not refs:
            log(console, "[ERR] At least one voice reference required."); return
        output = v_val_output.get().strip()

        # Collect param rows — rows with empty values generate a single base variation
        valid_rows = [(vp.get(), vv.get().strip()) for vp, vv, _ in param_rows if vv.get().strip()]
        if not valid_rows:
            # No values specified — generate a single variation with base params
            valid_rows = [(param_rows[0][0].get(), '_base')] if param_rows else []
            if not valid_rows:
                log(console, "[ERR] At least one parameter row required."); return

        if not output:
            params_str = '_'.join(p for p, v in valid_rows)
            output = os.path.join(DIR_OUTPUT, f"validation_{params_str}.wav")
            v_val_output.set(output)

        HANDOFF['val_xtts'] = ''
        HANDOFF['val_refs'] = []
        cmd = [sys.executable, os.path.join(SCRIPTS_DIR, 'voice_validator.py')]
        cmd += ['--prioritise', v_val_priority.get()]
        if v_val_blind.get():
            cmd += ['--blind']
        cmd += refs
        cmd += [v_val_lang.get()]
        # Pass each param row as --param name --values v1 v2 v3
        for param_name, values_str in valid_rows:
            cmd += ['--param', param_name, '--values'] + values_str.split()
        cmd += ['--text', v_val_text.get()]
        cmd += ['--output', output]
        if v_val_xtts.get().strip():
            cmd += ['--xtts-block', v_val_xtts.get().strip()]
        if v_val_audio.get().strip():
            cmd += ['--audio-block', v_val_audio.get().strip()]

        def _val_on_line(txt):
            # Capture the winning {} block printed after "Paste into the comparator"
            s = txt.strip()
            if s.startswith('{1,') or s.startswith('{1 '):
                HANDOFF['val_xtts'] = s
            if s.startswith('XTTS_REFS_JSON: '):
                HANDOFF['val_refs'] = json.loads(s.split(': ', 1)[1])
        run_cmd(cmd, console, btn, stop_btn, line_callback=_val_on_line)

    make_btn(foot, ">  Generate", lancer, row + 1)

    # Register as a target (Analyser -> Validator) and add hand-off to Comparator
    TARGETS['val_xtts']  = v_val_xtts
    TARGETS['val_audio'] = v_val_audio
    frm_vho = tk.Frame(f)
    frm_vho.grid(row=row + 2, column=0, columnspan=3, sticky='w', padx=6, pady=(0, 4))
    tk.Label(frm_vho, text="Send winning {} ->", fg="gray", font=("Arial", 8)).pack(side='left', padx=(0, 4))
    def _val_to_cmp():
        block = HANDOFF.get('val_xtts') or v_val_xtts.get().strip()
        ok = _handoff_set('cmp_xtts', block)
        refs = HANDOFF.get('val_refs') or split_paths(v_val_voices.get())
        if refs:
            _handoff_set('cmp_reference', refs[0])
            _handoff_set('cmp_clone_refs', ' ; '.join(refs))
        log(console, "[->] Sent winning {} to Comparator" if ok else "[!] Run a sweep first.")
    tk.Button(frm_vho, text="-> Comparator", command=_val_to_cmp).pack(side='left', padx=2)


# ── Tab: Optimiser ────────────────────────────────────────────────────────────

def tab_optimize(nb):
    f, foot = scrollable_tab(nb, "[Opt] Optimiser")
    f.grid_columnconfigure(1, weight=1)

    v_opt_voices = tk.StringVar()
    v_opt_lang   = tk.StringVar(value=DEFAULT_LANG)
    v_opt_xtts   = tk.StringVar()
    v_opt_text   = tk.StringVar(value="")
    v_opt_seeds  = tk.StringVar(value='0 42 100 200')
    v_opt_budget = tk.StringVar(value='60')
    v_opt_wacc   = tk.StringVar(value='0.6')
    v_opt_wid    = tk.StringVar(value='0.4')
    v_opt_maxref = tk.StringVar(value='30')
    v_opt_model  = tk.StringVar(value='small')
    v_opt_cond = tk.StringVar(value='34')
    v_opt_probes = tk.StringVar(value='2')
    v_opt_gcl = tk.StringVar(value='20 30')
    v_opt_chunks = tk.StringVar(value='4 6 8 10')
    v_opt_mrls = tk.StringVar(value='')
    v_opt_obj = tk.StringVar(value='identity')
    v_opt_method = tk.StringVar(value='rsm')
    v_opt_beams = tk.BooleanVar(value=False)

    TARGETS['opt_xtts'] = v_opt_xtts   # Analyser -> Optimiser hand-off
    TARGETS['opt_voices'] = v_opt_voices   # Curation -> Optimiser hand-off

    add_row(f, "Voice ref(s)", v_opt_voices, 0,
            [("Audio", "*.wav *.mp3 *.flac *.ogg"), ("All", "*.*")],
            multi=True, initialdir=DIR_VOICES)

    tk.Label(f, text="Language", anchor='w', width=20).grid(row=1, column=0, sticky='w', padx=6, pady=3)
    ttk.Combobox(f, textvariable=v_opt_lang, values=LANGS, width=8, state='readonly').grid(row=1, column=1, sticky='w', padx=4)
    _bind_default_text(v_opt_lang, v_opt_text)

    tk.Label(f, text="XTTS params {}", anchor='w', width=20).grid(row=2, column=0, sticky='w', padx=6, pady=3)
    tk.Entry(f, textvariable=v_opt_xtts).grid(row=2, column=1, sticky='ew', padx=4)

    tk.Label(f, text="Test text", anchor='w', width=20).grid(row=3, column=0, sticky='w', padx=6, pady=3)
    tk.Entry(f, textvariable=v_opt_text).grid(row=3, column=1, sticky='ew', padx=4)

    tk.Label(f, text="Seeds to screen", anchor='w', width=20).grid(row=4, column=0, sticky='w', padx=6, pady=3)
    tk.Entry(f, textvariable=v_opt_seeds).grid(row=4, column=1, sticky='ew', padx=4)

    frm_n = tk.Frame(f); frm_n.grid(row=5, column=0, columnspan=3, sticky='w', padx=6, pady=3)
    for lbl, var, w in [("Budget", v_opt_budget, 5), ("w_accent", v_opt_wacc, 5),
                        ("w_identity", v_opt_wid, 5), ("max_ref_len", v_opt_maxref, 5)]:
        tk.Label(frm_n, text=lbl).pack(side='left', padx=(6, 2))
        tk.Entry(frm_n, textvariable=var, width=w).pack(side='left')
    tk.Label(frm_n, text="whisper").pack(side='left', padx=(10, 2))
    ttk.Combobox(frm_n, textvariable=v_opt_model, values=['tiny', 'base', 'small', 'medium'],
                 width=8, state='readonly').pack(side='left')

    try:
        import torch as _t_opt
        _opt_dev = "cuda" if _t_opt.cuda.is_available() else "cpu"
    except Exception:
        _opt_dev = "cpu"
    v_opt_device = tk.StringVar(value=_opt_dev)
    tk.Label(f, text="Device", anchor='w', width=20).grid(row=6, column=0, sticky='w', padx=6, pady=3)
    ttk.Combobox(f, textvariable=v_opt_device, values=['cpu', 'cuda'], width=8, state='readonly').grid(row=6, column=1, sticky='w', padx=4)

    for row, label, var in (
            (7, 'Conditioning budget', v_opt_cond),
            (8, 'Sentences per candidate', v_opt_probes),
            (9, 'GPT lengths (seconds)', v_opt_gcl),
            (10, 'Chunk lengths (seconds)', v_opt_chunks),
            (11, 'Reference lengths to test', v_opt_mrls)):
        tk.Label(f, text=label, anchor='w').grid(row=row, column=0, sticky='w', padx=6)
        tk.Entry(f, textvariable=var).grid(row=row, column=1, sticky='ew', padx=4)
    advanced = tk.Frame(f)
    advanced.grid(row=12, column=0, columnspan=3, sticky='w', padx=6, pady=4)
    tk.Label(advanced, text='Objective').pack(side='left')
    ttk.Combobox(advanced, textvariable=v_opt_obj, values=['identity', 'timbre', 'both'],
                 width=9, state='readonly').pack(side='left', padx=4)
    tk.Label(advanced, text='Method').pack(side='left')
    ttk.Combobox(advanced, textvariable=v_opt_method, values=['rsm', 'coord'],
                 width=7, state='readonly').pack(side='left', padx=4)
    tk.Checkbutton(advanced, text='Test beam/greedy (RSM)', variable=v_opt_beams).pack(side='left')
    v_opt_advanced_conditioning = tk.BooleanVar(value=False)
    v_opt_joint_sampling = tk.BooleanVar(value=False)
    tk.Checkbutton(advanced, text='Speaker cap / ref trim',
                   variable=v_opt_advanced_conditioning).pack(side='left')
    tk.Checkbutton(advanced, text='Joint sampling (12)',
                   variable=v_opt_joint_sampling).pack(side='left')
    tk.Label(f, text='Budget = sampling only; conditioning and validation add generations. '
                    'Leave reference lengths empty to keep max_ref_len. Scores help shortlist; listen to the finalists.',
             wraplength=600, justify='left', fg='gray').grid(
                 row=14, column=0, columnspan=3, sticky='w', padx=6)
    console = add_console(foot, 0)

    def lancer(btn, stop_btn=None):
        refs = split_paths(v_opt_voices.get())
        if not refs:
            log(console, "[ERR] At least one voice reference required."); return
        if not v_opt_xtts.get().strip():
            log(console, "[ERR] XTTS {} block required (send it from the Analyser)."); return
        cmd = [sys.executable, os.path.join(SCRIPTS_DIR, 'xtts_optimize.py')]
        cmd += refs
        cmd += [v_opt_lang.get()]
        cmd += ['--xtts-block', v_opt_xtts.get().strip()]
        cmd += ['--text', v_opt_text.get()]
        if v_opt_seeds.get().strip():
            cmd += ['--seeds', v_opt_seeds.get().strip()]
        HANDOFF['opt_xtts'] = ''
        HANDOFF['opt_refs'] = []
        cmd += ['--budget', v_opt_budget.get().strip() or '60']
        cmd += ['--cond-budget', v_opt_cond.get().strip() or '34']
        cmd += ['--probe-texts', v_opt_probes.get().strip() or '2']
        cmd += ['--gpt-cond-lens', v_opt_gcl.get().strip() or '20 30']
        cmd += ['--gpt-chunks', v_opt_chunks.get().strip() or '4 6 8 10']
        cmd += ['--objective', v_opt_obj.get(), '--method', v_opt_method.get()]
        if v_opt_mrls.get().strip():
            cmd += ['--max-ref-lens', v_opt_mrls.get().strip()]
        if v_opt_beams.get():
            cmd += ['--probe-beams']
        if v_opt_advanced_conditioning.get():
            cmd += ['--advanced-conditioning']
        if v_opt_joint_sampling.get():
            cmd += ['--joint-sampling', '12']
        cmd += ['--w-accent', v_opt_wacc.get().strip() or '0.6']
        cmd += ['--w-identity', v_opt_wid.get().strip() or '0.4']
        cmd += ['--max-ref-len', v_opt_maxref.get().strip() or '30']
        cmd += ['--whisper-model', v_opt_model.get()]
        cmd += ['--device', v_opt_device.get()]

        def _opt_on_line(txt):
            s = txt.strip()
            if s.startswith('{1,') or s.startswith('{1 '):
                HANDOFF['opt_xtts'] = s
            if s.startswith('XTTS_REFS_JSON: '):
                HANDOFF['opt_refs'] = json.loads(s.split(': ', 1)[1])
        run_cmd(cmd, console, btn, stop_btn, line_callback=_opt_on_line)

    make_btn(foot, ">  Optimise", lancer, 1)

    frm_oho = tk.Frame(f)
    frm_oho.grid(row=13, column=0, columnspan=3, sticky='w', padx=6, pady=(0, 4))
    tk.Label(frm_oho, text="Send winning {} ->", fg="gray", font=("Arial", 8)).pack(side='left', padx=(0, 4))
    def _opt_to_cmp():
        block = HANDOFF.get('opt_xtts') or v_opt_xtts.get().strip()
        ok = _handoff_set('cmp_xtts', block)
        refs = split_paths(v_opt_voices.get())
        if refs:
            _handoff_set('cmp_reference', refs[0])
            _handoff_set('cmp_clone_refs', ' ; '.join(HANDOFF.get('opt_refs') or refs))
        log(console, "[->] Sent winning {} to Comparator" if ok else "[!] Run the optimiser first.")
    tk.Button(frm_oho, text="-> Comparator", command=_opt_to_cmp).pack(side='left', padx=2)


# ── Tab: Comparator ──────────────────────────────────────────────────────────


# ── Tab: RVC (timbre conversion) ─────────────────────────────────────────────

def tab_rvc(nb):
    f, foot = scrollable_tab(nb, "[RVC] Timbre")
    f.grid_columnconfigure(1, weight=1)

    # ── 1. Dataset (train data for Applio) ───────────────────────────────────
    tk.Label(f, text="1. Build training dataset (10+ min of the voice)",
             font=("Arial", 9, "bold"), anchor='w').grid(row=0, column=0, columnspan=3,
                                                         sticky='w', padx=6, pady=(6, 2))
    v_rvc_refs = tk.StringVar()
    v_rvc_ds   = tk.StringVar()
    v_rvc_min  = tk.StringVar(value='12')
    try:
        import torch as _t_rvc
        _rvc_dev = 'cuda' if _t_rvc.cuda.is_available() else 'cpu'
    except Exception:
        _rvc_dev = 'cpu'
    v_rvc_dev  = tk.StringVar(value=_rvc_dev)

    add_row(f, "Raw voice ref(s)", v_rvc_refs, 1,
            [("Audio", "*.wav *.mp3 *.flac *.ogg"), ("All", "*.*")],
            multi=True, initialdir=DIR_VOICES)
    add_row(f, "Dataset folder", v_rvc_ds, 2, save=True, initialdir=XTTS_ROOT)

    def _rvc_suggest(*_):
        if v_rvc_refs.get().strip() and not v_rvc_ds.get().strip():
            base = os.path.splitext(os.path.basename((split_paths(v_rvc_refs.get()) or [''])[0]))[0]
            v_rvc_ds.set(os.path.join(XTTS_ROOT, 'RVC_datasets', base))
    v_rvc_refs.trace_add('write', _rvc_suggest)

    frm_r1 = tk.Frame(f); frm_r1.grid(row=3, column=0, columnspan=3, sticky='w', padx=6, pady=2)
    tk.Label(frm_r1, text="Keep minutes").pack(side='left', padx=(6, 2))
    tk.Entry(frm_r1, textvariable=v_rvc_min, width=5).pack(side='left')
    tk.Label(frm_r1, text="Device").pack(side='left', padx=(10, 2))
    ttk.Combobox(frm_r1, textvariable=v_rvc_dev, values=['cpu', 'cuda'],
                 width=6, state='readonly').pack(side='left')
    tk.Label(frm_r1, text="-> then TRAIN in Applio (docs/RVC_GUIDE.md): 40k, rmvpe, "
                          "250-300 epochs, save every 50", fg='grey',
             font=("Arial", 8)).pack(side='left', padx=(12, 0))

    # ── 2. Convert (through the trained model) ────────────────────────────────
    tk.Label(f, text="2. Convert XTTS output through the trained RVC model",
             font=("Arial", 9, "bold"), anchor='w').grid(row=5, column=0, columnspan=3,
                                                         sticky='w', padx=6, pady=(10, 2))
    v_rvc_applio = tk.StringVar(value=os.path.expanduser('~/Applio'))
    v_rvc_pth    = tk.StringVar()
    v_rvc_idx    = tk.StringVar()
    v_rvc_in     = tk.StringVar()
    v_rvc_out    = tk.StringVar()
    v_rvc_pitch  = tk.StringVar(value='0')
    v_rvc_irate  = tk.StringVar(value='0.75')
    v_rvc_prot   = tk.StringVar(value='0.33')

    add_row(f, "Applio folder", v_rvc_applio, 6)
    add_row(f, "Model (.pth)", v_rvc_pth, 7, [("RVC model", "*.pth"), ("All", "*.*")],
            initialdir=os.path.expanduser('~/Applio/logs'))
    add_row(f, "Index (.index)", v_rvc_idx, 8, [("Index", "*.index"), ("All", "*.*")],
            initialdir=os.path.expanduser('~/Applio/logs'))
    add_row(f, "Input audio", v_rvc_in, 9,
            [("Audio", "*.wav *.mp3"), ("All", "*.*")], initialdir=DIR_OUTPUT)
    add_row(f, "Output audio", v_rvc_out, 10, [("WAV", "*.wav")], save=True,
            initialdir=DIR_OUTPUT)

    def _rvc_out_suggest(*_):
        if v_rvc_in.get().strip() and not v_rvc_out.get().strip():
            v_rvc_out.set(os.path.splitext(v_rvc_in.get().strip())[0] + '_rvc.wav')
    v_rvc_in.trace_add('write', _rvc_out_suggest)

    frm_r2 = tk.Frame(f); frm_r2.grid(row=11, column=0, columnspan=3, sticky='w', padx=6, pady=2)
    for lbl, var, w in [("Pitch (st)", v_rvc_pitch, 4), ("Index rate", v_rvc_irate, 5),
                        ("Protect", v_rvc_prot, 5)]:
        tk.Label(frm_r2, text=lbl).pack(side='left', padx=(6, 2))
        tk.Entry(frm_r2, textvariable=var, width=w).pack(side='left')
    tk.Label(frm_r2, text="(index rate ^ = more target timbre, more artefacts)",
             fg='grey', font=("Arial", 8)).pack(side='left', padx=(8, 0))

    # ── 3. Measure ────────────────────────────────────────────────────────────
    tk.Label(f, text="3. Measure identity vs the real reference",
             font=("Arial", 9, "bold"), anchor='w').grid(row=12, column=0, columnspan=3,
                                                         sticky='w', padx=6, pady=(10, 2))
    v_rvc_measref = tk.StringVar()
    add_row(f, "Real reference", v_rvc_measref, 13,
            [("Audio", "*.wav *.mp3"), ("All", "*.*")], initialdir=DIR_VOICES)

    console = add_console(foot, 0)

    def lancer_dataset(btn, stop_btn=None):
        refs = split_paths(v_rvc_refs.get())
        if not refs:
            log(console, "[ERR] Raw voice reference(s) required."); return
        if not v_rvc_ds.get().strip():
            log(console, "[ERR] Dataset folder required."); return
        cmd = [sys.executable, os.path.join(SCRIPTS_DIR, 'prepare_rvc_dataset.py')]
        cmd += refs + ['-o', v_rvc_ds.get().strip(),
                       '--keep-minutes', v_rvc_min.get().strip() or '12',
                       '--device', v_rvc_dev.get()]
        run_cmd(cmd, console, btn, stop_btn)

    def lancer_convert(btn, stop_btn=None):
        if not (v_rvc_in.get().strip() and v_rvc_pth.get().strip() and v_rvc_idx.get().strip()):
            log(console, "[ERR] Input, model .pth and .index are required."); return
        cmd = [sys.executable, os.path.join(SCRIPTS_DIR, 'rvc_convert.py'),
               v_rvc_in.get().strip(),
               '-o', v_rvc_out.get().strip() or
                     (os.path.splitext(v_rvc_in.get().strip())[0] + '_rvc.wav'),
               '--model', v_rvc_pth.get().strip(),
               '--index', v_rvc_idx.get().strip(),
               '--applio-dir', v_rvc_applio.get().strip() or os.path.expanduser('~/Applio'),
               '--pitch', v_rvc_pitch.get().strip() or '0',
               '--index-rate', v_rvc_irate.get().strip() or '0.75',
               '--protect', v_rvc_prot.get().strip() or '0.33']
        run_cmd(cmd, console, btn, stop_btn)

    def lancer_measure(btn, stop_btn=None):
        ref = v_rvc_measref.get().strip()
        if not ref:
            log(console, "[ERR] Real reference required."); return
        cands = [c for c in [v_rvc_in.get().strip(), v_rvc_out.get().strip()]
                 if c and os.path.exists(c)]
        if not cands:
            log(console, "[ERR] No existing input/converted file to measure."); return
        cmd = [sys.executable, os.path.join(SCRIPTS_DIR, 'speaker_identity.py'), ref] + cands
        run_cmd(cmd, console, btn, stop_btn)

    make_btn(foot, ">  1. Build dataset", lancer_dataset, 1)
    make_btn(foot, ">  2. Convert", lancer_convert, 1)
    make_btn(foot, ">  3. Measure identity (before/after)", lancer_measure, 1)



def tab_brainwave(nb):
    """Brainwave Studio as a tab.

    The generator lives in its own module and keeps working standalone; here it
    is simply given a notebook tab instead of a window, so binaural/isochronic
    beds can be built next to the meditation that will sit on top of them
    without switching applications.
    """
    f = ttk.Frame(nb)
    nb.add(f, text="[Wav] Brainwave")
    try:
        import brainwave_studio as _bw
        _bw.BrainwaveStudio(f)
    except Exception as e:
        msg = (f"Brainwave Studio could not be loaded:\n\n{type(e).__name__}: {e}\n\n"
               "It lives in brainwave_studio.py, expected next to this script.\n"
               "Audio preview also needs pygame (pip install pygame); export\n"
               "works without it.")
        tk.Label(f, text=msg, justify='left', anchor='nw',
                 fg='#a00', padx=16, pady=16).pack(fill='both', expand=True)
    return f


def tab_comparator(nb):
    f, foot = scrollable_tab(nb, "[Cmp] Comparator")
    f.grid_columnconfigure(1, weight=1)

    v_cmp_ref      = tk.StringVar()
    v_cmp_lang     = tk.StringVar(value=DEFAULT_LANG)
    v_cmp_xtts     = tk.StringVar()
    v_cmp_audio    = tk.StringVar()
    v_cmp_text     = tk.StringVar(value="")
    v_cmp_output   = tk.StringVar()
    v_cmp_opt_out  = tk.StringVar()
    v_cmp_clone_refs = tk.StringVar()
    TARGETS['cmp_reference'] = v_cmp_ref
    TARGETS['cmp_clone_refs'] = v_cmp_clone_refs
    TARGETS['cmp_xtts']  = v_cmp_xtts
    TARGETS['cmp_audio'] = v_cmp_audio

    row = 0
    # Reference file — used for both comparison AND XTTS cloning
    tk.Label(f, text="Reference voice", anchor="w", width=18).grid(row=row, column=0, sticky="w", padx=6, pady=3)
    tk.Label(f, text="used for comparison AND as XTTS voice reference",
             fg="gray", font=("Arial",8)).grid(row=row, column=1, sticky="w", padx=4)
    row += 1
    frm_r = tk.Frame(f); frm_r.grid(row=row, column=1, sticky="ew", padx=4)
    frm_r.grid_columnconfigure(0, weight=1)
    tk.Entry(frm_r, textvariable=v_cmp_ref).grid(row=0, column=0, sticky="ew")
    tk.Button(frm_r, text="Browse", width=8,
        command=lambda: browse_file(v_cmp_ref, [("Audio","*.wav *.mp3 *.flac"),("All","*.*")], initialdir=DIR_VOICES)
    ).grid(row=0, column=1, padx=2)

    row += 1
    add_row(f, 'Clone refs (optional)', v_cmp_clone_refs, row,
            [('Audio', '*.wav *.mp3 *.flac'), ('All', '*.*')],
            multi=True, initialdir=DIR_VOICES)
    row += 1
    tk.Label(f, text="Language", anchor="w", width=18).grid(row=row, column=0, sticky="w", padx=6, pady=3)
    ttk.Combobox(f, textvariable=v_cmp_lang, values=LANGS, width=8, state="readonly").grid(row=row, column=1, sticky="w", padx=4)
    _bind_default_text(v_cmp_lang, v_cmp_text)

    row += 1
    tk.Label(f, text="XTTS params {}", anchor="w", width=18).grid(row=row, column=0, sticky="w", padx=6, pady=3)
    tk.Label(f, text="{N, seed, trim_start, trim_end, fade_in, fade_out, temp, top_k, top_p, rep_pen, len_pen, gpt_cond_len, gpt_cond_chunk_len, sound_norm_refs, num_beams, do_sample, max_ref_len}",
             fg="gray", font=("Arial",8)).grid(row=row, column=1, sticky="w", padx=4)
    row += 1
    tk.Entry(f, textvariable=v_cmp_xtts).grid(row=row, column=1, sticky="ew", padx=4)

    row += 1
    tk.Label(f, text="Audio params []", anchor="w", width=18).grid(row=row, column=0, sticky="w", padx=6, pady=3)
    tk.Label(f, text="[N, LANG, speed, vol, eq_low, eq_mid, eq_high, hp, lp, NR, comp, de-ess, reverb, noise_gate, pan, limiter]",
             fg="gray", font=("Arial",8)).grid(row=row, column=1, sticky="w", padx=4)
    row += 1
    tk.Entry(f, textvariable=v_cmp_audio).grid(row=row, column=1, sticky="ew", padx=4)

    row += 1
    tk.Label(f, text="Test text", anchor="w", width=18).grid(row=row, column=0, sticky="nw", padx=6, pady=3)
    tk.Label(f, text="supports [pause=1s] syntax", fg="gray", font=("Arial",8)).grid(row=row, column=1, sticky="w", padx=4)
    row += 1
    cmp_editor_frame = tk.Frame(f)
    cmp_editor_frame.grid(row=row, column=0, columnspan=2, sticky="ew", padx=6, pady=2)
    cmp_editor_frame.grid_columnconfigure(0, weight=1)
    cmp_editor = scrolledtext.ScrolledText(cmp_editor_frame, height=5, font=("Courier", 9), wrap="word", undo=True)
    cmp_editor.pack(fill="both", expand=True)
    def _cmp_prefill(*_):
        """Pre-fill the comparator editor in the selected language, but only
        while it still holds an untouched built-in default."""
        cur = cmp_editor.get("1.0", "end").strip()
        if cur and cur not in _BUILTIN_TEXTS:
            return
        new = _default_text(v_cmp_lang.get()) + "\n[pause=1s]"
        _BUILTIN_TEXTS.add(new)
        cmp_editor.delete("1.0", "end")
        cmp_editor.insert("1.0", new)
    v_cmp_lang.trace_add('write', _cmp_prefill)
    _cmp_prefill()

    row += 1
    tk.Label(f, text="Clone output", anchor="w", width=18).grid(row=row, column=0, sticky="w", padx=6, pady=3)
    frm_o = tk.Frame(f); frm_o.grid(row=row, column=1, sticky="ew", padx=4)
    frm_o.grid_columnconfigure(0, weight=1)
    tk.Entry(frm_o, textvariable=v_cmp_output).grid(row=0, column=0, sticky="ew")
    tk.Button(frm_o, text="Browse", width=8,
        command=lambda: browse_file(v_cmp_output, [("WAV","*.wav")], save=True, initialdir=DIR_OUTPUT)
    ).grid(row=0, column=1, padx=2)

    row += 1
    tk.Label(f, text="Optimised output", anchor="w", width=18).grid(row=row, column=0, sticky="w", padx=6, pady=3)
    frm_p = tk.Frame(f); frm_p.grid(row=row, column=1, sticky="ew", padx=4)
    frm_p.grid_columnconfigure(0, weight=1)
    tk.Entry(frm_p, textvariable=v_cmp_opt_out).grid(row=0, column=0, sticky="ew")
    tk.Button(frm_p, text="Browse", width=8,
        command=lambda: browse_file(v_cmp_opt_out, [("WAV","*.wav")], save=True, initialdir=DIR_OUTPUT)
    ).grid(row=0, column=1, padx=2)

    row += 1
    frm_iter = tk.Frame(f)
    frm_iter.grid(row=row, column=0, columnspan=2, sticky='w', padx=6, pady=4)
    tk.Label(frm_iter, text="Iterations", width=10, anchor='w').pack(side='left')
    v_cmp_iter = tk.StringVar(value='3')    # the script's and the pipeline's default
    tk.Spinbox(frm_iter, from_=1, to=20, textvariable=v_cmp_iter, width=4).pack(side='left', padx=4)
    tk.Label(frm_iter, text="  Stop if EQ/volume change <", anchor='w').pack(side='left', padx=(12,2))
    v_cmp_conv = tk.StringVar(value='0.5')
    tk.Entry(frm_iter, textvariable=v_cmp_conv, width=5).pack(side='left')
    tk.Label(frm_iter, text="or [] unchanged", fg='gray', font=('Arial',8)).pack(side='left', padx=6)
    # Where EQ errors count. 'a' (equal-loudness) discounts 80 Hz by ~22 dB, so
    # on a deep voice it under-corrects the fundamental; 'voice' weights by the
    # reference's own spectrum.
    tk.Label(frm_iter, text="  EQ weighting").pack(side='left', padx=(12, 2))
    v_cmp_eqw = tk.StringVar(value='a')
    ttk.Combobox(frm_iter, textvariable=v_cmp_eqw, values=['a', 'voice', 'blend'],
                 width=6, state='readonly').pack(side='left')
    tk.Label(frm_iter, text="(a=loudness, voice=this speaker's spectrum)",
             fg='gray', font=('Arial', 8)).pack(side='left', padx=6)

    row += 1
    frm_search = tk.Frame(f)
    frm_search.grid(row=row, column=0, columnspan=2, sticky='w', padx=6, pady=4)
    tk.Label(frm_search, text="Audio search").pack(side='left')
    v_cmp_search = tk.StringVar(value='none')       # opt-in, as in [Auto]
    ttk.Combobox(frm_search, textvariable=v_cmp_search, values=['none', 'nelder', 'de'],
                 width=7, state='readonly').pack(side='left', padx=4)
    tk.Label(frm_search, text="Audio budget").pack(side='left', padx=(8, 2))
    v_cmp_budget = tk.StringVar(value='400')
    tk.Entry(frm_search, textvariable=v_cmp_budget, width=6).pack(side='left')
    tk.Label(frm_search, text="Target dBFS (optional)").pack(side='left', padx=(8, 2))
    v_cmp_target = tk.StringVar(value='')
    tk.Entry(frm_search, textvariable=v_cmp_target, width=6).pack(side='left')
    tk.Label(frm_search, text='EQ limit dB').pack(side='left', padx=(8, 2))
    v_cmp_eq_limit = tk.StringVar(value='4')
    tk.Entry(frm_search, textvariable=v_cmp_eq_limit, width=4).pack(side='left')

    row += 1
    frm_fields = tk.Frame(f)
    frm_fields.grid(row=row, column=0, columnspan=2, sticky='w', padx=6)
    v_cmp_all_fields = tk.BooleanVar(value=False)
    def _enable_full_audio_search(*_):
        if v_cmp_all_fields.get() and v_cmp_search.get() == 'none':
            v_cmp_search.set('nelder')
    v_cmp_all_fields.trace_add('write', _enable_full_audio_search)
    tk.Checkbutton(frm_fields, text="Include speed, pan and limiter",
                   variable=v_cmp_all_fields).pack(side='left')
    # What the [] search scores. ECAPA identity cannot see most effects (an EQ
    # or a filter moves it by less than its noise); the timbre and the acoustic
    # profile can. fidelity is its own search (finalists checked on three
    # sentences); the other three are the identity search of 3.9 with a
    # different second term.
    tk.Label(frm_fields, text="  Search target").pack(side='left', padx=(12, 2))
    v_cmp_objective = tk.StringVar(value='fidelity')
    ttk.Combobox(frm_fields, textvariable=v_cmp_objective,
                 values=['fidelity', 'identity', 'timbre', 'both'],
                 width=8, state='readonly').pack(side='left')
    tk.Label(frm_fields, text="(fidelity = ECAPA + acoustic profile; identity = ECAPA only; "
                              "timbre/both add pitch, brightness and HNR)",
             fg='gray', font=('Arial', 8)).pack(side='left', padx=6)

    row += 1
    console = add_console(foot, 0)

    def lancer(btn, stop_btn=None):
        ref = v_cmp_ref.get().strip()
        if not ref:
            log(console, "[ERR] Reference voice file required."); return
        if not v_cmp_xtts.get().strip() or not v_cmp_audio.get().strip():
            log(console, "[ERR] XTTS and Audio blocks required."); return

        output = v_cmp_output.get().strip() or os.path.join(DIR_OUTPUT, "comparator_clone.wav")
        opt_output = v_cmp_opt_out.get().strip() or os.path.join(DIR_OUTPUT, "comparator_optimised.wav")
        v_cmp_output.set(output)
        v_cmp_opt_out.set(opt_output)

        # Tolerant split: a reference whose name holds a space was cut into
        # fragments here. The first file is the comparison target; all of
        # them (first included) are passed again as cloning references.
        refs = split_paths(ref)
        if not refs:
            log(console, "[ERR] Reference voice file required."); return
        try:
            n_iter = int(v_cmp_iter.get() or 3)
            conv_thr = float(v_cmp_conv.get() or .5)
            audio_budget = int(v_cmp_budget.get().strip() or '400')
            eq_limit = float(v_cmp_eq_limit.get())
            if not math.isfinite(eq_limit) or eq_limit <= 0:
                raise ValueError('EQ limit must be finite and positive')
            if v_cmp_search.get() != 'none':
                from audio_parameter_search import EDITORIAL_FIELDS, worst_case_budget
                held = {} if v_cmp_all_fields.get() else EDITORIAL_FIELDS
                minimum = max(64, worst_case_budget(eq_limit, bool(v_cmp_target.get().strip()), held))
                if audio_budget < minimum:
                    raise ValueError(f'audio budget must be >= {minimum}')
            if v_cmp_target.get().strip():
                target = float(v_cmp_target.get())
                if not math.isfinite(target) or target >= 0:
                    raise ValueError('Target dBFS must be finite and negative')
        except ValueError as exc:
            log(console, f"[ERR] Invalid comparison settings: {exc}"); return

        # Write text to temp file
        import tempfile as _tf
        _tfile = _tf.NamedTemporaryFile(mode='w', suffix='.txt', delete=False, encoding='utf-8')
        _tfile.write(cmp_editor.get("1.0", "end-1c"))
        _tfile.close()

        def build_cmd(audio_block_str, out_clone, out_opt, max_iter, conv):
            cmd = [sys.executable, os.path.join(SCRIPTS_DIR, "voice_comparator.py")]
            cmd += [refs[0]]
            cmd += [v_cmp_lang.get()]
            cmd += ['--clone-refs'] + (split_paths(v_cmp_clone_refs.get()) or refs)
            cmd += ["--xtts-block", v_cmp_xtts.get().strip()]
            cmd += ["--audio-block", audio_block_str]
            cmd += ["--text-file", _tfile.name]
            cmd += ["--output", out_clone]
            cmd += ["--output-optimised", out_opt]
            cmd += ["--iterations", str(max_iter)]
            cmd += ["--conv-threshold", str(conv)]
            cmd += ['--optimise-audio', v_cmp_search.get(), '--optimise-budget', str(audio_budget)]
            cmd += ['--eq-limit', str(eq_limit)]
            if v_cmp_search.get() != 'none' and v_cmp_all_fields.get():
                cmd += ['--search-all-fields']
            if v_cmp_search.get() != 'none':
                # Said either way, so that the tab never leans on the script's
                # default. timbre and both are the identity search's second term.
                target = v_cmp_objective.get()
                cmd += ['--audio-objective', 'fidelity' if target == 'fidelity' else 'identity']
                if target in ('timbre', 'both'):
                    cmd += ['--objective', target]
            if v_cmp_target.get().strip():
                cmd += ['--target-dbfs', v_cmp_target.get().strip()]
            if v_cmp_eqw.get() != 'a':
                cmd += ["--eq-weighting", v_cmp_eqw.get()]
            return cmd

        def _on_line(txt):
            # Update Audio params [] field when Next [] is detected
            if 'Next []' in txt and '[1,' in txt:
                # Extract the data block [1, FR, ...] — last [ in the line
                idx = txt.rfind('[1,')
                if idx >= 0:
                    v_cmp_audio.set(txt[idx:])

        cmd = build_cmd(v_cmp_audio.get().strip(), output, opt_output, n_iter, conv_thr)
        run_cmd(cmd, console, btn, stop_btn, line_callback=_on_line)

    make_btn(foot, ">  Compare & Optimise", lancer, row + 1)

# ── Main ───────────────────────────────────────────────────────────────────

def main():
    global _root, _voice_lab
    root = tk.Tk()
    _root = root
    root.title("XTTS Voice Studio")
    root.geometry("980x830")
    root.resizable(True, True)

    style = ttk.Style()
    style.theme_use('clam')
    style.configure('TNotebook.Tab', font=('Arial', 10), padding=[10, 4])

    header = tk.Frame(root, bg='#1a1a2e', height=50)
    header.pack(fill='x')
    header.pack_propagate(False)
    tk.Label(header, text="XTTS Voice Studio",
             bg='#1a1a2e', fg='white',
             font=('Arial', 14, 'bold')).pack(pady=10)

    # Global player bar
    player_bar = tk.Frame(root, bg='#2c2c2c', pady=4)
    player_bar.pack(fill='x', padx=8, pady=(4,0))
    tk.Label(player_bar, text="Player:", bg='#2c2c2c', fg='white',
             font=('Arial',9,'bold'), width=7).pack(side='left', padx=4)
    v_player_path = tk.StringVar()
    tk.Entry(player_bar, textvariable=v_player_path, width=50).pack(side='left', padx=4, fill='x', expand=True)
    def _pbrowse():
        # Output_Song_files, not MP3toTXT: the player is there to listen to
        # what was just generated, and that is where it lands.
        p = filedialog.askopenfilename(
            filetypes=[("Audio", "*.wav *.mp3 *.flac *.ogg"), ("All", "*.*")],
            initialdir=_ensure_dir(DIR_OUTPUT))
        if p: v_player_path.set(p)
    tk.Button(player_bar, text="Browse", width=8, command=_pbrowse).pack(side='left', padx=2)
    play_btn = tk.Button(player_bar, text="> Play", width=8, bg='#1a6b9e', fg='white', font=('Arial',9,'bold'))
    play_btn.config(command=lambda b=play_btn: play_toggle(v_player_path.get(), b))
    play_btn.pack(side='left', padx=4)
    from studio_voice_lab import VoiceLab
    _voice_lab = VoiceLab(root, sys.modules[__name__])
    nb = ttk.Notebook(root)
    nb.pack(fill='both', expand=True, padx=8, pady=8)

    tab_generator(nb)
    tab_auto(nb)
    _voice_lab.tab(nb)
    tab_curate(nb)
    tab_analyser(nb)
    tab_transcribe(nb)
    tab_extract(nb)
    tab_pitch(nb)
    tab_convert(nb)
    tab_validator(nb)
    tab_optimize(nb)
    tab_comparator(nb)
    tab_rvc(nb)
    tab_brainwave(nb)

    def on_close():
        _stop_player()       # stop audio player if running
        root.destroy()
        os._exit(0)          # force-kill any background threads/processes

    root.protocol("WM_DELETE_WINDOW", on_close)
    root.mainloop()


if __name__ == "__main__":
    main()

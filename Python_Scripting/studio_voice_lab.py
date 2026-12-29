"""Voice model controls and training workspace, using Studio's normal player and jobs."""
import json
from pathlib import Path
import sys
import tkinter as tk
from tkinter import ttk

from studio_model import LAB, models, verify
from training_corpus import LANGS, read_rows, write_rows, clip_path


TRAINING_PROFILES = {"Auto": "auto", "Low VRAM": "low", "Full GPT": "full", "CPU (slow)": "cpu"}


class VoiceLab:
    def __init__(self, root, ui):
        self.ui = ui
        bar = ttk.Frame(root)
        bar.pack(fill='x', padx=10, pady=4)
        self.model = tk.StringVar(value="Original XTTS-v2")
        self.prosody = tk.BooleanVar(value=False)
        self.second = tk.BooleanVar(value=False)
        self.registry = {}
        ttk.Label(bar, text="XTTS model").pack(side="left")
        self.combo = ttk.Combobox(bar, state="readonly", textvariable=self.model, width=26)
        self.combo.pack(side="left", fill="x", expand=True, padx=6)
        ttk.Button(bar, text="Open...", width=8, command=self.open_model).pack(side="left")
        ttk.Checkbutton(bar, text="Prosody + acoustics", variable=self.prosody).pack(side="left", padx=8)
        ttk.Checkbutton(bar, text="WeSpeaker + ECAPA", variable=self.second).pack(side="left")
        self.refresh()

    def refresh(self):
        self.registry.update(dict(models()))
        self.combo.configure(values=["Original XTTS-v2", *self.registry])

    def open_model(self):
        path = self.ui.filedialog.askdirectory(title="Open a local XTTS model folder")
        if path:
            try:
                self.select(path, external=True)
            except (OSError, ValueError) as exc:
                self.ui.messagebox.showerror("XTTS model", str(exc))

    def select(self, path, external=False):
        if not path:
            self.model.set("Original XTTS-v2")
            return
        self.refresh()
        folder = verify(path)
        key = next((name for name, value in self.registry.items() if value == folder), None)
        if key is None:
            if not external:
                raise ValueError(f"Open this model with Open... before importing the preset: {folder}")
            key = str(folder)
            self.registry[key] = folder
            self.refresh()
        self.model.set(key)

    def current(self):
        return str(self.registry.get(self.model.get(), ""))

    def environment(self):
        return dict(XTTS_STUDIO_MODEL=self.current(),
                    XTTS_STUDIO_PROSODY=str(int(self.prosody.get())),
                    XTTS_STUDIO_SECOND=str(int(self.second.get())))

    def project_options(self):
        return (f"model_dir = {self.current()}\nprosody = {int(self.prosody.get())}\n"
                f"second_speaker = {int(self.second.get())}\n")

    def restore(self, cfg):
        if "model_dir" in cfg:
            self.select(cfg["model_dir"])
        for key, var in (("prosody", self.prosody), ("second_speaker", self.second)):
            if key in cfg:
                var.set(str(cfg[key]) == "1")

    def tab(self, nb):
        ui = self.ui
        f, foot = ui.scrollable_tab(nb, "[Train] Voice")
        f.grid_columnconfigure(0, weight=1)
        self.console = ui.add_console(foot, 1)
        self.console.configure(height=6)
        self.files, self.manifest, self.base, self.reference = [tk.StringVar() for _ in range(4)]
        self.lang = tk.StringVar(value=ui.DEFAULT_LANG.lower())
        self.name = tk.StringVar(value="MyVoice")
        self.epochs = tk.StringVar(value="3")
        self.batch = tk.StringVar(value="1")
        self.accum = tk.StringVar(value="4")
        self.lr = tk.StringVar(value="5e-6")
        self.profile = tk.StringVar(value="Auto")
        self.action = tk.StringVar(value="Prepare clips")
        self.location, self.rows = None, []
        self.listen_folder = None
        def group(i, title):
            box = ttk.LabelFrame(f, text=title, padding=5)
            box.grid(row=i, column=0, sticky="ew", padx=7, pady=4)
            box.columnconfigure(1, weight=1)
            return box
        def tip(parent, row, text):
            ttk.Label(parent, text=text, wraplength=670, justify="left").grid(
                row=row, column=0, columnspan=3, sticky="w", padx=5, pady=2)

        data = group(0, "1   Recordings - one speaker, one language")
        ui.add_row(data, "Source audio", self.files, 0, [("Audio","*.wav *.mp3 *.m4a *.flac *.ogg"),
                   ("All","*.*")], multi=True, initialdir=ui.DIR_VOICES)
        line = ttk.Frame(data)
        line.grid(row=1, column=0, columnspan=3, sticky="ew", padx=5)
        ttk.Label(line, text="Language").pack(side="left")
        ttk.Combobox(line, width=7, textvariable=self.lang, state="readonly",
                     values=LANGS).pack(side="left", padx=6)
        ttk.Label(line, text="Local Whisper - existing short clips can use a matching .txt file").pack(side="left")
        tip(data, 2, "Use your original recordings, without background music. Keep a separate clean "
                    "voice sample for listening tests. A few seconds only test the workflow.")
        review = group(1, "2   Review - listen, fix the words and mark the split")
        ui.add_row(review, "Corpus TSV", self.manifest, 0, [("Metadata", "*.tsv")],
                   initialdir=str(LAB/"Corpora"))
        grid = ttk.Frame(review)
        grid.grid(row=1, column=0, columnspan=3, sticky='ew', padx=4)
        grid.columnconfigure(0, weight=1)
        self.tree = ttk.Treeview(grid, columns=("split","file","text"), height=5,
                                 show="headings", selectmode="browse")
        for k, label, width in (("split","Set",60), ("file","Clip",130), ("text","Transcript",320)):
            self.tree.heading(k, text=label)
            self.tree.column(k, width=width, minwidth=40, stretch=(k=="text"))
        self.tree.grid(row=0, column=0, sticky="ew")
        scroll = ttk.Scrollbar(grid, command=self.tree.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.bind("<<TreeviewSelect>>", self.show_clip)
        self.tree.bind("<Double-Button-1>", self.play_clip)
        self.split = tk.StringVar(value="train")
        self.transcript = tk.StringVar()
        edit = ttk.Frame(review)
        edit.grid(row=2, column=0, columnspan=3, sticky='ew', padx=4, pady=3)
        ttk.Combobox(edit, values=("train","eval","skip"), width=7, state="readonly",
                     textvariable=self.split).pack(side="left")
        field = ttk.Entry(edit, textvariable=self.transcript)
        field.pack(side="left", fill="x", expand=True, padx=4)
        field.bind("<Return>", self.update_clip)
        ttk.Button(edit, text="Save row", command=self.update_clip).pack(side="left")
        controls = ttk.Frame(review)
        controls.grid(row=3, column=0, columnspan=3, sticky="w", padx=4)
        for label, func in (("Load TSV",self.open_corpus), ("Play clip",self.play_clip)):
            ttk.Button(controls, text=label, command=func).pack(side="left", padx=(0,6))
        self.stats = tk.StringVar(value="Save each correction with Enter or Save row.")
        ttk.Label(controls,textvariable=self.stats).pack(side="left")


        fit = group(2, "3   Train the GPT - Coqui 0.28")
        row = ttk.Frame(fit)
        row.grid(row=0, column=0, columnspan=3, sticky="w")
        for label, variable, width in (("Name",self.name,15),("Epochs",self.epochs,4),
               ("Batch",self.batch,4),("Accumulate",self.accum,4),("LR",self.lr,9)):
            ttk.Label(row,text=label).pack(side="left",padx=(4,2))
            ttk.Entry(row,textvariable=variable,width=width).pack(side="left")
        ttk.Label(fit, text="XTTS base folder").grid(row=1,column=0,padx=4,sticky="w")
        ttk.Entry(fit,textvariable=self.base).grid(row=1,column=1,sticky="ew",pady=4)
        def browse():
            path = ui.filedialog.askdirectory(title="XTTS-v2 with DVAE and mel statistics")
            if path:
                self.base.set(path)
        ttk.Button(fit,text="Browse",command=browse).grid(row=1,column=2,padx=4)
        tip(fit, 2, "Leave the folder empty to use the cache or download XTTS-v2. "
                    "Training starts from the base, not the model selected above.")
        profile_row = ttk.Frame(fit)
        profile_row.grid(row=3, column=0, columnspan=3, sticky="w", padx=5, pady=3)
        ttk.Label(profile_row, text="Memory profile").pack(side="left")
        ttk.Combobox(profile_row, textvariable=self.profile, state="readonly",
                     values=tuple(TRAINING_PROFILES), width=14).pack(side="left", padx=6)
        ttk.Label(profile_row, text="Auto selects Low VRAM below 8 GiB free on the GPU.").pack(side="left")
        tip(fit, 4, "Low VRAM and CPU (slow): Batch 1, last GPT block, output norms and audio head only. "
                    "To retry, reuse your reviewed metadata.tsv with Load TSV.")
        listen = group(3, "4   Listening tests - recording, base XTTS and trained XTTS")
        ui.add_row(listen,"Test reference",self.reference,0,[("Audio","*.wav *.flac")],
                   initialdir=ui.DIR_VOICES)
        self.sentences = tk.Text(listen,height=3,wrap="word")
        self.sentences.grid(row=1,column=0,columnspan=3,sticky="ew",padx=4)
        self.default_sentence = ui._default_text(self.lang.get())
        self.sentences.insert("1.0", self.default_sentence)
        def switch_language(*_):
            current = self.sentences.get("1.0", "end-1c").strip()
            if not current or current == self.default_sentence.strip():
                self.default_sentence = ui._default_text(self.lang.get())
                self.sentences.delete("1.0", "end")
                self.sentences.insert("1.0", self.default_sentence)
        self.lang.trace_add("write", switch_language)
        tip(listen,2,"Compare models uses the test reference and one sentence per line. "
                     "Compare references uses the selected run's first evaluation clip and its transcript instead.")
        # Keep playback reachable while the corpus and training form scroll.
        play = ttk.Frame(foot)
        play.grid(row=0, column=0, columnspan=3, sticky="ew", padx=8, pady=(4, 0))
        ttk.Label(play, text="Listen").grid(row=0, column=0, padx=(0, 5))
        self.pair = tk.StringVar(value="1")
        self.which = ttk.Combobox(play,textvariable=self.pair,state="readonly",values=["1"],width=9)
        self.which.grid(row=0, column=1, padx=(0, 4))
        self.players = {}
        self.ref_plan = None
        labels = (("R","R - Recording"), ("A","A - Base"), ("B","B - Trained"),
                  ("C","C - Base"), ("D","D - Trained"))
        for column, (key, label) in enumerate(labels, 2):
            player = ttk.Button(play, text=label, width=0, state="disabled",
                                command=lambda s=key:self.play_pair(s))
            player.grid(row=0, column=column, sticky="ew", padx=2)
            play.columnconfigure(column, weight=1)
            self.players[key] = player
        self.use_ref = ttk.Button(play, text="Use C/D reference", width=0, state="disabled",
                                  command=self.use_alternative)
        self.use_ref.grid(row=0, column=7, padx=(6, 0))

        # Measure once with the full labels to avoid resizing back and forth.
        full_width, compact = None, False
        def compact_labels(event):
            nonlocal full_width, compact
            if full_width is None:
                full_width = play.winfo_reqwidth()
            small = event.width < full_width
            if compact == small:
                return
            compact = small
            for key, label in labels:
                self.players[key].configure(text=key if compact else label)
            self.use_ref.configure(text="Use C/D" if compact else "Use C/D reference")
        play.bind("<Configure>", compact_labels)
        self.listen_note = tk.StringVar(value="Select a trained model at the top, then choose a comparison below.")
        ttk.Label(listen, textvariable=self.listen_note, wraplength=800, justify="left").grid(
            row=4, column=0, columnspan=3, sticky="w", padx=5, pady=2)
        controls = ttk.Frame(foot)
        controls.grid(row=2,column=0,columnspan=3,sticky="ew",padx=6)
        ttk.Label(controls,text="Action").pack(side="left")
        ttk.Combobox(controls,textvariable=self.action,state="readonly",width=24,
                     values=("Prepare clips","Check corpus","Train GPT","Compare models",
                             "Compare references","Check environment")
                     ).pack(side="left",padx=6)
        ttk.Button(controls,text="Refresh models",command=self.refresh).pack(side="left")
        self.reviewed = tk.BooleanVar(value=False)
        ttk.Checkbutton(controls,text="Transcripts reviewed",variable=self.reviewed).pack(side="left",padx=6)
        ui.make_btn(foot,">  Run selected action",self.run,3)
        self.report("[Listen] Select a trained XTTS model, then run Compare references to enable R, A, B, C and D.")

    def report(self, text):
        self.ui.log(self.console, text)

    def open_corpus(self):
        try:
            path = Path(self.manifest.get()).expanduser().resolve()
            data = read_rows(path)
            lang = json.loads((path.parent/"corpus.json").read_text(encoding="utf-8"))["language"]
            self.lang.set(lang)
            self.location, self.rows = path, data
            self.reviewed.set(False)
            self.tree.delete(*self.tree.get_children())
            for i, row in enumerate(self.rows):
                self.tree.insert("", "end", iid=str(i), values=self.values(row))
            if data:
                self.tree.selection_set("0")
                self.action.set("Check corpus")
            self.stats.set(f"{len(data)} clips. Enter saves a correction.")
        except (ValueError, KeyError, OSError) as exc:
            self.report(f"[ERR] Load failed: {exc}")

    @staticmethod
    def values(row):
        return row["split"],Path(row["file"]).name,row["text"]

    def show_clip(self, event=None):
        if self.tree.selection():
            row = self.rows[int(self.tree.selection()[0])]
            self.split.set(row['split'])
            self.transcript.set(row['text'])

    def update_clip(self, event=None):
        if not self.tree.selection():
            return
        i = int(self.tree.selection()[0])
        copy = list(self.rows)
        copy[i] = dict(copy[i], split=self.split.get(), text=self.transcript.get().strip())
        try:
            write_rows(self.location, copy)
        except (OSError, ValueError) as exc:
            self.report(f"[ERR] Save failed: {exc}")
            return
        self.reviewed.set(False)
        self.rows = copy
        self.tree.item(str(i), values=self.values(copy[i]))
        self.stats.set(f"Saved clip {i+1} of {len(copy)}.")

    def play_clip(self, event=None):
        if self.tree.selection():
            item = self.rows[int(self.tree.selection()[0])]
            self.ui.play_file(str(clip_path(self.location.parent, item["file"])))

    def play_pair(self, key):
        if not self.listen_folder:
            return
        if self.ref_plan:
            stem, number = key, self.which.current() + 1
        else:
            stem, number = {"A":"A_current", "B":"B_alternative"}[key], self.pair.get()
        self.ui.play_file(str(self.listen_folder / f"{stem}_{number}.wav"))

    def use_alternative(self):
        if not self.ref_plan:
            return
        self.reference.set(self.ref_plan["reference_cd"])
        self.lang.set(self.ref_plan["lang"])
        self.action.set("Compare models")
        self.report("[Listen] Test reference set to " + self.reference.get() + "\n")

    def listening_state(self, folder=None, plan=None):
        self.listen_folder, self.ref_plan = folder, plan
        for key, button in self.players.items():
            enabled = folder and (plan or key in "AB")
            button.configure(state="normal" if enabled else "disabled")
        self.use_ref.configure(state="normal" if plan else "disabled")
        if not folder:
            self.listen_note.set("Waiting for listening files. Check the log if the job stops.")
            return
        if plan:
            values = [f"Seed {s}" for s in plan["seeds"]]
            self.listen_note.set(f"R: {Path(plan['target']).name}   |   A/B: {Path(plan['reference_ab']).name}"
                                 f"   |   C/D: {Path(plan['reference_cd']).name}\n{plan['text']}")
        else:
            count = len(list(folder.glob("A_current_*.wav")))
            values = [str(i+1) for i in range(count)]
            self.listen_note.set("Same test reference. A: base XTTS. B: trained XTTS. Choose a sentence by number.")
        self.which.configure(values=values)
        self.pair.set(values[0])

    def result(self, line):
        if line.startswith("CORPUS_READY: "):
            self.manifest.set(line.split(": ",1)[1])
            self.open_corpus()
            self.action.set("Check corpus")
        elif line.startswith("MODEL_READY: "):
            self.select(line.split(": ",1)[1])
            self.action.set("Compare models")
        elif line.startswith("AUDITION_READY: "):
            self.listening_state(Path(line.split(": ",1)[1]))
        elif line.startswith("REFERENCES_READY: "):
            folder = Path(line.split(": ",1)[1])
            self.listening_state(folder, json.loads((folder/"test.json").read_text(encoding="utf-8")))

    def run(self, button, stop=None):
        cmd = [sys.executable, str(Path(self.ui.SCRIPTS_DIR)/"xtts_train.py")]
        action = self.action.get()
        if action == "Prepare clips":
            files = self.ui.split_paths(self.files.get())
            if not files:
                return self.report("[ERR] Choose one speaker's source files first.")
            cmd += ["prepare","--lang",self.lang.get(),*files]
        elif action == "Check environment":
            cmd += ["doctor"]
        elif action in ("Check corpus","Train GPT"):
            path = Path(self.manifest.get()).expanduser().resolve()
            if not path.is_file():
                return self.report("[ERR] Prepare or load a corpus first.")
            if action == "Check corpus":
                cmd += ["check",str(path)]
            else:
                if path != self.location or not self.reviewed.get():
                    return self.report("[ERR] Load the TSV, check and save each transcript, then tick Transcripts reviewed.")
                if self.tree.selection():
                    selected = self.rows[int(self.tree.selection()[0])]
                    if (self.transcript.get().strip() != selected['text']
                            or self.split.get() != selected['split']):
                        return self.report("[ERR] Save the pending correction before training.")
                cmd += ["train",str(path),"--name",self.name.get(),"--epochs",self.epochs.get(),
                        "--batch",self.batch.get(),"--accumulate",self.accum.get(),"--lr",self.lr.get(),
                        "--profile", TRAINING_PROFILES[self.profile.get()]]
                if self.base.get().strip():
                    cmd += ["--base", self.base.get().strip()]
        elif action == "Compare references":
            if not self.current():
                return self.report("[ERR] Select a trained Voice Lab model at the top.")
            self.listening_state()
            cmd += ["references", "--model", self.current()]
        else:
            if not self.current() or not self.reference.get().strip():
                return self.report("[ERR] Choose a trained model and a separate test reference.")
            self.listening_state()
            cmd += ["listen","--model",self.current(),"--reference",self.reference.get().strip(),
                    "--lang",self.lang.get(),"--text",self.sentences.get("1.0","end-1c")]
            if self.second.get():
                cmd.append("--second-speaker")
        self.ui.run_cmd(cmd,self.console,button,stop,line_callback=self.result)


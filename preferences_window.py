"""Fenêtre « ⚙ Préférences » d'Emaki : réglages qu'on change rarement, rangés par pages (Général, puis une page
par onglet), à la façon de PyCharm : liste des pages à gauche avec un champ de recherche, page à droite, boutons
OK / Annuler / Appliquer et « Rétablir les valeurs par défaut de cette page ».

Le module ne connaît pas Emaki : chaque page est décrite par un dictionnaire (voir `Page`) et ses réglages
pointent vers les variables Tk des onglets. La fenêtre travaille sur des copies de ces variables : rien ne change
dans les onglets avant « Appliquer » ou « OK » ; « Annuler » oublie tout.

Réglage (dictionnaire) :
    kind   : "file" | "dir" | "check" | "combo" | "spin" | "text" | "action" | "info"
    label  : libellé affiché (et cherché)
    var    : variable Tk de l'onglet (sauf action, info)
    source : widget d'origine (facultatif) : son infobulle (attribut _tooltip_fn) et son état (désactivé ou non)
    tip    : infobulle (texte ou fonction), si pas de source
    file   : filetypes (liste de couples) et title ; combo : values, readonly ; spin : from, to, inc ;
    text   : height ; action : buttons = [(texte, fonction)] ; info : text = fonction qui renvoie le texte
"""
import tkinter as tk
import unicodedata
from pathlib import Path
from tkinter import filedialog, ttk

from centering import center_window


def fold(text):
    """Minuscules sans accents, pour la recherche."""
    text = unicodedata.normalize("NFD", str(text or "").lower())
    return "".join(c for c in text if unicodedata.category(c) != "Mn")


def clone_var(var):
    """Copie de travail d'une variable Tk (même type, même valeur ; texte brut si la valeur est invalide)."""
    try:
        return type(var)(value=var.get())
    except (tk.TclError, ValueError, TypeError):
        return tk.StringVar(value=var._tk.globalgetvar(var._name))


def read_var(var):
    try:
        return var.get()
    except (tk.TclError, ValueError):
        return var._tk.globalgetvar(var._name)


def collect_defaults(pages):
    """Valeurs par défaut des réglages (à appeler avant de relire les réglages enregistrés)."""
    defaults = {}
    for page in pages:
        for section in page["sections"]:
            for item in section["items"]:
                if item.get("var") is not None:
                    defaults[str(item["var"])] = read_var(item["var"])
    return defaults


def item_matches(item, query):
    return query in fold(item.get("label", "")) or query in fold(item.get("search", ""))


def page_matches(page, query):
    if not query:
        return True
    if query in fold(page["title"]):
        return True
    return any(query in fold(s["title"]) or any(item_matches(i, query) for i in s["items"])
               for s in page["sections"])


class PreferencesWindow(tk.Toplevel):
    """Fenêtre des préférences. `pages` : liste de pages ; `defaults` : collect_defaults(pages) ;
    `on_apply(changed_pages)` : appelé après l'écriture des valeurs dans les onglets."""

    def __init__(self, master, pages, defaults, start=None, on_apply=None, colors=None, tooltip=None,
                 scroll_canvases=None):
        super().__init__(master)
        self.pages, self.defaults, self.on_apply = pages, defaults, on_apply
        self._colors = colors   # dictionnaire, ou fonction qui le renvoie (thème changé en direct)
        self.tooltip = tooltip
        self.scroll_canvases = scroll_canvases if scroll_canvases is not None else []
        self.title("Préférences — Emaki")
        self.transient(master)
        self.minsize(820, 560)
        self.temps = {}        # str(var) -> copie de travail
        self.originals = {}    # str(var) -> valeur à l'ouverture (ou au dernier « Appliquer »)
        self.current = None
        self._style()
        self._init_temps()
        self._build()
        self.protocol("WM_DELETE_WINDOW", self.cancel)
        self.bind("<Escape>", lambda e: self.cancel())
        self.bind("<Control-f>", lambda e: (self.search.focus_set(), "break")[1])
        self.show(start or pages[0]["key"])
        center_window(self, 980, 640)
        self.after(50, self.lift)

    @property
    def colors(self):
        colors = self._colors() if callable(self._colors) else self._colors
        return colors or {}

    def _style(self):
        self.configure(bg=self.colors.get("BG", "#f3f5f9"))
        style = ttk.Style(self)
        style.configure("PrefMatch.TLabel", background=self.colors.get("CARD", "#ffffff"),
                        foreground=self.colors.get("ACCENT", "#2563eb"))
        style.configure("PrefMatch.TCheckbutton", foreground=self.colors.get("ACCENT", "#2563eb"))
        style.configure("PrefPage.TLabel", background=self.colors.get("CARD", "#ffffff"),
                        foreground=self.colors.get("TEXT", "#1f2937"), font=("Segoe UI", 13, "bold"))
        c = self.colors
        style.configure("Prefs.Treeview", background=c.get("CARD", "#ffffff"), fieldbackground=c.get("CARD", "#ffffff"),
                        foreground=c.get("TEXT", "#1f2937"), rowheight=30, borderwidth=0, font=("Segoe UI", 10))
        style.map("Prefs.Treeview", background=[("selected", c.get("ACCENT", "#2563eb"))],
                  foreground=[("selected", "white")])
        style.layout("Prefs.Treeview", [("Treeview.treearea", {"sticky": "nswe"})])
        if hasattr(self, "canvas"):
            self.canvas.configure(bg=c.get("CARD", "#ffffff"))

    # --- copies de travail ---
    def _init_temps(self):
        self.temps.clear()
        self.originals.clear()
        for page in self.pages:
            if page.get("on_open"):
                page["on_open"]()
            for section in page["sections"]:
                for item in section["items"]:
                    var = item.get("var")
                    if var is not None and str(var) not in self.temps:
                        self.temps[str(var)] = clone_var(var)
                        self.originals[str(var)] = read_var(var)

    def temp(self, item):
        return self.temps[str(item["var"])]

    def changed_pages(self):
        keys = []
        for page in self.pages:
            for section in page["sections"]:
                for item in section["items"]:
                    var = item.get("var")
                    if var is not None and read_var(self.temps[str(var)]) != self.originals[str(var)]:
                        keys.append(page["key"])
                        break
                else:
                    continue
                break
        return keys

    # --- interface ---
    def _build(self):
        outer = ttk.Frame(self, style="Card.TFrame", padding=0)
        outer.pack(fill="both", expand=True, padx=12, pady=(12, 0))
        outer.columnconfigure(1, weight=1)
        outer.rowconfigure(0, weight=1)

        left = ttk.Frame(outer, style="Inner.TFrame", padding=(10, 10, 6, 10))
        left.grid(row=0, column=0, sticky="ns")
        left.rowconfigure(1, weight=1)
        self.search_var = tk.StringVar()
        self.search = ttk.Entry(left, textvariable=self.search_var, width=26)
        self.search.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        self._placeholder(self.search, "🔍 Rechercher un réglage")
        self.search_var.trace_add("write", lambda *a: self._filter())
        self.tree = ttk.Treeview(left, show="tree", selectmode="browse", height=12, style="Prefs.Treeview")
        self.tree.column("#0", width=240)
        self.tree.grid(row=1, column=0, sticky="ns")
        self.tree.bind("<<TreeviewSelect>>", self._on_select)
        self._fill_tree()

        sep = ttk.Separator(outer, orient="vertical")
        sep.grid(row=0, column=0, sticky="nse")

        right = ttk.Frame(outer, style="Inner.TFrame")
        right.grid(row=0, column=1, sticky="nsew")
        right.rowconfigure(0, weight=1)
        right.columnconfigure(0, weight=1)
        self.canvas = tk.Canvas(right, bg=self.colors.get("CARD", "#ffffff"), highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(right, orient="vertical", command=self.canvas.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.canvas.configure(yscrollcommand=scroll.set)
        self.page_frame = ttk.Frame(self.canvas, style="Inner.TFrame", padding=(18, 14, 18, 14))
        self._window = self.canvas.create_window((0, 0), window=self.page_frame, anchor="nw")
        self.page_frame.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(self._window, width=e.width))
        self.scroll_canvases.append(self.canvas)

        bottom = ttk.Frame(self, padding=(12, 10, 12, 12))
        bottom.pack(fill="x")
        ttk.Button(bottom, text="Rétablir les valeurs par défaut de cette page",
                   command=self.reset_page).pack(side="left")
        ttk.Button(bottom, text="OK", style="Accent.TButton", width=10, command=self.ok).pack(side="right")
        ttk.Button(bottom, text="Appliquer", width=10, command=self.apply).pack(side="right", padx=(0, 8))
        ttk.Button(bottom, text="Annuler", width=10, command=self.cancel).pack(side="right", padx=(0, 8))

    def _placeholder(self, entry, text):
        entry.placeholder = text

        def show(_e=None):
            if not self.search_var.get():
                entry.configure(foreground=self.colors.get("MUTED", "#6b7280"))
                entry.insert(0, text)
                entry.showing = True

        def hide(_e=None):
            if getattr(entry, "showing", False):
                entry.showing = False
                entry.delete(0, "end")
                entry.configure(foreground=self.colors.get("TEXT", "#1f2937"))

        entry.showing = False
        entry.bind("<FocusIn>", hide, add="+")
        entry.bind("<FocusOut>", lambda e: show() if not entry.get() else None, add="+")
        show()

    def query(self):
        if getattr(self.search, "showing", False):
            return ""
        return fold(self.search_var.get().strip())

    def _fill_tree(self):
        self.tree.delete(*self.tree.get_children())
        q = self.query()
        for page in self.pages:
            if page_matches(page, q):
                self.tree.insert("", "end", iid=page["key"], text="  " + page["title"])

    def _filter(self):
        if getattr(self.search, "showing", False):
            return
        current = self.current
        self._fill_tree()
        shown = self.tree.get_children()
        if current in shown:
            self.show(current, force=True)
        elif shown:
            self.show(shown[0])
        else:
            self._render(None)

    def _on_select(self, _event=None):
        sel = self.tree.selection()
        if sel and sel[0] != self.current:
            self.show(sel[0])

    def page(self, key):
        return next((p for p in self.pages if p["key"] == key), None)

    def show(self, key, force=False):
        """Affiche une page (et la sélectionne à gauche ; la recherche est effacée si elle la cache)."""
        if key not in self.tree.get_children():
            if self.query():
                self.search_var.set("")
                self._fill_tree()
            if key not in self.tree.get_children():
                key = self.pages[0]["key"]
        if key == self.current and not force:
            return
        self.current = key
        if self.tree.selection() != (key,):
            self.tree.selection_set(key)
        self.tree.see(key)
        self._render(self.page(key))

    def _render(self, page):
        for child in self.page_frame.winfo_children():
            child.destroy()
        self.canvas.yview_moveto(0)
        if page is None:
            ttk.Label(self.page_frame, text="Aucun réglage ne correspond à la recherche.",
                      style="Muted.TLabel").pack(anchor="w")
            return
        q = self.query()
        ttk.Label(self.page_frame, text=page["title"], style="PrefPage.TLabel").pack(anchor="w", pady=(0, 4))
        if page.get("note"):
            ttk.Label(self.page_frame, text=page["note"], style="Muted.TLabel", wraplength=620,
                      justify="left").pack(anchor="w", pady=(0, 6))
        for section in page["sections"]:
            ttk.Label(self.page_frame, text=section["title"], style="CardTitle.TLabel").pack(anchor="w",
                                                                                               pady=(14, 6))
            if section.get("note"):
                ttk.Label(self.page_frame, text=section["note"], style="Muted.TLabel", wraplength=620,
                          justify="left").pack(anchor="w", pady=(0, 6))
            for item in section["items"]:
                self._render_item(item, bool(q) and item_matches(item, q))

    def _tip(self, widget, item):
        if self.tooltip is None:
            return
        source = item.get("source")
        fn = getattr(source, "_tooltip_fn", None) if source is not None else None
        tip = item.get("tip")
        if fn is None and tip:
            fn = tip if callable(tip) else (lambda t=tip: t)
        if fn is not None:
            self.tooltip(widget, fn)

    def _enabled(self, item):
        source = item.get("source")
        if source is None:
            return True
        try:
            return not source.instate(["disabled"])
        except (tk.TclError, AttributeError):
            return True

    def _render_item(self, item, match):
        kind = item["kind"]
        label_style = "PrefMatch.TLabel" if match else "Muted.TLabel"
        f = self.page_frame
        state = "normal" if self._enabled(item) else "disabled"
        if kind == "check":
            w = ttk.Checkbutton(f, text=item["label"], variable=self.temp(item),
                                style="PrefMatch.TCheckbutton" if match else "TCheckbutton", state=state)
            w.pack(anchor="w", pady=(0, 6))
            self._tip(w, item)
            return
        if kind == "spin":
            row = ttk.Frame(f, style="Inner.TFrame")
            row.pack(fill="x", pady=(0, 8))
            lab = ttk.Label(row, text=item["label"], style=label_style)
            lab.pack(side="left")
            w = ttk.Spinbox(row, from_=item.get("from", 0), to=item.get("to", 100), increment=item.get("inc", 1),
                            textvariable=self.temp(item), width=8, state=state)
            w.pack(side="left", padx=(10, 0))
            self._tip(lab, item)
            return
        if kind == "action":
            row = ttk.Frame(f, style="Inner.TFrame")
            row.pack(fill="x", pady=(0, 8))
            if item.get("label"):
                ttk.Label(row, text=item["label"], style=label_style).pack(side="left", padx=(0, 10))
            for text, command in item["buttons"]:
                b = ttk.Button(row, text=text, command=command)
                b.pack(side="left", padx=(0, 8))
                self._tip(b, item)
            return
        if kind == "info":
            row = ttk.Frame(f, style="Inner.TFrame")
            row.pack(fill="x", pady=(0, 8))
            ttk.Label(row, text=item["label"], style=label_style).pack(anchor="w")
            text = item["text"]() if callable(item.get("text")) else item.get("text", "")
            ttk.Label(row, text=text, wraplength=620, justify="left").pack(anchor="w", pady=(2, 0))
            for text_b, command in item.get("buttons", []):
                ttk.Button(row, text=text_b, command=command).pack(anchor="w", pady=(4, 0))
            return
        lab = ttk.Label(f, text=item["label"], style=label_style)
        lab.pack(anchor="w", pady=(0, 3))
        self._tip(lab, item)
        if kind in ("file", "dir"):
            row = ttk.Frame(f, style="Inner.TFrame")
            row.pack(fill="x", pady=(0, 10))
            ttk.Entry(row, textvariable=self.temp(item), state=state).pack(side="left", fill="x", expand=True)
            ttk.Button(row, text="…", width=3, state=state,
                       command=lambda i=item: self._browse(i)).pack(side="left", padx=(6, 0))
        elif kind == "combo":
            values = item.get("values", [])
            w = ttk.Combobox(f, textvariable=self.temp(item), values=list(values() if callable(values) else values),
                             state=("readonly" if item.get("readonly", True) else "normal")
                             if state == "normal" else "disabled")
            w.pack(fill="x", pady=(0, 10))
        elif kind == "text":
            var = self.temp(item)
            text = tk.Text(f, height=item.get("height", 3), wrap="word", relief="flat", padx=8, pady=6,
                           bg=self.colors.get("CARD", "#ffffff"), fg=self.colors.get("TEXT", "#1f2937"),
                           insertbackground=self.colors.get("TEXT", "#1f2937"), highlightthickness=1,
                           highlightbackground=self.colors.get("BORDER", "#e3e7ee"),
                           highlightcolor=self.colors.get("ACCENT", "#2563eb"), undo=True)
            text.insert("1.0", var.get())
            text.edit_reset()
            text.pack(fill="x", pady=(0, 10))
            text.bind("<<Modified>>", lambda e, t=text, v=var: self._text_changed(t, v))

    def _text_changed(self, text, var):
        if text.edit_modified():
            var.set(text.get("1.0", "end-1c"))
            text.edit_modified(False)

    def _browse(self, item):
        var = self.temp(item)
        current = str(read_var(var) or "")
        start = Path(current).parent if item["kind"] == "file" else Path(current)
        options = dict(parent=self, title=item.get("title", item["label"]))
        if current and start.is_dir():
            options["initialdir"] = str(start)
        if item["kind"] == "dir":
            path = filedialog.askdirectory(**options)
        else:
            path = filedialog.askopenfilename(filetypes=item.get("filetypes") or [("Tous", "*.*")], **options)
        if path:
            var.set(str(Path(path)))

    # --- boutons ---
    def reset_page(self):
        page = self.page(self.current) if self.current else None
        if page is None:
            return
        for section in page["sections"]:
            for item in section["items"]:
                var = item.get("var")
                if var is not None and str(var) in self.defaults:
                    if item["kind"] in ("file", "dir") and not self.defaults[str(var)]:
                        continue   # pas de chemin par défaut : on garde celui choisi
                    try:
                        self.temps[str(var)].set(self.defaults[str(var)])
                    except tk.TclError:
                        pass
        self._render(page)

    def _vars(self):
        seen = {}
        for page in self.pages:
            for section in page["sections"]:
                for item in section["items"]:
                    var = item.get("var")
                    if var is not None:
                        seen.setdefault(str(var), var)
        return seen.values()

    def apply(self):
        """Écrit dans les onglets les seuls réglages modifiés ici (une valeur que l'onglet a changée par lui-même
        entre-temps, par ex. ④ qui suit le transformer de ②, n'est pas écrasée), puis relit les autres."""
        changed = self.changed_pages()
        for var in self._vars():
            key = str(var)
            value = read_var(self.temps[key])
            if value != self.originals[key]:
                try:
                    var.set(value)
                except tk.TclError:
                    pass
        if self.on_apply:
            self.on_apply(changed)
        for var in self._vars():   # nouvel état de référence ; effets de bord des onglets repris
            key = str(var)
            if read_var(self.temps[key]) == self.originals[key]:
                try:
                    self.temps[key].set(read_var(var))
                except tk.TclError:
                    pass
            self.originals[key] = read_var(var)
        if self.winfo_exists():   # thème changé : couleurs de la fenêtre et page redessinée
            self._style()
            self._render(self.page(self.current) if self.current else None)
        return changed

    def ok(self):
        self.apply()
        self.close()

    def cancel(self):
        self.close()

    def close(self):
        if self.canvas in self.scroll_canvases:
            self.scroll_canvases.remove(self.canvas)
        self.destroy()

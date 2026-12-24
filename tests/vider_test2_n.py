import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
src = open(_os.path.join(_TESTS, "smoke_gui2.py")).read().split("app = gui_app.App()")[0]
exec(compile(src, "smoke", "exec"))
infos=[]; gui_app.messagebox.showinfo = lambda *a, **k: infos.append(a[1][:60])
app = gui_app.App()
def t():
    i = app.i2i
    i.load_source("/tmp/a.png"); i._show_image("/tmp/b.png"); i.compare_var.set(True); i._toggle_compare(); app.update()
    print("original affiché:", i.viewer.image is i.source_image)
    i._tool_busy = True; print("outil en cours -> refus:", i.clear_inputs() is False, infos[-1:])
    i._tool_busy = False; i.clear_inputs(); app.update()
    print("après vidage, résultat affiché:", i.viewer.image is not None and i.source_image is None, "| compare:", i.compare_var.get())
    f = app.faceswap; f.load_target("/tmp/b.png"); f.clear_target(); f.events.put(("faces_error", "boom")); app.after(400, lambda: (print("erreur tardive ignorée:", not infos[1:] or "boom" not in str(infos)), app._on_close()))
app.after(1500, t); app.mainloop()

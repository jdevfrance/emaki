import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys, subprocess
sys.argv = ["x"]
src = open(_os.path.join(_TESTS, "smoke_gui2.py")).read().split("app = gui_app.App()")[0]
exec(compile(src, "smoke", "exec"))
app = gui_app.App(); app.geometry("1500x950")
def s():
    app.notebook.select(app.t2i)
    t = app.t2i
    t.negative.delete("1.0", "end"); t.negative.insert("1.0", "beard, stubble, mustache, HDR, overprocessed, oversharpened")
    app.update()
    for c in app._scroll_canvases:
        try: c.yview_moveto(0.12)
        except Exception: pass
    app.update(); app.after(500)
    app.update()
    subprocess.run(["import", "-window", "root", "/tmp/gn.png"]); app._on_close()
app.after(1500, s); app.mainloop()

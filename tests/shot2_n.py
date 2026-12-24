import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
src = open(_os.path.join(_TESTS, "smoke_gui2.py")).read().split("app = gui_app.App()")[0]
exec(compile(src, "smoke", "exec"))
import subprocess
app = gui_app.App(); app.geometry("1500x950+0+0")
def go():
    app.i2i.load_source("/tmp/a.png"); app.i2i._show_image("/tmp/b.png"); app._load_image("/tmp/a.png"); app._load_video("/tmp/v.gif"); app.notebook.select(app.i2i)
def shot():
    app.update(); subprocess.run(["import", "-window", "root", "/tmp/vider_i2i.png"]); app.notebook.select(app.i2v_tab); app.update(); app.after(1500, lambda: (subprocess.run(["import", "-window", "root", "/tmp/vider_i2v.png"]), app._on_close()))
app.after(1500, go); app.after(3500, shot); app.mainloop()

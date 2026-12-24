import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys, subprocess
sys.argv = ["x"]
src = open(_os.path.join(_TESTS, "smoke_gui2.py")).read().split("app = gui_app.App()")[0]
exec(compile(src, "smoke", "exec"))
app = gui_app.App(); app.geometry("1500x950")
def s():
    app.notebook.select(app.t2i); app.update()
    subprocess.run(["import", "-window", "root", "/tmp/tab2.png"])
    win = app.open_preferences("t2i"); app.update(); app.after(400); app.update()
    subprocess.run(["import", "-window", "root", "/tmp/prefs_t2i.png"])
    win.show("general"); app.update(); app.after(300); app.update()
    subprocess.run(["import", "-window", "root", "/tmp/prefs_gen.png"])
    win.search.event_generate("<FocusIn>"); win.search_var.set("fp8"); app.update(); app.after(300); app.update()
    subprocess.run(["import", "-window", "root", "/tmp/prefs_search.png"])
    app._on_close()
app.after(1500, s); app.mainloop()

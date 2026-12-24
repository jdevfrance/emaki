import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys, subprocess
sys.argv = ["x", "127.0.0.1:51234"]
src = open(_os.path.join(_TESTS, "smoke_gui2.py")).read().split("app = gui_app.App()")[0]
exec(compile(src, "smoke", "exec"))
app = gui_app.App(); app.geometry("1400x900+0+0"); t2i = app.t2i
def go():
    t2i.prompt.delete("1.0", "end"); t2i.prompt.insert("1.0", "(masterpiece:1.2), homme nu, plage, coucher de soleil, 8k")
    t2i._correct_prompt(); app.correction_dialog.geometry("1150x720+100+60")
def shot():
    app.update(); subprocess.run(["import", "-window", "root", "/tmp/corr.png"]); app.correction_dialog._close(); app.update()
    subprocess.run(["import", "-window", "root", "/tmp/corr_t2i.png"]); app._on_close()
app.after(1500, go); app.after(4500, shot); app.mainloop()

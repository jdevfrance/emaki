import sys, runpy
sys.argv = ["x", "127.0.0.1:51234"]
src = open("smoke_gui.py").read()
src = src.replace("step(t1, 2500); step(t2, 2700); step(t3, 6000)", """
def shot():
    print("history restored:", len(tab.history), "| request:", tab.request.get("1.0","end").strip()[:40])
    app.update(); import subprocess
    subprocess.run(["import", "-window", "root", "/tmp/prompt_ia_tab.png"])
    app._on_close()
app.geometry("1500x950+0+0")
step(shot, 3500)""")
exec(compile(src, "shot", "exec"))

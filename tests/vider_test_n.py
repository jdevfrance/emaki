import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys, json, threading, time
src = open(_os.path.join(_TESTS, "smoke_gui2.py")).read().split("app = gui_app.App()")[0]
exec(compile(src, "smoke", "exec"))
from PIL import Image, ImageDraw
import imageio, numpy as np
Image.new("RGB", (640, 480), (90, 60, 40)).save("/tmp/a.png"); Image.new("RGB", (480, 640), (40, 60, 90)).save("/tmp/b.png")
fr=[Image.new("RGB",(256,256),(k*10,k*5,60)) for k in range(20)]
fr[0].save("/tmp/v.gif", save_all=True, append_images=fr[1:], duration=60)
import wave
with wave.open("/tmp/s.wav", "wb") as f:
    f.setnchannels(1); f.setsampwidth(2); f.setframerate(8000); f.writeframes(b"\0\0" * 8000)
infos = []
gui_app.messagebox.showinfo = lambda *a, **k: infos.append(a[1][:90])
gui_app.messagebox.showerror = lambda *a, **k: infos.append("ERR " + a[1][:90])
app = gui_app.App(); app.geometry("1500x950+0+0")
R = []
def ok(name, cond): R.append((name, bool(cond)))
def load_all():
    app.t2i._show_image("/tmp/a.png")
    app.i2i.load_source("/tmp/a.png"); app.i2i._show_image("/tmp/b.png")
    app.faceswap.source_full = None
    app.faceswap.load_source("/tmp/a.png"); app.faceswap.target_path = None
    app.faceswap.load_target("/tmp/b.png"); app.faceswap._show_result("/tmp/a.png")
    app._load_image("/tmp/a.png"); app._load_video("/tmp/v.gif")
    app.s2v._load_image("/tmp/b.png"); app.s2v.audio_var.set("/tmp/s.wav"); app.s2v._load_video("/tmp/v.gif")
def per_tab():
    app.update()
    ok("chargé ②", app.t2i.last_image and app.t2i.viewer.image is not None)
    ok("chargé ⑤ vidéo", app.player.frames)
    # sorties une par une
    app.t2i.clear_output(); ok("② sortie vidée", app.t2i.last_image is None and app.t2i.viewer.image is None and str(app.t2i.send_btn.cget("state")) == "disabled")
    app.i2i.clear_output(); ok("④ sortie vidée, départ réaffiché", app.i2i.last_image is None and app.i2i.viewer.image is app.i2i.source_image)
    app.i2i.clear_inputs(); ok("④ entrée vidée", app.i2i.source_path is None and app.i2i.viewer.image is None and app.i2i.source_label.cget("text").startswith("Cliquez"))
    app.faceswap.clear_output(); ok("③ sortie vidée, cible réaffichée", app.faceswap.last_image is None and app.faceswap.result_image is None and app.faceswap.viewer.image is not None)
    app.faceswap.clear_source(); ok("③ source vidée", app.faceswap.source_full is None and str(app.faceswap.roi_btn.cget("state")) == "disabled")
    app.faceswap.clear_target(); ok("③ cible vidée", app.faceswap.target_path is None and app.faceswap.viewer.image is None)
    app.clear_i2v_output(); ok("⑤ vidéo vidée", app.last_video is None and not app.player.frames and app.player.counter.cget("text") == "0 / 0")
    app.clear_i2v_input(); ok("⑤ image vidée", app.image_path is None)
    app.s2v.clear_output(); ok("⑥ vidéo vidée", app.s2v.last_video is None and not app.s2v.player.frames)
    app.s2v.clear_image(); app.s2v.clear_audio(); ok("⑥ personnage et son vidés", app.s2v.image_path is None and app.s2v.audio_var.get() == "")
    load_all(); app.after(800, global_clear)
def global_clear():
    app.update()
    # ⑥ simule une génération en cours
    app.s2v.worker = threading.Thread(target=lambda: time.sleep(3)); app.s2v.worker.start()
    app._clear_tabs_dialog(); app.update()
    win = [w for w in app.winfo_children() if isinstance(w, gui_app.tk.Toplevel)][-1]
    btn = [b for b in win.winfo_children()[0].winfo_children()[-1].winfo_children() if b.cget("text") == "Vider"][0]
    btn.invoke(); app.update()
    ok("global : ② ③ ④ ⑤ vidés", app.t2i.last_image is None and app.faceswap.target_path is None and app.i2i.source_path is None and app.image_path is None and app.last_video is None)
    ok("global : ⑥ en génération laissé tel quel", app.s2v.last_video is not None and app.s2v.image_path is not None)
    ok("message ⑥ ignoré", any("⑥" in i for i in infos))
    app.s2v.worker.join()
    app._save_state()
    st = json.loads(gui_app.CONFIG_FILE.read_text(encoding="utf-8"))
    ok("état enregistré sans images", st.get("image") is None and st.get("last_video") is None and st["t2i"].get("last_image") is None and st["i2i"].get("source") is None and st["faceswap"].get("target") is None)
    import subprocess; subprocess.run(["import", "-window", "root", "/tmp/vider.png"])
    app._on_close()
app.after(1500, load_all); app.after(3500, per_tab)
app.mainloop()
for n, v in R: print(("OK  " if v else "ÉCHEC ") + n)
print("messages:", infos)

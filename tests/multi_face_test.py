import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys, types, time, shutil, subprocess
src = open(_os.path.join(_TESTS, "smoke_gui2.py")).read().split("app = gui_app.App()")[0]
exec(compile(src, "smoke", "exec"))
from PIL import Image, ImageDraw
import numpy as np
import face_swap_engine as fse
# Image cible : 3 « visages »
BOXES = [[80, 120, 260, 340], [420, 160, 560, 330], [700, 200, 800, 320]]
img = Image.new("RGB", (900, 600), (70, 90, 120)); d = ImageDraw.Draw(img)
for b in BOXES: d.ellipse(b, fill=(220, 180, 150))
img.save("/tmp/groupe.png"); Image.new("RGB", (300, 300), (200, 160, 140)).save("/tmp/source.png")
class F:
    def __init__(self, b): self.bbox = np.array(b, float)
def detect_faces(path, s):
    time.sleep(0.1)
    faces = [F([v + 3 for v in b]) for b in BOXES]   # légèrement décalés après chaque remplacement
    return sorted(faces, key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]), reverse=True)
N = [0]
def swap(s, log=print):
    time.sleep(0.2)
    faces = detect_faces(s.target, s); t = faces[s.face_index]
    im = Image.open(s.target).convert("RGB"); ImageDraw.Draw(im).ellipse([float(v) for v in t.bbox], fill=(80, 200, 90))
    N[0] += 1; out = f"/tmp/fs_out_{N[0]}.png"; im.save(out)
    return None, out, dict(similarity=0.62, faces=len(faces), bbox=[float(v) for v in t.bbox])
fse.detect_faces, fse.swap, fse.check_models = detect_faces, swap, lambda s: []
app = gui_app.App(); app.geometry("1500x950+0+0")
fs = app.faceswap; R = []
def ok(n, c): R.append((n, bool(c)))
def click_face(i):
    v = fs.viewer; v.update_idletasks()
    w, h = v.screen.winfo_width(), v.screen.winfo_height(); dw, dh = v._photo.width(), v._photo.height()
    b = fs.faces[i].bbox; cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    ev = types.SimpleNamespace(x=(w - dw) / 2 + cx * dw / v.image.width, y=(h - dh) / 2 + cy * dh / v.image.height)
    fs._click_face(ev)
steps = []
def step(f, delay=900): steps.append((f, delay))
def run_steps():
    if not steps:
        for n, c in R: print(("OK    " if c else "ÉCHEC ") + n)
        print("statut:", fs.status.cget("text").replace("\n", " | ")); app._on_close(); return
    f, delay = steps.pop(0); f(); app.after(delay, run_steps)
step(lambda: (app.notebook.select(fs), fs.load_source("/tmp/source.png"), fs.load_target("/tmp/groupe.png")), 1200)
def s1():
    ok("3 visages trouvés", len(fs.faces) == 3); click_face(1); ok("clic → visage n°2 choisi", fs.face_combo.current() == 1)
    fs._swap()
step(s1, 1500)
def s2():
    ok("enchaîné : la cible est le résultat", fs.target_path == "/tmp/fs_out_1.png" and len(fs.history) == 1)
    ok("n°2 marqué remplacé", "✓" in fs.face_combo.cget("values")[1])
    ok("1er visage non remplacé présélectionné", fs.face_combo.current() == 0)
    ok("envoi possible (dernier résultat)", fs.last_image == "/tmp/fs_out_1.png" and str(fs.send_btn.cget("state")) == "normal")
    subprocess.run(["import", "-window", "root", "/tmp/fs_tour2.png"])
    click_face(2); fs._swap()
step(s2, 1500)
def s3():
    ok("2e remplacement enchaîné", fs.target_path == "/tmp/fs_out_2.png" and len(fs.replaced) == 2)
    ok("n°3 marqué remplacé", "✓" in fs.face_combo.cget("values")[2])
    fs.compare_var.set(True); fs._refresh_view(); ok("Voir l'original = image de départ", fs.viewer.image is fs.origin_image)
    fs.compare_var.set(False); fs._refresh_view()
    fs._undo()
step(s3, 900)
def s4():
    ok("annuler → retour à l'image 1", fs.target_path == "/tmp/fs_out_1.png" and len(fs.replaced) == 1 and len(fs.history) == 1)
    fs.chain_var.set(False); click_face(0); fs._swap()
step(s4, 1500)
def s5():
    ok("sans enchaîner : résultat affiché, cible inchangée", fs.result_image is not None and fs.target_path == "/tmp/fs_out_1.png")
    fs._continue_on_result()
step(s5, 900)
def s6():
    ok("« Continuer sur le résultat » enchaîne", fs.target_path == "/tmp/fs_out_3.png" and len(fs.replaced) == 2)
    subprocess.run(["import", "-window", "root", "/tmp/fs_tour3.png"])
    fs.load_target("/tmp/groupe.png")
step(s6, 900)
def s7():
    ok("nouvelle image → nouvelle série", not fs.history and not fs.replaced and str(fs.undo_btn.cget("state")) == "disabled")
step(s7, 300)
app.after(1500, run_steps); app.mainloop()

import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys, os, json
sys.argv = ["x"]
src = open(_os.path.join(_TESTS, "smoke_gui2.py")).read().split("app = gui_app.App()")[0]
exec(compile(src, "smoke", "exec"))
from PIL import Image, ImageDraw
import numpy as np, paste_editor, detourage
INFO = []; gui_app.messagebox.showinfo = lambda *a, **k: INFO.append(a[1])
os.makedirs("/tmp/vf", exist_ok=True)
tgt = Image.new("RGB", (1600, 1200), (90, 110, 140)); tgt.save("/tmp/vf/cible.png")
srcimg = Image.new("RGB", (1200, 900), (200, 60, 60)); srcimg.save("/tmp/vf/source.png")
work, _ = detourage.working_copy(srcimg)
smask = Image.new("L", work.size, 0); ImageDraw.Draw(smask).ellipse((300, 200, 700, 600), fill=255)
R = []
def ok(n, c): R.append((n, bool(c)))
app = gui_app.App(); i2i = app.i2i
def s1():
    i2i.output_dir.set("/tmp/vf/out")
    ok("sans collage : réglages de force variable cachés", not i2i.variable_box.winfo_ismapped())
    i2i.load_source("/tmp/vf/cible.png")
    tw, _ = detourage.working_copy(tgt)
    result = paste_editor.build_montage("/tmp/vf/cible.png", "/tmp/vf/source.png", smask,
                                        dict(cx=tw.width / 2, cy=tw.height / 2, scale=1.0, angle=0, flip=False), "/tmp/vf/out")
    ok("montage : chemin, masque, zones", len(result) == 3 and result[2].mode == "RGB")
    i2i._paste_done(result)
    app.update()
    ok("après collage : réglages visibles", i2i.variable_box.winfo_ismapped())
    ok("force = la plus haute (bords 0,8), curseur grisé", abs(i2i.denoise_var.get() - 0.8) < 1e-6 and i2i.denoise_scale.instate(["disabled"]))
    ok("libellé « variable : cœur … »", i2i.denoise_label.cget("text").startswith("variable 0,35 · 0,80 · 0,50"))
    ok("info du masque : force variable", "force variable" in i2i.mask_info.cget("text"))
    ok("message : force variable expliquée", "force variable" in INFO[-1])
    ok("zones enregistrées à côté du masque", i2i.zones_path and os.path.isfile(i2i.zones_path))
    extra = i2i._extra_settings()
    ok("génération : carte de force + force max", extra["strength_map"] and os.path.isfile(extra["strength_map"]) and extra["denoise"] == 0.8 and extra["mask"])
    smap = np.asarray(Image.open(extra["strength_map"])) / 255
    ok("carte : cœur ≈ 0,35, bords 0,8", abs(smap.max() - 0.8) < 0.02 and np.isclose(smap[smap > 0.3].min(), 0.35, atol=0.03) or abs(np.median(smap[(smap > 0.3) & (smap < 0.4)]) - 0.35) < 0.03)
    import chroma_t2i
    st = chroma_t2i.T2ISettings(prompt="x", transformer="t", text_encoder="e", vae="v", **extra)
    ok("réglages Chroma acceptent strength_map", st.strength_map == extra["strength_map"])
    # réglages modifiés
    i2i.edge_var.set(0.9); i2i.core_var.set(0.3); i2i._on_variable_force()
    ok("bords 0,9 → force de départ 0,9", abs(i2i.denoise_var.get() - 0.9) < 1e-6)
    i2i.shadow_var.set(0.0)
    smap = np.asarray(Image.open(i2i._extra_settings()["strength_map"])) / 255
    ok("ombres 0 : décor autour intact (anneau à 0)", (np.asarray(i2i.strength_zones.split()[2]) > 127).any() and
       smap[np.asarray(i2i.strength_zones.split()[2].resize(Image.open(i2i._extra_settings()["strength_map"]).size)) > 127].max() < 0.5)
    i2i.shadow_var.set(0.5)
    i2i.variable_var.set(False); i2i._on_variable_force()
    ok("décoché : force unique, curseur actif, pas de carte", not i2i.denoise_scale.instate(["disabled"]) and i2i._extra_settings()["strength_map"] is None)
    i2i.variable_var.set(True); i2i._on_variable_force()
    i2i.edge_var.set(0.8); i2i.core_var.set(0.35); i2i._on_variable_force()
    app._save_state()
    st = json.loads(gui_app.CONFIG_FILE.read_text(encoding="utf-8"))
    ok("état enregistré (zones, valeurs)", st["i2i"].get("zones") == i2i.zones_path and abs(st["i2i"]["force_core"] - 0.35) < 1e-6)
    app._on_close()
s1_done = app.after(1500, s1); app.mainloop()
# relance : zones retrouvées
app = gui_app.App(); i2i = app.i2i
def s2():
    ok("relance : force variable retrouvée", i2i.strength_zones is not None and i2i.variable_box.winfo_ismapped() and i2i._extra_settings()["strength_map"])
    # masque modifié au pinceau : force unique
    m = i2i.mask_image.copy(); ImageDraw.Draw(m).rectangle((0, 0, 50, 50), fill=255)
    i2i._set_mask(m, 16)
    app.update()
    ok("masque modifié : force variable retirée", i2i.strength_zones is None and not i2i.variable_box.winfo_ismapped() and i2i._extra_settings()["strength_map"] is None)
    ok("curseur réactivé", not i2i.denoise_scale.instate(["disabled"]))
    i2i._clear_mask()
    ok("masque retiré : rien de cassé", i2i._extra_settings()["mask"] is None)
    for n, c in R: print(("OK    " if c else "ÉCHEC ") + n)
    print(f"{sum(c for _, c in R)}/{len(R)}")
    app._on_close()
app.after(1500, s2); app.mainloop()

"""Négatif générique : fusion avec le négatif de l'image, retrait des termes déjà ajoutés."""
import os as _os
_TESTS = _os.path.dirname(_os.path.abspath(__file__))   # dossier tests/ du dépôt
_EMAKI = _os.path.dirname(_TESTS)                        # racine d'Emaki
import sys
sys.path.insert(0, _EMAKI)
import chroma_t2i as c
R = []
def ok(n, cond): R.append((n, bool(cond)))
G = "bad anatomy, extra fingers, deformed hands"
ok("fusion : image puis générique", c.merge_negatives("beard, stubble", G) == "beard, stubble, bad anatomy, extra fingers, deformed hands")
ok("termes déjà présents non répétés (casse, espaces, point)", c.merge_negatives("Extra  Fingers, beard.", G) == "Extra  Fingers, beard., bad anatomy, deformed hands")
ok("rien de nouveau : négatif de l'image inchangé, au caractère près", c.merge_negatives("beard ,  bad anatomy, extra fingers, deformed hands ", G) == "beard ,  bad anatomy, extra fingers, deformed hands")
ok("négatif de l'image vide : générique seul", c.merge_negatives("", G) == G)
ok("générique vide : négatif de l'image seul", c.merge_negatives("beard", "") == "beard")
ok("virgule finale de l'image absorbée", c.merge_negatives("beard, ", "bad hands") == "beard, bad hands")
ok("générique sur plusieurs lignes", c.merge_negatives("beard", "bad hands\nextra arms,\n") == "beard, bad hands, extra arms")
ok("doublons dans le générique lui-même", c.merge_negatives("", "bad hands, Bad Hands, bad hands") == "bad hands")
ok("tout vide", c.merge_negatives("", "") == "")
ok("retrait : termes du générique ôtés d'un négatif proposé", c.strip_generic_terms("beard, Extra fingers, stubble, deformed hands", G) == "beard, stubble")
ok("retrait : rien à ôter -> texte inchangé", c.strip_generic_terms("beard ,stubble", G) == "beard ,stubble")
ok("retrait : générique vide -> inchangé", c.strip_generic_terms("beard, bad anatomy", "") == "beard, bad anatomy")
ok("retrait puis fusion = même négatif complet", c.merge_negatives(c.strip_generic_terms("beard, bad anatomy", G), G) == "beard, bad anatomy, extra fingers, deformed hands")
ok("générique par défaut : corps, mains, visage", all(k in c.DEFAULT_GENERIC_NEGATIVE for k in ("bad anatomy", "extra fingers", "deformed face")))
for n, cond in R: print(("OK    " if cond else "ÉCHEC ") + n)
print(f"{sum(cond for _, cond in R)}/{len(R)}")

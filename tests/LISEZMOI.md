# Tests d'Emaki

Tous les tests d'Emaki, avec leurs outils. Écrits et lancés sous Linux (Python 3.12 et 3.11, Xvfb) : les modules
lourds (torch, diffusers…) sont simulés par `smoke_gui2.py`, Ollama par `fake_ollama.py` (port 51234), Wan et
Chroma par de fausses fonctions dans chaque test. Aucun GPU n'est nécessaire (sauf `test_fp8_*`).

| Fichiers | Rôle |
|---|---|
| `test_*.py` | tests rapides, sans interface (quelques secondes chacun) |
| `*_gui_test.py`, `*_test.py` | tests de l'interface Tk (Xvfb, `DISPLAY=:99`) |
| `smoke_gui2.py` | en-tête commun : charge Emaki avec torch & co simulés |
| `fake_ollama.py` | faux serveur Ollama (streaming, réflexion, vision, analyse du storyboard…) |
| `rotation.py` | lance les tests d'une version (voir plus bas) |
| `outils/start_check.py` | démarrage d'Emaki (avec le garde-fou Windows) |
| `outils/check_keys.py` | vérifie que les touches liées existent dans Tk 8.6.12 (Python 3.11 sous Windows) |
| `outils/win_guard/` | garde-fou « comme Windows » : `PYTHONPATH=tests/outils/win_guard` fait refuser les touches inconnues de Tk 8.6.12 |
| `donnees/` | images utilisées par les tests (planche du storyboard 8 mm) |

## Lancer

```sh
cd tests
Xvfb :99 -screen 0 1600x1000x24 &          # une fois
python3.12 fake_ollama.py &                  # une fois
DISPLAY=:99 python3.12 storyboard_gui_test.py
python3.12 rotation.py storyboard_gui_test.py test_storyboard.py   # tests d'une version
python3.12 rotation.py --tout                                       # toute la suite
```

`rotation.py` : les tests liés au changement (donnés en argument), tous les tests rapides, et 20 % des autres
tests d'interface — ceux qui n'ont pas tourné depuis le plus longtemps d'abord, hasard entre égaux ; un test tiré
qui échoue est relancé une fois. Il démarre Xvfb et le faux Ollama s'ils manquent, vide les données d'Emaki avant
chaque test et écrit à la fin la ligne « Tests : … » du message de commit. Dernier passage de chaque test :
`rotation.json` (hors git).

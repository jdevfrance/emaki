"""Tests d'une version d'Emaki : incrémentaux + tous les tests rapides + 20 % des autres tests d'interface, par
rotation (ceux qui n'ont pas tourné depuis le plus longtemps d'abord, hasard entre égaux).

    python3.12 rotation.py storyboard_gui_test.py test_storyboard.py   # tests liés au changement
    python3.12 rotation.py --plan ...                                   # affiche la sélection sans rien lancer
    python3.12 rotation.py --tout                                       # toute la suite (tous les tests)

Chaque test est lancé dans un Xvfb et avec un faux Ollama vivants, données d'Emaki vidées ; un test tiré qui échoue
est relancé une fois (minutage). Dernier passage de chaque test : rotation.json. Dernière ligne : la ligne « Tests »
du message de commit.
"""
import json, os, random, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STATE = HERE / "rotation.json"
SHARE = 0.20
# hors rotation : utilitaires, tests manuels ou qui demandent des modèles / un GPU
EXCLUDE = {"smoke_gui2.py", "fake_ollama.py", "player_test.py", "rotation.py",
           "test_fp8_probe.py", "test_fp8_linear.py", "test_fp8_chroma.py"}   # fp8 : GPU nécessaire


def all_tests():
    names = sorted(p.name for p in HERE.glob("*.py") if p.name not in EXCLUDE and
                   (p.name.startswith("test_") or p.name.endswith("_test.py")))
    quick = [n for n in names if n.startswith("test_")]
    gui = [n for n in names if not n.startswith("test_")]
    return quick, gui


def load_state():
    try:
        return json.loads(STATE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def pick(related, state, share=SHARE, rng=random):
    quick, gui = all_tests()
    pool = [n for n in gui if n not in related]
    count = max(1, round(len(pool) * share)) if pool else 0
    rng.shuffle(pool)   # hasard entre égaux…
    pool.sort(key=lambda n: state.get(n, 0))   # …les plus anciens d'abord (tri stable)
    drawn = sorted(pool[:count])
    quick_extra = [n for n in quick if n not in related]
    return list(related), quick_extra, drawn


def ensure_services():
    if subprocess.run(["pgrep", "Xvfb"], capture_output=True).returncode:
        for f in ("/tmp/.X99-lock", "/tmp/.X11-unix/X99"):
            try:
                os.remove(f)
            except OSError:
                pass
        subprocess.Popen(["Xvfb", ":99", "-screen", "0", "1600x1000x24"], stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
        time.sleep(2)
    if subprocess.run(["pgrep", "-f", "fake_ollama.py"], capture_output=True).returncode:
        subprocess.Popen([sys.executable, str(HERE / "fake_ollama.py")], cwd=HERE, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
        time.sleep(1)


def run_one(name, timeout=600):
    ensure_services()
    for f in ("/tmp/fake_delay.txt", "/tmp/fake_loaded.txt", "/tmp/fake_sb_delay.txt", "/tmp/fake_slow.txt"):
        try:
            os.remove(f)
        except OSError:
            pass
    subprocess.run("rm -rf /root/emaki.data/* /tmp/emaki_home/*", shell=True)
    env = dict(os.environ, DISPLAY=":99")
    try:
        r = subprocess.run([sys.executable, name], cwd=HERE, env=env, capture_output=True, text=True, timeout=timeout)
        out, rc = r.stdout + r.stderr, r.returncode
    except subprocess.TimeoutExpired:
        return False, "délai dépassé"
    score = next((l.strip() for l in reversed(out.splitlines())
                  if l.strip() and (l.strip()[0].isdigit() or "ok," in l)), "")
    good = rc == 0 and "ÉCHEC" not in out
    return good, score if good else (score + " | " + " ; ".join(l.strip() for l in out.splitlines()
                                                                 if "ÉCHEC" in l or "Error" in l)[:400])


def main(argv):
    only_plan = "--plan" in argv
    related = [a for a in argv if not a.startswith("--")]
    state = load_state()
    related, quick, drawn = pick(related, state)
    if "--tout" in argv:   # suite complète : tous les tests d'interface
        drawn = sorted(n for n in all_tests()[1] if n not in related)
    print("Liés au changement :", ", ".join(related) or "—")
    print(f"Rapides ({len(quick)}) :", ", ".join(quick))
    print(f"Tirés ({len(drawn)}, rotation) :", ", ".join(drawn))
    if only_plan:
        return 0
    results = {}
    for group, names in (("liés", related), ("rapides", quick), ("tirés", drawn)):
        for name in names:
            good, info = run_one(name)
            if not good and group == "tirés":   # minutage : une seconde chance
                good2, info2 = run_one(name)
                info = (info2 + " (au 2e passage)") if good2 else info
                good = good2
            results[name] = (group, good, info)
            state[name] = time.time()
            print(("OK    " if good else "ÉCHEC ") + f"[{group}] {name} {info}", flush=True)
    STATE.write_text(json.dumps(state, indent=1), encoding="utf-8")
    failed = [n for n, (_, g, _) in results.items() if not g]
    def part(group):
        items = [f"{n.replace('.py', '')} {info.split(' |')[0]}".strip() for n, (gr, _, info) in results.items()
                 if gr == group]
        return ", ".join(items)
    print()
    head = ("suite complète rejouée" if "--tout" in argv else
            f"incrémentaux + rapides + {len(drawn)} tirés au sort (rotation), suite complète non rejouée")
    print(f"Tests : {head} — "
          + (f"liés : {part('liés')} ; " if related else "")
          + f"rapides : {len(quick)} fichiers {'OK' if all(results[n][1] for n in quick) else 'avec échecs'} ; "
          + f"tirés : {part('tirés')}" + (f" ; ÉCHECS : {', '.join(failed)}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

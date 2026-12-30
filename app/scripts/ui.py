"""Petits outils d'affichage dans le terminal (couleurs, pauses) pour les scènes."""
import sys

OR, VERT, ROSE, ROUGE, GRIS, GRAS, FIN = "\033[33m", "\033[32m", "\033[35m", "\033[31m", "\033[90m", "\033[1m", "\033[0m"
AUTO = "--auto" in sys.argv


def titre(texte: str) -> None:
    print(f"\n{GRAS}{OR}━━━ {texte} {'━' * max(3, 70 - len(texte))}{FIN}")


def pause(texte: str = "Entrée pour continuer…") -> None:
    if AUTO:
        return
    try:
        input(f"{GRIS}{texte}{FIN}")
    except EOFError:
        pass


def code(sql: str) -> None:
    for ligne in sql.strip().splitlines():
        print(f"  {GRIS}│{FIN} {OR}{ligne}{FIN}")


def couleur_sim(s: float) -> str:
    c = VERT if s >= 0.6 else (OR if s >= 0.35 else ROUGE)
    return f"{c}{s:5.2f}{FIN}"


def barre(s: float, largeur: int = 20) -> str:
    n = max(0, min(largeur, round(s * largeur)))
    return "█" * n + f"{GRIS}{'░' * (largeur - n)}{FIN}"


def couper(t: str, n: int) -> str:
    t = str(t)
    return t if len(t) <= n else t[: n - 1] + "…"

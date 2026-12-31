"""Clitic splitter based on Morph-it! (rule in protocollo.md, section T1b)."""
from pathlib import Path

MORPHIT = Path(__file__).parent.parent / "lessico" / "morphit.tsv"
CLITICI = sorted("glie gli me te ce ve se mi ti ci vi si lo la li le ne".split(), key=len, reverse=True)
VERBALI = ("VER:", "AUX:", "MOD:", "CAU:")
_lessico = None


def lessico():
    global _lessico
    if _lessico is None:
        _lessico = {}
        for riga in open(MORPHIT, encoding="utf-8"):
            c = riga.rstrip("\n").split("\t")
            if len(c) == 3:
                _lessico.setdefault(c[0], []).append(c[2])
    return _lessico


def dividi_gruppo(s):
    """'glielo' -> ['glie', 'lo']; None if it is not made only of clitics."""
    parti = []
    while s:
        c = next((c for c in CLITICI if s.startswith(c)), None)
        if c is None:
            return None
        parti.append(c); s = s[len(c):]
    return parti


def gruppo_finale(tag):
    """The clitic group at the end of a Morph-it verbal analysis, or None."""
    if not tag.startswith(VERBALI):
        return None
    ultimo = tag.rsplit("+", 1)[-1]
    return ultimo if "+" in tag and dividi_gruppo(ultimo) else None


def dividi(token):
    """'dirlo' -> ['dir', 'lo']; None if the form should not be split."""
    tags = lessico().get(token.lower())
    if not tags:
        return None
    gruppi = {gruppo_finale(t) for t in tags}
    if len(gruppi) != 1 or None in gruppi:  # also an analysis without clitics, or different groups: no split
        return None
    g = gruppi.pop()
    if not token.lower().endswith(g) or len(token) == len(g):
        return None
    parti, pos = [token[:-len(g)]], len(token) - len(g)
    for c in dividi_gruppo(g):
        parti.append(token[pos:pos + len(c)]); pos += len(c)
    return parti


def solo_senza_clitici(token):
    """True if Morph-it knows the form and none of its analyses has clitics (e.g. 'diversi', 'parla', 'egli')."""
    tags = lessico().get(token.lower())
    return bool(tags) and all(gruppo_finale(t) is None for t in tags)


if __name__ == "__main__":
    assert solo_senza_clitici("diversi") and solo_senza_clitici("parla") and solo_senza_clitici("egli")
    assert not solo_senza_clitici("farci") and not solo_senza_clitici("xyzzy")
    assert dividi_gruppo("glielo") == ["glie", "lo"] and dividi_gruppo("sene") == ["se", "ne"]
    assert dividi_gruppo("s") is None
    assert dividi("dirlo") == ["dir", "lo"]
    assert dividi("Andarsene") == ["Andar", "se", "ne"]
    assert dividi("fermatevi") == ["fermate", "vi"]
    assert dividi("parla") is None and dividi("parlo") is None
    assert dividi("porsi") is None  # also passato remoto of porgere
    assert dividi("ricordati") is None  # also a participle
    assert dividi("xyzlo") is None
    print("ok")

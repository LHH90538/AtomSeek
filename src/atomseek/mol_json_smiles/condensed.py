"""Bounded condensed-structure grammar. Never use gold SMILES to fill omissions.

Implicit concatenation, explicit -/=/#, carbonyl CO/COO, CF2, branches and
numeric linear repeats and named query atoms are supported. Formula H counts
are explicit; embedded table fragments retain their declared valence/H contract.
Open valences become attachment ports, never guessed hydrogens or charges.
"""

import re
from dataclasses import dataclass
from functools import lru_cache
from rdkit import Chem, rdBase
from rdkit.Chem import rdDepictor


class CondensedError(ValueError):
    pass


MAX_ATOMS = 2048
MAX_REPEAT = 256
CAPS = {
    "C": 4,
    "N": 3,
    "O": 2,
    "S": 2,
    "P": 3,
    "B": 3,
    "Si": 4,
    "F": 1,
    "Cl": 1,
    "Br": 1,
    "I": 1,
    "H": 1,
}
RESERVED = re.compile(
    r"(?:R\d*|R'+|X\d*|Y\d*|Z\d*|Ar\d*|G|M|L|EDG|EWG|TAG\w*|\d+[A-Z][a-z]?|[A-Z][a-z]?(?:•{1,2}|\d*[+-]))$"
)
ELLIPSIS = re.compile(r"\.{3,}|…")
LOOKUP = None
PORT_COUNTS = {}
VARIABLE_MATCH = VARIABLE_DEFINITION = QUERY_ATOM = NORMALIZE_LABEL = None
VARIABLE_TOKEN = None


def configure_aliases(
    lookup,
    *,
    port_counts=None,
    variable_match=None,
    variable_definition=None,
    query_atom=None,
    variable_pattern=None,
    normalize_label=None,
):
    global \
        LOOKUP, \
        PORT_COUNTS, \
        VARIABLE_MATCH, \
        VARIABLE_DEFINITION, \
        QUERY_ATOM, \
        VARIABLE_TOKEN, \
        NORMALIZE_LABEL
    LOOKUP = dict(lookup)
    PORT_COUNTS = dict(port_counts or {})
    VARIABLE_MATCH = variable_match
    VARIABLE_DEFINITION = variable_definition
    QUERY_ATOM = query_atom
    VARIABLE_TOKEN = re.compile(variable_pattern) if variable_pattern else None
    NORMALIZE_LABEL = normalize_label
    parse_cached.cache_clear()
    alias_fragment.cache_clear()


def normalize(text):
    return NORMALIZE_LABEL(text) if NORMALIZE_LABEL else text


def candidate(text):
    text = normalize(text)
    return (
        len(text) > 1
        and not RESERVED.fullmatch(text)
        and not (VARIABLE_TOKEN and VARIABLE_TOKEN.fullmatch(text))
        and bool(re.fullmatch(r"[A-Za-z0-9()=#+\-']+", text))
        and bool(re.match(r"(?:[A-Z]|\()", text))
    )


@dataclass
class Fragment:
    mol: object
    ports: tuple
    first: int
    last: int
    segments: tuple
    capped_smiles: str

    def copy_mol(self):
        return Chem.Mol(self.mol)

    def symmetric_two_ports(self):
        if len(self.ports) != 2:
            return False
        m = self.copy_mol()
        rw = Chem.RWMol(m)
        for number, root in enumerate(self.ports, 1):
            atom = Chem.Atom(0)
            atom.SetIsotope(number)
            i = rw.AddAtom(atom)
            rw.AddBond(root, i, Chem.BondType.SINGLE)
        m = rw.GetMol()
        with rdBase.BlockLogs():
            Chem.SanitizeMol(m)
        a = Chem.MolToSmiles(m)
        for atom in m.GetAtoms():
            if atom.GetAtomicNum() == 0 and atom.GetIsotope() in (1, 2):
                atom.SetIsotope(3 - atom.GetIsotope())
        return a == Chem.MolToSmiles(m)


class Builder:
    def __init__(self):
        self.atoms = []
        self.caps = []
        self.bonds = []

    def atom(self, symbol, h=0, charge=0, cap=None, isotope=0):
        if len(self.atoms) >= MAX_ATOMS:
            raise CondensedError("condensed_atom_limit")
        a = Chem.Atom(symbol)
        a.SetNumExplicitHs(h)
        a.SetNoImplicit(True)
        a.SetFormalCharge(charge)
        a.SetIsotope(isotope)
        self.atoms.append(a)
        self.caps.append(float(CAPS[symbol] if cap is None else cap))
        return len(self.atoms) - 1

    def query(self, label):
        if QUERY_ATOM is None:
            raise CondensedError("unconfigured_variable_identity")
        if len(self.atoms) >= MAX_ATOMS:
            raise CondensedError("condensed_atom_limit")
        atom = QUERY_ATOM(label)
        atom.SetNoImplicit(True)
        self.atoms.append(atom)
        self.caps.append(1.0)
        return len(self.atoms) - 1

    def bond(self, a, b, order=1):
        if a == b:
            raise CondensedError("condensed_self_bond")
        self.bonds.append((a, b, order))

    def append(self, fragment):
        offset = len(self.atoms)
        if offset + fragment.mol.GetNumAtoms() > MAX_ATOMS:
            raise CondensedError("condensed_atom_limit")
        for atom in fragment.mol.GetAtoms():
            self.atoms.append(Chem.Atom(atom))
            self.caps.append(float(atom.GetDoubleProp("_condensed_capacity")))
        for b in fragment.mol.GetBonds():
            self.bonds.append(
                (offset + b.GetBeginAtomIdx(), offset + b.GetEndAtomIdx(), b.GetBondTypeAsDouble())
            )
        return offset + fragment.first, offset + fragment.last, [offset + i for i in fragment.ports]

    def deficits(self):
        used = [float(a.GetNumExplicitHs()) for a in self.atoms]
        for a, b, t in self.bonds:
            used[a] += t
            used[b] += t
        return [c - u for c, u in zip(self.caps, used)]

    def finish(self, first, last, segments, allow_complete=False):
        deficits = self.deficits()
        ports = []
        for i, d in enumerate(deficits):
            if d < -0.01 or abs(d - round(d)) > 0.01:
                raise CondensedError("condensed_valence_conflict")
            if d > 2:
                raise CondensedError("condensed_unspecified_valence")
            ports.extend([i] * int(round(d)))
        if len(ports) > 2 or (not ports and not allow_complete):
            raise CondensedError("condensed_requires_one_or_two_single_ports")
        rw = Chem.RWMol()
        for atom, cap in zip(self.atoms, self.caps):
            atom.SetDoubleProp("_condensed_capacity", cap)
            rw.AddAtom(atom)
        types = {
            1: Chem.BondType.SINGLE,
            2: Chem.BondType.DOUBLE,
            3: Chem.BondType.TRIPLE,
            1.5: Chem.BondType.AROMATIC,
        }
        for a, b, t in self.bonds:
            rw.AddBond(a, b, types[t])
        core = rw.GetMol()
        capped = Chem.RWMol(core)
        for i in ports:
            dummy = capped.AddAtom(Chem.Atom(0))
            capped.AddBond(i, dummy, Chem.BondType.SINGLE)
        capped = capped.GetMol()
        try:
            with rdBase.BlockLogs():
                Chem.SanitizeMol(capped)
                rdDepictor.Compute2DCoords(capped)
        except (ValueError, RuntimeError) as e:
            raise CondensedError("condensed_invalid_chemistry:" + str(e)) from e
        smi = Chem.MolToSmiles(capped)
        # Remove caps after validation, preserving fixed explicit hydrogen counts.
        rw = Chem.RWMol(capped)
        for i in range(capped.GetNumAtoms() - 1, core.GetNumAtoms() - 1, -1):
            rw.RemoveAtom(i)
        m = rw.GetMol()
        for atom in m.GetAtoms():
            atom.SetNumRadicalElectrons(0)
        return Fragment(m, tuple(ports), first, last, tuple(segments), smi)


@lru_cache(maxsize=512)
def alias_fragment(label):
    if LOOKUP is not None and label in LOOKUP:
        mol, root = LOOKUP[label]
        count = PORT_COUNTS.get(label, 1)
    elif VARIABLE_MATCH and VARIABLE_MATCH(label):
        (mol, root), entry = VARIABLE_DEFINITION(label)
        # An embedded one-port amine may carry the H implied by its explicit
        # short-template contract. Other ambiguous/multiple-root ports are refused.
        if [1] in entry["external_bond_orders"]:
            count = 1
        elif entry["external_bond_orders"] == [[1, 1]]:
            count = 2
        else:
            raise CondensedError("non_single_condensed_variable_ports:" + label)
    else:
        raise CondensedError("unknown_condensed_alias:" + label)
    m = Chem.Mol(mol)
    core_count = m.GetNumAtoms()
    # Re-cap all attachment slots before inferring the fragment's hydrogen count.
    rw = Chem.RWMol(m)
    for _ in range(count):
        dummy = rw.AddAtom(Chem.Atom(0))
        rw.AddBond(root, dummy, Chem.BondType.SINGLE)
    m = rw.GetMol()
    m.GetAtomWithIdx(root).SetNumRadicalElectrons(0)
    with rdBase.BlockLogs():
        Chem.SanitizeMol(m)
    for atom in m.GetAtoms():
        if atom.GetIdx() >= core_count:
            continue
        h = atom.GetTotalNumHs()
        cap = sum(b.GetBondTypeAsDouble() for b in atom.GetBonds()) + h
        atom.SetNumExplicitHs(h)
        atom.SetNoImplicit(True)
        atom.SetDoubleProp("_condensed_capacity", cap)
    rw = Chem.RWMol(m)
    for i in range(m.GetNumAtoms() - 1, core_count - 1, -1):
        rw.RemoveAtom(i)
    core = rw.GetMol()
    return Fragment(core, (root,) * count, root, root, (label,), Chem.MolToSmiles(m))


class Parser:
    def __init__(self, text):
        if len(text) > 4096:
            raise CondensedError("condensed_text_limit")
        if not re.fullmatch(r"[A-Za-z0-9()=#+\-']+", text):
            raise CondensedError("unsupported_condensed_character")
        self.text = text
        self.i = 0
        self.b = Builder()
        self.segments = []

    def number(self):
        m = re.match(r"\d+", self.text[self.i :])
        if not m:
            return 1
        self.i += len(m[0])
        n = int(m[0])
        if not 1 <= n <= MAX_REPEAT:
            raise CondensedError("condensed_repeat_limit")
        return n

    def group_text(self):
        start = self.i
        level = 0
        while self.i < len(self.text):
            c = self.text[self.i]
            self.i += 1
            if c == "(":
                level += 1
            elif c == ")":
                level -= 1
                if level == 0:
                    return self.text[start + 1 : self.i - 1]
        raise CondensedError("unclosed_condensed_parenthesis")

    def unit(self):
        start = self.i
        tail = self.text[self.i :]
        # Prefer meaningful condensed atom runs; explicit H counts are fixed.
        atom_match = re.match(r"(Si|Cl|Br|C|N|O|S|P|B|F|I|H)(H(\d*)|D(\d*))?", tail)
        # Named aliases containing lower-case letters must be recognized as whole
        # spellings (Ph, Me, Boc); never accept an arbitrary SMILES in this parser.
        aliases = sorted(
            (k for k in (LOOKUP or {}) if len(k) > 1 and tail.startswith(k)), key=len, reverse=True
        )
        # Table templates are reusable tokens inside a longer expression. Try only
        # bounded prefixes; matching does not consult molecular reference labels.
        if VARIABLE_MATCH:
            dynamic = [
                tail[:end]
                for end in range(min(len(tail), 256), 1, -1)
                if VARIABLE_MATCH(tail[:end])
            ]
            aliases = sorted(set(aliases + dynamic), key=len, reverse=True)
        if aliases and (not atom_match or len(aliases[0]) > len(atom_match[0])):
            label = aliases[0]
            f = alias_fragment(label)
            self.i += len(label)
            first, last, ports = self.b.append(f)
            self.segments.append(label)
            return first, last
        if VARIABLE_TOKEN and (variable := VARIABLE_TOKEN.match(tail)):
            label = variable[0]
            self.i += len(label)
            root = self.b.query(label)
            self.segments.append(label)
            return root, root
        if not atom_match:
            raise CondensedError("unsupported_condensed_token_at:" + tail[:24])
        token = atom_match[0]
        symbol = atom_match[1]
        h = int(atom_match[3] or "1") if atom_match[2] and atom_match[2].startswith("H") else 0
        ds = int(atom_match[4] or "1") if atom_match[2] and atom_match[2].startswith("D") else 0
        self.i += len(token)
        charge = 0
        if self.i < len(self.text) and self.text[self.i] == "+":
            charge = 1
            self.i += 1
        cap = 4 if symbol == "N" and charge == 1 else CAPS[symbol]
        root = self.b.atom(symbol, h, charge, cap)
        for _ in range(ds):
            self.b.bond(root, self.b.atom("H", isotope=2))
        # CF2/CF3, CCl3 etc are branches on C, not a chain of halogens.
        halogens = 0
        if symbol == "C":
            while m := re.match(r"(F|Cl|Br|I)(\d*)", self.text[self.i :]):
                self.i += len(m[0])
                n = int(m[2] or "1")
                halogens += n
                if n > 4:
                    raise CondensedError("condensed_halogen_count")
                for _ in range(n):
                    self.b.bond(root, self.b.atom(m[1]))
        if (
            symbol == "C"
            and not h
            and not ds
            and not halogens
            and self.i < len(self.text)
            and self.text[self.i] == "O"
        ):
            # Conventional condensed CO / COO carbonyl; an explicit C-O suppresses it.
            # Never consume the O of OH as a second unmarked chain oxygen accidentally.
            self.i += 1
            self.b.bond(root, self.b.atom("O"), 2)
        elif symbol == "C" and h == 1 and self.text[self.i :] == "O":
            self.i += 1
            self.b.bond(root, self.b.atom("O"), 2)
        elif symbol == "S" and self.text[self.i :].startswith("O2"):
            self.i += 2
            self.b.caps[root] = 6
            for _ in range(2):
                self.b.bond(root, self.b.atom("O"), 2)
        self.segments.append(self.text[start : self.i])
        return root, root

    def run(self, allow_complete=False):
        first = current = None
        pending = 1
        while self.i < len(self.text):
            c = self.text[self.i]
            if c in "-=#":
                if current is None or pending != 1:
                    raise CondensedError("misplaced_condensed_bond")
                pending = {"-": 1, "=": 2, "#": 3}[c]
                self.i += 1
                if self.i == len(self.text):
                    raise CondensedError("incomplete_condensed_bond")
                continue
            if c == "(":
                inner = self.group_text()
                n = self.number()
                f = parse_condensed(inner)
                ports = list(f.ports)
                if len(ports) == 1:
                    if current is None:
                        if n != 1:
                            raise CondensedError("leading_repeated_monovalent_group_ambiguous")
                        en, ex, ps = self.b.append(f)
                        first = current = ps[0]
                    else:
                        for _ in range(n):
                            en, ex, ps = self.b.append(f)
                            self.b.bond(current, ps[0], pending)
                elif len(ports) == 2:
                    # Repeated two-port units make a linear chain. Two ports at the same atom
                    # are valid (CH2); otherwise textual entry/exit must be distinct endpoints.
                    for _ in range(n):
                        en, ex, ps = self.b.append(f)
                        if ps[0] != ps[1] and set(ps) != {en, ex}:
                            raise CondensedError("ambiguous_repeat_port_order")
                        entry = en if en in ps else ps[0]
                        exit = ex if ex in ps else ps[-1]
                        if current is None:
                            first = entry
                        else:
                            self.b.bond(current, entry, pending)
                        current = exit
                        pending = 1
                else:
                    raise CondensedError("ambiguous_condensed_group")
                self.segments.append("(" + inner + ")" + (str(n) if n != 1 else ""))
                pending = 1
                continue
            en, ex = self.unit()
            if first is None:
                first = en
            if current is not None:
                self.b.bond(current, en, pending)
            current = ex
            pending = 1
        if first is None:
            raise CondensedError("empty_condensed_formula")
        return self.b.finish(first, current, self.segments, allow_complete)


@lru_cache(maxsize=2048)
def parse_cached(text, allow_complete=False):
    try:
        return Parser(text).run(allow_complete), None
    except (ValueError, RuntimeError, KeyError, IndexError) as e:
        return None, str(e)


def component_fragment(text):
    """Only a top-level detached label may have no open valences."""
    text = normalize(text)
    if not candidate(text):
        return None
    return parse_cached(text, allow_complete=True)[0]


def parse_condensed(text):
    text = normalize(text)
    if ELLIPSIS.search(text):
        raise CondensedError("incomplete_condensed_formula_ellipsis")
    fragment, error = parse_cached(text)
    if fragment is None:
        raise CondensedError(error)
    return fragment


def inspect_condensed(text):
    match = ELLIPSIS.search(text)
    prefix = text[: match.start()] if match else text
    f = parse_condensed(prefix)
    segments = []
    i = 0
    while i < len(f.segments):
        if f.segments[i] == "CO" and i + 1 < len(f.segments) and f.segments[i + 1] == "O":
            segments.append("COO")
            i += 2
        else:
            segments.append(f.segments[i])
            i += 1
    return {
        "status": "partial" if match else "complete_fragment",
        "input": text,
        "parsed_prefix": prefix,
        "segments": list(f.segments),
        "structural_segments": segments,
        "linearized_formula": "-".join(segments) + ("-..." if match else ""),
        "attachment_atoms": list(f.ports),
        "attachment_count": len(f.ports),
        "fragment_smiles_with_explicit_ports": f.capped_smiles,
        "query_label_map": {
            str(a.GetAtomMapNum()): a.GetProp("atomLabel")
            for a in f.mol.GetAtoms()
            if a.HasProp("atomLabel")
        },
        "atoms": f.mol.GetNumAtoms(),
        "note": "Ellipsis is not expanded into a fabricated molecule."
        if match
        else "Ports must be bound to the actual external Mol-JSON neighbors.",
    }

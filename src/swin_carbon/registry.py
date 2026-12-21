"""User-defined public bond IDs; classifier channels are never public IDs."""

from dataclasses import dataclass


@dataclass(frozen=True)
class BondType:
    id: int
    name: str
    direction: str = "undirected"
    wild_id: int | None = None
    requires_attachment_region: bool = False


BONDS = {
    1: BondType(1, "single", wild_id=1),
    2: BondType(2, "double", wild_id=2),
    3: BondType(3, "triple", wild_id=3),
    4: BondType(4, "aromatic", wild_id=4),
    5: BondType(5, "solid_wedge", "narrow_to_wide", 5),
    6: BondType(6, "hashed_wedge", "narrow_to_wide", 6),
    7: BondType(7, "any", wild_id=7),
    8: BondType(8, "bold", wild_id=15),
    # Edges with the same start are alternative sites for ONE attachment.
    9: BondType(9, "unlocalized", "group_to_candidate"),
    10: BondType(10, "wavy", wild_id=13),
    11: BondType(11, "crossed_double", wild_id=14),
    12: BondType(12, "dative", "donor_to_acceptor", 11),
    13: BondType(13, "hashed", "undirected"),
    14: BondType(14, "arc", "undirected"),
}
LEGACY_BONDS = tuple(range(1, 14))
ACTIVE_BONDS = (*LEGACY_BONDS, 14)
REGISTRY_VERSION = "carbon14-user-bonds-1-14-arc-v4"


def class_mapping(active=ACTIVE_BONDS):
    active = tuple(active)
    if len(set(active)) != len(active) or any(t not in BONDS for t in active):
        raise ValueError("Invalid or duplicate active bond IDs")
    return (None, *active)


def public_to_class(bond_id, active=ACTIVE_BONDS):
    return class_mapping(active).index(bond_id)


def class_to_public(index, active=ACTIVE_BONDS):
    return class_mapping(active)[index]

"""只读竞技场配合字典与离线卡牌文本语义表加载器（零外部依赖）。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

RACE_NAMES: tuple[str, ...] = (
    "BEAST",
    "MECH",
    "UNDEAD",
    "PIRATE",
    "ELEMENTAL",
    "DRAGON",
    "DEMON",
    "MURLOC",
    "NAGA",
    "TOTEM",
    "ALL",
)
RACE_INDEX: dict[str, int] = {r: i for i, r in enumerate(RACE_NAMES)}

SPELL_SCHOOL_NAMES: tuple[str, ...] = (
    "ARCANE",
    "FIRE",
    "FROST",
    "NATURE",
    "HOLY",
    "SHADOW",
    "FEL",
)
SPELL_SCHOOL_INDEX: dict[str, int] = {s: i for i, s in enumerate(SPELL_SCHOOL_NAMES)}

MECHANIC_NAMES: tuple[str, ...] = (
    "BATTLECRY",
    "DEATHRATTLE",
    "TAUNT",
    "DISCOVER",
    "RUSH",
    "LIFESTEAL",
    "DIVINE_SHIELD",
    "REBORN",
    "FORGE",
    "EXCAVATE",
    "QUICKDRAW",
    "TITAN",
    "SECRET",
    "SPELLPOWER",
    "OVERLOAD",
    "COMBO",
    "CHOOSE_ONE",
    "TRADEABLE",
)
MECHANIC_INDEX: dict[str, int] = {m: i for i, m in enumerate(MECHANIC_NAMES)}


@dataclass(frozen=True)
class CardSynergyMeta:
    card_id: str
    mana_cost: int
    attack: int
    health: int
    durability: int
    card_type: str
    rarity: str
    card_class: str
    blood_runes: int
    frost_runes: int
    unholy_runes: int
    is_old_god: bool
    races: tuple[str, ...]
    spell_school: str
    mechanics: tuple[str, ...]
    enabler_conds: frozenset[int]
    payoff_conds: frozenset[int]
    is_fs_covered: bool


class ArenaSynergyDict:
    def __init__(self, cards: dict[str, CardSynergyMeta]) -> None:
        self.cards = cards

    @classmethod
    def load(cls, path: str | Path) -> "ArenaSynergyDict":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        cards: dict[str, CardSynergyMeta] = {}
        for cid, row in raw.get("cards", {}).items():
            cards[cid] = CardSynergyMeta(
                card_id=cid,
                mana_cost=int(row.get("mana_cost", 0)),
                attack=int(row.get("attack", 0)),
                health=int(row.get("health", 0)),
                durability=int(row.get("durability", 0)),
                card_type=str(row.get("card_type", "MINION")),
                rarity=str(row.get("rarity", "COMMON")),
                card_class=str(row.get("card_class", "NEUTRAL")),
                blood_runes=int(row.get("blood_runes", 0)),
                frost_runes=int(row.get("frost_runes", 0)),
                unholy_runes=int(row.get("unholy_runes", 0)),
                is_old_god=bool(row.get("is_old_god", False)),
                races=tuple(row.get("races", ())),
                spell_school=str(row.get("spell_school") or ""),
                mechanics=tuple(row.get("mechanics", ())),
                enabler_conds=frozenset(int(x) for x in row.get("enabler_conds", ())),
                payoff_conds=frozenset(int(x) for x in row.get("payoff_conds", ())),
                is_fs_covered=bool(row.get("is_fs_covered", False)),
            )
        return cls(cards=cards)

    def get(self, card_id: str) -> CardSynergyMeta | None:
        m = self.cards.get(card_id)
        if m is not None:
            return m
        alt = card_id[5:] if card_id.startswith("CORE_") else f"CORE_{card_id}"
        return self.cards.get(alt)

    def card_costs(self) -> dict[str, int]:
        return {cid: m.mana_cost for cid, m in self.cards.items()}

    def compute_deck_synergy(
        self,
        candidate_id: str,
        drafted_ids: Sequence[str],
    ) -> tuple[int, int, int, bool]:
        cand_meta = self.get(candidate_id)
        if cand_meta is None:
            return 0, 0, 0, False
        cand_payoffs = cand_meta.payoff_conds
        cand_enablers = cand_meta.enabler_conds
        fwd = 0
        rev = 0
        mutual = 0
        for did in drafted_ids:
            d_meta = self.get(did)
            if d_meta is None:
                continue
            is_fwd = bool(cand_payoffs and (cand_payoffs & d_meta.enabler_conds))
            is_rev = bool(d_meta.payoff_conds and (d_meta.payoff_conds & cand_enablers))
            if is_fwd:
                fwd += 1
            if is_rev:
                rev += 1
            if is_fwd and is_rev:
                mutual += 1
        return fwd, rev, mutual, cand_meta.is_fs_covered


class CardTextEmbeddingTable:
    def __init__(self, card_ids: list[str], embeddings: np.ndarray) -> None:
        self.card_ids = card_ids
        self.embeddings = embeddings.astype(np.float32)
        self.card_to_idx: dict[str, int] = {cid: i + 1 for i, cid in enumerate(card_ids)}

    @property
    def vocab_size(self) -> int:
        return int(self.embeddings.shape[0])

    @classmethod
    def load(cls, path: str | Path) -> "CardTextEmbeddingTable":
        data = np.load(str(path), allow_pickle=True)
        card_ids = [str(x) for x in data["card_ids"].tolist()]
        embeddings = data["embeddings"].astype(np.float32)
        return cls(card_ids=card_ids, embeddings=embeddings)

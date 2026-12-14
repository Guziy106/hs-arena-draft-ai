"""只读卡牌中文名与英雄皮肤映射仓库（从精简缓存 overlay_card_names.json 加载）。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CLASS_ZH_NAMES: dict[str, str] = {
    "DEATHKNIGHT": "死亡骑士",
    "DEMONHUNTER": "恶魔猎手",
    "DRUID": "德鲁伊",
    "HUNTER": "猎人",
    "MAGE": "法师",
    "PALADIN": "圣骑士",
    "PRIEST": "牧师",
    "ROGUE": "潜行者",
    "SHAMAN": "萨满祭司",
    "WARLOCK": "术士",
    "WARRIOR": "战士",
    "NEUTRAL": "中立",
}

HERO_PREFIX_FALLBACK: dict[str, str] = {
    "HERO_01": "WARRIOR",
    "HERO_02": "SHAMAN",
    "HERO_03": "ROGUE",
    "HERO_04": "PALADIN",
    "HERO_05": "HUNTER",
    "HERO_06": "DRUID",
    "HERO_07": "WARLOCK",
    "HERO_08": "MAGE",
    "HERO_09": "PRIEST",
    "HERO_10": "DEMONHUNTER",
    "HERO_11": "DEATHKNIGHT",
}


@dataclass(frozen=True)
class CardDisplayInfo:
    card_id: str
    name_zh: str
    name_en: str
    cost: int
    card_class: str
    rarity: str


class CardDisplayStore:
    def __init__(self, cards: dict[str, dict[str, Any]], heroes: dict[str, dict[str, Any]]) -> None:
        self._cards = cards
        self._heroes = heroes

    @classmethod
    def load(cls, cache_path: str | Path) -> "CardDisplayStore":
        data = json.loads(Path(cache_path).read_text(encoding="utf-8"))
        return cls(cards=data.get("cards", {}), heroes=data.get("heroes", {}))

    def get_card(self, card_id: str) -> CardDisplayInfo:
        row = self._cards.get(card_id)
        if row is not None:
            return CardDisplayInfo(
                card_id=card_id,
                name_zh=row.get("zh") or row.get("en") or card_id,
                name_en=row.get("en") or card_id,
                cost=int(row.get("cost", 0)),
                card_class=str(row.get("cls", "NEUTRAL")),
                rarity=str(row.get("rarity", "COMMON")),
            )
        return CardDisplayInfo(
            card_id=card_id,
            name_zh=card_id,
            name_en=card_id,
            cost=0,
            card_class="NEUTRAL",
            rarity="COMMON",
        )

    def resolve_hero_class(self, hero_card_id: str | None) -> str | None:
        if not hero_card_id:
            return None
        row = self._heroes.get(hero_card_id) or self._cards.get(hero_card_id)
        if row is not None and row.get("cls") in CLASS_ZH_NAMES and row.get("cls") != "NEUTRAL":
            return str(row["cls"])
        upper = hero_card_id.upper()
        for prefix, cls_name in HERO_PREFIX_FALLBACK.items():
            if upper.startswith(prefix):
                return cls_name
        return None

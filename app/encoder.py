"""独立无 PyTorch 依赖的 Draft Set-Transformer 特征编码器（Block A / B / C）。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from app.firestone_compact import CompactFirestoneStore
from app.synergy_compact import (
    ArenaSynergyDict,
    CardTextEmbeddingTable,
    MECHANIC_INDEX,
    MECHANIC_NAMES,
    RACE_INDEX,
    RACE_NAMES,
    SPELL_SCHOOL_INDEX,
    SPELL_SCHOOL_NAMES,
)

ALL_ARENA_CLASSES: tuple[str, ...] = (
    "DEATHKNIGHT",
    "DEMONHUNTER",
    "DRUID",
    "HUNTER",
    "MAGE",
    "PALADIN",
    "PRIEST",
    "ROGUE",
    "SHAMAN",
    "WARLOCK",
    "WARRIOR",
)

MAX_DRAFTED_LEN = 29
NUM_CANDIDATES = 3

CARD_TYPE_ORDER: tuple[str, ...] = ("MINION", "SPELL", "WEAPON", "LOCATION", "HERO")
CARD_TYPE_IDX: dict[str, int] = {t: i for i, t in enumerate(CARD_TYPE_ORDER)}

RARITY_ORDER: tuple[str, ...] = ("COMMON", "RARE", "EPIC", "LEGENDARY")
RARITY_IDX: dict[str, int] = {r: i for i, r in enumerate(RARITY_ORDER)}

CLASS_TO_IDX: dict[str, int] = {c: i for i, c in enumerate(ALL_ARENA_CLASSES)}

CARD_BASE_DIM = 26
CARD_XML_TAG_DIM = len(RACE_NAMES) + len(SPELL_SCHOOL_NAMES) + len(MECHANIC_NAMES)
BLOCK_A_STATIC_DIM = CARD_BASE_DIM + CARD_XML_TAG_DIM  # 62

BLOCK_B_BASE_DIM = 12
BLOCK_B_REL_DIM = 4
BLOCK_B_DIM = BLOCK_B_BASE_DIM + BLOCK_B_REL_DIM  # 16

NUM_CURVE_BUCKETS = 7
GLOBAL_CTX_DIM = len(ALL_ARENA_CLASSES) + 2 + 3 + 1 + NUM_CURVE_BUCKETS * 2  # 31
CAND_INTER_DIM = 2 + 6 + 8  # 16


def _curve_bucket_7(cost: int) -> int:
    if cost <= 1:
        return 0
    if cost >= 7:
        return 6
    return cost - 1


@dataclass
class EncodedDraftStep:
    global_ctx: np.ndarray
    drafted_card_idx: np.ndarray
    drafted_static: np.ndarray
    drafted_block_b: np.ndarray
    drafted_mask: np.ndarray
    cand_card_idx: np.ndarray
    cand_static: np.ndarray
    cand_block_b: np.ndarray
    cand_inter: np.ndarray
    legal_mask: np.ndarray


class DraftFeatureEncoder:
    def __init__(
        self,
        emb_table: CardTextEmbeddingTable,
        prior_store: CompactFirestoneStore,
        synergy_dict: ArenaSynergyDict,
    ) -> None:
        self.emb_table = emb_table
        self.prior_store = prior_store
        self.synergy_dict = synergy_dict
        self._card_costs = synergy_dict.card_costs()

        vocab_size = emb_table.vocab_size
        self._static_table = np.zeros((vocab_size, BLOCK_A_STATIC_DIM), dtype=np.float32)
        self._block_b_tables: dict[str, np.ndarray] = {}
        self._purity_tables: dict[str, np.ndarray] = {}

        self._build_static_table()
        self._build_prior_tables()

    def _lookup_card_idx(self, card_id: str) -> int:
        idx = self.emb_table.card_to_idx.get(card_id, 0)
        if idx == 0:
            alt = card_id[5:] if card_id.startswith("CORE_") else f"CORE_{card_id}"
            idx = self.emb_table.card_to_idx.get(alt, 0)
        return idx

    def _build_static_table(self) -> None:
        for cid, idx in self.emb_table.card_to_idx.items():
            meta = self.synergy_dict.get(cid)
            if meta is None:
                continue
            vec = np.zeros(BLOCK_A_STATIC_DIM, dtype=np.float32)
            vec[0] = min(max(meta.mana_cost, 0), 10) / 10.0
            c_oh = min(max(meta.mana_cost, 0), 7)
            vec[1 + c_oh] = 1.0
            vec[9] = min(max(meta.attack, 0), 12) / 12.0
            vec[10] = min(max(meta.health, 0), 12) / 12.0
            vec[11] = min(max(meta.durability, 0), 6) / 6.0
            t_idx = CARD_TYPE_IDX.get(meta.card_type)
            if t_idx is not None:
                vec[12 + t_idx] = 1.0
            r_idx = RARITY_IDX.get(meta.rarity)
            if r_idx is not None:
                vec[17 + r_idx] = 1.0
            vec[21] = 0.0 if meta.card_class == "NEUTRAL" else 1.0
            vec[22] = meta.blood_runes / 3.0
            vec[23] = meta.frost_runes / 3.0
            vec[24] = meta.unholy_runes / 3.0
            vec[25] = 1.0 if meta.is_old_god else 0.0

            off = CARD_BASE_DIM
            for r in meta.races:
                ri = RACE_INDEX.get(r)
                if ri is not None:
                    vec[off + ri] = 1.0
            off += len(RACE_NAMES)
            si = SPELL_SCHOOL_INDEX.get(meta.spell_school)
            if si is not None:
                vec[off + si] = 1.0
            off += len(SPELL_SCHOOL_NAMES)
            for m in meta.mechanics:
                mi = MECHANIC_INDEX.get(m)
                if mi is not None:
                    vec[off + mi] = 1.0
            self._static_table[idx] = vec

    def _build_prior_tables(self) -> None:
        self.prior_store.compute_cost_bucket_priors(card_costs=self._card_costs)
        vocab_size = self.emb_table.vocab_size
        classes = list(ALL_ARENA_CLASSES) + ["ALL"]
        for cls in classes:
            b_table = np.zeros((vocab_size, BLOCK_B_BASE_DIM), dtype=np.float32)
            w_table = np.zeros(vocab_size, dtype=np.float32)
            for cid, idx in self.emb_table.card_to_idx.items():
                meta = self.synergy_dict.get(cid)
                cost = meta.mana_cost if meta is not None else None
                sp = self.prior_store.get_smoothed_priors(
                    cid,
                    hero_class=cls,
                    mana_cost=cost,
                    card_costs=self._card_costs,
                )
                b_table[idx] = sp.to_block_b_tuple()
                w_table[idx] = sp.curve_purity_weight
            self._block_b_tables[cls] = b_table
            self._purity_tables[cls] = w_table

    def encode_step(
        self,
        hero_class: str,
        pick_index: int,
        drafted_card_ids: Sequence[str],
        candidate_ids: Sequence[str],
        legal_mask: Sequence[bool] | None = None,
    ) -> EncodedDraftStep:
        cls = hero_class.upper()
        b_table = self._block_b_tables.get(cls, self._block_b_tables["ALL"])
        w_table = self._purity_tables.get(cls, self._purity_tables["ALL"])

        n_drafted = min(len(drafted_card_ids), MAX_DRAFTED_LEN)
        drafted_slice = list(drafted_card_ids[:n_drafted])

        drafted_card_idx = np.zeros(MAX_DRAFTED_LEN, dtype=np.int64)
        drafted_static = np.zeros((MAX_DRAFTED_LEN, BLOCK_A_STATIC_DIM), dtype=np.float32)
        drafted_block_b = np.zeros((MAX_DRAFTED_LEN, BLOCK_B_DIM), dtype=np.float32)
        drafted_mask = np.zeros(MAX_DRAFTED_LEN, dtype=bool)

        hard_curve = np.zeros(NUM_CURVE_BUCKETS, dtype=np.float32)
        soft_curve = np.zeros(NUM_CURVE_BUCKETS, dtype=np.float32)

        max_blood = max_frost = max_unholy = drafted_old_gods = 0
        race_counts: dict[str, int] = {}
        school_counts: dict[str, int] = {}
        n_minions = n_spells = n_weapons = n_deathrattle = n_battlecry = n_exc_forge = 0

        for i, cid in enumerate(drafted_slice):
            cidx = self._lookup_card_idx(cid)
            drafted_card_idx[i] = cidx
            drafted_static[i] = self._static_table[cidx]
            drafted_block_b[i, :BLOCK_B_BASE_DIM] = b_table[cidx]
            drafted_mask[i] = True

            meta = self.synergy_dict.get(cid)
            if meta is not None:
                cb = _curve_bucket_7(meta.mana_cost)
                hard_curve[cb] += 1.0
                soft_curve[cb] += float(w_table[cidx])
                if cls == "DEATHKNIGHT":
                    max_blood = max(max_blood, meta.blood_runes)
                    max_frost = max(max_frost, meta.frost_runes)
                    max_unholy = max(max_unholy, meta.unholy_runes)
                if meta.is_old_god:
                    drafted_old_gods += 1
                if meta.card_type == "MINION":
                    n_minions += 1
                elif meta.card_type == "SPELL":
                    n_spells += 1
                elif meta.card_type == "WEAPON":
                    n_weapons += 1
                for r in meta.races:
                    race_counts[r] = race_counts.get(r, 0) + 1
                if meta.spell_school:
                    school_counts[meta.spell_school] = school_counts.get(meta.spell_school, 0) + 1
                if "DEATHRATTLE" in meta.mechanics:
                    n_deathrattle += 1
                if "BATTLECRY" in meta.mechanics:
                    n_battlecry += 1
                if ("EXCAVATE" in meta.mechanics) or ("FORGE" in meta.mechanics):
                    n_exc_forge += 1

        global_ctx = np.zeros(GLOBAL_CTX_DIM, dtype=np.float32)
        cls_idx = CLASS_TO_IDX.get(cls)
        if cls_idx is not None:
            global_ctx[cls_idx] = 1.0
        off = len(ALL_ARENA_CLASSES)
        global_ctx[off] = min(max(pick_index, 0), 29) / 29.0
        global_ctx[off + 1] = max(0, 30 - n_drafted) / 30.0
        global_ctx[off + 2] = max_blood / 3.0
        global_ctx[off + 3] = max_frost / 3.0
        global_ctx[off + 4] = max_unholy / 3.0
        global_ctx[off + 5] = 1.0 if drafted_old_gods >= 1 else 0.0
        off += 6
        global_ctx[off : off + NUM_CURVE_BUCKETS] = np.clip(hard_curve / 10.0, 0.0, 1.5)
        global_ctx[off + NUM_CURVE_BUCKETS : off + NUM_CURVE_BUCKETS * 2] = np.clip(
            soft_curve / 10.0, 0.0, 1.5
        )

        cand_card_idx = np.zeros(NUM_CANDIDATES, dtype=np.int64)
        cand_static = np.zeros((NUM_CANDIDATES, BLOCK_A_STATIC_DIM), dtype=np.float32)
        cand_block_b = np.zeros((NUM_CANDIDATES, BLOCK_B_DIM), dtype=np.float32)
        cand_inter = np.zeros((NUM_CANDIDATES, CAND_INTER_DIM), dtype=np.float32)

        deck_denom = float(max(1, n_drafted))
        deck_ratios = (
            n_minions / deck_denom,
            n_spells / deck_denom,
            n_weapons / deck_denom,
            n_deathrattle / deck_denom,
            n_battlecry / deck_denom,
            n_exc_forge / deck_denom,
        )

        for j in range(NUM_CANDIDATES):
            cid = candidate_ids[j] if j < len(candidate_ids) else ""
            cidx = self._lookup_card_idx(cid) if cid else 0
            cand_card_idx[j] = cidx
            cand_static[j] = self._static_table[cidx]
            cand_block_b[j, :BLOCK_B_BASE_DIM] = b_table[cidx]

            meta = self.synergy_dict.get(cid) if cid else None
            if meta is not None:
                cb = _curve_bucket_7(meta.mana_cost)
                cand_inter[j, 0] = min(hard_curve[cb] / 10.0, 1.5)
                cand_inter[j, 1] = min(soft_curve[cb] / 10.0, 1.5)
                fwd, rev, mut, is_cov = self.synergy_dict.compute_deck_synergy(cid, drafted_slice)
                cand_inter[j, 2] = min(fwd, 10) / 10.0
                cand_inter[j, 3] = min(rev, 10) / 10.0
                cand_inter[j, 4] = 1.0 if fwd > 0 else 0.0
                cand_inter[j, 5] = 1.0 if rev > 0 else 0.0
                cand_inter[j, 6] = min(mut, 10) / 10.0
                cand_inter[j, 7] = 1.0 if is_cov else 0.0

                same_race = 0
                if meta.races:
                    if "ALL" in meta.races:
                        same_race = sum(race_counts.values())
                    else:
                        same_race = sum(race_counts.get(r, 0) for r in meta.races) + race_counts.get(
                            "ALL", 0
                        )
                same_school = school_counts.get(meta.spell_school, 0) if meta.spell_school else 0
                cand_inter[j, 8] = min(same_race, 10) / 10.0
                cand_inter[j, 9] = min(same_school, 10) / 10.0
            cand_inter[j, 10:16] = deck_ratios

        d_wr = cand_block_b[:, 1]
        dr_wr = cand_block_b[:, 2]
        pr = cand_block_b[:, 3]
        oc_d = cand_block_b[:, 8]
        mean_pr = float(pr.mean())
        mean_oc = float(oc_d.mean())
        for j in range(NUM_CANDIDATES):
            others = [k for k in range(NUM_CANDIDATES) if k != j]
            cand_block_b[j, 12] = float(d_wr[j] - max(d_wr[others[0]], d_wr[others[1]]))
            cand_block_b[j, 13] = float(dr_wr[j] - max(dr_wr[others[0]], dr_wr[others[1]]))
            cand_block_b[j, 14] = float(pr[j] - mean_pr)
            cand_block_b[j, 15] = float(oc_d[j] - mean_oc)

        if legal_mask is not None:
            lmask = np.asarray(legal_mask, dtype=bool)
        else:
            lmask = np.ones(NUM_CANDIDATES, dtype=bool)
            for j in range(NUM_CANDIDATES):
                cid = candidate_ids[j] if j < len(candidate_ids) else ""
                meta = self.synergy_dict.get(cid) if cid else None
                if meta is None:
                    continue
                if cls == "DEATHKNIGHT":
                    if (
                        max(max_blood, meta.blood_runes)
                        + max(max_frost, meta.frost_runes)
                        + max(max_unholy, meta.unholy_runes)
                        > 3
                    ):
                        lmask[j] = False
                if drafted_old_gods >= 1 and meta.is_old_god:
                    lmask[j] = False
            if not lmask.any():
                lmask[:] = True

        return EncodedDraftStep(
            global_ctx=global_ctx,
            drafted_card_idx=drafted_card_idx,
            drafted_static=drafted_static,
            drafted_block_b=drafted_block_b,
            drafted_mask=drafted_mask,
            cand_card_idx=cand_card_idx,
            cand_static=cand_static,
            cand_block_b=cand_block_b,
            cand_inter=cand_inter,
            legal_mask=lmask,
        )

"""独立无 PyTorch 依赖的 Draft Set-Transformer 特征编码器（Block A / B / C）。"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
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

MAX_DRAFTED_LEN = 39
NUM_CANDIDATES = 3
MAX_PKG_CARDS = 3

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
    cand_pkg_card_idx: np.ndarray = field(
        default_factory=lambda: np.zeros((NUM_CANDIDATES, MAX_PKG_CARDS), dtype=np.int64)
    )
    cand_pkg_static: np.ndarray = field(
        default_factory=lambda: np.zeros(
            (NUM_CANDIDATES, MAX_PKG_CARDS, BLOCK_A_STATIC_DIM), dtype=np.float32
        )
    )
    cand_pkg_block_b: np.ndarray = field(
        default_factory=lambda: np.zeros(
            (NUM_CANDIDATES, MAX_PKG_CARDS, BLOCK_B_DIM), dtype=np.float32
        )
    )
    cand_pkg_mask: np.ndarray = field(
        default_factory=lambda: np.zeros((NUM_CANDIDATES, MAX_PKG_CARDS), dtype=bool)
    )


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
        candidate_pkg_cards: Sequence[Sequence[str]] | None = None,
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

        cand_pkg_card_idx = np.zeros((NUM_CANDIDATES, MAX_PKG_CARDS), dtype=np.int64)
        cand_pkg_static = np.zeros(
            (NUM_CANDIDATES, MAX_PKG_CARDS, BLOCK_A_STATIC_DIM), dtype=np.float32
        )
        cand_pkg_block_b = np.zeros(
            (NUM_CANDIDATES, MAX_PKG_CARDS, BLOCK_B_DIM), dtype=np.float32
        )
        cand_pkg_mask = np.zeros((NUM_CANDIDATES, MAX_PKG_CARDS), dtype=bool)
        if candidate_pkg_cards is not None:
            for j in range(min(NUM_CANDIDATES, len(candidate_pkg_cards))):
                pkg_list = candidate_pkg_cards[j]
                if not pkg_list:
                    continue
                slot_k = 0
                for raw_pcid in pkg_list:
                    if slot_k >= MAX_PKG_CARDS:
                        break
                    pcid = str(raw_pcid or "").strip()
                    if not pcid:
                        continue
                    pidx = self._lookup_card_idx(pcid)
                    cand_pkg_card_idx[j, slot_k] = pidx
                    cand_pkg_static[j, slot_k] = self._static_table[pidx]
                    cand_pkg_block_b[j, slot_k, :BLOCK_B_BASE_DIM] = b_table[pidx]
                    cand_pkg_mask[j, slot_k] = True
                    slot_k += 1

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
            cand_pkg_card_idx=cand_pkg_card_idx,
            cand_pkg_static=cand_pkg_static,
            cand_pkg_block_b=cand_pkg_block_b,
            cand_pkg_mask=cand_pkg_mask,
        )


MAX_CUT_POOL_LEN = 45
CUT_EXTRA_DIM = 14


@dataclass
class EncodedCutPool:
    global_ctx: np.ndarray
    card_idx: np.ndarray
    card_static: np.ndarray
    card_block_b: np.ndarray
    card_inter: np.ndarray
    card_extra: np.ndarray
    pool_mask: np.ndarray
    pool_len: int
    num_cuts: int


def _average_rank_pct(values: np.ndarray) -> np.ndarray:
    """置换不变的升序平均秩百分位（范围 [0, 1]，同值严格获得相同百分位）。"""
    n = len(values)
    if n <= 1:
        return np.zeros(n, dtype=np.float32)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    sorted_vals = values[order]
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(float(sorted_vals[j]) - float(sorted_vals[i])) <= 1e-12:
            j += 1
        avg_r = 0.5 * (i + j - 1)
        ranks[order[i:j]] = avg_r
        i = j
    return (ranks / float(n - 1)).astype(np.float32)


class CutFeatureEncoder:
    """复用 DraftFeatureEncoder 预计算表的待删卡池编码器（纯 NumPy，零破坏原 3 选 1）。"""

    def __init__(self, base_encoder: DraftFeatureEncoder) -> None:
        self.base = base_encoder

    def encode_pool(
        self,
        hero_class: str,
        pool_card_ids: Sequence[str],
        num_cuts: int = 5,
    ) -> EncodedCutPool:
        cls = hero_class.upper()
        b_table = self.base._block_b_tables.get(cls, self.base._block_b_tables["ALL"])
        w_table = self.base._purity_tables.get(cls, self.base._purity_tables["ALL"])

        pool_list = list(pool_card_ids[:MAX_CUT_POOL_LEN])
        n = len(pool_list)

        card_idx = np.zeros(MAX_CUT_POOL_LEN, dtype=np.int64)
        card_static = np.zeros((MAX_CUT_POOL_LEN, BLOCK_A_STATIC_DIM), dtype=np.float32)
        card_block_b = np.zeros((MAX_CUT_POOL_LEN, BLOCK_B_DIM), dtype=np.float32)
        card_inter = np.zeros((MAX_CUT_POOL_LEN, CAND_INTER_DIM), dtype=np.float32)
        card_extra = np.zeros((MAX_CUT_POOL_LEN, CUT_EXTRA_DIM), dtype=np.float32)
        pool_mask = np.zeros(MAX_CUT_POOL_LEN, dtype=bool)

        hard_curve = np.zeros(NUM_CURVE_BUCKETS, dtype=np.float32)
        soft_curve = np.zeros(NUM_CURVE_BUCKETS, dtype=np.float32)

        max_blood = 0
        max_frost = 0
        max_unholy = 0
        old_god_count = 0

        race_counts: dict[str, int] = {}
        school_counts: dict[str, int] = {}
        n_minions = 0
        n_spells = 0
        n_weapons = 0
        n_deathrattle = 0
        n_battlecry = 0
        n_exc_forge = 0

        copy_counts = Counter(pool_list)
        metas = []

        for i, cid in enumerate(pool_list):
            cidx = self.base._lookup_card_idx(cid)
            card_idx[i] = cidx
            card_static[i] = self.base._static_table[cidx]
            card_block_b[i, :BLOCK_B_BASE_DIM] = b_table[cidx]
            pool_mask[i] = True

            meta = self.base.synergy_dict.get(cid)
            metas.append(meta)
            if meta is not None:
                cb = _curve_bucket_7(meta.mana_cost)
                hard_curve[cb] += 1.0
                soft_curve[cb] += float(w_table[cidx])

                if cls == "DEATHKNIGHT":
                    max_blood = max(max_blood, meta.blood_runes)
                    max_frost = max(max_frost, meta.frost_runes)
                    max_unholy = max(max_unholy, meta.unholy_runes)
                if meta.is_old_god:
                    old_god_count += 1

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
        global_ctx[off] = 1.0
        global_ctx[off + 1] = 0.0
        global_ctx[off + 2] = max_blood / 3.0
        global_ctx[off + 3] = max_frost / 3.0
        global_ctx[off + 4] = max_unholy / 3.0
        global_ctx[off + 5] = 1.0 if old_god_count >= 1 else 0.0
        off += 6
        global_ctx[off : off + NUM_CURVE_BUCKETS] = np.clip(hard_curve / 10.0, 0.0, 1.5)
        global_ctx[off + NUM_CURVE_BUCKETS : off + NUM_CURVE_BUCKETS * 2] = np.clip(
            soft_curve / 10.0, 0.0, 1.5
        )

        if n > 0:
            d_wr = card_block_b[:n, 1]
            dr_wr = card_block_b[:n, 2]
            pr = card_block_b[:n, 3]
            oc_d = card_block_b[:n, 8]

            mean_d_wr = float(d_wr.mean())
            std_d_wr = float(d_wr.std()) + 1e-5
            mean_dr_wr = float(dr_wr.mean())
            std_dr_wr = float(dr_wr.std()) + 1e-5
            mean_pr = float(pr.mean())
            mean_oc = float(oc_d.mean())

            d_wr_rank = _average_rank_pct(d_wr)
            dr_wr_rank = _average_rank_pct(dr_wr)

            sorted_wr = np.sort(d_wr)
            k_idx = min(max(num_cuts - 1, 0), n - 1)
            kth_wr = float(sorted_wr[k_idx])
        else:
            mean_d_wr = mean_dr_wr = mean_pr = mean_oc = kth_wr = 0.0
            std_d_wr = std_dr_wr = 1.0
            d_wr_rank = np.zeros(0, dtype=np.float32)
            dr_wr_rank = np.zeros(0, dtype=np.float32)

        deck_denom = float(max(1, n))
        deck_ratios = (
            n_minions / deck_denom,
            n_spells / deck_denom,
            n_weapons / deck_denom,
            n_deathrattle / deck_denom,
            n_battlecry / deck_denom,
            n_exc_forge / deck_denom,
        )

        synergy_cache: dict[str, tuple[int, int, int, bool]] = {}
        for i, cid in enumerate(pool_list):
            cidx = int(card_idx[i])
            meta = metas[i]

            card_block_b[i, 12] = float(card_block_b[i, 1] - mean_d_wr)
            card_block_b[i, 13] = float(card_block_b[i, 2] - mean_dr_wr)
            card_block_b[i, 14] = float(card_block_b[i, 3] - mean_pr)
            card_block_b[i, 15] = float(card_block_b[i, 8] - mean_oc)

            same_bucket_hard_excl = 0.0
            same_bucket_soft_excl = 0.0
            if meta is not None:
                cb = _curve_bucket_7(meta.mana_cost)
                same_bucket_hard_excl = max(0.0, float(hard_curve[cb]) - 1.0)
                same_bucket_soft_excl = max(0.0, float(soft_curve[cb]) - float(w_table[cidx]))
                card_inter[i, 0] = min(same_bucket_hard_excl / 10.0, 1.5)
                card_inter[i, 1] = min(same_bucket_soft_excl / 10.0, 1.5)

                if cid not in synergy_cache:
                    others = pool_list[:i] + pool_list[i + 1 :]
                    synergy_cache[cid] = self.base.synergy_dict.compute_deck_synergy(cid, others)
                fwd, rev, mut, is_cov = synergy_cache[cid]
                card_inter[i, 2] = min(fwd, 10) / 10.0
                card_inter[i, 3] = min(rev, 10) / 10.0
                card_inter[i, 4] = 1.0 if fwd > 0 else 0.0
                card_inter[i, 5] = 1.0 if rev > 0 else 0.0
                card_inter[i, 6] = min(mut, 10) / 10.0
                card_inter[i, 7] = 1.0 if is_cov else 0.0

                same_race = 0
                if meta.races:
                    if "ALL" in meta.races:
                        same_race = max(0, sum(race_counts.values()) - len(meta.races))
                    else:
                        same_race = max(
                            0,
                            sum(race_counts.get(r, 0) for r in meta.races)
                            + race_counts.get("ALL", 0)
                            - len(meta.races),
                        )
                same_school = (
                    max(0, school_counts.get(meta.spell_school, 0) - 1) if meta.spell_school else 0
                )
                card_inter[i, 8] = min(same_race, 10) / 10.0
                card_inter[i, 9] = min(same_school, 10) / 10.0
            card_inter[i, 10:16] = deck_ratios

            copies = copy_counts[cid]
            card_extra[i, 0] = float(card_block_b[i, 1])
            card_extra[i, 1] = float(card_block_b[i, 2])
            card_extra[i, 2] = float((card_block_b[i, 1] - mean_d_wr) / std_d_wr)
            card_extra[i, 3] = float((card_block_b[i, 2] - mean_dr_wr) / std_dr_wr)
            card_extra[i, 4] = float(d_wr_rank[i])
            card_extra[i, 5] = float(dr_wr_rank[i])
            card_extra[i, 6] = float(card_block_b[i, 1] - kth_wr)
            card_extra[i, 7] = float(card_block_b[i, 0])
            card_extra[i, 8] = min(float(copies), 4.0) / 4.0
            card_extra[i, 9] = 1.0 if copies >= 2 else 0.0
            card_extra[i, 10] = min(same_bucket_hard_excl / 10.0, 1.5)
            card_extra[i, 11] = min(same_bucket_soft_excl / 10.0, 1.5)
            card_extra[i, 12] = float(num_cuts) / 10.0
            card_extra[i, 13] = float(n) / 40.0

        return EncodedCutPool(
            global_ctx=global_ctx,
            card_idx=card_idx,
            card_static=card_static,
            card_block_b=card_block_b,
            card_inter=card_inter,
            card_extra=card_extra,
            pool_mask=pool_mask,
            pool_len=n,
            num_cuts=num_cuts,
        )

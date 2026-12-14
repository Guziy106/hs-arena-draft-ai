"""精简只读 Firestone 先验加载器（读取 ~0.2 MB 的 firestone_priors_compact.json.gz）。"""

from __future__ import annotations

import gzip
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


def _canonical_class(name: str) -> str:
    return name.strip().upper().replace("-", "").replace(" ", "")


def _cost_bucket(cost: int) -> int:
    return max(1, min(10, int(cost)))


@dataclass(frozen=True)
class FirestoneCardStat:
    card_id: str
    hero_class: str
    pick_rate: float
    deck_winrate: float
    winrate_impact: float
    drawn_winrate: float | None
    mulligan_keep_rate: float | None
    mulligan_samples: int
    pick_rate_high_wins: float | None
    pick_rate_impact: float
    draft_samples: int
    draft_samples_high_wins: int
    decks_with_card: int
    decks_with_card_wins: int
    drawn: int
    drawn_wins: int
    played: int
    played_wins: int
    played_on_curve: int
    played_on_curve_wins: int
    sample_size: int
    mana_cost: int | None


@dataclass(frozen=True)
class SmoothedCardPriors:
    fs_prior_valid: float
    deck_wr_impact: float
    drawn_wr_impact: float
    pick_rate: float
    pick_rate_high_wins_delta: float
    mulligan_keep_rate: float
    on_curve_rate_smooth: float
    on_curve_rate_residual: float
    on_curve_wr_delta_smooth: float
    on_curve_valid: float
    log_on_curve_n: float
    log_sample_size: float
    curve_purity_weight: float

    def to_block_b_tuple(self) -> tuple[float, ...]:
        return (
            self.fs_prior_valid,
            self.deck_wr_impact,
            self.drawn_wr_impact,
            self.pick_rate,
            self.pick_rate_high_wins_delta,
            self.mulligan_keep_rate,
            self.on_curve_rate_smooth,
            self.on_curve_rate_residual,
            self.on_curve_wr_delta_smooth,
            self.on_curve_valid,
            self.log_on_curve_n,
            self.log_sample_size,
        )


class CompactFirestoneStore:
    """100% 数学等价于主仓库 FirestonePriorStore 的精简只读容器。"""

    def __init__(
        self,
        stats: Iterable[FirestoneCardStat],
        class_winrates: dict[str, float] | None = None,
    ) -> None:
        self._by_class_and_card: dict[tuple[str, str], FirestoneCardStat] = {}
        self._by_card_fallback: dict[str, FirestoneCardStat] = {}
        self.class_winrates: dict[str, float] = {
            _canonical_class(k): float(v) for k, v in (class_winrates or {}).items()
        }
        self._bucket_priors_cache: dict[int, tuple[float, float]] | None = None
        self._bucket_priors_costs_id: int | None = None
        for item in stats:
            cls_key = _canonical_class(item.hero_class)
            self._by_class_and_card[(cls_key, item.card_id)] = item
            if cls_key == "ALL" or item.card_id not in self._by_card_fallback:
                self._by_card_fallback[item.card_id] = item

    @classmethod
    def load_gz(cls, gz_path: str | Path) -> "CompactFirestoneStore":
        with gzip.open(gz_path, "rt", encoding="utf-8") as f:
            payload = json.load(f)
        stats: list[FirestoneCardStat] = []
        for r in payload.get("rows", []):
            stats.append(
                FirestoneCardStat(
                    card_id=str(r[0]),
                    hero_class=str(r[1]),
                    pick_rate=float(r[2]),
                    deck_winrate=float(r[3]),
                    winrate_impact=float(r[4]),
                    drawn_winrate=None if r[5] is None else float(r[5]),
                    mulligan_keep_rate=None if r[6] is None else float(r[6]),
                    mulligan_samples=int(r[7]),
                    pick_rate_high_wins=None if r[8] is None else float(r[8]),
                    pick_rate_impact=float(r[9]),
                    draft_samples=int(r[10]),
                    draft_samples_high_wins=int(r[11]),
                    decks_with_card=int(r[12]),
                    decks_with_card_wins=int(r[13]),
                    drawn=int(r[14]),
                    drawn_wins=int(r[15]),
                    played=int(r[16]),
                    played_wins=int(r[17]),
                    played_on_curve=int(r[18]),
                    played_on_curve_wins=int(r[19]),
                    sample_size=int(r[20]),
                    mana_cost=None if r[21] is None else int(r[21]),
                )
            )
        return cls(stats=stats, class_winrates=payload.get("class_winrates", {}))

    def get_exact(self, card_id: str, hero_class: str) -> FirestoneCardStat | None:
        cls_key = _canonical_class(hero_class)
        alt_id = card_id[5:] if card_id.startswith("CORE_") else f"CORE_{card_id}"
        for cid in (card_id, alt_id):
            stat = self._by_class_and_card.get((cls_key, cid))
            if stat is not None:
                return stat
        return None

    def get(self, card_id: str, hero_class: str = "ALL") -> FirestoneCardStat | None:
        cls_key = _canonical_class(hero_class)
        alt_id = card_id[5:] if card_id.startswith("CORE_") else f"CORE_{card_id}"
        for cid in (card_id, alt_id):
            for c in (cls_key, "ALL"):
                stat = self._by_class_and_card.get((c, cid))
                if stat is not None:
                    return stat
            if cid in self._by_card_fallback:
                return self._by_card_fallback[cid]
        return None

    def compute_cost_bucket_priors(
        self,
        card_costs: dict[str, int] | None = None,
        *,
        min_played: int = 50,
        m_ocr_global: float = 30.0,
    ) -> dict[int, tuple[float, float]]:
        costs_id = id(card_costs) if card_costs is not None else 0
        if self._bucket_priors_cache is not None and self._bucket_priors_costs_id == costs_id:
            return self._bucket_priors_cache

        def _resolve_cost(cid: str, st: FirestoneCardStat) -> int | None:
            if card_costs is not None:
                if cid in card_costs:
                    return card_costs[cid]
                alt = cid[5:] if cid.startswith("CORE_") else f"CORE_{cid}"
                if alt in card_costs:
                    return card_costs[alt]
            return st.mana_cost

        bucket_pc: dict[int, int] = defaultdict(int)
        bucket_p: dict[int, int] = defaultdict(int)
        bucket_cards: dict[int, list[tuple[int, int]]] = defaultdict(list)

        global_stats = [st for (cls, _), st in self._by_class_and_card.items() if cls == "ALL"]
        if not global_stats:
            global_stats = list(self._by_card_fallback.values())

        for st in global_stats:
            cost = _resolve_cost(st.card_id, st)
            if cost is None or cost <= 0:
                continue
            b = _cost_bucket(cost)
            if st.played >= min_played:
                bucket_pc[b] += st.played_on_curve
                bucket_p[b] += st.played
                bucket_cards[b].append((st.played_on_curve, st.played))

        total_pc = sum(bucket_pc.values())
        total_p = sum(bucket_p.values())
        fallback_mu = (total_pc / total_p) if total_p > 0 else 0.20

        result: dict[int, tuple[float, float]] = {}
        for b in range(1, 11):
            p_sum = bucket_p.get(b, 0)
            mu_b = (bucket_pc[b] / p_sum) if p_sum > 0 else fallback_mu
            pairs = bucket_cards.get(b, [])
            if pairs:
                smoothed_vals = [
                    (pc + m_ocr_global * mu_b) / (p + m_ocr_global) for pc, p in pairs
                ]
                p75_b = float(np.percentile(smoothed_vals, 75))
            else:
                p75_b = max(0.05, mu_b * 1.25)
            p75_b = max(p75_b, 0.05)
            result[b] = (float(mu_b), float(p75_b))

        self._bucket_priors_cache = result
        self._bucket_priors_costs_id = costs_id
        return result

    def get_smoothed_priors(
        self,
        card_id: str,
        hero_class: str = "ALL",
        *,
        mana_cost: int | None = None,
        card_costs: dict[str, int] | None = None,
        m_deck: float = 50.0,
        m_drawn: float = 50.0,
        m_pick_hw: float = 20.0,
        m_mulligan: float = 20.0,
        m_ocr_global: float = 30.0,
        m_ocr_class: float = 30.0,
        m_played: float = 50.0,
        m_wr: float = 100.0,
    ) -> SmoothedCardPriors:
        cls_key = _canonical_class(hero_class)
        st_cls = self.get_exact(card_id, cls_key) if cls_key != "ALL" else None
        st_glb = self.get_exact(card_id, "ALL")
        st_eff = st_cls if st_cls is not None else st_glb

        if st_eff is None:
            return SmoothedCardPriors(
                fs_prior_valid=0.0,
                deck_wr_impact=0.0,
                drawn_wr_impact=0.0,
                pick_rate=0.33,
                pick_rate_high_wins_delta=0.0,
                mulligan_keep_rate=0.5,
                on_curve_rate_smooth=0.0,
                on_curve_rate_residual=0.0,
                on_curve_wr_delta_smooth=0.0,
                on_curve_valid=0.0,
                log_on_curve_n=0.0,
                log_sample_size=0.0,
                curve_purity_weight=0.0,
            )

        base_wr_g = self.class_winrates.get("ALL", 0.5)
        base_wr_c = self.class_winrates.get(cls_key, base_wr_g)

        if st_glb is not None and st_glb.decks_with_card > 0:
            w_deck_g = (st_glb.decks_with_card_wins + m_deck * base_wr_g) / (
                st_glb.decks_with_card + m_deck
            )
        elif st_glb is not None and st_glb.sample_size > 0:
            w_deck_g = (st_glb.deck_winrate * st_glb.sample_size + m_deck * base_wr_g) / (
                st_glb.sample_size + m_deck
            )
        else:
            w_deck_g = base_wr_g

        if st_cls is not None and st_cls.decks_with_card > 0:
            prior_c = w_deck_g - base_wr_g + base_wr_c
            w_deck_c = (st_cls.decks_with_card_wins + m_deck * prior_c) / (
                st_cls.decks_with_card + m_deck
            )
            deck_wr_impact = w_deck_c - base_wr_c
        elif st_cls is not None and st_cls.sample_size > 0:
            prior_c = w_deck_g - base_wr_g + base_wr_c
            w_deck_c = (st_cls.deck_winrate * st_cls.sample_size + m_deck * prior_c) / (
                st_cls.sample_size + m_deck
            )
            deck_wr_impact = w_deck_c - base_wr_c
        else:
            deck_wr_impact = w_deck_g - base_wr_g

        if st_glb is not None and st_glb.drawn > 0:
            w_drawn_g = (st_glb.drawn_wins + m_drawn * base_wr_g) / (st_glb.drawn + m_drawn)
        elif st_glb is not None and st_glb.drawn_winrate is not None:
            w_drawn_g = st_glb.drawn_winrate
        else:
            w_drawn_g = w_deck_g

        if st_cls is not None and st_cls.drawn > 0:
            prior_dr_c = w_drawn_g - base_wr_g + base_wr_c
            w_drawn_c = (st_cls.drawn_wins + m_drawn * prior_dr_c) / (st_cls.drawn + m_drawn)
            drawn_wr_impact = w_drawn_c - base_wr_c
        elif st_cls is not None and st_cls.drawn_winrate is not None:
            drawn_wr_impact = st_cls.drawn_winrate - base_wr_c
        else:
            drawn_wr_impact = w_drawn_g - base_wr_g

        pick_rate = float(st_eff.pick_rate)
        if st_eff.pick_rate_high_wins is not None and st_eff.draft_samples_high_wins > 0:
            raw_pr_delta = st_eff.pick_rate_high_wins - st_eff.pick_rate
            shrink_hw = st_eff.draft_samples_high_wins / (
                st_eff.draft_samples_high_wins + m_pick_hw
            )
            pick_rate_hw_delta = max(-0.5, min(0.5, raw_pr_delta * shrink_hw))
        elif st_glb is not None and st_glb.pick_rate_high_wins is not None and st_glb.draft_samples_high_wins > 0:
            raw_pr_delta = st_glb.pick_rate_high_wins - st_glb.pick_rate
            shrink_hw = st_glb.draft_samples_high_wins / (
                st_glb.draft_samples_high_wins + m_pick_hw
            )
            pick_rate_hw_delta = max(-0.5, min(0.5, raw_pr_delta * shrink_hw))
        else:
            pick_rate_hw_delta = 0.0

        if st_eff.mulligan_keep_rate is not None and st_eff.mulligan_samples > 0:
            mull_prior = (
                st_glb.mulligan_keep_rate
                if (st_glb is not None and st_glb.mulligan_keep_rate is not None)
                else 0.5
            )
            mull_kept = st_eff.mulligan_keep_rate * st_eff.mulligan_samples
            mulligan_keep_rate = (mull_kept + m_mulligan * mull_prior) / (
                st_eff.mulligan_samples + m_mulligan
            )
        elif st_glb is not None and st_glb.mulligan_keep_rate is not None:
            mulligan_keep_rate = float(st_glb.mulligan_keep_rate)
        else:
            mulligan_keep_rate = 0.5

        cost = mana_cost
        if cost is None and card_costs is not None:
            cost = card_costs.get(card_id)
            if cost is None:
                alt = card_id[5:] if card_id.startswith("CORE_") else f"CORE_{card_id}"
                cost = card_costs.get(alt)
        if cost is None:
            cost = st_eff.mana_cost

        if cost is None or cost <= 0:
            on_curve_rate_smooth = 0.0
            on_curve_rate_residual = 0.0
            on_curve_wr_delta_smooth = 0.0
            on_curve_valid = 0.0
            log_on_curve_n = 0.0
            curve_purity_weight = 0.0
        else:
            b = _cost_bucket(cost)
            bucket_priors = self.compute_cost_bucket_priors(card_costs=card_costs)
            mu_b, p75_b = bucket_priors.get(b, (0.20, 0.25))

            p_g = st_glb.played if st_glb is not None else 0
            pc_g = st_glb.played_on_curve if st_glb is not None else 0
            pw_g = st_glb.played_wins if st_glb is not None else 0
            pcw_g = st_glb.played_on_curve_wins if st_glb is not None else 0

            r_ocr_g = (pc_g + m_ocr_global * mu_b) / (p_g + m_ocr_global)

            if st_cls is not None:
                p_c = st_cls.played
                pc_c = st_cls.played_on_curve
                pw_c = st_cls.played_wins
                pcw_c = st_cls.played_on_curve_wins
                r_ocr_c = (pc_c + m_ocr_class * r_ocr_g) / (p_c + m_ocr_class)
            else:
                p_c, pc_c, pw_c, pcw_c = p_g, pc_g, pw_g, pcw_g
                r_ocr_c = r_ocr_g

            on_curve_rate_smooth = float(max(0.0, min(1.0, r_ocr_c)))
            on_curve_rate_residual = float(on_curve_rate_smooth - mu_b)

            w_played_g = (pw_g + m_played * base_wr_g) / (p_g + m_played)
            if st_cls is not None:
                w_played_prior = w_played_g - base_wr_g + base_wr_c
                w_played_c = (pw_c + m_played * w_played_prior) / (p_c + m_played)
            else:
                w_played_c = w_played_g

            if pc_c > 0:
                w_curve_c = (pcw_c + m_wr * w_played_c) / (pc_c + m_wr)
                raw_delta = w_curve_c - w_played_c
                on_curve_wr_delta_smooth = float(max(-0.15, min(0.15, raw_delta)))
                on_curve_valid = 1.0
                log_on_curve_n = math.log1p(pc_c) / 10.0
            else:
                if pc_g > 0:
                    w_curve_g = (pcw_g + m_wr * w_played_g) / (pc_g + m_wr)
                    on_curve_wr_delta_smooth = float(
                        max(-0.15, min(0.15, (w_curve_g - w_played_g) * 0.5))
                    )
                else:
                    on_curve_wr_delta_smooth = 0.0
                on_curve_valid = 0.0
                log_on_curve_n = 0.0

            if on_curve_valid > 0.0 or pc_g > 0:
                curve_purity_weight = float(max(0.0, min(1.0, on_curve_rate_smooth / max(p75_b, 1e-4))))
            else:
                curve_purity_weight = 0.0

        eff_decks = st_eff.decks_with_card if st_eff.decks_with_card > 0 else st_eff.sample_size
        log_sample_size = math.log1p(max(0, eff_decks)) / 10.0

        return SmoothedCardPriors(
            fs_prior_valid=1.0,
            deck_wr_impact=float(max(-0.35, min(0.35, deck_wr_impact))),
            drawn_wr_impact=float(max(-0.35, min(0.35, drawn_wr_impact))),
            pick_rate=float(max(0.0, min(1.0, pick_rate))),
            pick_rate_high_wins_delta=float(pick_rate_hw_delta),
            mulligan_keep_rate=float(max(0.0, min(1.0, mulligan_keep_rate))),
            on_curve_rate_smooth=on_curve_rate_smooth,
            on_curve_rate_residual=on_curve_rate_residual,
            on_curve_wr_delta_smooth=on_curve_wr_delta_smooth,
            on_curve_valid=on_curve_valid,
            log_on_curve_n=float(log_on_curve_n),
            log_sample_size=float(log_sample_size),
            curve_purity_weight=curve_purity_weight,
        )

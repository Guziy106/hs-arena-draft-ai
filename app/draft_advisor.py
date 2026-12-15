"""零 PyTorch 依赖的纯 NumPy 双模型路由竞技场选牌顾问。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from app.card_display import CLASS_ZH_NAMES, CardDisplayStore
from app.encoder import MAX_DRAFTED_LEN, CutFeatureEncoder, DraftFeatureEncoder
from app.firestone_compact import CompactFirestoneStore
from app.model_numpy import NumpyCutHead, NumpyDraftPolicyNet
from app.synergy_compact import ArenaSynergyDict, CardTextEmbeddingTable

TOP6_CLASSES: frozenset[str] = frozenset(
    {"DEATHKNIGHT", "HUNTER", "PALADIN", "SHAMAN", "WARLOCK", "WARRIOR"}
)


@dataclass
class PackageCardView:
    card_id: str
    name_zh: str
    cost: int


@dataclass
class CandidateAdvice:
    card_id: str
    name_zh: str
    cost: int
    rarity: str
    primary_prob: float
    rl_prob: float
    bc_prob: float
    fs_winrate: float | None
    fs_wr_delta: float | None
    fs_pick_rate: float | None
    is_primary_best: bool = False
    is_rl_best: bool = False
    is_bc_best: bool = False
    package_cards: list[PackageCardView] = field(default_factory=list)


@dataclass
class HeroOptionAdvice:
    hero_card_id: str
    hero_class: str
    class_zh: str
    winrate: float | None
    is_best: bool = False


@dataclass
class CutCardAdvice:
    rank: int  # 1-based，1=最建议删除
    card_id: str
    name_zh: str
    cost: int
    rarity: str
    cut_logit: float
    cut_prob: float
    fs_winrate: float | None
    fs_wr_delta: float | None
    copy_count: int = 1
    is_recommended_cut: bool = False


@dataclass
class CutAdvice:
    hero_class: str
    hero_class_zh: str
    deck_size: int
    num_cuts: int
    ranked_cards: list[CutCardAdvice]
    top_cuts: list[CutCardAdvice]
    mana_curve: list[int]


@dataclass
class DraftAdvice:
    hero_class: str
    hero_class_zh: str
    pick_number: int
    deck_size: int
    route_label: str
    primary_source: str
    is_top6_class: bool
    has_disagreement: bool
    candidates: list[CandidateAdvice]
    mana_curve: list[int]


def _softmax(logits: np.ndarray) -> np.ndarray:
    x = logits - float(np.max(logits))
    e = np.exp(x)
    s = float(np.sum(e))
    return e / s if s > 0 else np.full_like(logits, 1.0 / max(1, len(logits)))


class LiveDraftAdvisor:
    """纯 NumPy 双模型实时选牌顾问（无需 PyTorch，单步推理 ~1-2ms）。"""

    def __init__(self, base_dir: str | Path) -> None:
        root = Path(base_dir)
        self.card_store = CardDisplayStore.load(root / "data" / "overlay_card_names.json")
        self.emb_table = CardTextEmbeddingTable.load(root / "data" / "card_text_emb.npz")
        self.prior_store = CompactFirestoneStore.load_gz(
            root / "data" / "firestone_priors_compact.json.gz"
        )
        self.synergy_dict = ArenaSynergyDict.load(root / "data" / "fs_synergy_dict.json")
        self.encoder = DraftFeatureEncoder(
            emb_table=self.emb_table,
            prior_store=self.prior_store,
            synergy_dict=self.synergy_dict,
        )
        self.cut_encoder = CutFeatureEncoder(self.encoder)
        self.rl_model = NumpyDraftPolicyNet.load(
            root / "models" / "draft_v2_rl_best_pareto.npz", self.emb_table.embeddings
        )
        self.bc_model = NumpyDraftPolicyNet.load(
            root / "models" / "draft_v2_bc.npz", self.emb_table.embeddings
        )
        cut_npz = root / "models" / "draft_v2_cut_head.npz"
        self.cut_head: NumpyCutHead | None = NumpyCutHead.load(cut_npz) if cut_npz.exists() else None
        self.class_winrates = dict(self.prior_store.class_winrates)

    @property
    def has_cut_model(self) -> bool:
        return self.cut_head is not None

    def advise_heroes(self, hero_card_ids: Sequence[str]) -> list[HeroOptionAdvice]:
        items: list[HeroOptionAdvice] = []
        for hid in hero_card_ids:
            cls = self.card_store.resolve_hero_class(hid) or "UNKNOWN"
            cls_zh = CLASS_ZH_NAMES.get(cls, cls)
            wr = self.class_winrates.get(cls)
            items.append(
                HeroOptionAdvice(
                    hero_card_id=hid,
                    hero_class=cls,
                    class_zh=cls_zh,
                    winrate=wr,
                )
            )
        if items:
            best_idx = max(
                range(len(items)),
                key=lambda i: items[i].winrate if items[i].winrate is not None else -1.0,
            )
            items[best_idx].is_best = True
        return items

    def advise_cards(
        self,
        *,
        hero_card_id: str | None,
        deck_cards: Sequence[str],
        card_options: Sequence[dict[str, Any]],
        draft_slot: int | None = None,
    ) -> DraftAdvice | None:
        if not card_options:
            return None

        hero_class = self.card_store.resolve_hero_class(hero_card_id) or "DEATHKNIGHT"
        hero_class_zh = CLASS_ZH_NAMES.get(hero_class, hero_class)

        cand_ids = [str(opt.get("card_id", "")) for opt in card_options[:3]]
        cand_pkg_cards: list[list[str]] = [
            [str(pid) for pid in (opt.get("package_card_ids") or []) if str(pid).strip()]
            for opt in card_options[:3]
        ]
        while len(cand_ids) < 3:
            cand_ids.append("")
            cand_pkg_cards.append([])
        has_pkg_cards = any(len(p) > 0 for p in cand_pkg_cards)

        deck_list = list(deck_cards)
        pick_index = min(29, len(deck_list))

        enc = self.encoder.encode_step(
            hero_class=hero_class,
            pick_index=pick_index,
            drafted_card_ids=deck_list[:MAX_DRAFTED_LEN],
            candidate_ids=cand_ids,
            candidate_pkg_cards=cand_pkg_cards if has_pkg_cards else None,
        )

        rl_logits, _ = self.rl_model.forward_single(
            global_ctx=enc.global_ctx,
            drafted_card_idx=enc.drafted_card_idx,
            drafted_static=enc.drafted_static,
            drafted_block_b=enc.drafted_block_b,
            drafted_mask=enc.drafted_mask,
            cand_card_idx=enc.cand_card_idx,
            cand_static=enc.cand_static,
            cand_block_b=enc.cand_block_b,
            cand_inter=enc.cand_inter,
            legal_mask=enc.legal_mask,
            cand_pkg_card_idx=enc.cand_pkg_card_idx,
            cand_pkg_static=enc.cand_pkg_static,
            cand_pkg_block_b=enc.cand_pkg_block_b,
            cand_pkg_mask=enc.cand_pkg_mask,
        )
        bc_logits, _ = self.bc_model.forward_single(
            global_ctx=enc.global_ctx,
            drafted_card_idx=enc.drafted_card_idx,
            drafted_static=enc.drafted_static,
            drafted_block_b=enc.drafted_block_b,
            drafted_mask=enc.drafted_mask,
            cand_card_idx=enc.cand_card_idx,
            cand_static=enc.cand_static,
            cand_block_b=enc.cand_block_b,
            cand_inter=enc.cand_inter,
            legal_mask=enc.legal_mask,
            cand_pkg_card_idx=enc.cand_pkg_card_idx,
            cand_pkg_static=enc.cand_pkg_static,
            cand_pkg_block_b=enc.cand_pkg_block_b,
            cand_pkg_mask=enc.cand_pkg_mask,
        )

        n_real = min(3, len(card_options))
        rl_probs = _softmax(rl_logits[:n_real])
        bc_probs = _softmax(bc_logits[:n_real])

        if len(deck_list) == 0 and has_pkg_cards:
            primary_source = "BC"
            primary_probs = bc_probs
            route_label = "首抓传说包→BC-v2"
        elif len(deck_list) >= 30:
            primary_source = "BC"
            primary_probs = bc_probs
            route_label = "战败重抓→BC-v2"
        elif hero_class in TOP6_CLASSES:
            primary_source = "RL"
            primary_probs = rl_probs
            route_label = "RL-v2 主推"
        else:
            primary_source = "BC"
            primary_probs = bc_probs
            route_label = "非Top6→BC-v2参考"

        rl_best = int(np.argmax(rl_probs))
        bc_best = int(np.argmax(bc_probs))
        primary_best = int(np.argmax(primary_probs))

        candidates: list[CandidateAdvice] = []
        for idx in range(n_real):
            opt = card_options[idx]
            cid = str(opt.get("card_id", ""))
            info = self.card_store.get_card(cid)
            stat = self.prior_store.get(cid, hero_class)
            fs_wr = stat.deck_winrate if stat is not None else None
            fs_delta = stat.winrate_impact if stat is not None else None
            fs_pick = stat.pick_rate if stat is not None else None

            pkg_views: list[PackageCardView] = []
            for pid in opt.get("package_card_ids") or []:
                pinfo = self.card_store.get_card(str(pid))
                pkg_views.append(
                    PackageCardView(card_id=str(pid), name_zh=pinfo.name_zh, cost=pinfo.cost)
                )

            candidates.append(
                CandidateAdvice(
                    card_id=cid,
                    name_zh=info.name_zh,
                    cost=info.cost,
                    rarity=info.rarity,
                    primary_prob=float(primary_probs[idx]),
                    rl_prob=float(rl_probs[idx]),
                    bc_prob=float(bc_probs[idx]),
                    fs_winrate=fs_wr,
                    fs_wr_delta=fs_delta,
                    fs_pick_rate=fs_pick,
                    is_primary_best=(idx == primary_best),
                    is_rl_best=(idx == rl_best),
                    is_bc_best=(idx == bc_best),
                    package_cards=pkg_views,
                )
            )

        curve = [0] * 7
        for cid in deck_list:
            c = self.card_store.get_card(cid).cost
            b = 0 if c <= 1 else (6 if c >= 7 else c - 1)
            curve[b] += 1

        pick_num = draft_slot if (draft_slot is not None and draft_slot > 0) else (len(deck_list) + 1)

        return DraftAdvice(
            hero_class=hero_class,
            hero_class_zh=hero_class_zh,
            pick_number=pick_num,
            deck_size=len(deck_list),
            route_label=route_label,
            primary_source=primary_source,
            is_top6_class=(hero_class in TOP6_CLASSES),
            has_disagreement=(rl_best != bc_best),
            candidates=candidates,
            mana_curve=curve,
        )

    def advise_cuts(
        self,
        hero_class: str | None,
        deck_cards: Sequence[str],
        num_cuts: int = 5,
    ) -> CutAdvice | None:
        """地下模式重抓删牌阶段纯 NumPy 推理：返回全套按删牌分降序建议及 Top-K 删牌推荐。"""
        if self.cut_head is None or not deck_cards:
            return None

        raw_cls = (hero_class or "").strip().upper()
        if raw_cls in CLASS_ZH_NAMES:
            resolved_cls = raw_cls
        else:
            resolved_cls = self.card_store.resolve_hero_class(hero_class) or "DEATHKNIGHT"
        hero_class_zh = CLASS_ZH_NAMES.get(resolved_cls, resolved_cls)

        deck_list = [str(c).strip() for c in deck_cards if str(c).strip()]
        n = len(deck_list)
        if n == 0:
            return None
        k = max(1, min(int(num_cuts), n))

        enc = self.cut_encoder.encode_pool(
            hero_class=resolved_cls,
            pool_card_ids=deck_list,
            num_cuts=k,
        )
        logits_all = self.cut_head.forward_single(
            self.bc_model,
            global_ctx=enc.global_ctx,
            card_idx=enc.card_idx,
            card_static=enc.card_static,
            card_block_b=enc.card_block_b,
            card_inter=enc.card_inter,
            card_extra=enc.card_extra,
            pool_mask=enc.pool_mask,
        )
        logits = logits_all[:n]
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))

        order = np.argsort(-logits, kind="mergesort")
        copy_counts: dict[str, int] = {}
        for cid in deck_list:
            copy_counts[cid] = copy_counts.get(cid, 0) + 1

        ranked: list[CutCardAdvice] = []
        for rank_idx, orig_idx in enumerate(order, start=1):
            cid = deck_list[int(orig_idx)]
            info = self.card_store.get_card(cid)
            stat = self.prior_store.get(cid, resolved_cls)
            fs_wr = stat.deck_winrate if stat is not None else None
            fs_delta = stat.winrate_impact if stat is not None else None
            ranked.append(
                CutCardAdvice(
                    rank=rank_idx,
                    card_id=cid,
                    name_zh=info.name_zh,
                    cost=info.cost,
                    rarity=info.rarity,
                    cut_logit=float(logits[int(orig_idx)]),
                    cut_prob=float(probs[int(orig_idx)]),
                    fs_winrate=fs_wr,
                    fs_wr_delta=fs_delta,
                    copy_count=copy_counts[cid],
                    is_recommended_cut=(rank_idx <= k),
                )
            )

        curve = [0] * 7
        for cid in deck_list:
            c = self.card_store.get_card(cid).cost
            b = 0 if c <= 1 else (6 if c >= 7 else c - 1)
            curve[b] += 1

        return CutAdvice(
            hero_class=resolved_cls,
            hero_class_zh=hero_class_zh,
            deck_size=n,
            num_cuts=k,
            ranked_cards=ranked,
            top_cuts=ranked[:k],
            mana_curve=curve,
        )

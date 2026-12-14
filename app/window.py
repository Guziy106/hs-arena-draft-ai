"""本地透明置顶竞技场选牌悬浮窗（纯 tkinter，零额外 GUI 依赖）。"""

from __future__ import annotations

import tkinter as tk
from typing import Any

from app.draft_advisor import (
    CandidateAdvice,
    CutAdvice,
    DraftAdvice,
    HeroOptionAdvice,
    LiveDraftAdvisor,
)
from app.probe_client import ArenaProbeClient

BG_ROOT = "#12151E"
BG_HEADER = "#1B2030"
BG_CARD = "#1A1F2E"
BG_CARD_BEST = "#1E2D24"
BORDER_NORMAL = "#2E364D"
BORDER_BEST = "#3ED598"
BORDER_WARN = "#F59E0B"

FG_PRIMARY = "#F3F6FC"
FG_SECONDARY = "#9AA5B8"
FG_MUTED = "#6B768C"
FG_ACCENT = "#3ED598"
FG_WARN = "#FBBF24"
FG_BLUE = "#60A5FA"
FG_PURPLE = "#C084FC"

CURVE_LABELS = ("0-1", "2", "3", "4", "5", "6", "7+")


class DraftOverlayWindow:
    def __init__(
        self,
        advisor: LiveDraftAdvisor,
        probe: ArenaProbeClient | None = None,
        *,
        alpha: float = 0.92,
        mock_snapshot: dict[str, Any] | None = None,
    ) -> None:
        self.advisor = advisor
        self.probe = probe
        self.mock_snapshot = mock_snapshot
        self.alpha_levels = (0.92, 0.78, 0.62)
        self.alpha_idx = 0
        self.collapsed = False
        self._last_version = -1
        self._drag_x = 0
        self._drag_y = 0

        self.root = tk.Tk()
        self.root.title("HS Arena Draft AI")
        self.root.configure(bg=BG_ROOT)
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.attributes("-alpha", alpha)

        screen_w = self.root.winfo_screenwidth()
        win_w = 720
        pos_x = max(20, (screen_w - win_w) // 2)
        pos_y = 18
        self.root.geometry(f"{win_w}x260+{pos_x}+{pos_y}")

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self) -> None:
        outer = tk.Frame(
            self.root,
            bg=BG_ROOT,
            highlightbackground=BORDER_NORMAL,
            highlightthickness=1,
        )
        outer.pack(fill=tk.BOTH, expand=True)

        header = tk.Frame(outer, bg=BG_HEADER, height=34)
        header.pack(fill=tk.X)
        header.pack_propagate(False)

        self.status_dot = tk.Label(
            header, text="●", bg=BG_HEADER, fg=FG_WARN, font=("Microsoft YaHei UI", 10)
        )
        self.status_dot.pack(side=tk.LEFT, padx=(10, 4))

        self.title_label = tk.Label(
            header,
            text="HS Arena Draft AI  |  等待炉石传说...",
            bg=BG_HEADER,
            fg=FG_PRIMARY,
            font=("Microsoft YaHei UI", 9, "bold"),
        )
        self.title_label.pack(side=tk.LEFT)

        self.route_badge = tk.Label(
            header,
            text="",
            bg=BG_HEADER,
            fg=FG_BLUE,
            font=("Microsoft YaHei UI", 8, "bold"),
        )
        self.route_badge.pack(side=tk.LEFT, padx=(10, 0))

        tk.Button(
            header,
            text="✕",
            command=self._on_close,
            bg=BG_HEADER,
            fg=FG_SECONDARY,
            activebackground="#DC2626",
            activeforeground=FG_PRIMARY,
            bd=0,
            padx=8,
            font=("Microsoft YaHei UI", 9),
            cursor="hand2",
        ).pack(side=tk.RIGHT)

        self.btn_collapse = tk.Button(
            header,
            text="收起",
            command=self._toggle_collapse,
            bg=BG_HEADER,
            fg=FG_SECONDARY,
            activebackground=BG_CARD,
            activeforeground=FG_PRIMARY,
            bd=0,
            padx=6,
            font=("Microsoft YaHei UI", 8),
            cursor="hand2",
        )
        self.btn_collapse.pack(side=tk.RIGHT)

        tk.Button(
            header,
            text="透明",
            command=self._cycle_alpha,
            bg=BG_HEADER,
            fg=FG_SECONDARY,
            activebackground=BG_CARD,
            activeforeground=FG_PRIMARY,
            bd=0,
            padx=6,
            font=("Microsoft YaHei UI", 8),
            cursor="hand2",
        ).pack(side=tk.RIGHT)

        for w in (header, self.status_dot, self.title_label, self.route_badge):
            w.bind("<ButtonPress-1>", self._start_drag)
            w.bind("<B1-Motion>", self._do_drag)

        self.body = tk.Frame(outer, bg=BG_ROOT)
        self.body.pack(fill=tk.BOTH, expand=True, padx=10, pady=(8, 8))

        self.banner_label = tk.Label(
            self.body,
            text="",
            bg="#3B2A12",
            fg=FG_WARN,
            font=("Microsoft YaHei UI", 8, "bold"),
            pady=3,
        )

        self.cards_frame = tk.Frame(self.body, bg=BG_ROOT)
        self.cards_frame.pack(fill=tk.BOTH, expand=True)

        tk.Label(
            self.cards_frame,
            text="请打开炉石传说并进入【地下竞技场 / 普通竞技场】选牌界面\n按住顶部标题栏可自由拖动本窗口位置",
            bg=BG_ROOT,
            fg=FG_SECONDARY,
            font=("Microsoft YaHei UI", 10),
            justify=tk.CENTER,
        ).pack(expand=True, pady=36)

        self.footer = tk.Frame(outer, bg=BG_HEADER, height=26)
        self.footer.pack(fill=tk.X)
        self.footer.pack_propagate(False)

        self.footer_label = tk.Label(
            self.footer,
            text="只读模式 · 零注入 · 零自动化 · 纯 NumPy 本地推理",
            bg=BG_HEADER,
            fg=FG_MUTED,
            font=("Microsoft YaHei UI", 8),
        )
        self.footer_label.pack(side=tk.LEFT, padx=10)

    def _start_drag(self, event: tk.Event) -> None:
        self._drag_x = event.x
        self._drag_y = event.y

    def _do_drag(self, event: tk.Event) -> None:
        nx = self.root.winfo_x() + (event.x - self._drag_x)
        ny = self.root.winfo_y() + (event.y - self._drag_y)
        self.root.geometry(f"+{nx}+{ny}")

    def _cycle_alpha(self) -> None:
        self.alpha_idx = (self.alpha_idx + 1) % len(self.alpha_levels)
        self.root.attributes("-alpha", self.alpha_levels[self.alpha_idx])

    def _toggle_collapse(self) -> None:
        self.collapsed = not self.collapsed
        if self.collapsed:
            self.body.pack_forget()
            self.footer.pack_forget()
            self.btn_collapse.configure(text="展开")
            self.root.geometry(f"{self.root.winfo_width()}x36")
        else:
            self.body.pack(fill=tk.BOTH, expand=True, padx=10, pady=(8, 8))
            self.footer.pack(fill=tk.X)
            self.btn_collapse.configure(text="收起")
            self._auto_resize()

    def _auto_resize(self) -> None:
        if self.collapsed:
            return
        self.root.update_idletasks()
        req_h = max(165, min(360, self.root.winfo_reqheight()))
        self.root.geometry(f"720x{req_h}")

    def _clear_cards(self) -> None:
        for child in self.cards_frame.winfo_children():
            child.destroy()
        self.banner_label.pack_forget()

    def _show_message(self, header_text: str, body_text: str, dot_color: str = FG_WARN) -> None:
        self.status_dot.configure(fg=dot_color)
        self.title_label.configure(text=header_text)
        self.route_badge.configure(text="")
        self._clear_cards()
        tk.Label(
            self.cards_frame,
            text=body_text,
            bg=BG_ROOT,
            fg=FG_SECONDARY,
            font=("Microsoft YaHei UI", 10),
            justify=tk.CENTER,
        ).pack(expand=True, pady=28)
        self.footer_label.configure(text="只读模式 · 零注入 · 零自动化 · 纯 NumPy 本地推理")
        self._auto_resize()

    def _render_heroes(self, heroes: list[HeroOptionAdvice], mode_text: str) -> None:
        self.status_dot.configure(fg=FG_ACCENT)
        self.title_label.configure(text=f"{mode_text}  |  选择英雄")
        self.route_badge.configure(text="Firestone 职业胜率参考", fg=FG_BLUE)
        self._clear_cards()

        for col, h in enumerate(heroes[:3]):
            self.cards_frame.columnconfigure(col, weight=1, uniform="hero")
            bg = BG_CARD_BEST if h.is_best else BG_CARD
            border = BORDER_BEST if h.is_best else BORDER_NORMAL
            card = tk.Frame(
                self.cards_frame,
                bg=bg,
                highlightbackground=border,
                highlightthickness=2 if h.is_best else 1,
                padx=10,
                pady=10,
            )
            card.grid(row=0, column=col, sticky="nsew", padx=5, pady=4)

            tk.Label(
                card,
                text="★ 推荐职业" if h.is_best else f"候选 {col + 1}",
                bg=bg,
                fg=FG_ACCENT if h.is_best else FG_MUTED,
                font=("Microsoft YaHei UI", 8, "bold"),
            ).pack(anchor="w")

            tk.Label(
                card,
                text=h.class_zh,
                bg=bg,
                fg=FG_PRIMARY,
                font=("Microsoft YaHei UI", 13, "bold"),
            ).pack(anchor="w", pady=(4, 4))

            wr_str = f"地下模式胜率: {h.winrate * 100:.1f}%" if h.winrate is not None else "暂无职业胜率数据"
            tk.Label(
                card,
                text=wr_str,
                bg=bg,
                fg=FG_ACCENT if h.is_best else FG_SECONDARY,
                font=("Microsoft YaHei UI", 9, "bold"),
            ).pack(anchor="w")

        self.footer_label.configure(text="选完英雄后将自动进入 3 选 1 实时 AI 推荐")
        self._auto_resize()

    def _render_draft_advice(self, advice: DraftAdvice, mode_text: str, record_text: str) -> None:
        self.status_dot.configure(fg=FG_ACCENT)
        self.title_label.configure(
            text=f"{mode_text}  |  {advice.hero_class_zh}  |  第 {advice.pick_number}/30 抓 (已选 {advice.deck_size} 张)  {record_text}"
        )
        badge_color = FG_ACCENT if advice.primary_source == "RL" else FG_BLUE
        self.route_badge.configure(text=f"[{advice.route_label}]", fg=badge_color)

        self._clear_cards()

        if advice.has_disagreement:
            rl_name = next((c.name_zh for c in advice.candidates if c.is_rl_best), "")
            bc_name = next((c.name_zh for c in advice.candidates if c.is_bc_best), "")
            self.banner_label.configure(
                text=f"⚡ RL 与 人类BC 存在分歧：RL 倾向【{rl_name}】，BC 倾向【{bc_name}】（可结合当前套牌节奏拍板）"
            )
            self.banner_label.pack(fill=tk.X, pady=(0, 6), before=self.cards_frame)

        for col, cand in enumerate(advice.candidates):
            self.cards_frame.columnconfigure(col, weight=1, uniform="cand")
            self._build_candidate_card(col, cand, advice.primary_source)

        curve_parts = [f"{lbl}费:{cnt}" for lbl, cnt in zip(CURVE_LABELS, advice.mana_curve)]
        self.footer_label.configure(text="法力曲线  " + "  ".join(curve_parts), fg=FG_SECONDARY)
        self._auto_resize()

    def _build_candidate_card(
        self, col: int, cand: CandidateAdvice, primary_source: str
    ) -> None:
        bg = BG_CARD_BEST if cand.is_primary_best else BG_CARD
        border = BORDER_BEST if cand.is_primary_best else BORDER_NORMAL
        card = tk.Frame(
            self.cards_frame,
            bg=bg,
            highlightbackground=border,
            highlightthickness=2 if cand.is_primary_best else 1,
            padx=10,
            pady=8,
        )
        card.grid(row=0, column=col, sticky="nsew", padx=5, pady=2)

        top_row = tk.Frame(card, bg=bg)
        top_row.pack(fill=tk.X)

        tk.Label(
            top_row,
            text=f"★ 推荐 #{col + 1}" if cand.is_primary_best else f"候选 #{col + 1}",
            bg=bg,
            fg=FG_ACCENT if cand.is_primary_best else FG_MUTED,
            font=("Microsoft YaHei UI", 8, "bold"),
        ).pack(side=tk.LEFT)

        tk.Label(
            top_row,
            text=f"{cand.cost}费",
            bg="#263047",
            fg=FG_BLUE,
            font=("Microsoft YaHei UI", 8, "bold"),
            padx=5,
        ).pack(side=tk.RIGHT)

        tk.Label(
            card,
            text=cand.name_zh,
            bg=bg,
            fg=FG_PRIMARY,
            font=("Microsoft YaHei UI", 11, "bold"),
            anchor="w",
            wraplength=200,
            justify=tk.LEFT,
        ).pack(fill=tk.X, pady=(4, 2))

        tk.Label(
            card,
            text=f"{primary_source} {cand.primary_prob * 100:5.1f}%",
            bg=bg,
            fg=FG_ACCENT if cand.is_primary_best else FG_PRIMARY,
            font=("Consolas", 15, "bold"),
            anchor="w",
        ).pack(fill=tk.X)

        other_label = "BC" if primary_source == "RL" else "RL"
        other_prob = cand.bc_prob if primary_source == "RL" else cand.rl_prob
        other_best = cand.is_bc_best if primary_source == "RL" else cand.is_rl_best
        other_star = " ★" if other_best else ""
        tk.Label(
            card,
            text=f"对照 {other_label}: {other_prob * 100:.1f}%{other_star}",
            bg=bg,
            fg=FG_WARN if (other_best and not cand.is_primary_best) else FG_SECONDARY,
            font=("Microsoft YaHei UI", 8),
            anchor="w",
        ).pack(fill=tk.X, pady=(1, 2))

        if cand.fs_winrate is not None:
            delta_str = ""
            if cand.fs_wr_delta is not None:
                sign = "+" if cand.fs_wr_delta >= 0 else ""
                delta_str = f" ({sign}{cand.fs_wr_delta * 100:.1f}%)"
            pick_str = f"  选率 {cand.fs_pick_rate * 100:.0f}%" if cand.fs_pick_rate is not None else ""
            fs_text = f"FS胜率 {cand.fs_winrate * 100:.1f}%{delta_str}{pick_str}"
        else:
            fs_text = "FS先验: 暂无数据"

        tk.Label(
            card,
            text=fs_text,
            bg=bg,
            fg=FG_MUTED,
            font=("Microsoft YaHei UI", 8),
            anchor="w",
        ).pack(fill=tk.X)

        if cand.package_cards:
            pkg_lines = [f"· [{p.cost}费] {p.name_zh}" for p in cand.package_cards]
            tk.Label(
                card,
                text="传说包配牌:\n" + "\n".join(pkg_lines),
                bg=bg,
                fg=FG_PURPLE,
                font=("Microsoft YaHei UI", 8),
                anchor="w",
                justify=tk.LEFT,
            ).pack(fill=tk.X, pady=(5, 0))

    def _apply_snapshot(self, snap: dict[str, Any]) -> None:
        status = snap.get("status", "waiting_for_hearthstone")
        if status == "waiting_for_hearthstone":
            self._show_message(
                "HS Arena Draft AI  |  等待炉石传说...",
                "未检测到炉石传说进程，启动游戏并进入竞技场选牌后将自动激活",
                dot_color=FG_WARN,
            )
            return
        if status in ("starting", "connecting", "reconnecting"):
            self._show_message(
                "HS Arena Draft AI  |  正在连接只读探针...",
                "正在初始化游戏内存映射，请稍候...",
                dot_color=FG_BLUE,
            )
            return
        if status != "ok":
            detail = str(snap.get("detail") or "等待恢复连接...")
            if status == "probe_exited":
                detail = "只读探针已退出（请确认本机已安装 .NET 8 Desktop/Runtime）"
            self._show_message(f"HS Arena Draft AI  |  状态: {status}", detail, dot_color=FG_WARN)
            return

        scene = snap.get("scene_mode")
        if scene != "DRAFT":
            self._show_message(
                f"HS Arena Draft AI  |  已连接炉石 (当前界面: {scene})",
                "当前不在竞技场选牌界面，进入选牌后将自动弹出 3 选 1 推荐",
                dot_color=FG_ACCENT,
            )
            return

        game_type = snap.get("game_type")
        mode_text = "地下竞技场" if game_type == "GT_UNDERGROUND_ARENA" else "竞技场"
        if snap.get("draft_mode") == "REDRAFTING":
            mode_text += "·重抓"

        hero_options = snap.get("hero_options")
        card_options = snap.get("card_options")

        if hero_options and not card_options:
            self._render_heroes(self.advisor.advise_heroes(hero_options), mode_text)
            return

        if card_options:
            wins = snap.get("wins")
            losses = snap.get("losses")
            record_text = (
                f"({wins}胜{losses}负)"
                if (wins is not None and losses is not None and wins >= 0 and losses >= 0)
                else ""
            )
            advice = self.advisor.advise_cards(
                hero_card_id=snap.get("hero_card_id"),
                deck_cards=snap.get("deck_cards") or [],
                card_options=card_options,
                draft_slot=snap.get("draft_slot"),
            )
            if advice is not None:
                self._render_draft_advice(advice, mode_text, record_text)
                return

        # 地下模式重抓删牌阶段：无 3 选 1 候选且当前卡组超过 30 张
        deck_cards = snap.get("deck_cards") or []
        if len(deck_cards) > 30 and self.advisor.has_cut_model:
            wins = snap.get("wins")
            losses = snap.get("losses")
            record_text = (
                f"({wins}胜{losses}负)"
                if (wins is not None and losses is not None and wins >= 0 and losses >= 0)
                else ""
            )
            num_cuts = len(deck_cards) - 30
            cut_advice = self.advisor.advise_cuts(
                hero_class=snap.get("hero_card_id"),
                deck_cards=deck_cards,
                num_cuts=num_cuts,
            )
            if cut_advice is not None:
                self._render_cut_advice(cut_advice, mode_text, record_text)
                return

        self._show_message(
            f"{mode_text}  |  已进入竞技场界面",
            "正在等待 3 选 1 候选牌加载...",
            dot_color=FG_ACCENT,
        )

    def _render_cut_advice(
        self,
        advice: CutAdvice,
        mode_text: str,
        record_text: str,
    ) -> None:
        """地下模式重抓删牌阶段：渲染轻量「建议删牌 Top-K」面板。"""
        self.status_dot.configure(fg=FG_WARN)
        self.title_label.configure(
            text=(
                f"{mode_text}·删牌  |  {advice.hero_class_zh}  |  "
                f"当前 {advice.deck_size} 张 → 建议删 {advice.num_cuts} 张  {record_text}"
            )
        )
        self.route_badge.configure(text="[CutHead-v1]", fg=FG_WARN)

        self._clear_cards()
        self.banner_label.configure(
            text=f"✂ 重抓删牌建议：按模型推荐删除分降序标出 Top-{min(5, advice.num_cuts)} 张最优先移除单卡"
        )
        self.banner_label.pack(fill=tk.X, pady=(0, 6), before=self.cards_frame)

        show_cards = advice.top_cuts[:5]
        for col, item in enumerate(show_cards):
            self.cards_frame.columnconfigure(col, weight=1, uniform="cut")
            bg = "#2A1B1E" if col < 3 else BG_CARD
            border = "#EF4444" if col < 3 else BORDER_WARN
            card = tk.Frame(
                self.cards_frame,
                bg=bg,
                highlightbackground=border,
                highlightthickness=2 if col < 3 else 1,
                padx=8,
                pady=7,
            )
            card.grid(row=0, column=col, sticky="nsew", padx=4, pady=2)

            top_row = tk.Frame(card, bg=bg)
            top_row.pack(fill=tk.X)
            tk.Label(
                top_row,
                text=f"✂ 删 #{item.rank}",
                bg=bg,
                fg="#F87171" if col < 3 else FG_WARN,
                font=("Microsoft YaHei UI", 8, "bold"),
            ).pack(side=tk.LEFT)
            tk.Label(
                top_row,
                text=f"{item.cost}费",
                bg="#263047",
                fg=FG_BLUE,
                font=("Microsoft YaHei UI", 8, "bold"),
                padx=4,
            ).pack(side=tk.RIGHT)

            dup_tag = f" (×{item.copy_count})" if item.copy_count >= 2 else ""
            tk.Label(
                card,
                text=f"{item.name_zh}{dup_tag}",
                bg=bg,
                fg=FG_PRIMARY,
                font=("Microsoft YaHei UI", 10, "bold"),
                anchor="w",
                wraplength=120,
                justify=tk.LEFT,
            ).pack(fill=tk.X, pady=(4, 2))

            tk.Label(
                card,
                text=f"删率 {item.cut_prob * 100:4.1f}%",
                bg=bg,
                fg="#F87171" if col < 3 else FG_WARN,
                font=("Consolas", 12, "bold"),
                anchor="w",
            ).pack(fill=tk.X)

            if item.fs_wr_delta is not None:
                sign = "+" if item.fs_wr_delta >= 0 else ""
                fs_txt = f"FS差 {sign}{item.fs_wr_delta * 100:.2f}%"
            else:
                fs_txt = "FS: 暂无"
            tk.Label(
                card,
                text=fs_txt,
                bg=bg,
                fg=FG_MUTED,
                font=("Microsoft YaHei UI", 8),
                anchor="w",
            ).pack(fill=tk.X, pady=(2, 0))

        curve_parts = [f"{lbl}费:{cnt}" for lbl, cnt in zip(CURVE_LABELS, advice.mana_curve)]
        self.footer_label.configure(
            text="当前池曲线  " + "  ".join(curve_parts),
            fg=FG_SECONDARY,
        )
        self._auto_resize()

    def _poll_loop(self) -> None:
        if self.mock_snapshot is not None:
            if self._last_version == -1:
                self._last_version = 0
                self._apply_snapshot(self.mock_snapshot)
            return

        if self.probe is not None:
            ver, snap = self.probe.get_latest()
            if ver != self._last_version:
                self._last_version = ver
                self._apply_snapshot(snap)

        self.root.after(120, self._poll_loop)

    def _on_close(self) -> None:
        if self.probe is not None:
            self.probe.stop()
        self.root.destroy()

    def run(self) -> None:
        if self.probe is not None:
            self.probe.start()
        self.root.after(100, self._poll_loop)
        self.root.mainloop()

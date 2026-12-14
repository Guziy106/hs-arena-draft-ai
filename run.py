"""HS Arena Draft AI 独立启动入口（零 PyTorch 依赖，双击 start.bat 即可运行）。"""

from __future__ import annotations

import argparse
from pathlib import Path

from app.draft_advisor import LiveDraftAdvisor
from app.probe_client import ArenaProbeClient
from app.window import DraftOverlayWindow

BASE_DIR = Path(__file__).resolve().parent

MOCK_DK_SNAPSHOT = {
    "status": "ok",
    "pid": 9999,
    "scene_mode": "DRAFT",
    "game_type": "GT_UNDERGROUND_ARENA",
    "draft_mode": "DRAFTING",
    "draft_step": "DRAFT_SLOT_CARD",
    "hero_card_id": "HERO_11",
    "wins": 0,
    "losses": 0,
    "draft_slot": 1,
    "card_options": [
        {"card_id": "TTN_850", "package_card_ids": ["TTN_736", "TTN_450", "TTN_454"]},
        {"card_id": "CORE_RLK_086", "package_card_ids": ["RLK_715", "ETC_102", "RLK_720"]},
        {"card_id": "RLK_223", "package_card_ids": ["RLK_512", "RLK_516", "RLK_505"]},
    ],
    "deck_size": 0,
    "deck_cards": [],
}


def main() -> None:
    parser = argparse.ArgumentParser(description="HS Arena Draft AI 独立选牌悬浮窗")
    parser.add_argument("--interval-ms", type=int, default=300, help="探针轮询间隔（毫秒）")
    parser.add_argument("--alpha", type=float, default=0.92, help="悬浮窗透明度（0.4~1.0）")
    parser.add_argument("--mock", action="store_true", help="离线演示模式（不连炉石直接预览界面）")
    args = parser.parse_args()

    advisor = LiveDraftAdvisor(base_dir=BASE_DIR)
    if args.mock:
        win = DraftOverlayWindow(
            advisor=advisor,
            probe=None,
            alpha=args.alpha,
            mock_snapshot=MOCK_DK_SNAPSHOT,
        )
    else:
        probe_exe = BASE_DIR / "probe" / "bin" / "ArenaDraftProbe.exe"
        probe = ArenaProbeClient(probe_exe=probe_exe, interval_ms=args.interval_ms)
        win = DraftOverlayWindow(advisor=advisor, probe=probe, alpha=args.alpha)

    win.run()


if __name__ == "__main__":
    main()

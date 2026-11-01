#!/usr/bin/env python
"""V2 模拟盘接线回归：持仓数必须与 config.MAX_POSITIONS 同源。

背景（2026-11-01 实锤）：2026-10-13 的生产变更把 TOP_N_BUY 改到 20、config.MAX_POSITIONS
也改成 20，但 `scripts/v2_simulation_daily.py` 里仍硬编码 `max_positions=10`
⇒ 20 条信号只有前 10 条会被处理、其余永远 pending，**变更静默未生效**。
本测试锁住"不得硬编码"这条：必须引用 config 的 MAX_POSITIONS。

运行（铁律六：py312）：
    /home/zhulei/anaconda3/envs/zhulei_py312/bin/python -m pytest tests/test_v2_sim_wiring.py -q
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

PROJ = Path(__file__).resolve().parents[1]
if str(PROJ) not in sys.path:
    sys.path.insert(0, str(PROJ))

from sequoia_x.simulation.config import MAX_POSITIONS  # noqa: E402


def test_v2_sim_max_positions_uses_config():
    """V2 模拟盘的 max_positions 必须是 config.MAX_POSITIONS（不得写死数字）。"""
    src = (PROJ / "scripts" / "v2_simulation_daily.py").read_text(encoding="utf-8")
    tree = ast.parse(src)

    calls = [
        n for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "SimEngine"
    ]
    assert calls, "v2_simulation_daily.py 里找不到 SimEngine(...) 调用"

    kw = {k.arg: k.value for k in calls[0].keywords}
    val = kw.get("max_positions")
    assert isinstance(val, ast.Name) and val.id == "MAX_POSITIONS", (
        "max_positions 必须写 MAX_POSITIONS（引用 config），不得硬编码；"
        "否则会与 TOP_N_BUY 漂移，导致『买了 N 只信号却只执行前 10 只』"
    )

    # 同一文件里所有调用的 max_positions 都不得是字面量（日报显示那处也曾写死 10）
    for n in ast.walk(tree):
        if not isinstance(n, ast.Call):
            continue
        for k in n.keywords:
            if (k.arg == "max_positions"
                    and isinstance(k.value, ast.Constant)
                    and k.value.value != MAX_POSITIONS):
                pytest.fail(
                    f"v2_simulation_daily.py 第 {k.value.lineno} 行把 max_positions "
                    f"写死为 {k.value.value}（config.MAX_POSITIONS={MAX_POSITIONS}）"
                )


def test_buy_count_matches_config():
    """TOP_N_BUY（每月买几只）必须等于 config.MAX_POSITIONS（台位数/预算分母）。"""
    src = (PROJ / "scripts" / "v2_monthly_retrain.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    top_n = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "TOP_N_BUY" for t in node.targets
        ):
            top_n = ast.literal_eval(node.value)

    assert top_n is not None, "v2_monthly_retrain.py 里找不到 TOP_N_BUY 常量"
    assert top_n == MAX_POSITIONS, (
        f"TOP_N_BUY={top_n} 与 config.MAX_POSITIONS={MAX_POSITIONS} 不一致："
        "MAX_POSITIONS 同时是台位数与每只预算的分母，二者必须相等才能满仓"
    )

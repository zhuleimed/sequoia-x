"""V2 模拟盘日常操作（pipeline 步骤：LLM 模拟盘操作之后执行）

流程（与 LLM 模拟盘同一套 T+1 执行引擎，独立数据库 sim_v2.db）：
  1. V2 模拟盘日操作：SimEngine(sim_v2.db).run_daily()
     - 先执行待卖出（T 日开盘价）→ 释放仓位
     - 再执行待买入（T 日开盘价）→ 递补（allow_same_day=True：重训日=交易日时，
       凌晨重训信号当天晚上以当日开盘价买入，与回测"次月首日开盘买入"口径一致）
     - 收盘价更新估值 + 13 条卖出规则评估 → 标记 pending_sell
  2. 月末清仓（模式 A，2026-08-17 定稿）：月末最后交易日（akshare 交易日历判定，
     不固定 30/31 日）以**当日收盘价**卖出全部持仓（liquidate_all_at_close）
     → 重训后首个交易日满仓新 TOP20（与回测"月末强制清仓 + 月初满仓换仓"口径一致）
  3. V2 组合日报推送（复用 reporter，wxpusher；月末清仓记录入"今日卖出"）
  4. 月末检测：今天是否月末最后交易日 → 日志提示重训 cron（每月 1 日 03:00）

用法：
  python scripts/v2_simulation_daily.py            # 日常（pipeline 调用）
  python scripts/v2_simulation_daily.py --no-push  # 不推送（调试）

依赖：
  - 数据同步/LLM 模拟盘操作已完成（pipeline 顺序保证）
  - sim_v2.db 独立数据库（与 LLM 完全隔离，100 万初始资金）
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from sequoia_x.core.config import get_settings
from sequoia_x.core.logger import get_logger
from sequoia_x.simulation.config import MAX_POSITIONS
from sequoia_x.simulation.engine import SimEngine
from sequoia_x.simulation.models import (
    get_account_summary,
    get_all_positions,
    get_realized_unrealized_pnl,
)
from sequoia_x.simulation.reporter import build_daily_summary_text, push_daily_summary

logger = get_logger(__name__)

# V2 独立模拟盘数据库（与 LLM 模拟盘 data/sequoia_v2.db 完全隔离）
SIM_V2_DB = str(PROJECT_DIR / "data" / "sim_v2.db")


def is_last_trading_day_of_month(settings) -> bool:
    """判断今天是否为月末最后交易日。

    用途：月末清仓标记（模式 A）+ 重训定时提示。
    优先用 akshare 交易日历（准确，覆盖 2 月春节前 <25 日的月末交易日）；
    失败回退旧逻辑（≥25 日 + 今日已同步）——网络异常不阻断清仓判定主链路。

    旧逻辑局限：数据只同步到今天，MAX(date) 恒等于 today，不能单独作为月末依据；
    必须叠加"今天已是当月下旬（≥25 日）"，否则月初（如 8-3）会误判。
    春节前最后交易日 <25 日（如 2023-01-20）会漏判 → 回退逻辑已知局限。
    """
    today = datetime.now().strftime("%Y-%m-%d")

    # 方案 1：akshare 交易日历（准确）
    try:
        import akshare as ak
        cal = ak.tool_trade_date_hist_sina()
        dates = [str(d)[:10] for d in cal["trade_date"]]
        if today in dates:
            idx = dates.index(today)
            if idx < len(dates) - 1:
                return dates[idx + 1][:7] != today[:7]
            return True  # 今天是日历最后一天
    except Exception:
        logger.warning("akshare 交易日历获取失败，回退旧判定逻辑")

    # 方案 2：回退（≥25 日 + 今日已同步）
    if int(today[8:10]) < 25:
        return False
    conn = sqlite3.connect(settings.db_path)  # stock_daily 在主库
    try:
        row = conn.execute(
            "SELECT MAX(date) FROM stock_daily WHERE date LIKE ?",
            (today[:7] + "%",),
        ).fetchone()
    finally:
        conn.close()
    return row is not None and row[0] == today


def main() -> None:
    parser = argparse.ArgumentParser(description="V2 模拟盘日常操作")
    parser.add_argument("--no-push", action="store_true", help="不推送日报（调试）")
    args = parser.parse_args()

    settings = get_settings()
    today = datetime.now().strftime("%Y-%m-%d")
    logger.info("=" * 60)
    logger.info(f"V2 模拟盘日常操作 | {today} | 独立数据库: {SIM_V2_DB}")
    logger.info("=" * 60)

    # ── 1. V2 模拟盘日操作（T+1 模型，与 LLM 模拟盘同引擎）──
    # V2 规则：持仓上限 20 只 × 单票上限 10%（2026-10-13 起；与 TOP_N_BUY=20 对齐，100万满仓）
    #   ★ 2026-11-01 修复：这里原来硬编码 max_positions=10，而 config.MAX_POSITIONS 已是 20
    #     ⇒ TOP_N_BUY=20 的信号只有前 10 只被处理，其余永远 pending（生产变更静默未生效）。
    #     现在直接引用 config 常量，杜绝两处数字再次漂移。
    #
    # v1.5.2(2026-09-05 固化) V4 长期卖出门槛 = hard_stop_only（用户拍板，见 memory
    #   min-hold-bug-and-month-end-hold 记 70月A/B 裁决）：去掉曾用于"9月一次性整改"的
    #   日期窗，改为**永久**只保留硬止损护栏、停用月内动量规则(死叉/负夏普/相对弱势)
    #   卖出——与"买满10→持有评估整月→月末清仓"初衷一致；月度全清(模式A)不受影响。
    #   阈值 2026-09-27 由 -8% 放宽到 -12%（用户选定 E1，依据见 config.py 注释）。
    #   ⚠️ 原注释引的"70 月 A/B: C +7865%/夏普2.82"是**泄漏口径**数字，已作废；
    #      干净口径（69 月, purge）重跑：A +23.9% / C(-8%) +44.8% / **E1(-12%) +87.6%** / B +152.1%。
    sim = SimEngine(
        settings,
        db_path=SIM_V2_DB,
        max_positions=MAX_POSITIONS,
        per_stock_budget=100_000,
        allow_same_day=True,  # 重训信号凌晨产生，交易日当晚以当日开盘价买入（回测口径）
        push_tag="V2",  # 消息加【V2 N/N】前缀，与 LLM 模拟盘分组区分
        equal_weight_cash=True,  # 每只预算 = 现金 / 可买空缺数（= MAX_POSITIONS − 当前持仓；2026-10-13 起持仓数 20 ⇒ 除数是 20，不再固定除 10）
        sell_rules_mode="hard_stop_only",  # v1.5.2 固化长期 = 只留硬止损(现-12%) + 月末清仓
    )
    result = sim.run_daily(push_report=False)  # 日报统一由本脚本推送
    logger.info(f"V2 模拟盘更新完成: {result}")

    # 月末判定（akshare 交易日历优先，失败回退旧逻辑；一天只调一次）
    is_eom = is_last_trading_day_of_month(settings)

    # ── 2. 月末清仓（模式 A：月末最后交易日以当日收盘价卖出全部持仓）──
    #    与回测"月末强制清仓 + 月初满仓换仓"口径一致；不固定 30/31 日，
    #    以 akshare 交易日历判定月末最后交易日；清仓后重写日结（upsert）。
    if is_eom:
        eom_sold = sim.liquidate_all_at_close(today, reason="月末清仓（换仓）")
        if eom_sold:
            logger.info(
                f"📌 月末最后交易日：以收盘价清仓 {len(eom_sold)} 只 → "
                f"下月重训后首日满仓新 TOP20（模式 A 月度换仓）"
            )
            result["sold"] = (result.get("sold") or []) + eom_sold
        else:
            logger.info("📌 今天是月末最后交易日（无持仓可清仓）")

    # ── 3. V2 组合日报推送 ──
    if not args.no_push:
        try:
            account = get_account_summary(SIM_V2_DB, today)
            positions = get_all_positions(SIM_V2_DB)
            # 已实现/未实现盈亏拆分（2026-08-12 新增，日报展示）
            realized, unrealized = get_realized_unrealized_pnl(SIM_V2_DB)
            # 2026-10-01 fix: 日报"待卖出"须排除【本日已卖出】的个股。
            #   场景: run_daily 先评估卖出规则→标记 pending_sell(如 600363 硬止损),
            #   随后月末清仓 liquidate_all_at_close 已将其卖出(result["sold"] 含之)。
            #   若日报仍照搬 result["marked_sell"], 会出现"已清仓却又提示明日卖出"的矛盾。
            _sold_syms = {t.get("symbol") for t in (result.get("sold") or [])}
            _pending_sells = [
                p for p in (result.get("marked_sell") or [])
                if p.get("symbol") not in _sold_syms
            ]
            text = build_daily_summary_text(
                today,
                account,
                positions,
                result.get("bought", []),
                result.get("sold", []),
                cancelled=result.get("cancelled"),
                pending_sells=_pending_sells,
                max_positions=MAX_POSITIONS,
                realized_pnl=realized,
                unrealized_pnl=unrealized,
            )
            header = f"【V2 模型模拟盘日报 {today}】\n"
            # 组内序号：卖出报告（sold 逐笔，含月末清仓；买入不推消息）之后，日报为最后一条
            n_trades = len(result.get("sold") or [])
            header = f"【V2 {n_trades + 1}/{n_trades + 1}】\n" + header
            push_daily_summary(settings, header + text)
            logger.info("V2 组合日报已推送")
        except Exception as e:
            logger.warning(f"V2 日报推送失败: {e}")

    # ── 4. 月末/非月末提示（cron 每月 1 日 03:00 自动触发）──
    if is_eom:
        logger.info(
            "📌 今天是月末最后交易日——V2 月度重训将在下月 1 日 03:00 自动启动"
            "（cron: 0 3 1 * *（2026-08-10 由 00:00 调整） → v2_monthly_retrain.py）"
        )
    else:
        logger.info("非月末，无重训/清仓安排")


if __name__ == "__main__":
    main()

"""模拟盘核心引擎 — SimEngine。

T+1 模型（同 019 ETF 模拟盘）：
  T 日 20:00（管线 Step 2: 策略选股+LLM）
    → 产生买入信号（save_llm_recommendations）
    → 保存到数据库，今日不交易

  T+1 日 20:00（管线 Step 2.5: --sim-update）
    → 执行 T 日待执行买入信号（用 T+1 日开盘价，检查涨停/停牌）
    → 更新所有持仓估值（用 T+1 日收盘价）
    → 运行卖出规则（多因子评分 ≥ 60 则触发）
    → 写入账户总览

每日流程（run_daily）：
  1. 交易日判断（跳过非交易日）
  2. 加载账户状态 + 检查数据就绪
  3. 查询待执行买入信号
  4. 执行买入（开盘价，检查涨停/停牌/仓位上限）
  5. 更新所有持仓估值（收盘价）
  6. 逐只持仓运行卖出规则
  7. 触发卖出者：以收盘价卖出 → 生成交易报告 → 推送
  8. 写入账户总览
  9. 推送组合日报
"""

from __future__ import annotations

import math
import sqlite3
from datetime import date, datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from sequoia_x.core.config import Settings
from sequoia_x.core.logger import get_logger
from sequoia_x.data.engine import DataEngine

from sequoia_x.simulation.config import (
    INITIAL_CAPITAL,
    PER_STOCK_BUDGET,
    MAX_POSITIONS,
    COMMISSION_RATE,
    STAMP_TAX_RATE,
    SLIPPAGE,
    INDEX_SYMBOL,
    HARD_STOP_LOSS,
)
from sequoia_x.simulation.models import (
    init_sim_tables,
    get_pending_signals,
    insert_position,
    get_all_positions,
    update_position_valuation,
    remove_position,
    get_positions_pending_sell,
    mark_position_for_sell,
    clear_pending_sell,
    get_today_recommended_symbols,
    increment_llm_override,
    reset_llm_override,
    insert_closed_trade,
    upsert_account_daily,
    get_account_summary,
    get_recent_account_days,
    get_cash_balance,
    get_realized_unrealized_pnl,
)
from sequoia_x.simulation.signals import (
    mark_signal_executed,
    mark_signal_cancelled,
)
from sequoia_x.simulation.rules import evaluate_exit
from sequoia_x.simulation.reporter import (
    build_trade_report_text,
    build_daily_summary_text,
    push_trade_report,
)

logger = get_logger(__name__)

# ── 涨跌停限制（A 股） ──
LIMIT_10PCT = 0.10


class SimEngine:
    """模拟盘执行引擎（多仓位版本）。

    Attributes:
        settings: 系统配置。
        engine: 数据引擎（用于读取股票行情）。
        db_path: 数据库路径。
    """

    def __init__(
        self,
        settings: Settings,
        db_path: str | None = None,
        max_positions: int | None = None,
        per_stock_budget: float | None = None,
        allow_same_day: bool = False,
        push_tag: str = "",
        equal_weight_cash: bool = False,
        use_weights: bool = True,
        sell_rules_mode: str = "all",
        sell_rules_until: str | None = None,
    ) -> None:
        self.settings = settings
        self.engine = DataEngine(settings)
        # V4 独立模拟盘：db_path 可自定义（sim_v2.db），与 LLM 模拟盘完全隔离
        self.db_path = db_path or settings.db_path
        # 持仓参数可实例级覆盖（V4=10只×10万，LLM 默认 20只×5万 不变）
        self.max_positions = max_positions or MAX_POSITIONS
        self.per_stock_budget = per_stock_budget or PER_STOCK_BUDGET
        # 2026-09-01: V4 等权满仓——True 时买入预算按"当前现金 / 可买空缺数"均摊,
        #   随账户资金放大(如 100万→200万 时每只预算同步放大), 避免固定预算导致的
        #   末只超额/资金闲置。仅 V4(sim_v2.db) 开启; LLM 模拟盘默认 False 保持原逻辑。
        self.equal_weight_cash = equal_weight_cash
        # 2026-10-03（P0 方向一）：是否按信号携带的 target_weight 分配买入预算。
        #   默认 True 但**只在信号确实带权重时生效**（NULL→按 1.0 处理 = 等权），
        #   故对老信号完全无影响；需要"一键回纯等权"时传 use_weights=False。
        self.use_weights = use_weights
        # V4 专用：True 时当日信号当日执行（重训信号凌晨产生，交易日当晚以当日开盘价买入；
        # LLM 模拟盘默认 False=严格 T+1 不变）
        self.allow_same_day = allow_same_day
        # 推送分组标识（"LLM"/"V2"）：消息加【组名 序号】前缀，微信端乱序时可识别归属。
        # 空串=不加前缀（LSTM 等未启用场景，行为不变）
        self.push_tag = push_tag
        self._push_seq = 0  # 组内序号（卖出报告/清仓报告计数，日报为最后一条）
        # v1.5(2026-09-05) 月度"纯持有+硬止损"冻结（仅 V2 sim_v2.db 实例开启；默认 all=None 不改 LLM sim）：
        #   sell_rules_mode = "all"(月内全规则) | "hard_stop_only"(只留 -12% 硬止损,动量规则停用; **现盘用此档**) | "none"(无月内规则)
        #   sell_rules_until = "YYYY-MM-DD"(含当天) 冻结截止；<=该日期前按 mode 简化规则，
        #      超过则自动回到 "all"（自清除，避免污染下月）。月末清仓(liquidate_all_at_close)与
        #      重训买入链不受影响。
        if sell_rules_mode not in ("all", "none", "hard_stop_only"):
            raise ValueError(f"sell_rules_mode 必须是 all/none/hard_stop_only, 收到 {sell_rules_mode!r}")
        self.sell_rules_mode = sell_rules_mode
        self.sell_rules_until = sell_rules_until
        self._log_sell_policy()   # 启动自检：把本实例的卖出档位打进日志（2026-10-04 用户要求）
        init_sim_tables(self.db_path)

    def _log_sell_policy(self) -> None:
        """启动自检：打印本实例的"月内卖出档位"，防止档位被误改而不自知。

        背景（2026-10-04 用户要求）：V4 盘 = 只留硬止损（用户 09-05 拍板），
        LLM 盘 = 全规则（有意保留）——**两个盘档位不同**，必须一眼能分清。
        账户与库文件一一对应，故把库名写进同一行，避免看日志时混淆。
        每次模拟盘运行（pipeline 每晚都会新建引擎）都会打印这一行，可直接 grep 校验。
        """
        if self.sell_rules_mode == "hard_stop_only":
            detail = "只留硬止损（动量规则/死叉/夏普/相对弱势 全部停用）"
        elif self.sell_rules_mode == "none":
            detail = "完全不止损（纯持有到月末清仓）"
        else:
            detail = "全规则（硬止损/移动止盈/时间/死叉/夏普/相对弱势/LSTM，评分≥60卖出）"
        logger.info(
            f"卖出档位自检 [{Path(self.db_path).name}] mode={self.sell_rules_mode} | "
            f"硬止损={HARD_STOP_LOSS:.0%} | 冻结截止={self.sell_rules_until or '长期'} | {detail}"
        )

    def _push_trade_report(self, trade: dict) -> None:
        """推送交易报告（带分组序号前缀）。"""
        self._push_seq += 1
        push_trade_report(self.settings, trade, tag=self._push_tag_prefix(self._push_seq))

    def _push_tag_prefix(self, seq: int) -> str:
        """分组序号前缀，如【LLM 1】；push_tag 为空时返回空串。"""
        return f"【{self.push_tag} {seq}】" if self.push_tag else ""

    # ════════════════════════════════════════════════════════
    #  主入口
    # ════════════════════════════════════════════════════════

    def run_daily(self, push_report: bool = True) -> dict:
        """执行一个交易日的完整模拟盘流程。

        T+1 模型（同 019 ETF 模拟盘）：
          Step 3: 执行待执行订单（用今日 OPEN）
            ├─ 先卖出（pending_sell → 释放仓位）
            └─ 再买入（pending 信号 → 递补）
          Step 4: 更新估值 + 运行卖出规则（用今日 CLOSE）
            └─ 触发则标记 pending_sell（明日 OPEN 执行）
          Step 5: 写入账户日结

        Args:
            push_report: 是否推送通用日报。LSTM 策略应传 False。

        Returns:
            {"status": "ok"|"skipped"|"error", "actions": [...], ...}
        """
        today_str = date.today().isoformat()
        results: dict = {
            "date": today_str,
            "status": "ok",
            "actions": [],
            "bought": [],
            "sold": [],
            "cancelled": [],
            "marked_sell": [],  # 2026-10-01: 统一为 list(原为 0, 与后续赋值的 list 类型不一致)
            "positions_updated": 0,
        }

        # ── 1. 交易日检查 ──
        if not self._is_trade_day():
            logger.info(f"sim_run_daily: {today_str} 非交易日，跳过")
            results["status"] = "skipped"
            return results

        logger.info(f"═══ 模拟盘每日更新 [{today_str}] ═══")

        # ── 2. 检查数据就绪 ──
        latest_date = self.engine._get_last_date_range()
        if not latest_date or latest_date < today_str:
            logger.warning(f"sim_run_daily: 数据未就绪（latest={latest_date}），跳过")
            results["status"] = "skipped"
            results["detail"] = f"latest_data={latest_date}"
            return results

        # ── 3. 执行待执行订单（T+1 模型，均用今日 OPEN 价） ──
        #    先卖出（释放仓位）→ 再买入（递补）
        sold, bought, cancelled = self._execute_pending_orders(today_str)
        results["sold"] = sold
        results["bought"] = bought
        results["cancelled"] = cancelled
        if sold:
            results["actions"].append(f"卖出 {len(sold)} 只")
        if bought:
            results["actions"].append(f"买入 {len(bought)} 只")
        if cancelled:
            results["actions"].append(f"取消 {len(cancelled)} 只")

        # ── 4. 更新估值 + 运行卖出规则（用今日 CLOSE 评估，标记待卖出） ──
        #    触发条件 → 写入 pending_sell_reason，明日 OPEN 再执行卖出
        marked_positions = self._update_and_evaluate(today_str)
        results["marked_sell"] = marked_positions
        if marked_positions:
            results["actions"].append(f"标记待卖出 {len(marked_positions)} 只")

        # ── 5. 写入账户日结 ──
        self._write_account_daily(today_str)
        results["positions_updated"] = len(get_all_positions(self.db_path))

        # ── 6. 推送组合日报（仅 LLM 策略；LSTM 用独立日报函数）──
        if push_report:
            self._push_daily_summary(today_str, results)

        logger.info(f"═══ 模拟盘更新完成 [{today_str}] ═══")
        if bought:
            logger.info(f"  买入: {' '.join(b['symbol'] for b in bought)}")
        if sold:
            sold_str = " ".join(f'{c["symbol"]}({c["pnl_pct"]:+.1%})' for c in sold)
            logger.info(f"  卖出: {sold_str}")
        if results["marked_sell"]:
            logger.info(f"  标记待卖出: {len(results['marked_sell'])} 只")
        logger.info(f"  当前持仓: {results['positions_updated']} 只")

        return results

    # ════════════════════════════════════════════════════════
    #  待执行订单（T+1 模型：先卖后买，均用开盘价）
    # ════════════════════════════════════════════════════════

    def _execute_pending_orders(self, today_str: str) -> tuple[list[dict], list[dict]]:
        """执行所有待执行订单：先卖出（释放仓位），再买入（递补）。

        均用今日 OPEN 价格执行。卖出和买入的决策依据都是 T-1 日 CLOSE 数据。

        Returns:
            (sold_list, bought_list)
        """
        # 重置 T+1 标记 + 递增持仓天数
        import sqlite3
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("UPDATE sim_positions SET today_opened=0")
            conn.execute("UPDATE sim_positions SET hold_days = hold_days + 1")
            conn.commit()
        sold = self._execute_pending_sells(today_str)
        bought, cancelled = self._execute_pending_buys(today_str)
        return sold, bought, cancelled

    def _execute_pending_sells(self, today_str: str) -> list[dict]:
        """执行所有待卖出订单。

        读取 pending_sell_reason 标记的持仓，用今日 OPEN 价卖出。
        检查跌停/停牌 → 失败则取消标记（不顺延，今晚重新评估）。

        Returns:
            [{"symbol": "600519", "pnl": 1234.56, "pnl_pct": 0.0414, ...}, ...]
        """
        pending = get_positions_pending_sell(self.db_path)
        if not pending:
            return []

        sold: list[dict] = []

        for pos in pending:
            pos_id = pos["id"]
            sym = pos["symbol"]

            # 获取今日行情
            today_data = self._get_today_data(sym, today_str)
            if today_data is None:
                clear_pending_sell(self.db_path, pos_id)
                logger.warning(f"sim 卖 {sym}: 无今日行情，取消待卖出")
                continue

            open_price = today_data["open"]
            prev_close = today_data.get("prev_close", open_price)
            volume = today_data.get("volume", 0)

            # 跌停检查（跌停时卖不出）
            if self._is_limit_down(open_price, prev_close):
                clear_pending_sell(self.db_path, pos_id)
                logger.info(f"sim 卖 {sym}: 开盘跌停，取消待卖出（今晚重新评估）")
                continue

            # 停牌检查
            if volume == 0:
                clear_pending_sell(self.db_path, pos_id)
                logger.info(f"sim 卖 {sym}: 停牌，取消待卖出（今晚重新评估）")
                continue

            # 执行卖出
            exit_reason = pos.get("pending_sell_reason", "规则触发")
            trade = self._execute_sell(
                pos_id=pos_id,
                symbol=sym,
                shares=pos["shares"],
                buy_price=pos["buy_price"],
                buy_date=pos["buy_date"],
                sell_price=open_price,        # ← 关键：用开盘价卖出
                hold_days=pos["hold_days"],
                total_cost=pos["total_cost"],
                strategy_from=pos.get("strategy_from", ""),
                exit_reason=exit_reason,
            )
            if trade:
                sold.append(trade)
                self._push_trade_report(trade)

        return sold

    def liquidate_all_at_close(self, date_str: str,
                               reason: str = "月末清仓（换仓）") -> list[dict]:
        """月末清仓（模式 A）：以指定日收盘价卖出全部持仓。

        与回测"月末强制清仓"口径对应——但模拟盘在月末最后交易日收盘后（18:10 运行）
        以**当日收盘价**直接卖出（回测用当日开盘价，晚 18:10 时收盘价更真实）。
        T+1 保护：当日新买入（today_opened=1）跳过，次日再处理。

        Returns:
            已卖出交易列表（供日报"今日卖出"显示）。
        """
        sold: list[dict] = []
        for pos in get_all_positions(self.db_path):
            if pos.get("today_opened"):
                logger.info(f"sim 月末清仓 {pos['symbol']}: 当日买入 T+1 保护，跳过")
                continue
            today_data = self._get_today_data(pos["symbol"], date_str)
            if today_data is None:
                logger.warning(f"sim 月末清仓 {pos['symbol']}: 无 {date_str} 行情，跳过（保留持仓）")
                continue
            close_price = today_data["close"]
            if close_price <= 0:
                logger.warning(f"sim 月末清仓 {pos['symbol']}: 收盘价无效，跳过")
                continue
            trade = self._execute_sell(
                pos_id=pos["id"],
                symbol=pos["symbol"],
                shares=pos["shares"],
                buy_price=pos["buy_price"],
                buy_date=pos["buy_date"],
                sell_price=close_price,        # ← 关键：以当日收盘价卖出
                hold_days=pos["hold_days"],
                total_cost=pos["total_cost"],
                strategy_from=pos.get("strategy_from", ""),
                exit_reason=reason,
            )
            if trade:
                sold.append(trade)
                self._push_trade_report(trade)
        if sold:
            # 清仓后重写日结（upsert 不重复；run_daily 的日结是清仓前状态）
            self._write_account_daily(date_str)
            logger.info(f"sim 月末清仓完成: {len(sold)} 只，以 {date_str} 收盘价卖出")
        return sold

    def _execute_pending_buys(self, today_str: str) -> list[dict]:
        """执行待买入信号（T-1 日 LLM 推荐；V4 重训信号可当日执行）。

        用今日 OPEN 价买入。检查涨停/停牌/仓位上限/资金。
        超出仓位的信号取消（不留存）。

        Returns:
            [{"symbol": "600519", "shares": 300, "price": 150.00, ...}, ...]
        """
        # 使用实例级持仓参数（LLM 默认 20只×5万，V4 覆盖为 10只×10万）
        _MAX_POS = self.max_positions
        _PER_BUDGET = self.per_stock_budget

        signals = get_pending_signals(self.db_path, allow_same_day=self.allow_same_day)
        if not signals:
            return [], []

        # 检查当前持仓（卖出已执行完，此时仓位已释放）
        current_positions = get_all_positions(self.db_path)
        # 已在持仓中的股票不允许重复买入（防止同一股票多笔仓位）
        held_symbols = {p["symbol"] for p in current_positions}
        if len(current_positions) >= _MAX_POS:
            logger.info(f"sim 买: 持仓已达上限({_MAX_POS}只)，取消所有买入信号")
            for s in signals:
                mark_signal_cancelled(self.db_path, s["id"], "持仓已达上限")
            return [], []

        slots_available = _MAX_POS - len(current_positions)
        cash_balance = self._get_cash()

        # 2026-09-01: V4 等权满仓——均摊预算 = 当前现金 / 可买空缺数(循环前固定计算)。
        #   使每只买入金额随账户资金放大(消除"末只超额/资金闲置"), 兼顾整手取整的少量残留。
        _ew_budget = (cash_balance / slots_available) if (self.equal_weight_cash and slots_available > 0) else None

        bought: list[dict] = []
        cancelled: list[dict] = []

        for signal in signals[:slots_available]:
            sym = signal["symbol"]
            cancel_reason = None

            # 已在持仓中的股票不允许重复买入
            if sym in held_symbols:
                cancel_reason = f"已在持仓中（{sym}）"
                mark_signal_cancelled(self.db_path, signal["id"], cancel_reason)
                logger.info(f"sim 买 {sym}: 已在持仓中，跳过")
                cancelled.append({"symbol": sym, "reason": cancel_reason})
                continue

            today_data = self._get_today_data(sym, today_str)
            if today_data is None:
                cancel_reason = "无今日行情数据"
                mark_signal_cancelled(self.db_path, signal["id"], cancel_reason)
                logger.warning(f"sim 买 {sym}: {cancel_reason}")
                cancelled.append({"symbol": sym, "reason": cancel_reason})
                continue

            open_price = today_data["open"]
            prev_close = today_data.get("prev_close", open_price)
            volume = today_data.get("volume", 0)

            if self._is_limit_up(open_price, prev_close):
                cancel_reason = f"开盘涨停（前收{prev_close:.2f}→开{open_price:.2f}）"
                mark_signal_cancelled(self.db_path, signal["id"], cancel_reason)
                logger.info(f"sim 买 {sym}: 涨停")
                cancelled.append({"symbol": sym, "reason": cancel_reason})
                continue

            if self._is_limit_down(open_price, prev_close):
                cancel_reason = "开盘跌停"
                mark_signal_cancelled(self.db_path, signal["id"], cancel_reason)
                logger.info(f"sim 买 {sym}: 跌停")
                cancelled.append({"symbol": sym, "reason": cancel_reason})
                continue

            if volume == 0:
                cancel_reason = "停牌（当日零成交）"
                mark_signal_cancelled(self.db_path, signal["id"], cancel_reason)
                logger.info(f"sim 买 {sym}: 停牌")
                cancelled.append({"symbol": sym, "reason": cancel_reason})
                continue

            if _ew_budget is not None:
                # V4 等权满仓: 每只预算 = 均摊预算(min 当前现金), 随账户资金放大
                base_budget = min(_ew_budget, cash_balance)
            else:
                # 原逻辑: 每只固定预算上限
                base_budget = min(_PER_BUDGET, cash_balance)
            # 2026-10-03（P0 方向一）：按信号携带的目标权重分配预算。
            #   · target_weight 为 NULL（老数据 / 未启用）→ 权重 1.0 = 等权，行为与历史**完全一致**
            #   · 口径与回测一致（均值 1）：每只预算 = 基准预算 × 权重
            #   · 回滚开关：SimEngine(use_weights=False) → 忽略权重，回纯等权
            #   ★ 2026-11-01 修复：原来写成 `_w <= 0 → 1.0`，把优化器明确给的 **0 权重**
            #     也改成了满权重 ⇒ 下面 `if _w == 0` 的分支永远进不去，0 权重股会被照买。
            #     现在只有 NULL（老数据）才回 1.0；0 保持 0 → 预算 0 → 不买（与回测同口径）。
            _w = signal.get("target_weight")
            if not self.use_weights or _w is None:
                _w = 1.0
            elif _w < 0:
                _w = 0.0  # 异常负数按 0 处理，避免负预算
            budget = min(base_budget * _w, cash_balance)
            buy_price = open_price * (1 + SLIPPAGE)
            max_shares = int(budget // buy_price // 100) * 100

            if max_shares <= 0:
                if _w == 0:
                    # 组合优化给 0 权重 = 明确"不买这只"（回测同口径：预算 0 自然买不进）
                    cancel_reason = "组合优化权重为0（不买入）"
                else:
                    cancel_reason = f"资金不足（预算{budget:.0f}，不够1手）"
                mark_signal_cancelled(self.db_path, signal["id"], cancel_reason)
                cancelled.append({"symbol": sym, "reason": cancel_reason})
                continue

            cost = max_shares * buy_price
            commission = max(cost * COMMISSION_RATE, 0.0)
            total_cost = cost + commission

            if total_cost > cash_balance:
                max_shares = int(cash_balance // buy_price // 100) * 100
                if max_shares <= 0:
                    cancel_reason = "现金余额不足"
                    mark_signal_cancelled(self.db_path, signal["id"], cancel_reason)
                    cancelled.append({"symbol": sym, "reason": cancel_reason})
                    continue
                cost = max_shares * buy_price
                commission = max(cost * COMMISSION_RATE, 0.0)
                total_cost = cost + commission

            try:
                insert_position(self.db_path, symbol=sym,
                    strategy_from=signal.get("strategy_from", ""),
                    buy_date=today_str, buy_price=round(buy_price, 4),
                    shares=max_shares, total_cost=round(total_cost, 2),
                    signal_id=signal["id"])
            except sqlite3.IntegrityError as e:
                # 兜底：同一股票同一天已开仓（如重复信号残留），取消本信号而非崩溃
                cancel_reason = f"重复开仓冲突（{e}）"
                mark_signal_cancelled(self.db_path, signal["id"], cancel_reason)
                logger.warning(f"sim 买 {sym}: {cancel_reason}")
                cancelled.append({"symbol": sym, "reason": cancel_reason})
                continue
            mark_signal_executed(self.db_path, signal["id"],
                                 round(buy_price, 4), max_shares)
            cash_balance -= total_cost
            # 关键：同批次信号中可能重复出现同一股票（如多次运行 main.py 产生重复信号），
            # 已买入的必须加入 held_symbols，后续重复信号走"已在持仓中"取消分支，
            # 否则 insert_position 触发 UNIQUE(symbol, buy_date) 冲突导致整个模拟盘更新崩溃
            held_symbols.add(sym)
            bought.append({"symbol": sym, "shares": max_shares,
                           "price": round(buy_price, 4), "cost": round(total_cost, 2)})
            logger.info(f"sim 买: {sym} {max_shares}股 @ {buy_price:.4f}")

        remaining = signals[slots_available:]
        for s in remaining:
            r = "仓位不足，取消待下次推荐"
            mark_signal_cancelled(self.db_path, s["id"], r)
            cancelled.append({"symbol": s["symbol"], "reason": r})
        if remaining:
            logger.info(f"sim 买: 取消 {len(remaining)} 条未执行信号")

        return bought, cancelled

    # ════════════════════════════════════════════════════════
    #  估值更新 + 卖出判定（T+1 模型：只标记，不平仓）
    # ════════════════════════════════════════════════════════

    def _update_and_evaluate(self, today_str: str) -> list[dict]:
        """更新所有持仓估值，运行卖出规则，触发则标记待卖出（明日 OPEN 执行）。

        注意：这里只写入 pending_sell_reason，不实际平仓。
        实际卖出在次日 _execute_pending_sells() 中以开盘价执行。

        Returns:
            标记为待卖出的持仓列表：[{"symbol":"000757","reason":"..."}, ...]
        """
        positions = get_all_positions(self.db_path)
        if not positions:
            return []

        index_df = self._get_index_df(today_str)
        # 获取今日 LLM 推荐的股票（用于卖出覆盖：推荐股不卖出）
        today_llm_picks = get_today_recommended_symbols(self.db_path, today_str)
        marked_positions: list[dict] = []

        # v1.5(2026-09-05) 月内卖出冻结判定（仅 V2 实例 sell_rules_mode≠"all" 时生效）
        # 冻结在 sell_rules_until(含当天) 前有效；超过该日期自动回到全规则（自清除）。
        freeze_active = self.sell_rules_mode != "all" and (
            self.sell_rules_until is None or today_str <= self.sell_rules_until)
        only_hard_stop = freeze_active and self.sell_rules_mode == "hard_stop_only"
        freeze_no_rules = freeze_active and self.sell_rules_mode == "none"

        for pos in positions:
            # 已标记待卖出的跳过（等待明日执行）
            if pos.get("pending_sell_reason"):
                continue

            sym = pos["symbol"]
            pos_id = pos["id"]

            df = self.engine.get_ohlcv(sym)
            if df.empty:
                continue

            today_mask = df["date"] == today_str
            if not today_mask.any():
                continue

            today_row = df[today_mask].iloc[-1]
            close_price = today_row["close"]

            # 更新估值
            update_position_valuation(
                self.db_path, pos_id, close_price,
                pos["shares"], pos["total_cost"],
            )

            # 重新读取持仓
            updated_pos = self._get_position(pos_id)
            if updated_pos is None:
                continue

            # 运行卖出规则
            # v1.4 (2026-08-12): 传入今日开盘价 day_open → 硬止损"开盘价优先+收盘确认"双轨触发，
            # 跳空低开跌破止损线当天即标记卖出，收窄 T+1 模型下的止损跳空亏损
            if freeze_no_rules:
                # 冻结"none"：完全停止月内规则卖出（仅保留月末清仓；硬止损也不跑）。
                # 估值已在上方更新，仅不标记卖出。
                continue
            result = evaluate_exit(
                entry_price=updated_pos["buy_price"],
                current_price=close_price,
                highest_price=updated_pos["highest_price"] or updated_pos["buy_price"],
                hold_days=updated_pos["hold_days"],
                symbol=sym,
                symbol_df=df.tail(30),
                index_df=index_df.tail(30) if index_df is not None else None,
                today_opened=bool(updated_pos.get("today_opened", 0)),
                day_open=float(today_row["open"]) if "open" in today_row.index else None,
                only_hard_stop=only_hard_stop,  # v1.5 冻结 hard_stop_only(=纯持有+硬止损护栏)
            )

            if result.should_exit:
                # LLM 同日推荐覆盖：若该股也在今日 LLM 推荐中，则继续持有
                # 但连续覆盖 ≥ 3 次后强制卖出，不再覆盖
                if sym in today_llm_picks:
                    override_count = increment_llm_override(self.db_path, pos_id)
                    MAX_OVERRIDE = 3
                    if override_count >= MAX_OVERRIDE:
                        mark_position_for_sell(self.db_path, pos_id,
                                               f"LLM覆盖{MAX_OVERRIDE}次后强制卖出({result.reason})")
                        marked_positions.append({"symbol": sym, "reason": result.reason})
                        logger.info(
                            f"sim 评: {sym} LLM已连续覆盖{override_count}次，"
                            f"强制执行卖出"
                        )
                    else:
                        logger.info(
                            f"sim 评: {sym} 卖出触发但 LLM 同日推荐"
                            f"（第{override_count}次覆盖），继续持有"
                        )
                    continue

                # 未覆盖：标记待卖出（明日以开盘价执行）
                mark_position_for_sell(self.db_path, pos_id, result.reason)
                marked_positions.append({"symbol": sym, "reason": result.reason})
                logger.info(
                    f"sim 评: {sym} 触发卖出（{result.reason}），"
                    f"明日 OPEN 执行"
                )

        return marked_positions

    # ════════════════════════════════════════════════════════
    #  卖出执行
    # ════════════════════════════════════════════════════════

    def _execute_sell(self, pos_id: int, symbol: str, shares: int,
                      buy_price: float, buy_date: str, sell_price: float,
                      hold_days: int, total_cost: float,
                      strategy_from: str, exit_reason: str) -> Optional[dict]:
        """以收盘价卖出持仓。

        计算含佣金+印花税+滑点的净收入，写入 closed_trades 表。

        Returns:
            交易记录 dict（用于生成报告），或 None（失败时）。
        """
        sell_px = sell_price * (1 - SLIPPAGE)
        revenue = shares * sell_px
        commission = max(revenue * COMMISSION_RATE, 0.0)
        stamp_tax = max(revenue * STAMP_TAX_RATE, 0.0)
        net_revenue = revenue - commission - stamp_tax
        pnl = net_revenue - total_cost
        pnl_pct = pnl / total_cost if total_cost > 0 else 0.0

        # 计算持有期最大回撤（从历史数据）
        max_dd = self._calc_max_drawdown(symbol, buy_date, date.today().isoformat())

        # 计算持有期夏普率
        sharpe = self._calc_hold_sharpe(symbol, buy_date, date.today().isoformat())

        trade = {
            "symbol": symbol,
            "name": self._get_stock_name(symbol),
            "strategy_from": strategy_from,
            "buy_date": buy_date,
            "sell_date": date.today().isoformat(),
            "hold_days": hold_days,
            "buy_price": buy_price,
            "sell_price": round(sell_px, 4),
            "shares": shares,
            "total_cost": total_cost,
            "total_revenue": round(net_revenue, 2),
            "commission": round(commission, 2),
            "stamp_tax": round(stamp_tax, 2),
            "pnl": round(pnl, 2),
            "pnl_pct": round(pnl_pct, 6),
            "max_drawdown": round(max_dd, 6) if max_dd is not None else None,
            "sharpe_ratio": round(sharpe, 4) if sharpe is not None else None,
            "exit_reason": exit_reason,
        }

        # 从持仓表删除
        removed = remove_position(self.db_path, pos_id)
        if removed is None:
            logger.error(f"sim: 卖出 {symbol} 时持仓记录不存在")
            return None

        # 写入已完成交易
        insert_closed_trade(self.db_path, trade)

        logger.info(
            f"sim: 卖出 {symbol} {shares}股 @ {sell_px:.4f} "
            f"PNL={pnl:+.2f}({pnl_pct:+.2%}) "
            f"原因: {exit_reason}"
        )

        return trade

    # ════════════════════════════════════════════════════════
    #  账户总览
    # ════════════════════════════════════════════════════════

    def _write_account_daily(self, today_str: str) -> None:
        """写入当日账户总览。"""
        # 运行时读取配置（支持 LSTM 等策略动态覆盖模块级参数）
        from sequoia_x.simulation.config import INITIAL_CAPITAL as _INIT_CAP

        positions = get_all_positions(self.db_path)
        cash = self._get_cash()
        stock_value = sum(p["current_value"] or 0 for p in positions)
        total_value = cash + stock_value
        position_count = len(positions)

        # 计算当日盈亏
        prev_day = get_account_summary(self.db_path,
                                       self._get_prev_trade_day(today_str))
        if prev_day:
            daily_pnl = total_value - prev_day["total_value"]
            daily_pnl_pct = daily_pnl / prev_day["total_value"] if prev_day["total_value"] > 0 else 0.0
        else:
            daily_pnl = total_value - _INIT_CAP
            daily_pnl_pct = daily_pnl / _INIT_CAP if _INIT_CAP > 0 else 0.0

        total_pnl = total_value - _INIT_CAP
        total_return = total_pnl / _INIT_CAP if _INIT_CAP > 0 else 0.0

        record = {
            "date": today_str,
            "cash": round(cash, 2),
            "stock_value": round(stock_value, 2),
            "total_value": round(total_value, 2),
            "daily_pnl": round(daily_pnl, 2),
            "daily_pnl_pct": round(daily_pnl_pct, 6),
            "total_pnl": round(total_pnl, 2),
            "total_return": round(total_return, 6),
            "position_count": position_count,
        }
        upsert_account_daily(self.db_path, record)
        logger.info(
            f"sim: 账户日结 {today_str} 总资产{total_value:.2f} "
            f"({total_return:+.2%}) 持仓{position_count}只"
        )

    # ════════════════════════════════════════════════════════
    #  日报推送
    # ════════════════════════════════════════════════════════

    def _push_daily_summary(self, today_str: str, results: dict) -> None:
        """推送组合日报到微信。"""
        try:
            positions = get_all_positions(self.db_path)
            account = get_account_summary(self.db_path, today_str)
            # 已实现/未实现盈亏拆分（2026-08-12 新增，日报展示）
            realized, unrealized = get_realized_unrealized_pnl(self.db_path)
            # 2026-10-01 fix: 与 v2_simulation_daily 同一防线——"待卖出"须排除【本日已卖出】的个股。
            #   否则若调用方在 run_daily 之后又执行了卖出(如月末清仓), 日报会显示
            #   "已卖出却又待卖"的矛盾(见 09-30 600363 案例)。对 LLM 模拟盘无副作用
            #   (已卖出的本就不应再列"待卖"), 但可防御引擎被复用于含清仓的场景。
            _sold_syms = {t.get("symbol") for t in (results.get("sold") or [])}
            _pending_sells = [
                p for p in (results.get("marked_sell") or [])
                if p.get("symbol") not in _sold_syms
            ]
            text = build_daily_summary_text(
                today_str=today_str,
                account=account,
                positions=positions,
                bought=results.get("bought", []),
                sold=results.get("sold", []),
                cancelled=results.get("cancelled", []),
                pending_sells=_pending_sells,
                max_positions=self.max_positions,
                realized_pnl=realized,
                unrealized_pnl=unrealized,
            )
            if text:
                # 日报是组内最后一条：序号=交易报告数+1，总数=序号（如【LLM 3/3】）
                if self.push_tag:
                    n = self._push_seq + 1
                    text = f"【{self.push_tag} {n}/{n}】\n{text}"
                from wxpusher import WxPusher
                WxPusher.send_message(
                    content=text,
                    token=self.settings.wxpusher_token,
                    topic_ids=self.settings.wxpusher_topic_ids,
                    content_type=1,
                )
                logger.info("sim: 组合日报推送成功")
        except Exception as e:
            logger.warning(f"sim: 组合日报推送失败: {e}")

    # ════════════════════════════════════════════════════════
    #  辅助方法
    # ════════════════════════════════════════════════════════

    def _is_trade_day(self) -> bool:
        """判断当日是否为交易日（复用 DataSync 的判断逻辑）。"""
        from sequoia_x.data.sync import DataSync
        return DataSync(self.settings).is_trade_day()

    def _get_cash(self) -> float:
        """获取当前可用现金余额。"""
        return get_cash_balance(self.db_path)

    def _get_today_data(self, symbol: str, today_str: str) -> Optional[dict]:
        """获取某只股票今日的开盘价、前收盘价、成交量。

        从主库（settings.db_path）的 stock_daily 表查询：
          - 今日行（date = today_str）：获取 open, volume
          - 前一日行（date < today_str 的最新行）：获取 close（作为前收盘价）

        注意：行情数据在全市场主库（sequoia_v2.db），模拟盘独立库（如 sim_v2.db）
        只有 sim_* 表，必须用 settings.db_path 查行情。
        """
        with sqlite3.connect(self.settings.db_path) as conn:
            # 今日数据
            row = conn.execute(
                "SELECT open, close, volume FROM stock_daily WHERE symbol=? AND date=?",
                (symbol, today_str),
            ).fetchone()
            if row is None:
                return None

            # 前一日收盘
            prev = conn.execute(
                "SELECT close FROM stock_daily WHERE symbol=? AND date<? "
                "ORDER BY date DESC LIMIT 1",
                (symbol, today_str),
            ).fetchone()

        return {
            "open": row[0] or 0.0,
            "close": row[1] or 0.0,
            "volume": row[2] or 0,
            "prev_close": prev[0] if prev else row[0],
        }

    def _get_position(self, pos_id: int) -> Optional[dict]:
        """按 ID 获取持仓记录。"""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute("SELECT * FROM sim_positions WHERE id=?", (pos_id,)).fetchone()
        return dict(row) if row else None

    def _get_index_df(self, today_str: str) -> Optional[pd.DataFrame]:
        """获取上证指数日线数据（用于相对强弱比较）。

        指数数据在主库（settings.db_path）的 index_daily 表。
        """
        try:
            with sqlite3.connect(self.settings.db_path) as conn:
                df = pd.read_sql(
                    "SELECT date, close FROM index_daily WHERE symbol=? "
                    "ORDER BY date",
                    conn,
                    params=(INDEX_SYMBOL,),
                )
            if not df.empty:
                df["date"] = pd.to_datetime(df["date"])
                return df
        except Exception as e:
            logger.debug(f"sim: 指数数据获取失败: {e}")
        return None

    def _get_prev_trade_day(self, today_str: str) -> str:
        """获取前一个交易日。"""
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT date FROM sim_account_daily WHERE date<? "
                "ORDER BY date DESC LIMIT 1",
                (today_str,),
            ).fetchone()
        return row[0] if row else today_str

    def _get_stock_name(self, symbol: str) -> str:
        """获取股票名称（本地 SQLite 优先，腾讯 API 回退）。"""
        return self.engine.get_stock_name(symbol)

    def _calc_max_drawdown(self, symbol: str, start_date: str, end_date: str) -> Optional[float]:
        """计算某只股票在指定区间内的最大回撤。"""
        try:
            df = self.engine.get_ohlcv(symbol)
            if df.empty:
                return None
            mask = (df["date"] >= start_date) & (df["date"] <= end_date)
            segment = df[mask]
            if len(segment) < 2:
                return None
            closes = segment["close"].values
            peak = closes[0]
            max_dd = 0.0
            for c in closes:
                if c > peak:
                    peak = c
                dd = (peak - c) / peak
                if dd > max_dd:
                    max_dd = dd
            return -max_dd
        except Exception:
            return None

    def _calc_hold_sharpe(self, symbol: str, start_date: str, end_date: str) -> Optional[float]:
        """计算持有期间的年化夏普率。"""
        try:
            df = self.engine.get_ohlcv(symbol)
            if df.empty:
                return None
            mask = (df["date"] >= start_date) & (df["date"] <= end_date)
            segment = df[mask]
            if len(segment) < 5:
                return None
            closes = segment["close"].values
            daily_rets = pd.Series(closes).pct_change().dropna().values
            if len(daily_rets) < 2:
                return None
            mean_r = float(np.mean(daily_rets))
            std_r = float(np.std(daily_rets, ddof=1))
            if std_r < 1e-10:
                return 0.0
            rf_daily = 0.03 / 252
            return (mean_r - rf_daily) / std_r * math.sqrt(252)
        except Exception:
            return None

    @staticmethod
    def _is_limit_up(open_price: float, prev_close: float) -> bool:
        """判断开盘是否涨停。"""
        if prev_close <= 0:
            return False
        return open_price >= prev_close * (1 + LIMIT_10PCT)

    @staticmethod
    def _is_limit_down(open_price: float, prev_close: float) -> bool:
        """判断开盘是否跌停。"""
        if prev_close <= 0:
            return False
        return open_price <= prev_close * (1 - LIMIT_10PCT)

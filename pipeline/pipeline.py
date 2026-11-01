#!/usr/bin/env python
"""Sequoia-X V2 全自动管线编排器。

由 cron 在 18:10 启动，依次执行 sync → strategy → 018 → 未来项目。
上一步完成立即启动下一步，不依赖固定时间。

使用方法：
    python pipeline/pipeline.py

新增项目：在下方 STEPS 配置列表中加一项即可，无需改其他代码。
状态文件：/public/home/hpc/zhulei/superman/quant/code/pipeline_status.json
"""

from __future__ import annotations

import subprocess
import sys
import time
from datetime import date, datetime
from pathlib import Path

# ── 让 Python 能找到 sequoia_x 包 ──
PROJECT_DIR: Path = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_DIR))

from pipeline.status import PipelineStatus, push_pipeline_summary
from sequoia_x.core.logger import get_logger

logger = get_logger(__name__)

# ════════════════════════════════════════════════════════════
#  路径常量（请根据实际环境调整）
# ════════════════════════════════════════════════════════════

PY312: str = "/home/zhulei/anaconda3/envs/zhulei_py312/bin/python"  # 004 项目 Python 3.12
PY39: str = "/home/zhulei/anaconda3/envs/zhulei/bin/python"         # 018 项目 Python 3.9
P018_DIR: str = "/public/home/hpc/zhulei/superman/quant/code/018_unified_trading"

# ════════════════════════════════════════════════════════════
#  步骤配置（按顺序执行）
# ════════════════════════════════════════════════════════════
#
# 新增项目在这里加一项，格式：
#   {
#       "id":       唯一标识（snake_case，用于 status.json key）
#       "name":     中文名称（日志和推送显示）
#       "cmd":      命令参数列表（不含 python 自身）
#       "cwd":      工作目录
#       "python":   Python 可执行文件路径
#       "required": True=进程崩溃退出时终止管线；False=失败告警继续
#       "timeout":  超时秒数，到达后强制 kill 该进程（0=不限制）
#   }
#

STEPS: list[dict] = [
    # ── 1. 数据同步（必需） ──
    {
        "id": "sync",
        "name": "数据同步",
        "cmd": ["main.py", "--sync-only"],
        "cwd": str(PROJECT_DIR),
        "python": PY312,
        "required": True,
        "timeout": 14400,  # 4h（baostock 慢时 3h 不够用）
    },
    # ── 1.5. 数据校验（同步完立即对拍，非必需） ──
    # 【2026-10-06 新增】用同花顺 daily-k-10d（1MB）当独立标尺，校验刚同步的数据。
    #   背景：2026-10-06 跨源对拍一次查出 3 类历史事故（07-06 污染 / 复权口径 /
    #   单位错乱），但都是**几个月后**才发现的。此步骤让同类问题在**当天**就报警。
    #   成本：1MB 流量 + 约 5 秒。
    #   required=False：校验失败/告警**不阻断选股**（数据对不对由人决策，不停管线）。
    #   API Key 从 .env 读取（见该脚本头部注释——cron 不加载 bashrc）。
    {
        "id": "verify_data",
        "name": "数据校验(同花顺对拍)",
        "cmd": ["scripts/daily_dump_verify.py"],
        "cwd": str(PROJECT_DIR),
        "python": PY312,
        "required": False,
        "timeout": 600,  # 10min（正常约 5s；留足余量应对网络慢）
    },
    # ── 1.6. 数据体检（单位自证 / 价格跳变，非必需） ──
    # 【2026-10-16 新增】科创板 volume ×100 事故后加的**第二道防线**。
    #   为什么已有 verify_data 还要它：verify_data 靠**同花顺对拍**，有两个盲区 ——
    #     ① 只覆盖**最近 10 个交易日**（更早的问题查不到）；
    #     ② dump 接口不可用/限流时该步骤整体失效。
    #   本步骤是**表级、本地**检查（`--quick` 不联网），覆盖所有写入者
    #   （含 `backfill_history.py` 这类**绕过 sync 直接 executemany 写库**的脚本）。
    #   实测耗时 **8 秒**；判据：近 N 日 `amount/volume/close` 越界行数 ≥ 30 即告警。
    #   API Key 不需要（--quick 不联网）；required=False：告警不阻断选股。
    #   ⚠️ **不加 `--no-push`** —— 第二道防线的意义就是"能喊出来"，
    #      静默的检查等于没有（与 verify_data 保持一致）。
    {
        "id": "audit_data",
        "name": "数据体检(单位自证/跳变)",
        "cmd": ["scripts/audit_data_integrity.py", "--quick"],
        "cwd": str(PROJECT_DIR),
        "python": PY312,
        "required": False,
        "timeout": 300,  # 5min（实测约 8s；留足余量）
    },
    # ── 2. 策略选股 + LLM（必需） ──
    # 【2026-10-01 变更】原 LLM 策略（8策略→LLM）已由独立子项目 024_llm_hs300 取代
    #   （LLM 直接从沪深300成份股选2只）。子项目**不自己拉数据**，就着本管线
    #   sync 完成后的位置运行 —— 与"原 LLM 策略的启动时机"一致。
    #   数据全部来自本项目库(只读复用)。
    {
        "id": "llm_hs300",
        "name": "LLM-HS300选股(024)",
        "cmd": ["scripts/main_hs300.py"],
        "cwd": str(PROJECT_DIR.parent / "024_llm_hs300"),
        "python": PY312,
        "required": False,   # 失败不阻断本管线（不影响 V4）
        "timeout": 1800,     # 30min（LLM 分析 300 只）
    },
    # ── 2.5. LSTM 增量学习（已暂停-新模型开发中） ──
    # {
    #     "id": "lstm_incremental",
    #     "name": "LSTM 增量学习",
    #     "cmd": ["-m", "sequoia_x.model_selection.train", "--incremental"],
    #     "cwd": str(PROJECT_DIR),
    #     "python": PY312,
    #     "required": False,
    #     "timeout": 600,  # 10min
    # },
    # ── 2.6. LSTM 预测+信号写入（已暂停-新模型开发中） ──
    # {
    #     "id": "lstm_predict",
    #     "name": "LSTM 预测+信号写入",
    #     "cmd": ["-m", "sequoia_x.model_selection.simulation.daily"],
    #     "cwd": str(PROJECT_DIR),
    #     "python": PY312,
    #     "required": False,
    #     "timeout": 900,  # 15min（包括股票池预测）
    # },
    # ── 3. 模拟盘更新（策略选股后执行，T+1 模式） ──
    # 【2026-10-01 变更】原 LLM 模拟盘改由 024_llm_hs300 的 sim_update_hs300.py 承担
    #   （独立库 sim_hs300.db，买卖/日结/收益率逻辑与原策略完全相同）。
    {
        "id": "sim_hs300",
        "name": "HS300模拟盘日结(024)",
        "cmd": ["scripts/sim_update_hs300.py"],
        "cwd": str(PROJECT_DIR.parent / "024_llm_hs300"),
        "python": PY312,
        "required": False,
        "timeout": 900,   # 15min
    },
    # ── 3.1 LLM-HS300 月度报告（仅月末最后交易日触发，其余日子秒退）──
    # 【2026-11-01 用户决定：停用独立推送】
    #   原因：LLM 月报已并入"V4+LLM 模拟盘月度报告"（次月 1 日重训后推送，
    #   见 scripts/v2_monthly_retrain.py Step6）⇒ 两份内容重复，只保留合并版。
    #   脚本本身保留（含月份口径修复），需要时可手动补推/打印：
    #     cd ../024_llm_hs300 && python scripts/monthly_report_hs300.py --month 2026-10
    #     （默认 = 上个月；加 --no-push 只打印不推送）
    # {
    #     "id": "monthly_report_hs300",
    #     "name": "LLM-HS300月度报告(024)",
    #     "cmd": ["scripts/monthly_report_hs300.py", "--if-month-end"],
    #     "cwd": str(PROJECT_DIR.parent / "024_llm_hs300"),
    #     "python": PY312,
    #     "required": False,
    #     "timeout": 300,
    # },
    # ── 3.4. V2 模拟盘日常操作（LLM 模拟盘之后，独立 sim_v2.db，完全隔离）──
    {
        "id": "v2_simulation",
        "name": "V2模拟盘操作",
        "cmd": ["scripts/v2_simulation_daily.py"],
        "cwd": str(PROJECT_DIR),
        "python": PY312,
        "required": False,
        "timeout": 900,  # 15min（买卖执行+估值+日报推送）
    },
    # ── 3.5. 策略汇总推送（可选，必须在模拟盘更新之后） ──
    {
        "id": "strategy_summary",
        "name": "策略汇总推送",
        "cmd": ["-m", "sequoia_x.simulation.strategy_summary", "--push"],
        "cwd": str(PROJECT_DIR),
        "python": PY312,
        "required": False,
        "timeout": 30,
    },
    # ── 4. 018 LSTM 策略（可选，已暂停） ──
    # {
    #     "id": "p018_lstm",
    #     "name": "018 LSTM 策略",
    #     "cmd": ["run_daily.py", "--strategy", "lstm"],
    #     "cwd": P018_DIR,
    #     "python": PY39,
    #     "required": False,
    #     "timeout": 1800,  # 30min
    # },
    # ── 4. 018 指标策略（可选，已暂停） ──
    # {
    #     "id": "p018_indicator",
    #     "name": "018 指标策略",
    #     "cmd": ["run_daily.py", "--strategy", "indicator"],
    #     "cwd": P018_DIR,
    #     "python": PY39,
    #     "required": False,
    #     "timeout": 1800,  # 30min
    # },
    # ── 未来项目加入示例 ──
    # {
    #     "id": "p019",
    #     "name": "019 项目",
    #     "cmd": ["run.py"],
    #     "cwd": "/public/home/hpc/zhulei/superman/quant/code/019_xxx",
    #     "python": PY312,
    #     "required": False,
    #     "timeout": 1800,
    # },
]


# ════════════════════════════════════════════════════════════
#  交易日判断（轻量级，无 baostock 依赖）
# ════════════════════════════════════════════════════════════


def is_trade_day(check_date: date | None = None) -> bool:
    """判断当日是否为 A 股交易日。

    两层策略：
    1. 周末过滤（最快）
    2. chinese_calendar 节假日判断

    Args:
        check_date: 检查日期，默认当天。

    Returns:
        True 表示交易日或无法确定（fail-open）。
    """
    if check_date is None:
        check_date = date.today()
    # 第1层：周末
    if check_date.weekday() >= 5:
        return False
    # 第2层：chinese_calendar 离线库
    try:
        from chinese_calendar import is_workday

        return is_workday(check_date)
    except ImportError:
        logger.warning("chinese_calendar 未安装，默认视为交易日")
        return True


# ════════════════════════════════════════════════════════════
#  步骤执行器
# ════════════════════════════════════════════════════════════


def run_step(step: dict, status: PipelineStatus) -> bool:
    """执行一个管线步骤。

    Args:
        step:    步骤配置字典
        status:  PipelineStatus 实例

    Returns:
        True=可继续管线（成功 或 非必需步骤失败），
        False=必须终止。
    """
    sid: str = step["id"]
    name: str = step["name"]
    cmd: list[str] = [step["python"]] + step["cmd"]
    cwd: str = step["cwd"]
    required: bool = step["required"]
    timeout: int | None = step["timeout"] or None  # None = 不限制

    logger.info(f"═══ 步骤 [{sid}] {name} 开始 ═══")
    status.start_step(sid)
    t0: float = time.time()

    try:
        result = subprocess.run(
            cmd,
            cwd=cwd,
            timeout=timeout,
        )
        elapsed: float = time.time() - t0
        success: bool = result.returncode == 0

        if success:
            logger.info(f"✅ [{sid}] {name} 完成（耗时 {elapsed:.0f}s）")
            status.complete_step(sid, success=True)
            return True
        else:
            logger.error(
                f"❌ [{sid}] {name} 失败"
                f"（退出码 {result.returncode}, 耗时 {elapsed:.0f}s）"
            )
            status.complete_step(
                sid, success=False, error=f"exit code {result.returncode}"
            )
            if required:
                logger.error(f"管线终止：必需步骤 [{sid}] 失败")
                return False
            logger.warning(f"可选步骤 [{sid}] 失败，继续管线")
            return True

    except subprocess.TimeoutExpired:
        elapsed = time.time() - t0
        err = f"超时（{timeout}s）"
        logger.error(f"❌ [{sid}] {name} {err}（耗时 {elapsed:.0f}s）")
        status.complete_step(sid, success=False, error=err)
        if required:
            return False
        return True

    except Exception as e:
        elapsed = time.time() - t0
        err = str(e)
        logger.error(f"❌ [{sid}] {name} 异常: {err}（耗时 {elapsed:.0f}s）")
        status.complete_step(sid, success=False, error=err)
        if required:
            return False
        return True


# ════════════════════════════════════════════════════════════
#  管线入口
# ════════════════════════════════════════════════════════════


def main() -> None:
    t0: float = time.time()

    logger.info("=" * 60)
    logger.info("Sequoia-X 全自动管线启动")
    logger.info(f"日期: {date.today().isoformat()}")
    logger.info(f"时间: {datetime.now().strftime('%H:%M:%S')}")
    logger.info("=" * 60)

    # ────────────────────────────────────────────────
    #  交易日判断（管线级前置条件）
    # ────────────────────────────────────────────────
    if not is_trade_day():
        logger.info("⏭️ 非交易日，管线跳过")
        status = PipelineStatus()
        status.reset()
        status.data["pipeline_status"] = "skipped"
        status.data["started_at"] = datetime.now().strftime("%H:%M:%S")
        status.finish("skipped")

        # 推送跳过通知
        _push_skip_notice()
        return

    # ────────────────────────────────────────────────
    #  初始化状态文件
    # ────────────────────────────────────────────────
    status = PipelineStatus()
    if status.data is not None:
        prev = status.data.get("pipeline_status")
        if prev == "running":
            logger.warning("检测到上一轮管线状态为 running，可能异常中断，重置")
    status.reset()
    status.data["started_at"] = datetime.now().strftime("%H:%M:%S")
    status.save()

    # 注册所有步骤
    for step_cfg in STEPS:
        status.add_step(step_cfg["id"], step_cfg["name"])

    # ────────────────────────────────────────────────
    #  逐步骤执行
    # ────────────────────────────────────────────────
    pipeline_ok: bool = True
    completed: int = 0
    total: int = len(STEPS)

    for step_cfg in STEPS:
        ok = run_step(step_cfg, status)
        if ok:
            completed += 1
        else:
            pipeline_ok = False
            break  # 必需步骤失败，终止管线

    # ────────────────────────────────────────────────
    #  结束
    # ────────────────────────────────────────────────
    elapsed: float = time.time() - t0
    final_status: str = "completed" if pipeline_ok else "failed"
    status.finish(final_status)

    logger.info("=" * 60)
    logger.info(
        f"管线运行完成: {final_status}"
        f"（{completed}/{total} 步骤通过, 总耗时 {elapsed:.0f}s）"
    )
    logger.info("=" * 60)

    # 推送全管线汇总
    push_pipeline_summary(status.data)


def _push_skip_notice() -> None:
    """推送非交易日跳过通知到微信。"""
    try:
        from wxpusher import WxPusher

        from sequoia_x.core.config import get_settings

        settings = get_settings()
        today_str: str = date.today().strftime("%m-%d")
        now_str: str = datetime.now().strftime("%H:%M")
        WxPusher.send_message(
            content=(
                f"Sequoia-X 管线 | {today_str}\n\n"
                f"⏭️ 非交易日，今日管线跳过\n"
                f"{now_str} 检测到周末/节假日"
            ),
            token=settings.wxpusher_token,
            topic_ids=settings.wxpusher_topic_ids,
            content_type=1,
        )
        logger.info("跳过通知推送成功")
    except Exception as e:
        logger.warning(f"推送跳过通知异常: {e}")


if __name__ == "__main__":
    main()

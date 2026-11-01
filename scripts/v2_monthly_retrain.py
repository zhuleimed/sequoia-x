"""V4 月度重训 + 选股 + 信号入库（cron 每月 1 日 03:00 触发（2026-08-10: 与月末链错开——19:00 月末链约 8h 至 02:00, 03:00 重训零重叠））

时机依据（用户设计）：
  - 月末最后交易日 18:10 同步完成 → 上月数据 100% 完整
  - 下月 1 日 03:00 重训（月末链 02:00 完成后 1h 缓冲, 凌晨训练不占盘面时间）
  - 重训完成 → 选股信号入库 sim_v2.db（strategy_from="V2"）
  - 信号日期标记为"上月最后交易日"→ 下一个交易日晚上 --sim-update
    执行买入（用当日开盘价）——若 1 日不是交易日则自动顺延（T+1 模型天然支持）

流程：
  1. 增量重建预测缓存：T2/T1/T3（build_prediction_cache，--skip-t4）
  2. T4 训练（t4_monthly_worker）
  3. 从 prediction_cache 读最新月预测 → Rank 融合选股 → TOP_N
  4. 写入 sim_v2.db（submit_buy_signals，strategy_name="V2"）
  5. V4 荐股推送（wxpusher）

用法（cron, 2026-08-10: 00:00 → 03:00 与月末链错开）：
  0 3 1 * * cd <project> && python scripts/v2_monthly_retrain.py >> logs/v2_retrain_$(date +%Y%m).log 2>&1
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from sequoia_x.core.config import get_settings
from sequoia_x.core.logger import get_logger
from sequoia_x.simulation.signals import submit_buy_signals

logger = get_logger(__name__)

SIM_V2_DB = str(PROJECT_DIR / "data" / "sim_v2.db")
# LLM 模拟盘台账（2026-10-01 起搬到独立子项目 024_llm_hs300）。
# ⚠️ 不能再用 settings.db_path：旧 LLM 盘的 sim_* 表已于 2026-10-09 归档清空，
#    读它永远得到"本月无模拟盘交易数据"（2026-11-01 用户发现并修复）。
LLM_HS300_DB = PROJECT_DIR.parent / "024_llm_hs300" / "data" / "sim_hs300.db"
CACHE_PATH = PROJECT_DIR / "output/backtest_v2/prediction_cache.json"
TOP_N_BUY = 20           # 每月买入数（2026-10-13 由 10 改为 20）
#   依据：docs/2026-10-13_模拟盘权重与持仓数变更方案.md（定位决策 C：低回撤持有）
#   必须与 simulation/config.py 的 MAX_POSITIONS(=20) 一致 —— MAX_POSITIONS 同时是
#   "台位数"与"每只预算的分母"（engine.py: slots_available = MAX_POSITIONS - len(positions)），
#   二者对齐才能满仓（20 只 × 均值 1.0 的 target_weight × 现金/20 = 满仓）。
#   ⚠️ 若将来要买 >20 只，须同时提高 MAX_POSITIONS。
PYTHON = sys.executable


def get_target_month() -> str:
    """重训目标月 = 当前月（下月 1 日运行时，重训本月信号用）。"""
    return datetime.now().strftime("%Y-%m")


def _check_extra_coverage() -> None:
    """扩展维度覆盖率检查: 某类 <90% 时日志告警 + wxpusher 推送（不阻断重训）。

    2026-09-01 fix: 改用**实际数据文件数**统计覆盖率，而非 manifest.subsets.success
    ——后者是"本次采集新增数"，数据新鲜时跳过采集 → success=0 → 误报 0% 覆盖率。
    实际数据（data/extra_features/{subset}/*.parquet）才是真实覆盖。
    """
    import os
    import glob
    extra_dir = PROJECT_DIR / "data/extra_features"
    # 2026-09-01: 股票池总数动态取（不再硬编码 5206），从 .stock_pool.json 读；缺省 5206
    total = 5206
    try:
        import json as _json
        _pool = _json.loads((PROJECT_DIR / "output/backtest_v2/.stock_pool.json").read_text())
        if isinstance(_pool, list) and _pool:
            total = len(_pool)
    except Exception:
        pass
    low = []
    subsets = ["fund_flow", "finance", "holders", "consensus", "news", "xdxr"]
    for subset in subsets:
        sub_dir = extra_dir / subset
        if not sub_dir.is_dir():
            low.append(f"{subset}=0%")
            logger.warning(f"Step0: {subset} 目录缺失")
            continue
        ok = len(glob.glob(str(sub_dir / "*.parquet")))
        cov = ok / total * 100
        if cov < 90 and subset != "consensus":  # consensus 允许 64%（数据源限制，报警但差异）
            low.append(f"{subset}={cov:.0f}%")
            logger.warning(f"Step0: {subset} 覆盖率仅 {cov:.0f}% ({ok}/{total})")
    if low:
        try:
            from wxpusher import WxPusher
            settings = get_settings()
            WxPusher.send_message(
                content=f"⚠️ 扩展维度覆盖率不足: {', '.join(low)}（V4重训 Step0）",
                token=settings.wxpusher_token,
                topic_ids=settings.wxpusher_topic_ids,
                content_type=1,
            )
            logger.info(f"Step0: 覆盖率告警已推送: {low}")
        except Exception as e:
            logger.warning(f"Step0: 告警推送失败: {e}")
    else:
        logger.info("Step0: 扩展维度覆盖率全部达标(≥90%)")


def _notify(title: str, body: str) -> None:
    """wxpusher 微信推送（失败告警, 不阻断流程）。"""
    try:
        from wxpusher import WxPusher
        settings = get_settings()
        WxPusher.send_message(content=f"{title}\n{body}", token=settings.wxpusher_token,
                              topic_ids=settings.wxpusher_topic_ids, content_type=1)
        logger.info(f"告警已推送: {title}")
    except Exception as e:
        logger.warning(f"告警推送失败: {e}")


def wait_for_cache_ready(target_month: str, max_wait_h: float = 12.0) -> bool:
    """等待月末自动链的训练缓存就绪（2026-08-07: 8/31 19:00 拉取+重建 2-6h,
    9/1 03:00 重训启动时可能尚未完成 → 每 5min 轮询, 最长 12h 后失败告警）。

    判定: 树模型缓存(121/88 按 config) metadata 存在 + 维度正确 + 采样日覆盖到上月最后交易日。
    """
    import json as _json
    import time

    from sequoia_x.model_selection_v2.config import get_config
    from sequoia_x.model_selection_v2.labels import (
        _dataset_cache_path, _get_sample_dates, resolve_sample_end,
    )
    from sequoia_x.data.engine import DataEngine
    from sequoia_x.core.config import Settings as _Settings

    cfg = get_config()
    engine = DataEngine(_Settings())
    cfg.sample_end = resolve_sample_end(cfg, engine.db_path)  # DB 最后交易日（与月末重建同口径，动态非硬编码）
    # 2026-09-01 fix: 覆盖率基准 = "最后一个有完整未来标签窗口(20交易日)的采样日"。
    # 不能要求覆盖到 DB 最后交易日(如8/31)或采样日最后一天(8/21)——它们未来20日窗口不完整，
    # 该采样日本身在当前数据下 0 样本（如 8/21）。正确 = 在 sample_end 往前推 predict_horizon_t2
    # 个交易日的日期之前、最接近的采样日（当前=8/07；下月 9/30 时自动变 9/07 左右，动态不硬编码）。
    sample_dates = _get_sample_dates(engine, cfg)
    # 2026-09-01 fix: 覆盖率基准 = "最后一个有完整未来标签窗口(20交易日)的采样日"。
    # 直接用 sqlite 查 DB 交易日（稳健，不依赖单只股票 get_ohlcv——部分股票可能无数据导致 fallback 到 8/21）。
    _all_days = []
    try:
        import sqlite3
        _conn = sqlite3.connect(engine.db_path)
        raw_days = _conn.execute("SELECT DISTINCT date FROM stock_daily ORDER BY date").fetchall()
        _conn.close()
        _all_days = [str(r[0]) for r in raw_days if str(r[0]) <= cfg.sample_end]
    except Exception:
        _all_days = []
    if len(_all_days) > cfg.predict_horizon_t2:
        _cutoff = _all_days[-cfg.predict_horizon_t2]      # 未来窗口起始: 最后第20个交易日前
        _cands = [d for d in sample_dates if d <= _cutoff]
        last_date = _cands[-1] if _cands else sample_dates[0]  # 动态最后一个完整 label 采样日
    else:
        last_date = sample_dates[-1]
    pool_path = PROJECT_DIR / "output/backtest_v2/.stock_pool.json"
    if not pool_path.exists():
        _notify("❌ V4 重训: .stock_pool.json 缺失",
                "月末自动链未正常运行（应写入股票池）。请检查 logs/month_end_pull_*.log")
        return False
    symbols = _json.loads(pool_path.read_text())
    want_extra = bool(getattr(cfg, "extra_features", False))

    def _check_ready(include_extra: bool) -> tuple[bool, str]:
        """单缓存就绪判定: metadata 存在 + 维度正确 + 采样日覆盖到上月最后交易日。

        维度基准动态化：base 特征数(88) + 扩展特征数（若 cache_dir 存在则从其 metadata 读
        实际 X_shape[2]，否则按 base + 估算）。2026-09-01 起不再硬编码 129——
        feature_version 演变（129/更多）时自动适配。
        """
        cache_dir, _ = _dataset_cache_path(cfg, symbols, include_market_state=True,
                                           include_extra=include_extra)
        meta_path = cache_dir / "metadata.json"
        if not meta_path.exists():
            return False, f"缓存缺失 {cache_dir.name}"
        try:
            m = _json.loads(meta_path.read_text())
            # 目标维度：直接用该缓存自身应达到的维度（include_extra 决定是否含扩展特征）。
            # 以 base+extra 的实际列数推算，避免硬编码 129。若无法推算则读 metadata 已有维度。
            extra_feat = getattr(cfg, "extra_features", False)
            _base_dim = 88  # base 行情特征（含 market_state）
            want_dim = _base_dim + (0 if not include_extra else m["X_shape"][2] - _base_dim) \
                if include_extra else _base_dim
            # 动态：用 metadata 中记录的真实维度作为目标（最贴近实际，feature_version 无关）
            if include_extra and "feature_version" not in m.get("params", {}):
                want_dim = m["X_shape"][2]
            if m["X_shape"][2] != want_dim:
                return False, f"维度错误 {m['X_shape'][2]}≠{want_dim}"
            dates = _json.loads((cache_dir / "dates.json").read_text())
            if not dates or dates[-1] < last_date:
                return False, f"采样日未覆盖 {last_date}（止于 {dates[-1] if dates else '空'}）"
            return True, f"{cache_dir.name} {m['X_shape']} 止于 {dates[-1]}"
        except Exception as e:
            return False, f"缓存元数据异常: {e}"

    deadline = time.time() + max_wait_h * 3600
    waited = 0
    _triggered_rebuild = False  # 2026-09-01: 月末链失败自愈——只触发一次补建, 防冲突
    while True:
        # 就绪判定: 优先扩展特征维（V4 配置目标）; 缺失但 88 就绪（自动链数据不全回退）→ 降级接受
        ok, msg = _check_ready(want_extra)
        # ── 2026-09-01 自愈: 等待 45min 仍未就绪(疑似月末链失败/未完成) → 主动触发一次缓存补建,
        #    而不是干等到 12h 超时。恢复"8/31 月末链验证崩溃但标记已写"这类假就绪 → 实际覆盖不足的故障。
        if not ok and waited >= 45 and not _triggered_rebuild:
            _triggered_rebuild = True
            _notify("⚠️ V4 重训: 缓存等待 45min 未就绪, 自动触发训练数据集缓存补建",
                    f"原因: {msg}\n将调用 rebuild_dataset_cache.py 重建(预计10min-3h)。若月末链正在重建(本应 19:00 启动)"
                    f"请留意日志避免重复。")
            logger.warning(f"自动补建训练缓存 (waited={waited}min, reason={msg})...")
            try:
                _rs = subprocess.run(
                    [PYTHON, "-u", "scripts/rebuild_dataset_cache.py"],
                    cwd=str(PROJECT_DIR), timeout=8 * 3600,
                )
                logger.warning(f"自动补建完成 exit={_rs.returncode}")
                if _rs.returncode != 0:
                    _notify("❌ V4 重训: 缓存自动补建失败",
                            f"rebuild_dataset_cache.py exit={_rs.returncode}, 继续等待/最终超时")
            except Exception as _e:
                logger.error(f"自动补建异常: {_e}")
        ok, msg = _check_ready(want_extra)
        if not ok and want_extra:
            ok88, msg88 = _check_ready(False)
            if ok88:
                _notify("⚠️ V4 重训自动回退 88 维",
                        "扩展特征维缓存未就绪, 但 88 维缓存已就绪 → 本次按 88 维重训（保底机制）")
                logger.warning(f"扩展特征维未就绪, 接受 88 维降级: {msg88}")
                return True
            reason = f"{msg}; 88 维: {msg88}"
        elif not ok:
            reason = msg
        else:
            logger.info(f"缓存就绪: {msg}")
            return True

        if time.time() > deadline:
            _notify("❌ V4 重训等待缓存超时",
                    f"等待 {max_wait_h:.0f}h 未就绪: {reason}\n请检查 logs/month_end_pull_*.log（月末自动链）")
            logger.error(f"缓存等待超时: {reason}")
            return False
        if waited % 30 == 0 or waited == 0:
            logger.info(f"缓存未就绪（{waited}min）, 每 5min 重试, 最长 {max_wait_h:.0f}h: {reason}")
        time.sleep(300)
        waited += 5


def build_prediction_cache(target_month: str) -> bool:
    """T2/T1/T3 预测缓存构建（增量，断点续跑）。"""
    logger.info(f"Step1: T2/T1/T3 预测缓存构建（{target_month}）...")
    # 注: V3 合成序列增强（--synth-series）不纳入 V2 生产重训（2026-08-10 用户明确:
    #   V3 体系功能不在 V2 生产 cron 中实现; 将来 V3 替代 V2 时再集成, 见 V3 §20.3）
    r = subprocess.run(
        [PYTHON, "-u", "scripts/build_prediction_cache.py",
         "--start-month", target_month, "--end-month", target_month, "--skip-t4"],
        cwd=str(PROJECT_DIR),
    )
    return r.returncode == 0


def train_t4(target_month: str) -> bool:
    """T4 LSTM 单月训练+预测（追加到缓存）。"""
    logger.info(f"Step2: T4 LSTM 训练（{target_month}）...")
    r = subprocess.run(
        [PYTHON, "-u", "scripts/t4_monthly_worker.py", "--month", target_month],
        cwd=str(PROJECT_DIR),
    )
    return r.returncode == 0


def select_stocks(target_month: str) -> tuple[list[str], dict]:
    """从预测缓存读最新月预测 → Rank 融合 → TOP_N 选股。

    Returns:
        (buy_list, pred_info): 选股列表 + 预测摘要（用于荐股推送）。
    """
    cache = json.loads(CACHE_PATH.read_text())
    entry = cache.get(target_month)
    if entry is None:
        logger.error(f"缓存无 {target_month} 预测")
        return [], {}

    symbols = entry["symbols"]
    t2 = np.array(entry["t2"])
    t4 = np.array(entry["t4"])

    # ── 风控 1：T2 分布预警（与回测一致）──
    # 最优 100 只的 T2 预测均值 < -5% → 系统性看空 → 本月空仓
    top100_idx = np.argsort(-t2)[:min(100, len(symbols))]
    top100_t2_mean = float(np.mean(t2[top100_idx]))
    if top100_t2_mean < -0.05:
        logger.warning(
            f"T2 分布预警: top100均值={top100_t2_mean:.4f} < -0.05, "
            f"系统性看空 → 本月空仓"
        )
        return [], {
            "n_pool": len(symbols), "t2_mean_top": top100_t2_mean,
            "t4_mean_top": 0.0, "buy_list": [], "signal": "空仓",
        }

    # ── Rank 融合选股（**统一实现**：`integration.fuse_ranks`，2026-09-27，待办 #14）──
    # 统一前：本处是 `(rank_t2 + rank_t4)/2`（固定 0.5），而回测引擎另写了一版按 T4 离散度
    # 自适应（0.40~0.70）—— 同一逻辑两处各写一遍、公式还不一样，8/21 的"回测↔模拟盘口径一致"
    # 核对又恰好不含融合权重，所以差异一直存在。现统一到一个函数（**等权 0.5 = 本处原口径**，
    # 故生产行为不变；引擎改为向生产看齐）。
    from sequoia_x.model_selection_v2.integration import fuse_ranks
    rank_scores, w_t4_used = fuse_ranks(t2, t4)
    if w_t4_used == 0.0:      # T4 未完成（占位 0）→ fuse_ranks 内部已退化为纯 T2
        logger.warning("T4 预测为占位（std≈0），本次仅用 T2")

    order = np.argsort(rank_scores)[:TOP_N_BUY]
    buy_list = [symbols[i] for i in order]

    pred_info = {
        "n_pool": len(symbols),
        "t2_mean_top": float(np.mean(t2[order])),
        "t4_mean_top": float(np.mean(t4[order])),
        "buy_list": buy_list,
    }
    return buy_list, pred_info


def push_recommendation(target_month: str, pred_info: dict) -> None:
    """V4 荐股报告推送（wxpusher，直接 send_message，不依赖已废弃的选股播报格式）。"""
    try:
        from wxpusher import WxPusher

        from sequoia_x.data.engine import DataEngine

        settings = get_settings()
        lines = [f"【V4 模型月度荐股 {target_month}】"]
        lines.append(f"股票池: {pred_info['n_pool']} 只 | "
                     f"T2 头部均值: {pred_info['t2_mean_top']:+.2%} | "
                     f"T4 头部均值: {pred_info['t4_mean_top']:+.2%}")
        lines.append("买入候选（T+1 开盘执行）:")
        eng = DataEngine(settings)
        for i, sym in enumerate(pred_info["buy_list"], 1):
            name = eng.get_stock_name(sym)
            lines.append(f"  {i}. {sym} {name}")
        result = WxPusher.send_message(
            content="\n".join(lines),
            token=settings.wxpusher_token,
            topic_ids=settings.wxpusher_topic_ids,
            content_type=1,
        )
        if result.get("code") == 1000:
            logger.info("V4 荐股已推送")
        else:
            logger.warning(f"V4 荐股推送失败: {result}")
    except Exception as e:
        logger.warning(f"V4 荐股推送失败: {e}")


def _compute_buy_weights(buy_list: list[str]) -> list[float] | None:
    """按 `config.BUY_WEIGHT_METHOD` 计算目标权重（2026-10-03，P0 方向一）。

    口径与回测一致：**均值 1**（每只买入金额 = 基准预算 × 权重）。
    返回 None = 不启用/计算失败 → 调用方按等权处理（老行为，绝不阻塞信号入库）。
    参考数据只用**主库最新日期及之前**（= 本次训练截止日），无前视。
    """
    from sequoia_x.simulation.config import BUY_WEIGHT_METHOD, BUY_WEIGHT_PARAMS
    if not BUY_WEIGHT_METHOD:
        logger.info("BUY_WEIGHT_METHOD 为空 → 按等权提交信号（旧行为）")
        return None
    try:
        import sqlite3
        from sequoia_x.data.engine import DataEngine
        from sequoia_x.model_selection_v2.backtest.monthly_engine import apply_sizing

        settings = get_settings()
        with sqlite3.connect(settings.db_path) as conn:
            ref = conn.execute("SELECT MAX(date) FROM stock_daily").fetchone()[0]
        sigs = apply_sizing(
            BUY_WEIGHT_METHOD,
            [{"symbol": s, "rank": i + 1} for i, s in enumerate(buy_list)],
            DataEngine(settings), ref_date=ref, db_path=settings.db_path,
            params=BUY_WEIGHT_PARAMS,
        )
        weights = [float(s.get("weight", 1.0)) for s in sigs]
        logger.info(f"目标权重[{BUY_WEIGHT_METHOD}] ref={ref}: "
                    + " ".join(f"{s['symbol']}={s['weight']}" for s in sigs))
        return weights
    except Exception as e:
        logger.exception(f"目标权重计算失败，回退等权（不影响信号入库）: {e}")
        return None


def main() -> None:
    import time as _time
    t_main = _time.time()
    target_month = get_target_month()
    logger.info("=" * 60)
    logger.info(f"V4 月度重训启动 | 目标月={target_month} | {datetime.now()}")
    logger.info("=" * 60)

    # ── Step0: 辅助维度增量刷新（资金流向/财务/股东/研报/新闻/分红, 见 collect_extra_features.py）──
    #    月末 19:00 已全量刷新（month_end_pull.py, 24-48h 缓冲）; 1 号只补缺失+failed 清单
    #    完成后做覆盖率检查: <90% 告警推送（当月特征质量可见, 不阻断重训）
    try:
        subprocess.run(
            [PYTHON, str(PROJECT_DIR / "scripts/collect_extra_features.py"),
             "--codes", str(PROJECT_DIR / "scripts/all_a_codes.txt"),
             "--refresh-days", "40"],
            check=False, timeout=3600,
        )
        logger.info(f"Step0: 辅助维度刷新完成（{(_time.time()-t_main)/60:.0f}min）")
        _check_extra_coverage()
    except Exception as e:
        logger.warning(f"Step0: 辅助维度刷新异常(不阻断重训): {e}")

    # ── Step0.5: 等待月末自动链训练缓存就绪（2026-08-07）──
    #    8/31 19:00 拉取 + 重建 2-6h, 9/1 03:00 启动时可能未完成 → 轮询等待（最长 12h）
    if not wait_for_cache_ready(target_month):
        _notify("❌ V4 月度重训中止（缓存未就绪）",
                f"{target_month} 信号未产生, 请人工介入排查月末自动链")
        sys.exit(1)
    logger.info(f"训练缓存就绪，继续重训（累计 {(_time.time()-t_main)/60:.0f}min）")

    # ── Step1: T2/T1/T3 缓存构建（增量，断点续跑）──
    if not build_prediction_cache(target_month):
        _notify("❌ V4 重训 Step1 失败", "T2/T1/T3 预测缓存构建失败, 请查 logs/v2_retrain_*.log")
        logger.error("T2/T1/T3 构建失败，重训终止")
        sys.exit(1)
    logger.info(f"Step1 完成（累计 {(_time.time()-t_main)/60:.0f}min）")

    # ── Step2: T4 训练（追加 T4 预测到缓存）──
    if not train_t4(target_month):
        _notify("❌ V4 重训 Step2 失败", "T4 LSTM 训练失败, 请查 logs/v2_retrain_*.log")
        logger.error("T4 训练失败，重训终止（可重跑续跑）")
        sys.exit(1)
    logger.info(f"Step2 T4 完成（累计 {(_time.time()-t_main)/60:.0f}min）")

    # ── Step3: 选股（Rank 融合）──
    buy_list, pred_info = select_stocks(target_month)
    if not buy_list:
        logger.error("选股为空，重训终止")
        sys.exit(1)
    logger.info(f"选股完成: {len(buy_list)} 只（累计 {(_time.time()-t_main)/60:.0f}min）")
    logger.info(f"  预测摘要: 池子={pred_info.get('n_pool')} 只 | "
                f"T2 头部均值={pred_info.get('t2_mean_top', 0):+.2%} | "
                f"T4 头部均值={pred_info.get('t4_mean_top', 0):+.2%}")

    # ── Step3.5: 目标权重（2026-10-03，P0 方向一"分钱方法"）──
    # 依据：69 个月回测，最小方差 > 等权（等权最差），见 docs/2026-10-03_P0实施记录 §七。
    # 失败/未启用 → None → 等权（旧行为），不影响信号入库。
    buy_weights = _compute_buy_weights(buy_list)

    # ── Step4: 信号入库 sim_v2.db（strategy_from="V2"）──
    n = submit_buy_signals(
        db_path=SIM_V2_DB,
        symbols=buy_list,
        strategy_name="V2",
        top_n=TOP_N_BUY,
        weights=buy_weights,
    )
    logger.info(f"V4 买入信号已写入 sim_v2.db: {n} 条")

    # ── Step5: 荐股推送 ──
    push_recommendation(target_month, pred_info)

    # ── Step6: V4 + LLM 模拟盘月度汇总报告推送（对应 V1 月末月度报告）──
    try:
        from sequoia_x.simulation.reporter import build_monthly_report_text, push_daily_summary
        settings = get_settings()
        # 上个月（重训目标月的前一月）的模拟盘月度汇总
        y, m = int(target_month[:4]), int(target_month[5:7])
        prev_m = m - 1
        if prev_m <= 0:
            prev_m, y = 12, y - 1

        # 合并两个模拟盘的月度报告：
        #   V2        模拟盘 → sim_v2.db（独立库）
        #   LLM-HS300 模拟盘 → 024_llm_hs300/data/sim_hs300.db（2026-10-01 起独立台账）
        #   ★ 2026-11-01 修复：原来读 settings.db_path（004 主库），但旧 LLM 盘的
        #     sim_* 表已于 2026-10-09 归档清空 ⇒ 月报永远显示"本月无模拟盘交易数据"。
        v2_text = build_monthly_report_text(y, prev_m, SIM_V2_DB)
        if LLM_HS300_DB.exists():
            llm_text = build_monthly_report_text(y, prev_m, str(LLM_HS300_DB))
        else:
            llm_text = f"  ▶ 月度概况\n    LLM-HS300 台账不存在: {LLM_HS300_DB}"
            logger.warning(f"LLM-HS300 台账不存在，月报该段无法生成: {LLM_HS300_DB}")

        if not v2_text and not llm_text:
            logger.info("V4/LLM 月度报告均为空，跳过")
        else:
            report = [f"【V4 + LLM 模拟盘月度报告 {y}-{prev_m:02d}】", ""]
            report.append("═══ V4 模拟盘 ═══")
            report.append(v2_text or "（本月无模拟盘交易数据）")
            report.append("")
            report.append("═══ LLM-HS300 模拟盘 ═══")
            report.append(llm_text or "（本月无模拟盘交易数据）")
            push_daily_summary(settings, "\n".join(report))
            logger.info(f"V4+LLM 月度报告已推送（{y}-{prev_m:02d}）")
    except Exception as e:
        logger.warning(f"V4+LLM 月度报告推送失败: {e}")

    # ── Step7: 首跑验收（2026-10-02 新增）──
    #   为什么挂在链尾: 10/1 那次验收是人工补跑的, 而且**跑早了**（重训未结束）→ 误报
    #   "t4 全 0 训练失败"; 误报之后又没人重跑, 于是"本月重训是否通过验收"一直是空白。
    #   挂在链尾 ⇒ 每月自动产生一次明确结论（通过 / 异常并推微信）, 不依赖人工记得跑。
    #   env 放行口: 此刻本进程（重训）仍在运行, 验收脚本的前置保护会挡下自动调用 ——
    #   故显式设置 POST_RETRAIN_VERIFY_ALLOW_RUNNING=1（人工手动跑时不要设, 见该脚本注释）。
    try:
        _r = subprocess.run(
            [PYTHON, str(PROJECT_DIR / "scripts/post_retrain_verify.py"),
             "--month", target_month, "--notify"],
            cwd=str(PROJECT_DIR), timeout=600,
            env=dict(os.environ, POST_RETRAIN_VERIFY_ALLOW_RUNNING="1"),
        )
        if _r.returncode == 0:
            logger.info("Step7: 首跑验收通过 ✅（名单可按计划执行）")
        else:
            logger.error(f"Step7: 首跑验收异常 exit={_r.returncode}"
                         f"（{'已推送告警' if _r.returncode == 1 else '执行异常'}）")
    except Exception as e:
        logger.warning(f"Step7: 首跑验收执行失败（不阻断重训主链）: {e}")

    logger.info(f"V4 月度重训完成 | 耗时见日志 | 信号待下个交易日执行")


if __name__ == "__main__":
    main()

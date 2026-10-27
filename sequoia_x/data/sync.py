"""数据同步模块：负责 baostock → SQLite 的全量/增量数据同步。

DataSync 专注于数据同步管线，持有 DataEngine 实例以复用查询能力。
"""

from __future__ import annotations

import os
import sqlite3
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from sequoia_x.core.config import Settings
from sequoia_x.data.tencent_source import (HithinkValuationSource, SinaSource,
                                           TencentSource, to_sina_code)
from sequoia_x.core.logger import get_logger
from sequoia_x.data.engine import DataEngine

logger = get_logger(__name__)

# ── 价格跳变自检参数（2026-09-25）──
# A 股涨跌停 ±10%（创业板/科创板 ±20%），单日 >25% 必为异常。
PRICE_JUMP_PCT: float = 0.25
# 单日异常行数达到此值即告警：合法极端行情（新股首日/退市整理期）实测每日 ≤14 行，
# 而历史事故日为 631~2,053 行 —— 30 是安全分界。
PRICE_JUMP_ALERT_ROWS: int = 30

# 2026-08-20: 同花顺交易日历模块级缓存（is_trade_day 当日复用，避免反复打接口）
_HITHINK_TRADE_DAYS: set[str] | None = None

# 2026-08-21: 本地交易日历快照（baostock 全历史拉取, 见 scripts/download_trade_days.py）。
# 同花顺日历仅 1 年窗口, 撑不起 2020-09 起的历史回测; 本地快照覆盖全历史, is_trade_day 优先查它。
# _LOCAL_SNAPSHOT_MAX = 快照覆盖的最新 yyyyMMdd, 用于判断某日期是否超出快照窗口(新增交易日)。
_LOCAL_TRADE_DAYS: set[str] | None = None
_LOCAL_SNAPSHOT_MAX: str = ""


def _load_local_trade_days() -> set[str] | None:
    """加载本地交易日历快照 (data/trade_days.json)。失败/不存在返回 None。模块级缓存。

    路径绝对化: sync.py 位于 sequoia_x/data/sync.py → 项目根 = parent*3。
    """
    global _LOCAL_TRADE_DAYS, _LOCAL_SNAPSHOT_MAX
    if _LOCAL_TRADE_DAYS is not None:
        return _LOCAL_TRADE_DAYS
    try:
        import json as _json
        proj_root = Path(__file__).resolve().parent.parent.parent
        path = proj_root / "data" / "trade_days.json"
        if path.exists():
            data = _json.loads(path.read_text())
            days = data.get("days", [])
            _LOCAL_TRADE_DAYS = set(days)
            _LOCAL_SNAPSHOT_MAX = max(days) if days else ""
            logger.debug(f"_load_local_trade_days: {len(_LOCAL_TRADE_DAYS)} 个交易日, "
                         f"max={_LOCAL_SNAPSHOT_MAX}")
        else:
            logger.debug("_load_local_trade_days: 无本地快照 trade_days.json")
    except Exception:
        _LOCAL_TRADE_DAYS = set()
    return _LOCAL_TRADE_DAYS or None


# 一天"退市"超过本地这个比例 → 判定为数据源故障（而非真退市）
MAX_DELIST_RATIO = 0.10


def _looks_like_mass_delisting(n_local: int, n_remote: int,
                               *, max_ratio: float = MAX_DELIST_RATIO) -> bool:
    """远程股票名单是否小到"不可能全是真退市"——即**数据源故障**的信号。

    2026-09-23 事故：同花顺不可用 + baostock 超时，`query_stock_basic` 只返回部分行（1643），
    却被当成全量远程名单 → 本地 5222 只里 3579 只被判退市并归档（含 000001 平安银行）。
    正常每天退市不过个位数，一周也到不了 10%；骤减 >10% 只可能是数据源坏了。

    抽成独立函数是为了**可单测**——护栏必须实测它会拦，不能只写着好看。
    """
    return bool(n_local) and n_remote < n_local * (1 - max_ratio)


# 均价 / 收盘 的合理区间。超出即判定"volume 或 amount 的单位错了"。
# 取宽区间（0.5~2.0）是为了**不误伤真实数据**：上市首日、极端行情的 vwap 天然偏离 close，
# 但**单位错一律是 100 倍 / 10000 倍级别**（实测事故值：0.010、0.238），必然落在区间外。
VWAP_RATIO_LO, VWAP_RATIO_HI = 0.5, 2.0


def _check_unit_self_consistency(df: pd.DataFrame) -> int:
    """入库自证：`amount / volume ≈ close`（CLAUDE.md「成交量单位规则」的强制要求）。

    历史上**三次数据事故全是单位错**，且都能被这一条一次抓出：
      · 2026-09-18 腾讯实时行情 amount 单位是**万元**（成交额小 1 万倍）
      · 2026-08-10~21 科创板（688）volume **大 100 倍**
      · 2026-09-19 amount 被前向填充 / 写死 0.0
      · **2026-10-16 科创板 volume 又大 100 倍**（本函数诞生的直接原因）

    **只告警、不阻断**：阻断会误伤上市首日等真实极端行情；
    而告警是 loud 的 —— 每天同步都会打，不会被无声吞掉。

    Returns:
        越界行数（供测试断言用）。
    """
    need = {"amount", "volume", "close"}
    if not need.issubset(df.columns) or df.empty:
        return 0
    a = pd.to_numeric(df["amount"], errors="coerce")
    v = pd.to_numeric(df["volume"], errors="coerce")
    c = pd.to_numeric(df["close"], errors="coerce")
    ok = (a > 0) & (v > 0) & (c > 0)
    if not ok.any():
        return 0
    ratio = a[ok] / v[ok] / c[ok]
    off = ratio[(ratio < VWAP_RATIO_LO) | (ratio > VWAP_RATIO_HI)]
    if len(off):
        syms = (df.loc[off.index, "symbol"].astype(str).tolist()
                if "symbol" in df.columns else [])
        logger.warning(
            f"⚠️ 单位自证未通过：{len(off)}/{int(ok.sum())} 行『均价/收盘』越界"
            f"（区间 {ratio.min():.4f}~{ratio.max():.4f}）"
            f"，疑似 volume/amount 单位错误（手↔股 / 万元↔元）| 样例 {syms[:5]}"
        )
    return int(len(off))


class DataSync:
    """数据同步模块，负责 baostock → SQLite 的全量/增量数据同步。

    持有 DataEngine 引用以复用查询能力（get_all_symbols, get_local_symbols 等），
    管理 baostock 连接生命周期（单会话复用）。
    """

    @staticmethod
    def _bs_get_data(rs) -> pd.DataFrame:
        """安全获取 baostock 查询结果（兼容 pandas 3.0 移除 df.append）。

        因 baostock 的 ResultData.get_data() 内部使用 df.append()，
        在 pandas >= 2.0 中已移除，故此方法手动逐行拼接。
        """
        rows: list[list[str]] = []
        while rs.next():
            rows.append(rs.get_row_data())
        if not rows:
            return pd.DataFrame()
        return pd.DataFrame(rows, columns=rs.fields)

    def __init__(self, settings: Settings) -> None:
        """初始化 DataSync。

        Args:
            settings: 系统配置对象（需含 db_path, start_date）。
        """
        self.settings: Settings = settings
        self.db_path: str = settings.db_path
        self.start_date: str = settings.start_date
        self.engine = DataEngine(settings)
        self._bs_logged_in: bool = False
        self._init_db()

    def _init_db(self) -> None:
        """初始化数据库表结构。

        调用 engine._init_db() 确保 stock_daily 和 sync_log 表存在，
        同时补充 sync_log 增强字段（兼容已有数据库的 ALTER TABLE 迁移）。
        """
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.engine._init_db()
        # 为旧版 sync_log 表补充新字段（DataEngine._init_db 已处理，此处做二次保障）
        try:
            with sqlite3.connect(self.db_path) as conn:
                for col_sql in [
                    "ALTER TABLE sync_log ADD COLUMN is_trade_day INTEGER DEFAULT 1",
                    "ALTER TABLE sync_log ADD COLUMN api_status TEXT DEFAULT ''",
                    "ALTER TABLE sync_log ADD COLUMN coverage REAL DEFAULT 0.0",
                    "ALTER TABLE sync_log ADD COLUMN duration_seconds REAL DEFAULT 0.0",
                ]:
                    try:
                        conn.execute(col_sql)
                    except sqlite3.OperationalError:
                        pass
                conn.commit()
        except Exception:
            pass

    # ── baostock 连接管理 ──

    def _bs_login(self) -> bool:
        """登录 baostock，设置 _bs_logged_in 标志。

        Returns:
            True 表示登录成功。
        """
        if self._bs_logged_in:
            return True
        import baostock as bs
        lg = bs.login()
        if lg.error_code != "0":
            logger.error(f"baostock 登录失败: {lg.error_msg}")
            return False
        self._bs_logged_in = True
        logger.info("baostock 登录成功")
        return True

    def _bs_logout(self) -> None:
        """登出 baostock（若已登录）。"""
        if not self._bs_logged_in:
            return
        import baostock as bs
        bs.logout()
        self._bs_logged_in = False
        logger.info("baostock 已登出")

    # ── 批量写入（性能优化） ──

    def _open_db(self) -> None:
        """打开持久化 SQLite 连接（批量写入优化）。"""
        self._db_conn = sqlite3.connect(self.db_path)
        self._db_conn.execute("PRAGMA journal_mode=WAL")
        self._db_conn.execute("PRAGMA synchronous=NORMAL")
        self._batch_buffer: list[dict] = []

    def _close_db(self) -> None:
        """关闭持久化连接。"""
        if hasattr(self, '_batch_buffer') and self._batch_buffer:
            self._flush_batch()
        if hasattr(self, '_db_conn') and self._db_conn:
            self._db_conn.close()
            self._db_conn = None

    def _flush_batch(self) -> int:
        """将缓冲区中的数据批量写入 stock_daily。

        使用持久化连接 + 事务包裹，避免逐只写入时的连接/提交开销。
        """
        if not self._batch_buffer:
            return 0

        all_stock_cols: list[str] = [
            "symbol", "date", "open", "high", "low", "close", "volume", "turnover",
            "amount", "pctChg", "peTTM", "pbMRQ", "psTTM", "pcfNcfTTM",
        ]
        # 取第一条记录的列作为基准
        cols_present: list[str] = [c for c in all_stock_cols if c in self._batch_buffer[0]]
        placeholders: str = ", ".join(f":{c}" for c in cols_present)
        cols_str: str = ", ".join(cols_present)

        count: int = len(self._batch_buffer)
        self._db_conn.executemany(
            f"INSERT OR REPLACE INTO stock_daily ({cols_str}) VALUES ({placeholders})",
            self._batch_buffer,
        )
        self._db_conn.commit()
        self._batch_buffer.clear()

        logger.debug(f"_flush_batch: 批量写入 {count} 条")
        return count

    def _buffer_row(self, record: dict) -> None:
        """将一行数据加入批量缓冲区，达到阈值自动刷盘。"""
        self._batch_buffer.append(record)
        if len(self._batch_buffer) >= 500:
            self._flush_batch()

    def _write_to_db(self, df: pd.DataFrame) -> int:
        """清洗 DataFrame 并加入批量缓冲区（不再立即写盘）。

        对于小 DataFrame（1行），直接放入缓冲区由 _flush_batch 批量写入。
        对于大 DataFrame（回填场景），直接写入以控制内存。

        Args:
            df: 包含行情字段的 DataFrame。

        Returns:
            处理的行数。
        """
        if df.empty:
            return 0

        numeric_cols: list[str] = [
            "open", "high", "low", "close", "volume", "turnover", "amount",
            "pctChg", "peTTM", "pbMRQ", "psTTM", "pcfNcfTTM",
        ]
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        df = df.dropna(subset=["close"])

        # 停牌处理：成交量为空填0，其他字段向前填充
        if "volume" in df.columns:
            df["volume"] = df["volume"].fillna(0.0)

        # 确保按日期排序，使前向填充顺序正确
        if "date" in df.columns:
            df = df.sort_values("date")

        # 其他数值字段：用上一交易日数据向前填充，仍为空则填0
        # pctChg 除外：单日属性，前向填充=假数据；缺失必须留 NULL（消费者自行计算）
        # 2026-09-19（amount/turnover 事故收尾）：
        #   amount  —— 前向填充会把"昨天的成交额"填进今天、填 0 更是假数据。
        #              改用 close×volume 兜底（本库约定 amount 单位=元，与 09-18 修复同口径）。
        #   turnover—— 缺失一律留 NULL。写 0.0 会被消费端读成"真实换手率为 0"，
        #              022 就是因此在 08-04~09-18 期间判所有换手类因子异常。
        ffill_cols = [
            c for c in numeric_cols
            if c not in ("volume", "pctChg", "amount", "turnover") and c in df.columns
        ]
        if ffill_cols:
            df[ffill_cols] = df[ffill_cols].ffill().fillna(0.0)
        if "amount" in df.columns and {"close", "volume"}.issubset(df.columns):
            miss = df["amount"].isna() | (df["amount"] == 0.0)
            if miss.any():
                df.loc[miss, "amount"] = (
                    df.loc[miss, "close"].astype(float) * df.loc[miss, "volume"].astype(float)
                )

        # ★ 入库自证（2026-10-16 科创板 volume ×100 事故后新增）
        #   见 CLAUDE.md「成交量单位规则」——历史上**三次事故全是单位错**
        #   （腾讯万元 amount / 科创板手↔股 / amount 写死 0），共同特征都是"均价严重偏离当日价格"。
        #   放在这里是所有写库路径的必经之地（小批量走缓冲区、大批量直接写盘都经过本函数）。
        _check_unit_self_consistency(df)

        if df.empty:
            return 0

        count: int = len(df)

        if count <= 5:
            # 小批量：放入缓冲区
            stock_cols: list[str] = [
                "symbol", "date", "open", "high", "low", "close", "volume", "turnover",
                "amount", "pctChg", "peTTM", "pbMRQ", "psTTM", "pcfNcfTTM",
            ]
            cols_present: list[str] = [c for c in stock_cols if c in df.columns]
            for rec in df[cols_present].to_dict("records"):
                self._buffer_row(rec)
        else:
            # 大批量：直接写盘（回填场景，数据量大）
            all_stock_cols: list[str] = [
                "symbol", "date", "open", "high", "low", "close", "volume", "turnover",
                "amount", "pctChg", "peTTM", "pbMRQ", "psTTM", "pcfNcfTTM",
            ]
            cols_present: list[str] = [c for c in all_stock_cols if c in df.columns]
            records = df[cols_present].to_dict("records")
            placeholders: str = ", ".join(f":{c}" for c in cols_present)
            cols_str: str = ", ".join(cols_present)
            self._db_conn.executemany(
                f"INSERT OR REPLACE INTO stock_daily ({cols_str}) VALUES ({placeholders})",
                records,
            )
            self._db_conn.commit()

        logger.debug(f"_write_to_db: 写入 {count} 条记录（{df['date'].nunique()} 个日期）")
        return count

    def _log_sync(self, result: dict, duration: float) -> None:
        """将同步结果写入增强版 sync_log 表。

        Args:
            result: run_full() 返回的结果字典。
            duration: 同步耗时（秒）。
        """
        today_str = date.today().strftime("%Y-%m-%d")
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO sync_log "
                    "(date, status, stock_count, delisted_count, new_listed_count, "
                    "backfilled_days, is_trade_day, api_status, coverage, duration_seconds, error_msg) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        today_str,
                        result.get("status", "unknown"),
                        result.get("stock_count", 0),
                        result.get("delisted", 0),
                        result.get("new_listed", 0),
                        result.get("backfilled", 0),
                        0 if not result.get("is_trade_day", True) else 1,
                        result.get("api_status", ""),
                        result.get("coverage", 0.0),
                        duration,
                        result.get("error", ""),
                    ),
                )
                conn.commit()
            logger.info(f"sync_log 写入完成: status={result.get('status')}")
        except Exception as e:
            logger.warning(f"sync_log 写入失败: {e}")

    # ── 交易日历 ──

    def is_trade_day(self, check_date: date | None = None) -> bool:
        """判断指定日期是否为 A 股交易日。

        判断策略（五层）：
        1. 周末过滤 — 周六/周日一定不开盘（最快路径）
        2. 本地交易日历快照 — baostock 全历史拉取存本地（data/trade_days.json, 见
           scripts/download_trade_days.py），覆盖历史回测，离线精确，优先于在线源
        3. 同花顺交易日历 — 在线补充快照未覆盖的新增交易日（近一年窗口）
        4. chinese_calendar 离线库 — 同花顺不可用时回退
        5. fail-open — 以上均失败时假定为交易日，避免漏数据

        Args:
            check_date: 待检查日期，默认当天。

        Returns:
            True 表示是交易日或无法确定（fail-open）。
        """
        if check_date is None:
            check_date = date.today()
        date_str: str = check_date.strftime("%Y-%m-%d")
        date_compact: str = date_str.replace("-", "")

        # 第1层：周末一定不开盘
        if check_date.weekday() >= 5:  # 5=周六, 6=周日
            logger.info(f"is_trade_day: {date_str} 是周末，非交易日")
            return False

        # 第2层：本地交易日历快照（2026-08-21 新增；baostock 全历史, 优先于在线源）。
        # 若快照存在且 check_date 未超出快照覆盖窗口(_LOCAL_SNAPSHOT_MAX), 直接用它判断:
        # 历史回测离线且精确(不受同花顺1年窗口/在线波动影响)。超出窗口(新增交易日)落到第3层。
        local_td = _load_local_trade_days()
        if local_td and date_compact <= _LOCAL_SNAPSHOT_MAX:
            return date_compact in local_td
        # 快照缺失或日期超出快照窗口 → 落到在线源

        # 第3层：同花顺交易日历（2026-08-20 替换 baostock；近一年窗口覆盖新增）
        if os.environ.get("HITHINK_FINANCE_API_KEY"):
            try:
                import requests as _req
                td = self._hithink_trade_days()
                if td is not None:
                    return date_str.replace("-", "") in td
            except Exception as e:
                logger.debug(f"is_trade_day: 同花顺日历异常 {e}，尝试离线判断")

        # 第4层：chinese_calendar 离线节假日判断
        try:
            from chinese_calendar import is_workday
            result = is_workday(check_date)
            if result:
                logger.info(f"is_trade_day: {date_str} chinese_calendar 判断为工作日")
            else:
                logger.info(f"is_trade_day: {date_str} chinese_calendar 判断为节假日")
            return result
        except ImportError:
            logger.debug("is_trade_day: chinese_calendar 未安装")
        except Exception as e:
            logger.debug(f"is_trade_day: chinese_calendar 异常 {e}")

        # 第4层：fail-open，假定为交易日
        logger.warning(f"is_trade_day: {date_str} 所有数据源均不可用，假定为交易日")
        return True

    def _hithink_trade_days(self) -> set[str] | None:
        """同花顺交易日历（近一年窗口, yyyyMMdd 集合）。失败/无Key返回 None。

        2026-08-20 替换 baostock query_trade_dates 作为 is_trade_day 第2层。
        模块级缓存避免每次判断都打接口（当日多次调用复用）。
        """
        global _HITHINK_TRADE_DAYS
        if _HITHINK_TRADE_DAYS is not None:
            return _HITHINK_TRADE_DAYS
        if not os.environ.get("HITHINK_FINANCE_API_KEY"):
            return None
        try:
            import requests as _req
            r = _req.get(
                "https://fuyao.aicubes.cn/api/a-share/calendar/trading-days",
                headers={"X-api-key": os.environ["HITHINK_FINANCE_API_KEY"]},
                timeout=15,
            )
            j = r.json()
            if j.get("code") != 0:
                return None
            _HITHINK_TRADE_DAYS = {it["date"] for it in j.get("data", {}).get("item", [])}
            return _HITHINK_TRADE_DAYS
        except Exception as e:
            logger.debug(f"_hithink_trade_days 异常: {e}")
            return None

    # ── 股票列表同步 ──

    def _hithink_all_a_share(self) -> dict[str, str] | None:
        """同花顺全量 A 股 (ticker → name)，分页 1000/页。失败/无 Key 返回 None。

        2026-08-20 替换 baostock query_stock_basic 作为 get_active_stocks 主源。
        覆盖沪深+北交全部 asset_type=a-share，含代码与名称。
        """
        if not os.environ.get("HITHINK_FINANCE_API_KEY"):
            return None
        import requests as _req
        tickers: dict[str, str] = {}
        offset = 0
        try:
            while True:
                r = _req.get(
                    "https://fuyao.aicubes.cn/api/meta/tickers/list",
                    params={"asset_type": "a-share", "limit": 1000, "offset": offset},
                    headers={"X-api-key": os.environ["HITHINK_FINANCE_API_KEY"]},
                    timeout=20,
                )
                j = r.json()
                if j.get("code") != 0:
                    if tickers:
                        break  # 已有足够数据，容忍单页失败
                    return None
                items = j.get("data", {}).get("item", [])
                for it in items:
                    tk = it.get("ticker")
                    if tk:
                        tickers[tk] = it.get("name") or ""
                if len(items) < 1000:
                    break
                offset += 1000
            return tickers
        except Exception as e:
            logger.debug(f"_hithink_all_a_share 异常: {e}")
            return tickers or None

    def get_active_stocks(self) -> dict:
        """获取全量 A 股并对比本地变化（同花顺主源, baostock 后备）。

        2026-08-20: 主源改为同花顺 tickers/list（摆脱 baostock 依赖）;
        baostock 作为失败后备，确保容错。返回契约不变。

        Returns:
            dict:
                - symbols (list[str]): 远程全量 symbol 列表（纯数字代码）
                - new_listed (list[str]): 远程有但本地无的新上市股票
                - delisted (list[str]): 本地有但远程无的退市股票
                - count (int): 远程股票总数
                - names (dict[str,str]): code → name
        """
        local_symbols: list[str] = self.engine.get_local_symbols()

        # ── 主源：同花顺 tickers/list（全 A 股, 分页）──
        remote_symbols: list[str] = []
        names: dict[str, str] = {}
        try:
            hl = self._hithink_all_a_share()
            if hl:
                # 2026-09-24：同花顺含北交所（92xxxx 350 只）而 baostock 分支的 mask 只取
                # sh.6/sz.0/sz.3（沪深）——两条路给**不同股票池**，源切换即静默改变universe。
                # 此处按同一口径过滤，保证「同花顺在/不在」股票池恒定（实测过滤后 5227 只，
                # 是本地 5222 只的超集、缺 0 只）。
                hl = {k: v for k, v in hl.items() if k.startswith(("6", "0", "3"))}
                remote_symbols = sorted(hl.keys())
                names = {k: v for k, v in hl.items() if isinstance(k, str)}
                logger.info(f"get_active_stocks: 同花顺 {len(remote_symbols)} 只")
            else:
                logger.warning("get_active_stocks: 同花顺列表不可用, 切换 baostock")
        except Exception as e:
            logger.error(f"get_active_stocks 同花顺异常: {e}")

        # ── 后备：baostock query_stock_basic（仅当同花顺失败）──
        if not remote_symbols:
            if not self._bs_login():
                logger.error("get_active_stocks: baostock 登录失败")
                return {"symbols": [], "new_listed": [], "delisted": [], "count": 0}
            import baostock as bs
            try:
                rs = bs.query_stock_basic(code_name="", code="")
                if rs.error_code != "0":
                    logger.error("get_active_stocks: query_stock_basic 失败")
                    return {"symbols": [], "new_listed": [], "delisted": [], "count": 0}
                raw = self._bs_get_data(rs)
                if not raw.empty:
                    mask = (
                        raw["code"].str.startswith(("sh.6", "sz.0", "sz.3"))
                        & (raw["type"] == "1") & (raw["status"] == "1")
                    )
                    remote_symbols = raw.loc[mask, "code"].str.split(".").str[1].tolist()
                    try:
                        names = {
                            k: v for k, v in dict(zip(
                                raw.loc[mask, "code"].str.split(".").str[1],
                                raw.loc[mask, "code_name"])).items() if isinstance(k, str)
                        }
                    except Exception:
                        pass
            except Exception as e:
                logger.error(f"get_active_stocks baostock 异常: {e}")
                return {"symbols": [], "new_listed": [], "delisted": [], "count": 0}

        if not remote_symbols:
            logger.warning("get_active_stocks: 全源为空")
            return {"symbols": [], "new_listed": [], "delisted": [], "count": 0}

        remote_set: set[str] = set(remote_symbols)
        local_set: set[str] = set(local_symbols)

        # ── ⚠️ 名单断崖保护（2026-09-24，事故修复）─────────────────────────
        # 2026-09-23 事故：同花顺不可用 + baostock 超时，query_stock_basic **只返回了部分行**
        #   （1643 行）却被当成"全量远程名单" → 本地 5222 只里 3579 只被判"退市"并归档
        #   （含 000001 平安银行）→ stock_daily 从 5222 只掉到 1643 只、
        #   stock_list.delisted_date 被写脏（3579 只标成 2026-09-23 退市），
        #   下游 022 的 panel 跟着只剩 1/3，整条链路的因子都在残市场上算。
        # 判据：正常每天退市不过个位数；**一天"退市"超过本地 10% 必然是数据源故障**。
        # 宁可这一轮不同步（下次再试），也绝不能把活跃股归档。
        # 安全性：返回空 → sync_stock_list 会跳过列表更新（不写 delisted_date、不归档），
        #        而 sync_daily 用的是本地 _get_local_last_dates，不受影响。
        if _looks_like_mass_delisting(len(local_set), len(remote_set)):
            drop = 1 - len(remote_set) / max(len(local_set), 1)
            logger.error(
                f"get_active_stocks: ⚠️ 远程名单异常偏小（远程 {len(remote_set)} / 本地 {len(local_set)}，"
                f"骤减 {drop:.1%} > {MAX_DELIST_RATIO:.0%}）——判定为【数据源故障】而非真退市，"
                "**中止本轮股票列表更新**（避免把活跃股误判退市并归档；历史事故见 2026-09-23）。"
                "请检查同花顺 / baostock 可用性后重跑。"
            )
            return {"symbols": [], "new_listed": [], "delisted": [], "count": 0}

        # ── 通用：对比本地, 输出新增/退市/名称 ──
        new_listed: list[str] = sorted(remote_set - local_set)
        delisted: list[str] = sorted(local_set - remote_set)
        logger.info(
            f"get_active_stocks: 远程 {len(remote_symbols)} 只，"
            f"本地 {len(local_symbols)} 只，"
            f"新增 {len(new_listed)} 只，退市 {len(delisted)} 只"
        )
        return {
            "symbols": remote_symbols,
            "new_listed": new_listed,
            "delisted": delisted,
            "count": len(remote_symbols),
            "names": names,
        }

    def sync_stock_list(self) -> dict:
        """将活跃股票列表持久化到 SQLite stock_list 表。

        逻辑分支：
        - 若本地 stock_list 为空 → 全量 INSERT OR IGNORE
        - 否则 → 新股 INSERT，退市股 UPDATE delisted_date

        Returns:
            dict:
                - status (str): "ok" 或 "error"
                - new_listed (list[str]): 新上市股票
                - delisted (list[str]): 退市股票
                - total (int): 总股票数
        """
        active = self.get_active_stocks()
        if not active.get("symbols"):
            # baostock 偶发返回空（网络波动/服务器瞬时故障），
            # 不阻断管线——跳过股票列表更新，继续日线同步（Tencent/Sina 不依赖 baostock）
            logger.warning("sync_stock_list: get_active_stocks 返回空，跳过股票列表更新")
            return {"status": "ok", "new_listed": [], "delisted": [], "total": 0, "skipped": True}

        try:
            with sqlite3.connect(self.db_path) as conn:
                # 确保 stock_list 表存在
                conn.execute(
                    """CREATE TABLE IF NOT EXISTS stock_list (
                        symbol       TEXT PRIMARY KEY,
                        listed_date  TEXT,
                        delisted_date TEXT,
                        updated_at   TEXT DEFAULT (datetime('now','localtime')),
                        name         TEXT
                    )"""
                )
                # 2026-09-26：现网 stock_list 的 name 列是**手工 ALTER** 加的（仓库里查不到
                # 那句 ALTER）→ 这个 CREATE 语句原先不含 name，**新建库会缺列**，随后的
                # `INSERT ... (symbol, name)` 会直接报 "no such column: name"。
                # 这里做一次幂等补列，兼顾老库与新库。
                _cols = {r[1] for r in conn.execute("PRAGMA table_info(stock_list)")}
                if "name" not in _cols:
                    conn.execute("ALTER TABLE stock_list ADD COLUMN name TEXT")

                count_row = conn.execute(
                    "SELECT COUNT(*) FROM stock_list"
                ).fetchone()
                is_empty = count_row[0] == 0 if count_row else True

                if is_empty:
                    # 全量写入（含股票名称）
                    names = active.get("names", {})
                    for sym in active["symbols"]:
                        name = names.get(sym)
                        conn.execute(
                            "INSERT OR IGNORE INTO stock_list (symbol, name) VALUES (?, ?)",
                            (sym, name),
                        )
                    logger.info(
                        f"sync_stock_list: 全量写入 {active['count']} 只股票"
                    )
                else:
                    # 增量：新股 INSERT（含名称）
                    names = active.get("names", {})
                    for sym in active["new_listed"]:
                        name = names.get(sym)
                        conn.execute(
                            "INSERT OR IGNORE INTO stock_list (symbol, name) VALUES (?, ?)",
                            (sym, name),
                        )
                    # 2026-09-26：补历史空名。原路径只在 is_empty / new_listed 时写 name，
                    # 而 `INSERT OR IGNORE` 对已存在的行**不会更新** → 历史上带空 name 插入的
                    # 行永远停在 NULL（实测 5,931 行里 5,327 行为空，含 600000 浦发银行）。
                    # 名字每次同步都能从同花顺 tickers/list 拿到，这里顺手补上；
                    # 先查空名数量，为 0 时零额外开销（正常月份就是 0）。
                    if names:
                        _missing = conn.execute(
                            "SELECT COUNT(*) FROM stock_list WHERE name IS NULL OR name=''"
                        ).fetchone()[0]
                        if _missing:
                            _filled = 0
                            for _sym, _nm in names.items():
                                if not _nm:
                                    continue
                                _filled += conn.execute(
                                    "UPDATE stock_list SET name=? "
                                    "WHERE symbol=? AND (name IS NULL OR name='')",
                                    (_nm, _sym),
                                ).rowcount
                            if _filled:
                                logger.info(
                                    f"sync_stock_list: 补历史空名 {_filled} 只"
                                    f"（补前空名 {_missing} 只）"
                                )
                    # 退市股更新 delisted_date
                    today_str: str = date.today().strftime("%Y-%m-%d")
                    for sym in active["delisted"]:
                        conn.execute(
                            "UPDATE stock_list SET delisted_date = ? WHERE symbol = ?",
                            (today_str, sym),
                        )
                    if active["new_listed"]:
                        logger.info(
                            f"sync_stock_list: 新增 {len(active['new_listed'])} 只"
                        )
                    if active["delisted"]:
                        logger.info(
                            f"sync_stock_list: 退市 {len(active['delisted'])} 只"
                        )

                conn.commit()

            return {
                "status": "ok",
                "new_listed": active["new_listed"],
                "delisted": active["delisted"],
                "total": active["count"],
            }
        except Exception as e:
            logger.error(f"sync_stock_list 异常: {e}")
            return {"status": "error", "new_listed": [], "delisted": [], "total": 0}

    # ── 增量日线同步 ──

    def _get_local_last_dates(self) -> dict[str, str]:
        """查询本地 stock_daily 表中每个 symbol 的最大日期。

        Returns:
            dict: {symbol: "YYYY-MM-DD", ...}，异常时返回空字典。
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                rows = conn.execute(
                    "SELECT symbol, MAX(date) FROM stock_daily GROUP BY symbol"
                ).fetchall()
            result: dict[str, str] = {}
            for row in rows:
                if row[0] is not None and row[1] is not None:
                    result[row[0]] = row[1]
            return result
        except Exception as e:
            logger.warning(f"_get_local_last_dates 异常: {e}")
            return {}

    def sync_daily(self, force: bool = False) -> dict:
        """增量日线同步：拉取每个 symbol 的最新日线数据写入 stock_daily。

        非 force 模式：
        1. 检查今日是否为交易日（非交易日跳过）
        2. 时间门控：当前时间 < 配置的 sync_after_hour:30 时跳过
        3. 通过 _get_local_last_dates 获取各 symbol 最新日期
        4. 仅拉取 last_date+1 至今天的数据

        force 模式：从 start_date 全量拉取所有 symbol。

        Bug 修复（对比原始 sync_today_bulk）：
        - last_local_date 作用域修复：增量模式的 start_date 通过
          _get_local_last_dates 统一获取，避免局部变量未定义问题。
        - 不再重复 login/logout：由 _bs_login / _bs_logout 统一管理
          会话生命周期。

        Args:
            force: 是否强制全量拉取（忽略交易日判断和时间门控）。

        Returns:
            dict:
                - status (str): "ok" | "skipped" | "error"
                - stock_count (int): 成功写入的股票数量
                - is_trade_day (bool): 是否为交易日
                - error (str): 错误信息（仅 status="error" 时有内容）
        """
        today_str: str = date.today().strftime("%Y-%m-%d")

        # ── 非 force 模式下的前置检查 ──
        if not force:
            # 交易日检查
            if not self.is_trade_day():
                logger.info("sync_daily: 非交易日，跳过同步")
                return {
                    "status": "skipped",
                    "stock_count": 0,
                    "is_trade_day": False,
                    "error": "",
                }

            # 时间门控
            now: datetime = datetime.now()
            sync_hour: int = int(getattr(self.settings, "sync_after_hour", 17))
            if now.hour < sync_hour or (now.hour == sync_hour and now.minute < 30):
                logger.info(
                    f"sync_daily: 时间门控跳过（{now.strftime('%H:%M')} < "
                    f"{sync_hour:02d}:30）"
                )
                return {
                    "status": "skipped",
                    "stock_count": 0,
                    "is_trade_day": True,
                    "error": "",
                }

            # 增量模式：从本地已有 symbol 出发
            symbols: list[str] = self.engine.get_local_symbols()
            if not symbols:
                symbols = self.engine.get_all_symbols()

            # 补充 baostock 上有但本地尚未拉取过的股票（新股）
            # 使用 get_active_stocks() 而非 stock_list，避免旧版遗留的退市僵尸股被纳入
            try:
                active = self.get_active_stocks()
                active_syms = set(active.get("symbols", []))
                existing = set(symbols)
                new_syms = sorted(active_syms - existing)
                if new_syms:
                    symbols.extend(new_syms)
                    logger.info(f"sync_daily: 补充 {len(new_syms)} 只新股: {' '.join(new_syms[:10])}{'...' if len(new_syms) > 10 else ''}")
            except Exception as e:
                # 2026-09-25：debug → warning。补充新股失败意味着**当日新上市的股票不会被纳入**。
                # 说明：本项目的 logger 硬编码 level=DEBUG，故 debug 消息**并非不输出**，
                #   而是被淹没——实测 09-24 管线日志 DEBUG 5244 行 / WARNING 仅 1 行，
                #   一条 DEBUG 失败的信噪比约 1:5244，实际等同于看不见。
                #   改用 warning 后同类失败一眼可见（也便于 grep WARNING/ERROR 巡检）。
                # 失败本身不阻断存量同步，故不升 ERROR。
                logger.warning(f"sync_daily: 补充新股失败（当日新上市股票将不被纳入）: {e}")

            # 获取每个 symbol 的最新日期（Bug 修复 #1：作用域统一在块开头）
            last_dates: dict[str, str] = self._get_local_last_dates()

            # 计算每个 symbol 的拉取起始日期
            symbol_starts: dict[str, str] = {}
            for sym in symbols:
                last_date: str | None = last_dates.get(sym)
                if last_date is not None:
                    dt: datetime = datetime.strptime(last_date, "%Y-%m-%d")
                    start: str = (dt + timedelta(days=1)).strftime("%Y-%m-%d")
                else:
                    start = self.start_date
                # 仅当起始日期不晚于今天时才拉取
                if start <= today_str:
                    symbol_starts[sym] = start

            logger.info(
                f"sync_daily 增量模式: {len(symbol_starts)}/{len(symbols)} 只待拉取"
            )
        else:
            # force 模式：跳过交易日判断和时间门控，保持增量逻辑
            # 起始日期使用 last_date（而非 last_date+1），通过 INSERT OR REPLACE 去重
            # 这样可以覆盖已有记录的新增字段（如 peTTM 等估值指标）
            symbols = self.engine.get_local_symbols()
            if not symbols:
                symbols = self.engine.get_all_symbols()

            # 补充 baostock 上有但本地尚未拉取过的股票（新股）
            # 使用 get_active_stocks() 而非 stock_list，避免旧版遗留的退市僵尸股被纳入
            try:
                active = self.get_active_stocks()
                active_syms = set(active.get("symbols", []))
                existing = set(symbols)
                new_syms = sorted(active_syms - existing)
                if new_syms:
                    symbols.extend(new_syms)
                    logger.info(f"sync_daily force: 补充 {len(new_syms)} 只新股: {' '.join(new_syms[:10])}{'...' if len(new_syms) > 10 else ''}")
            except Exception as e:
                # 2026-09-25：debug → warning，理由同上方非 force 分支
                logger.warning(f"sync_daily force: 补充新股失败（当日新上市股票将不被纳入）: {e}")
            last_dates = self._get_local_last_dates()
            symbol_starts = {}
            for sym in symbols:
                last_date = last_dates.get(sym)
                if last_date is not None:
                    start = last_date  # 从最后日期开始（覆盖模式）
                else:
                    start = self.start_date
                if start <= today_str:
                    symbol_starts[sym] = start
            logger.info(
                f"sync_daily force 模式（覆盖）: {len(symbol_starts)}/{len(symbols)} 只待拉取"
            )

        if not symbol_starts:
            logger.info("sync_daily: 无待拉取股票，跳过")
            return {
                "status": "skipped",
                "stock_count": 0,
                "is_trade_day": True,
                "error": "",
            }

        # Bug 修复 #2：由 _bs_login 统一管理会话，不再重复 login
        # 2026-08-18: 行情源为 tencent/sina（SOURCE_NAMES 不含 baostock），无需 baostock 登录；
        # baostock 仅用于股票列表/交易日/估值（get_active_stocks/is_trade_day/_fill_valuation_gaps）

        # 批量写入优化：打开持久化 SQLite 连接
        self._open_db()

        import baostock as bs

        stock_count: int = 0
        symbols_list: list[str] = list(symbol_starts.keys())
        # ── 三轨制：源健康追踪 + 动态优先级 ──
        # 三个数据源平级独立，按健康度排序尝试
        # 2026-08-03: baostock 排第一（2026-06-20 起异常一个多月，08-03 实测恢复且速度最快 29ms/请求）
        #   - 全字段（OHLCV+4估值+换手率 turn）
        #   - ⚠️ 复权口径铁律（2026-08-10 实测确认）：全库为【不复权】价（除权日有完整跳空，
        #     100% 匹配腾讯 bfq / baostock adjustflag=3）。所有拉取一律 adjustflag="3"（不复权）——
        #     增量/补拉/回填统一口径，禁止再写前复权/后复权（复权只在计算层做，见 021 因子库/特征层）。
        #     前复权价随拉取日基准漂移，补拉除权日前历史会产生断层；不复权=实际成交价，永不漂移。
        #   - ⚠️ baostock 为 TCP 长连接（端口 10070），不允许多进程同时拉取 → 本函数必须单进程串行
        #   - 异常时自动降级：连续失败 5 次 → 排到最后；每 50 只试探恢复一级
        # 2026-08-18: 用户要求消除 baostock 不稳定依赖（见记忆 lstm-model-selection-strategy）。
        # 默认禁用 baostock（慢/限流/不稳定），用腾讯+新浪；确需用时 USE_BAOSTOCK=1 环境变量启用。
        USE_BAOSTOCK = os.environ.get("USE_BAOSTOCK", "0") == "1"
        SOURCE_NAMES = ["tencent", "sina"] + (["baostock"] if USE_BAOSTOCK else [])
        source_failures: dict[str, int] = {s: 0 for s in SOURCE_NAMES}
        source_successes: dict[str, int] = {s: 0 for s in SOURCE_NAMES}
        FAILOVER_THRESHOLD = 5           # 连续失败 N 次 → 降级到最后
        RECOVERY_INTERVAL = 50           # 每 N 只股票检查一次降级源是否恢复
        # 预创建可复用实例（避免每只股票都新建 HTTP 连接）
        _tencent_inst = TencentSource()
        _sina_inst = SinaSource()
        requests_since_login: int = 0
        max_requests_per_conn: int = 1400
        batch_start_time: float = time.time()
        batch_start_count: int = 0
        log_batch_size: int = 100
        # 本轮使用的数据源（用于进度日志）
        _current_source: str = "tencent"

        def _log_batch_progress(current_idx: int) -> None:
            nonlocal batch_start_time, batch_start_count
            now = time.time()
            elapsed = now - batch_start_time
            batch_count = current_idx - batch_start_count
            rate = f"{elapsed / batch_count:.2f}s" if batch_count > 0 else "N/A"
            # 本批股票代码范围
            batch_syms = symbols_list[batch_start_count:current_idx]
            sym_range = f"{batch_syms[0]}~{batch_syms[-1]}" if len(batch_syms) >= 2 else (batch_syms[0] if batch_syms else "?")
            # 数据来源标识（三轨制）
            source_tag = _current_source.capitalize()
            ok_count = source_successes.get(_current_source, 0)
            fail_count = source_failures.get(_current_source, 0)
            source_detail = f" ok={ok_count} fail={fail_count}"
            logger.info(
                f"sync_daily 进度: [{current_idx}/{len(symbols_list)}] "
                f"成功{stock_count}只 [{sym_range}] "
                f"[来源:{source_tag}{source_detail} "
                f"本批{batch_count}只 {elapsed:.0f}s {rate}/只]"
            )
            batch_start_time = now
            batch_start_count = current_idx

        def _proactive_reconnect() -> bool:
            nonlocal requests_since_login
            logger.info(
                f"sync_daily: 主动重连"
                f"(已执行 {requests_since_login} 次请求)"
            )
            self._bs_logout()
            time.sleep(0.3)
            ok = self._bs_login()
            if ok:
                requests_since_login = 0
                logger.info("sync_daily: 主动重连成功")
            else:
                logger.error("sync_daily: 主动重连失败")
            return ok

        try:
            for i, sym in enumerate(symbols_list):
                bs_code = self.engine._to_baostock_code(sym)
                start = symbol_starts[sym]

                # ① 主动重连: 每 1400 次请求重新登录（baostock 连接有上限）
                if requests_since_login >= max_requests_per_conn and i > 0:
                    if not _proactive_reconnect():
                        logger.error("sync_daily: 主动重连失败，终止同步")
                        break

                data = None

                # ===== 三轨制：依次尝试 Tencent → Sina → baostock =====
                # 根据源健康度动态排序：健康源在前，连续失败的源降级到最后

                # 每 RECOVERY_INTERVAL 只，将降级源恢复一级优先级
                if i > 0 and i % RECOVERY_INTERVAL == 0:
                    for s in SOURCE_NAMES:
                        if source_failures[s] >= FAILOVER_THRESHOLD:
                            source_failures[s] = FAILOVER_THRESHOLD - 1  # 降一级
                            logger.debug(f"sync_daily: {s} 降级状态缓解（failures={source_failures[s]}）")

                # 按失败次数排序（失败少优先），同分按 SOURCE_NAMES 原始顺序
                attempt_order = sorted(
                    SOURCE_NAMES,
                    key=lambda s: (
                        1 if source_failures[s] >= FAILOVER_THRESHOLD else 0,
                        SOURCE_NAMES.index(s),
                    ),
                )

                for src in attempt_order:
                    if data is not None:
                        break
                    try:
                        if src == "tencent":
                            tc_code = TencentSource.to_baostock_code(bs_code)
                            tc_df = _tencent_inst.get_daily(tc_code, 5)
                            # 2026-10-27 修复（停牌股成交额被覆盖）：get_daily 返回的是
                            # “最近 N 条”，不是“从 start 开始”。当天停牌的股票，最后一行
                            # 其实是它停牌前的最后一个交易日；而下面 amount 取自“今天”的
                            # 实时快照（停牌时为空）→ 入库兜底成 close×volume → INSERT OR
                            # REPLACE 把那天真实成交额覆盖掉（10-26 实测 3 只，偏差
                            # 1.7%~4.1%，并引发 022 realign 98 个因子失配超时）。
                            # 必须先按 start 过滤：过滤后为空 = 今天没有新数据 → 交给下个源。
                            if tc_df is not None and not tc_df.empty and "date" in tc_df.columns:
                                tc_df = tc_df[tc_df["date"].astype(str) >= start]
                            if tc_df is not None and not tc_df.empty:
                                latest = tc_df.iloc[-1:].copy()
                                if not latest.empty:
                                    latest["symbol"] = sym
                                    rt = _tencent_inst.get_realtime(tc_code)
                                    # 2026-09-18 修复：腾讯实时行情 parts[37] 的成交额单位是**万元**，
                                    # 而本库 stock_daily.amount 的约定是**元** —— 原样写入会让当日成交额
                                    # 小 10000 倍（实测 08-04~09-17 共 118,530 行受影响，进而污染
                                    # 022 的 turnover_rate/成交额/VWAP 类因子与 021 因子库）。
                                    # 判定自证：改后 amount/volume ≈ close（中位比值 0.999871）。
                                    latest["amount"] = float(rt["amount"]) * 10000.0 if rt else float("nan")
                                    # pctChg：用腾讯快照标准昨收（除权日=除权基准价）计算，
                                    # 与 baostock adjustflag=3 口径一致；快照不可用留 NaN → 写库 NULL
                                    if rt and rt.get("close_yest", 0) > 0:
                                        latest["pctChg"] = round(
                                            (latest.iloc[0]["close"] - rt["close_yest"]) / rt["close_yest"] * 100, 2
                                        )
                                    else:
                                        latest["pctChg"] = float("nan")
                                    # 2026-09-18 修复：turnover 降级时**写 NULL 而不是 0.0** ——
                                    # 0.0 读起来是"真实换手率为 0"（会让下游的换手类因子整块失真，
                                    # 实测 021 因子库因此所有换手因子翻译必败）；NULL 才是"未知"的本库惯例。
                                    latest["turnover"] = float("nan")
                                    # 估值字段：peTTM/pbMRQ 从腾讯实时行情获取；psTTM/pcfNcfTTM 暂无源，填0等baostock恢复
                                    latest["peTTM"] = float(rt["pe"]) if (rt and rt.get("pe") is not None) else 0.0
                                    latest["pbMRQ"] = float(rt["pb"]) if (rt and rt.get("pb") is not None) else 0.0
                                    latest["psTTM"] = 0.0
                                    latest["pcfNcfTTM"] = 0.0
                                    data = latest
                                    _current_source = "tencent"

                        elif src == "sina":
                            sina_code = to_sina_code(bs_code)
                            sina_df = _sina_inst.get_daily(sina_code, 5)
                            # 2026-10-27 同上：Sina 返回的也是“最近 N 条”，停牌股的最后一
                            # 行会早于 start；不过滤就会把旧日期的行当成“今天”写回。
                            if sina_df is not None and not sina_df.empty and "date" in sina_df.columns:
                                sina_df = sina_df[sina_df["date"].astype(str) >= start]
                            if sina_df is not None and not sina_df.empty:
                                latest = sina_df.iloc[-1:].copy()
                                if not latest.empty:
                                    latest["symbol"] = sym
                                    # 2026-09-18 修复：sina 降级路径拿不到成交额/换手率 → 写 NULL
                                    # （原为 0.0，会让下游把"未知"误读成"成交额/换手率为 0"）
                                    latest["amount"] = float("nan")
                                    # pctChg：默认 NaN（写库 NULL），下方用腾讯快照标准昨收计算覆盖
                                    latest["pctChg"] = float("nan")
                                    latest["turnover"] = float("nan")
                                    # 估值字段：即使OHLCV来自Sina，仍从腾讯实时行情获取peTTM/pbMRQ
                                    try:
                                        sina_rt = _tencent_inst.get_realtime(
                                            TencentSource.to_baostock_code(bs_code))
                                        latest["peTTM"] = float(sina_rt["pe"]) if (sina_rt and sina_rt.get("pe") is not None) else 0.0
                                        latest["pbMRQ"] = float(sina_rt["pb"]) if (sina_rt and sina_rt.get("pb") is not None) else 0.0
                                        # pctChg：腾讯快照昨收（除权日=除权基准价），与 baostock 口径一致
                                        if sina_rt and sina_rt.get("close_yest", 0) > 0:
                                            latest["pctChg"] = round(
                                                (latest.iloc[0]["close"] - sina_rt["close_yest"]) / sina_rt["close_yest"] * 100, 2
                                            )
                                    except Exception:
                                        latest["peTTM"] = 0.0
                                        latest["pbMRQ"] = 0.0
                                    latest["psTTM"] = 0.0
                                    latest["pcfNcfTTM"] = 0.0
                                    data = latest
                                    _current_source = "sina"

                        elif src == "baostock":
                            bs_rs = bs.query_history_k_data_plus(
                                bs_code,
                                "date,open,high,low,close,volume,amount,turn,pctChg,peTTM,pbMRQ,psTTM,pcfNcfTTM",
                                start_date=start,
                                end_date=today_str,
                                frequency="d",
                                adjustflag="3",
                            )
                            requests_since_login += 1
                            if bs_rs.error_code == "0":
                                bs_data = self._bs_get_data(bs_rs)
                                if bs_data is not None and not bs_data.empty:
                                    bs_data["symbol"] = sym
                                    bs_data.rename(columns={"turn": "turnover"}, inplace=True)
                                    data = bs_data
                                    _current_source = "baostock"

                        # 更新源健康计数
                        if data is not None:
                            source_successes[src] += 1
                            source_failures[src] = 0
                        else:
                            source_failures[src] += 1

                    except Exception as e:
                        source_failures[src] += 1
                        logger.debug(f"sync_daily {sym}: {src} 异常: {e}")

                if data is None:
                    logger.debug(f"sync_daily {sym}: 三个数据源均失败，跳过")
                    continue

                written = self._write_to_db(data)
                if written > 0:
                    stock_count += 1

                time.sleep(0.15)

                if (i + 1) % log_batch_size == 0:
                    _log_batch_progress(i + 1)

            if (i + 1) % log_batch_size != 0 and (i + 1) > 0:
                _log_batch_progress(i + 1)

            logger.info(
                f"sync_daily 完成: 共{len(symbols_list)}只, "
                f"有效写入{stock_count}只"
            )
            self._close_db()
            return {
                "status": "ok",
                "stock_count": stock_count,
                "is_trade_day": True,
                "error": "",
            }
        except Exception as e:
            logger.error(f"sync_daily 异常: {e}")
            self._close_db()
            return {
                "status": "error",
                "stock_count": stock_count,
                "is_trade_day": True,
                "error": str(e),
            }

    # ── 价格跳变自检（2026-09-25 新增）──

    def check_price_jumps(self, days: int = 5, threshold: int = PRICE_JUMP_ALERT_ROWS) -> dict:
        """价格跳变自检：抓"整行价格错乱"这类 **coverage 检查抓不到**的数据事故。

        背景（2026-09-25，LLM 模拟盘归因诊断时发现）：
          stock_daily 历史上多次出现整行价格错乱——
          2024-01-02（1,901 行）/ 2026-06-09（2,053 行）/
          2026-07-06（631 行）/ 2026-07-07（642 行），累计约 5,200 行。
          特征：**全部为深市代码**，呈 off-by-one 行错位（某只股票被写入上一只股票
          的当日数据）；行内自洽（amount/volume ≈ close），
          当日 sync_log 的 status=ok、coverage=1.0。
          即：既有的完整性检查**完全发现不了**，直到做归因分析时才偶然发现，
          此时脏数据已进入 V4 训练集与模拟盘信号。

        判据：
          单日 |close / prev_close − 1| > 25%  或  |open / prev_close − 1| > 25%
          （A 股涨跌停 ±10%，创业板/科创板 ±20%，故 >25% 必为异常。）

        阈值为何取 30 行/日：
          新股上市首日、退市整理期等**合法**极端行情每天最多约 15 行
          （实测长尾最大 14 行），而真实事故日为 631~2,053 行 —— 30 是安全分界。

        Args:
            days: 检查最近多少个交易日。
            threshold: 单日异常行数达到该值即判 warning。

        Returns:
            dict: status("ok"|"warning"|"error")、checked_days、total_anomalies、
                  by_date（{日期: 异常行数}）、worst_date、worst_count
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                # 多取 1 天：最早那天用来给次日提供 prev_close
                dates = [
                    r[0] for r in conn.execute(
                        "SELECT DISTINCT date FROM stock_daily ORDER BY date DESC LIMIT ?",
                        (days + 1,),
                    ).fetchall()
                ]
                if len(dates) < 2:
                    return {"status": "ok", "checked_days": [], "total_anomalies": 0,
                            "by_date": {}, "worst_date": "", "worst_count": 0}
                scan_from = min(dates)
                check_days = sorted(d for d in dates if d > scan_from)
                df = pd.read_sql(
                    "SELECT symbol, date, open, close FROM stock_daily "
                    "WHERE date >= ? ORDER BY symbol, date",
                    conn, params=(scan_from,),
                )
        except Exception as e:
            logger.warning(f"check_price_jumps 执行异常: {e}")
            return {"status": "error", "checked_days": [], "total_anomalies": 0,
                    "by_date": {}, "worst_date": "", "worst_count": 0, "error": str(e)}

        if df.empty:
            return {"status": "ok", "checked_days": check_days, "total_anomalies": 0,
                    "by_date": {}, "worst_date": "", "worst_count": 0}

        for c in ("open", "close"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df["prev_close"] = df.groupby("symbol")["close"].shift(1)
        df = df[df["prev_close"] > 0]
        jump = (
            ((df["close"] / df["prev_close"] - 1).abs() > PRICE_JUMP_PCT)
            | ((df["open"] / df["prev_close"] - 1).abs() > PRICE_JUMP_PCT)
        )
        bad = df[jump]
        bad = bad[bad["date"].isin(check_days)]

        by_date: dict[str, int] = bad.groupby("date").size().to_dict()
        worst_date = max(by_date, key=lambda k: by_date[k]) if by_date else ""
        worst_count = by_date.get(worst_date, 0)
        status = "warning" if worst_count >= threshold else "ok"

        if status == "warning":
            top = sorted(by_date.items(), key=lambda kv: kv[1], reverse=True)[:5]
            logger.error(
                f"⚠️ 价格跳变自检告警：{worst_date} 有 {worst_count} 行单日 |涨跌| > "
                f"{PRICE_JUMP_PCT:.0%}（阈值 {threshold}），疑似整行价格错乱。"
                f"近 {len(check_days)} 日异常行数 Top5: {top}。"
                f"请核查后运行 scripts/fix_price_corruption_20260706.py"
            )
        elif len(bad):
            logger.info(
                f"价格跳变自检: 近 {len(check_days)} 日共 {len(bad)} 行 >{PRICE_JUMP_PCT:.0%} "
                f"（均在正常范围，多为新股/退市整理期）。最大单日 {worst_date}: {worst_count} 行"
            )
        else:
            logger.info(f"价格跳变自检: 近 {len(check_days)} 日无异常跳变")

        return {
            "status": status,
            "checked_days": check_days,
            "total_anomalies": int(len(bad)),
            "by_date": by_date,
            "worst_date": worst_date,
            "worst_count": int(worst_count),
        }

    # ── 缺失诊断与修复 ──

    def check_missing(self, days: int = 5) -> dict:
        """检查最近 N 个交易日的数据完整性。

        诊断逻辑：
        1. 通过 _get_local_last_dates 获取各 symbol 最新日期
        2. 找到全局 latest_date（所有 symbol 中最新的日期）
        3. 从 latest_date 往前推 days*2 个日历日作为检查区间（确保覆盖 N 个交易日）
        4. 用 baostock query_trade_dates 获取区间内的理论交易日列表
        5. 对每个 symbol，查询其在交易日列表中的实际覆盖，标记缺失

        Args:
            days: 检查最近多少个交易日（默认 5）。

        Returns:
            dict:
                - status (str): "ok" 或 "error"
                - latest_date (str): 全体 symbol 中最新的数据日期 "YYYY-MM-DD"
                - trade_days_expected (int): 理论交易日数
                - total_missing (int): 缺失总数（各 symbol 缺失交易日之和）
                - missing_by_symbol (dict[str, list[str]]): {symbol: [缺失日期列表], ...}
        """
        last_dates: dict[str, str] = self._get_local_last_dates()
        if not last_dates:
            logger.warning("check_missing: 本地无任何行情数据")
            return {
                "status": "ok",
                "latest_date": "",
                "trade_days_expected": 0,
                "total_missing": 0,
                "missing_by_symbol": {},
            }

        # 找到全局最新的数据日期
        all_dates: list[str] = list(last_dates.values())
        latest_date: str = max(all_dates)
        dt_latest: datetime = datetime.strptime(latest_date, "%Y-%m-%d")
        # 用 days*2 日历日确保覆盖 N 个交易日（周末/节假日多退少补）
        dt_start: datetime = dt_latest - timedelta(days=days * 2)
        start_str: str = dt_start.strftime("%Y-%m-%d")

        # 获取检查区间内的理论交易日列表（baostock 拉取交易日期，用户确认保留）
        if not self._bs_login():
            logger.error("check_missing: baostock 登录失败")
            return {
                "status": "error",
                "latest_date": latest_date,
                "trade_days_expected": 0,
                "total_missing": 0,
                "missing_by_symbol": {},
            }

        import baostock as bs
        trade_days: list[str] = []
        try:
            rs = bs.query_trade_dates(start_date=start_str, end_date=latest_date)
            if rs.error_code == "0":
                data = self._bs_get_data(rs)
                if not data.empty:
                    trade_days = data.loc[
                        data["is_trading_day"] == "1", "calendar_date"
                    ].tolist()
        except Exception as e:
            logger.warning(f"check_missing: 交易日查询异常: {e}，假定全为交易日")
        # 回退：query_trade_dates 异常或返回错误码时，生成区间内所有日历日
        if not trade_days:
            cursor: datetime = dt_start
            while cursor <= dt_latest:
                trade_days.append(cursor.strftime("%Y-%m-%d"))
                cursor += timedelta(days=1)

        if not trade_days:
            logger.warning("check_missing: 检查区间内无交易日")
            return {
                "status": "ok",
                "latest_date": latest_date,
                "trade_days_expected": 0,
                "total_missing": 0,
                "missing_by_symbol": {},
            }

        trade_days_set: set[str] = set(trade_days)

        # 批量查询区间内所有 symbol 的实际覆盖日期
        actual_dates_by_symbol: dict[str, set[str]] = {}
        try:
            with sqlite3.connect(self.db_path) as conn:
                placeholders: str = ",".join(["?"] * len(trade_days))
                rows = conn.execute(
                    f"SELECT symbol, date FROM stock_daily "
                    f"WHERE date IN ({placeholders})",
                    trade_days,
                ).fetchall()
            for sym, d in rows:
                if sym not in actual_dates_by_symbol:
                    actual_dates_by_symbol[sym] = set()
                actual_dates_by_symbol[sym].add(d)
        except Exception as e:
            logger.warning(f"check_missing: 批量查询 stock_daily 异常: {e}")
            return {
                "status": "error",
                "latest_date": latest_date,
                "trade_days_expected": len(trade_days),
                "total_missing": 0,
                "missing_by_symbol": {},
            }

        # 对比每个 symbol 的缺失
        missing_by_symbol: dict[str, list[str]] = {}
        total_missing: int = 0

        for sym, sym_last in last_dates.items():
            # 仅检查最新日期落在区间内的 symbol（或至少靠近）
            if sym_last < start_str:
                # 该 symbol 的数据远落后于全局最新，暂不归入此类短期缺失
                continue
            actual: set[str] = actual_dates_by_symbol.get(sym, set())
            missing: list[str] = sorted(trade_days_set - actual)
            if missing:
                missing_by_symbol[sym] = missing
                total_missing += len(missing)

        logger.info(
            f"check_missing: 区间 {start_str}~{latest_date}，"
            f"理论 {len(trade_days)} 个交易日，"
            f"{len(missing_by_symbol)} 只股票缺失 {total_missing} 条数据"
        )
        return {
            "status": "ok",
            "latest_date": latest_date,
            "trade_days_expected": len(trade_days),
            "total_missing": total_missing,
            "missing_by_symbol": missing_by_symbol,
        }

    def repair_missing(self, days: int = 5, max_stocks: int | None = None) -> dict:
        """修复最近 N 个交易日内的缺失数据。

        修复策略：
        1. 调用 check_missing(days) 获取缺失报告
        2. 按缺失日期数量降序排列（max_stocks=None 则全部修复）
        3. 对每只股票，用 bs.query_history_k_data_plus 拉取缺失范围数据
        4. _write_to_db 写入，失败股票记录到重试队列，最多重试 2 轮

        Args:
            days: 检查范围（天），默认 5。
            max_stocks: 最多修复多少只股票，None 表示不限制（全部修复）。

        Returns:
            dict:
                - status (str): "ok" | "skipped" | "error"
                - checked (int): 检查区间的理论股票数
                - affected_stocks (int): 实际修复的股票数
                - total_filled (int): 写入的总记录数
        """
        t0: float = time.time()
        report: dict = self.check_missing(days)

        if report.get("status") == "error":
            return {
                "status": "error",
                "checked": 0,
                "affected_stocks": 0,
                "total_filled": 0,
            }

        missing: dict[str, list[str]] = report.get("missing_by_symbol", {})
        if not missing:
            logger.info("repair_missing: 无需修复，数据完整")
            return {
                "status": "skipped",
                "checked": len(report.get("missing_by_symbol", {})),
                "affected_stocks": 0,
                "total_filled": 0,
            }

        # 按缺失数量降序排列
        ranked_all: list[tuple[str, list[str]]] = sorted(
            missing.items(), key=lambda kv: len(kv[1]), reverse=True
        )
        ranked: list[tuple[str, list[str]]] = (
            ranked_all if max_stocks is None else ranked_all[:max_stocks]
        )

        logger.info(
            f"repair_missing: 共 {len(ranked_all)} 只股票缺失，"
            f"本次修复 {'全部' if max_stocks is None else f'前{len(ranked)}'} 只"
        )

        self._bs_login()
        import baostock as bs

        self._open_db()  # 批量写入优化

        logger.info(f"repair_missing: 开始修复 {len(ranked)} 只股票")
        affected: int = 0
        total_filled: int = 0
        failed_retry: list[tuple[str, str, str]] = []  # (sym, earliest, latest)
        _last_progress: float = time.time()  # 进度日志时间戳

        try:
            for sym, missing_dates in ranked:
                if not missing_dates:
                    continue
                bs_code: str = self.engine._to_baostock_code(sym)
                # 缺失日期区间：最早到最晚，一次查询覆盖
                earliest: str = min(missing_dates)
                latest_str: str = max(missing_dates)

                try:
                    rs = bs.query_history_k_data_plus(
                        bs_code,
                        "date,open,high,low,close,volume,amount,turn,pctChg,peTTM,pbMRQ,psTTM,pcfNcfTTM",
                        start_date=earliest,
                        end_date=latest_str,
                        frequency="d",
                        adjustflag="3",
                    )
                    data = None
                    if rs.error_code == "0":
                        bs_data: pd.DataFrame = self._bs_get_data(rs)
                        if bs_data is not None and not bs_data.empty:
                            data = bs_data
                    if data is None:
                        tc_code = TencentSource.to_baostock_code(bs_code)
                        tc = TencentSource(request_interval=0.15)
                        tc_df = tc.get_daily(tc_code, 30)
                        if tc_df is not None and not tc_df.empty:
                            tc_df["date"] = tc_df["date"].astype(str)
                            mask = tc_df["date"].between(earliest, latest_str)
                            subset = tc_df[mask].copy()
                            if not subset.empty:
                                subset["symbol"] = sym
                                # 2026-09-19：不再写 turnover = 0.0（本路径走 INSERT OR REPLACE，
                                # 写 0 会**覆盖已有的真实换手率**）。缺失留 NULL 落库。
                                subset["turnover"] = float("nan")
                                subset["peTTM"] = None
                                subset["pbMRQ"] = None
                                subset["psTTM"] = None
                                subset["pcfNcfTTM"] = None
                                data = subset
                                logger.debug(f"repair_missing {sym}: baostock 失败，Tencent 补 {len(data)} 条")
                    if data is None:
                        failed_retry.append((sym, earliest, latest_str))
                        continue

                    data["symbol"] = sym
                    data.rename(columns={"turn": "turnover"}, inplace=True)
                    n: int = self._write_to_db(data)
                    if n > 0:
                        affected += 1
                        total_filled += n
                    else:
                        failed_retry.append((sym, earliest, latest_str))

                except Exception as e:
                    logger.warning(f"repair_missing {sym} 拉取异常: {e}")
                    continue

                # 每处理 50 只打印一次进度日志
                if (affected + total_filled) > 0 and time.time() - _last_progress > 30:
                    _last_progress = time.time()
                    logger.info(
                        f"repair_missing 进度: {len(ranked)} 只中已处理 "
                        f"(affected={affected}, filled={total_filled}, "
                        f"retry_queue={len(failed_retry)})"
                    )

            # ── 重试失败股票（最多 2 轮，指数退避） ──
            for retry_round in range(1, 3):
                if not failed_retry:
                    break
                retry_sleep: float = 0.5 * retry_round  # 0.5s → 1.0s
                logger.info(
                    f"repair_missing: 第 {retry_round} 轮重试 "
                    f"{len(failed_retry)} 只失败股票（等待 {retry_sleep}s）"
                )
                time.sleep(retry_sleep)

                still_failed: list[tuple[str, str, str]] = []
                for sym, earliest, latest_str in failed_retry:
                    try:
                        rs = bs.query_history_k_data_plus(
                            self.engine._to_baostock_code(sym),
                            "date,open,high,low,close,volume,amount,turn,pctChg,peTTM,pbMRQ,psTTM,pcfNcfTTM",
                            start_date=earliest,
                            end_date=latest_str,
                            frequency="d",
                            adjustflag="3",
                        )
                        data = None
                        if rs.error_code == "0":
                            bs_data = self._bs_get_data(rs)
                            if bs_data is not None and not bs_data.empty:
                                data = bs_data
                        if data is None:
                            tc_code = TencentSource.to_baostock_code(sym)
                            tc = TencentSource(request_interval=0.15)
                            tc_df = tc.get_daily(tc_code, 30)
                            if tc_df is not None and not tc_df.empty:
                                tc_df["date"] = tc_df["date"].astype(str)
                                mask = tc_df["date"].between(earliest, latest_str)
                                subset = tc_df[mask].copy()
                                if not subset.empty:
                                    subset["symbol"] = sym
                                    # 2026-09-19：同上——写 0 会 INSERT OR REPLACE 覆盖真实换手率
                                    subset["turnover"] = float("nan")
                                    subset["peTTM"] = None
                                    subset["pbMRQ"] = None
                                    subset["psTTM"] = None
                                    subset["pcfNcfTTM"] = None
                                    data = subset
                                    logger.debug(f"repair_missing {sym}: retry Tencent 补 {len(data)} 条")
                        if data is None:
                            still_failed.append((sym, earliest, latest_str))
                            continue
                        data["symbol"] = sym
                        data.rename(columns={"turn": "turnover"}, inplace=True)
                        n = self._write_to_db(data)
                        if n > 0:
                            affected += 1
                            total_filled += n
                        else:
                            still_failed.append((sym, earliest, latest_str))
                        time.sleep(0.15)
                    except Exception:
                        still_failed.append((sym, earliest, latest_str))
                failed_retry = still_failed

            if failed_retry:
                logger.warning(
                    f"repair_missing: {len(failed_retry)} 只股票 2 轮重试后仍失败"
                )

            # 构建结果并记录到 sync_log
            result: dict = {
                "status": "ok",
                "stock_count": affected,
                "is_trade_day": True,
                "api_status": "ok",
                "coverage": 1.0,
                "error": "",
            }
            self._log_sync(result, time.time() - t0)

            logger.info(
                f"repair_missing 完成: 修复 {affected} 只，"
                f"写入 {total_filled} 条"
            )
            self._close_db()
            return {
                "status": "ok",
                "checked": len(report.get("missing_by_symbol", {})),
                "affected_stocks": affected,
                "total_filled": total_filled,
            }
        except Exception as e:
            logger.error(f"repair_missing 异常: {e}")
            self._close_db()
            return {
                "status": "error",
                "checked": len(report.get("missing_by_symbol", {})),
                "affected_stocks": affected,
                "total_filled": total_filled,
            }

    # ── 历史回填 ──

    def backfill(self) -> dict:
        """历史日线数据全量回填（从 settings.start_date 到今天的所有交易日）。

        回填策略：
        1. 获取活跃股票列表
        2. 生成 start_date → today 的全部交易日
        3. 对每只股票按约 800 条一批分段拉取（适配 baostock 单次查询上限）
        4. 每批写入 stock_daily

        Returns:
            dict:
                - status (str): "ok" | "error"
                - stock_count (int): 成功回填的股票数
                - total_records (int): 写入的总记录数
                - duration_seconds (float): 耗时（秒）
                - error (str): 错误信息
        """
        t0: float = time.time()

        active: dict = self.get_active_stocks()
        symbols: list[str] = active.get("symbols", [])
        if not symbols:
            logger.error("backfill: 无法获取活跃股票列表")
            return {
                "status": "error",
                "stock_count": 0,
                "total_records": 0,
                "duration_seconds": 0.0,
                "error": "无法获取活跃股票列表",
            }

        today_str: str = date.today().strftime("%Y-%m-%d")

        # 获取全部交易日列表
        if not self._bs_login():
            return {
                "status": "error",
                "stock_count": 0,
                "total_records": 0,
                "duration_seconds": time.time() - t0,
                "error": "baostock 登录失败",
            }

        import baostock as bs

        trade_days: list[str] = []
        try:
            rs = bs.query_trade_dates(
                start_date=self.start_date, end_date=today_str
            )
            if rs.error_code == "0":
                data = self._bs_get_data(rs)
                if not data.empty:
                    trade_days = data.loc[
                        data["is_trading_day"] == "1", "calendar_date"
                    ].tolist()
        except Exception as e:
            logger.error(f"backfill: 交易日查询异常: {e}")
            return {
                "status": "error",
                "stock_count": 0,
                "total_records": 0,
                "duration_seconds": time.time() - t0,
                "error": str(e),
            }

        if not trade_days:
            logger.warning("backfill: 交易日列表为空")
            return {
                "status": "error",
                "stock_count": 0,
                "total_records": 0,
                "duration_seconds": time.time() - t0,
                "error": "交易日列表为空",
            }

        # 按约 800 条一批切分交易日列表
        batch_size: int = 800
        trade_batches: list[list[str]] = [
            trade_days[i : i + batch_size]
            for i in range(0, len(trade_days), batch_size)
        ]

        logger.info(
            f"backfill: {len(symbols)} 只股票，"
            f"{len(trade_days)} 个交易日，{len(trade_batches)} 批"
        )

        stock_count: int = 0
        total_records: int = 0

        try:
            for s_idx, sym in enumerate(symbols):
                bs_code: str = self.engine._to_baostock_code(sym)
                sym_records: int = 0

                for batch in trade_batches:
                    batch_start: str = batch[0]
                    batch_end: str = batch[-1]

                    try:
                        rs = bs.query_history_k_data_plus(
                            bs_code,
                            "date,open,high,low,close,volume,amount,turn,pctChg,peTTM,pbMRQ,psTTM,pcfNcfTTM",
                            start_date=batch_start,
                            end_date=batch_end,
                            frequency="d",
                            adjustflag="3",
                        )
                        if rs.error_code != "0":
                            continue
                        chunk: pd.DataFrame = self._bs_get_data(rs)
                        if chunk.empty:
                            continue

                        chunk["symbol"] = sym
                        chunk.rename(columns={"turn": "turnover"}, inplace=True)
                        n: int = self._write_to_db(chunk)
                        sym_records += n
                    except Exception:
                        continue

                if sym_records > 0:
                    stock_count += 1
                    total_records += sym_records

                # 每 10 只股票打一次进度日志（历史回填较慢）
                if (s_idx + 1) % 10 == 0:
                    elapsed: float = time.time() - t0
                    logger.info(
                        f"backfill 进度: {s_idx + 1}/{len(symbols)} 只，"
                        f"已写入 {total_records} 条（{elapsed:.0f}s）"
                    )

                # 期间保持连接活跃
                time.sleep(0.1)

            duration: float = time.time() - t0
            result: dict = {
                "status": "ok",
                "stock_count": stock_count,
                "is_trade_day": True,
                "api_status": "ok",
                "coverage": 1.0,
                "backfilled": len(trade_days),
                "error": "",
            }
            self._log_sync(result, duration)

            logger.info(
                f"backfill 完成: {stock_count}/{len(symbols)} 只，"
                f"共 {total_records} 条，耗时 {duration:.0f}s"
            )
            return {
                "status": "ok",
                "stock_count": stock_count,
                "total_records": total_records,
                "duration_seconds": duration,
                "error": "",
            }
        except Exception as e:
            logger.error(f"backfill 异常: {e}")
            return {
                "status": "error",
                "stock_count": stock_count,
                "total_records": total_records,
                "duration_seconds": time.time() - t0,
                "error": str(e),
            }

    # ── 指数日线同步 ──

    # 6 大指数 baostock 代码映射
    INDEX_CODES: dict[str, str] = {
        "sh.000001": "上证指数",
        "sh.000016": "上证50",
        "sh.000300": "沪深300",
        "sh.000905": "中证500",
        "sz.399001": "深证成指",
        "sz.399106": "深证综指",
    }

    def _write_index_to_db(self, df: pd.DataFrame) -> int:
        """将指数 DataFrame 写入 index_daily 表。"""
        if df.empty:
            return 0

        for col in ["open", "high", "low", "close", "volume", "amount", "pctChg"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=["close"])

        if df.empty:
            return 0

        count: int = len(df)
        records = df.to_dict("records")
        with sqlite3.connect(self.db_path) as conn:
            conn.executemany(
                """INSERT OR REPLACE INTO index_daily
                   (symbol, date, open, high, low, close, volume, amount, pctChg)
                   VALUES (:symbol, :date, :open, :high, :low, :close, :volume, :amount, :pctChg)""",
                records,
            )
            conn.commit()
        logger.info(f"_write_index_to_db: 写入 {count} 条指数记录")
        return count

    def _fill_valuation_gaps(self, days: int = 5) -> dict:
        """回填估值字段（baostock 主力历史段，同花顺快照补新增/缺口）。

        2026-08-03 优化（估值失真事故后，全量修复见 scripts/backfill_valuation_full.py）:
          1. Phase 3a baostock 优先（返回当日真实历史估值，亏损股为负值）
          2. 缺失判定含 =0（0 视为缺失；负值是亏损股真实语义，不补）
          3. baostock 按股票一次拉全区间批量更新（原逐条查询，提速 ~1500 倍）
        2026-08-20 改为: Phase 3b 用同花顺估值快照替换原 TDX 后备——只补缺失字段
          （含 psTTM/pcfNcfTTM、亏损股负值保留），不覆盖 baostock 已填真值。
        """
        today_str: str = date.today().strftime("%Y-%m-%d")
        start_date: str = (date.today() - timedelta(days=days)).strftime("%Y-%m-%d")

        self._open_db()
        null_rows = self._db_conn.execute(
            "SELECT symbol, date, close FROM stock_daily "
            "WHERE date >= ? AND date <= ? "
            "AND (peTTM IS NULL OR peTTM = 0 OR pbMRQ IS NULL OR pbMRQ = 0 "
            "     OR psTTM IS NULL OR psTTM = 0 OR pcfNcfTTM IS NULL OR pcfNcfTTM = 0) "
            "ORDER BY symbol, date",
            (start_date, today_str)
        ).fetchall()

        if not null_rows:
            logger.info("_fill_valuation_gaps: 无缺失字段")
            self._close_db()
            return {"status": "ok", "filled": 0}

        t0 = time.time()
        logger.info(f"_fill_valuation_gaps: 发现 {len(null_rows)} 条缺失记录")

        # ── Phase 3a: baostock 估值回填（主力，真实历史值）──
        bs_filled = 0
        bs_available = False
        try:
            import baostock as bs
            if self._bs_login():
                bs_available = True
                logger.info("_fill_valuation_gaps: baostock 可用，开始回填")

                # 按股票分组：每股一次拉全区间（原逐条查询，提速 ~1500 倍）
                by_symbol: dict[str, list] = {}
                for sym, dt, price in null_rows:
                    by_symbol.setdefault(sym, []).append(dt)

                requests_since_login = 0
                for i, (sym, dates) in enumerate(by_symbol.items()):
                    # baostock 连接上限管理（同 sync_daily 模式，1200 次请求重新登录）
                    if requests_since_login >= 1200 and i > 0:
                        self._bs_logout()
                        if not self._bs_login():
                            raise RuntimeError("baostock 重新登录失败")
                        requests_since_login = 0
                    try:
                        bs_code = self.engine._to_baostock_code(sym)
                        rs = bs.query_history_k_data_plus(
                            bs_code,
                            "date,peTTM,pbMRQ,psTTM,pcfNcfTTM",
                            start_date=dates[0], end_date=dates[-1],
                            frequency="d", adjustflag="3",
                        )
                        requests_since_login += 1
                        if rs.error_code == "0":
                            data = self._bs_get_data(rs)
                            if data is not None and not data.empty:
                                # 批量更新该股缺失窗口内的行；空字符串 → None（仍缺失，下轮再补）
                                update_rows = []
                                for _, row in data.iterrows():
                                    dt = str(row.get("date"))
                                    vals = []
                                    for f in ("peTTM", "pbMRQ", "psTTM", "pcfNcfTTM"):
                                        v = row.get(f)
                                        s = str(v).strip() if v is not None else ""
                                        vals.append(float(s) if s and s.lower() != "nan" else None)
                                    update_rows.append((*vals, sym, dt))
                                if update_rows:
                                    self._db_conn.executemany(
                                        "UPDATE stock_daily SET peTTM=?, pbMRQ=?, psTTM=?, pcfNcfTTM=? "
                                        "WHERE symbol=? AND date=?",
                                        update_rows,
                                    )
                                    bs_filled += len(update_rows)
                    except Exception:
                        pass  # 单只失败跳过，其余继续（断点式容忍）
                self._db_conn.commit()
                self._bs_logout()
                elapsed = time.time() - t0
                logger.info(
                    f"_fill_valuation_gaps baostock: 完成 {bs_filled} 条, "
                    f"耗时 {elapsed:.0f}s"
                )
            else:
                # 2026-08-20: baostock 失败不再"切 TDX"，Phase 3b 同花顺仍会运行补缺口
                logger.warning("_fill_valuation_gaps: baostock 登录失败（Phase 3a 贡献 0，同花顺 Phase 3b 继续）")
        except Exception as e:
            logger.warning(f"_fill_valuation_gaps: baostock 异常({e})（Phase 3a 贡献 0，同花顺 Phase 3b 继续）")

        # ── Phase 3b: 同花顺估值快照（新增日 + ps/pcf 缺口；负值保留）──
        # 2026-08-20: 以同花顺替换 TDX/mootdx 后备。优势（实测，见 HithinkValuationSource）：
        #   口径对齐 baostock、亏损股负值保留、补 psTTM/pcfNcfTTM（baostock 常为 0）、
        #   100只/请求 ≈52请求/全市场，无限流。限制：仅当前快照，不补历史段（baostock 负责）。
        # 注意：不覆盖 baostock 历史已填真值——null_rows 仅含缺失/0 行，此处只填这些行。
        hithink_filled = 0
        try:
            hk = HithinkValuationSource()
            if hk.available():
                symbols = sorted(set(row[0] for row in null_rows))
                cache = hk.batch_valuation(symbols)
                if cache:
                    logger.info(
                        f"_fill_valuation_gaps: 同花顺快照 {len(cache)}/{len(symbols)} 只 "
                        f"(耗时 {time.time()-t0:.0f}s)"
                    )
                    # 先批量读出缺失行当前值，避免逐行 SELECT（分块规避 SQLite 变量上限）
                    curs = self._db_conn.cursor()
                    cur_map: dict[tuple, tuple] = {}
                    if null_rows:
                        for i in range(0, len(null_rows), 300):
                            chunk = null_rows[i:i + 300]
                            ph = ",".join(["(?,?)"] * len(chunk))
                            q = (f"SELECT symbol, date, peTTM, pbMRQ, psTTM, pcfNcfTTM "
                                 f"FROM stock_daily WHERE (symbol, date) IN ({ph})")
                            for r in curs.execute(q, [x for row in chunk for x in (row[0], row[1])]):
                                cur_map[(r[0], r[1])] = (r[2], r[3], r[4], r[5])

                    updates = []
                    for sym, dt, price in null_rows:
                        v = cache.get(sym)
                        if not v:
                            continue
                        cur = cur_map.get((sym, dt))
                        if not cur:
                            continue
                        cur_pe, cur_pb, cur_ps, cur_pcf = cur
                        # 只为当前仍缺失(=NULL/0)的字段填快照值；已有值(含 baostock 已填)的字段不动
                        new_pe = v["peTTM"] if (cur_pe is None or cur_pe == 0) else cur_pe
                        new_pb = v["pbMRQ"] if (cur_pb is None or cur_pb == 0) else cur_pb
                        new_ps = v["psTTM"] if (cur_ps is None or cur_ps == 0) else cur_ps
                        new_pcf = v["pcfNcfTTM"] if (cur_pcf is None or cur_pcf == 0) else cur_pcf
                        if (new_pe, new_pb, new_ps, new_pcf) == (cur_pe, cur_pb, cur_ps, cur_pcf):
                            continue  # 该行已无缺口（baostock 已填），同花顺不重写
                        updates.append((new_pe, new_pb, new_ps, new_pcf, sym, dt))
                    if updates:
                        self._db_conn.executemany(
                            "UPDATE stock_daily SET peTTM=?, pbMRQ=?, psTTM=?, pcfNcfTTM=? "
                            "WHERE symbol=? AND date=?",
                            updates,
                        )
                    self._db_conn.commit()
                    hithink_filled = len(updates)
                    logger.info(
                        f"_fill_valuation_gaps 同花顺: 完成 {hithink_filled} 条, "
                        f"耗时 {time.time()-t0:.0f}s"
                    )
                else:
                    logger.warning("_fill_valuation_gaps: 同花顺批量估值返回空，估值保持原值")
            else:
                logger.info("_fill_valuation_gaps: 未配置 HITHINK_FINANCE_API_KEY，跳过同花顺 Phase 3b")
        except Exception as e:
            logger.warning(f"_fill_valuation_gaps: 同花顺后备异常: {e}")

        self._close_db()
        total_filled = bs_filled + hithink_filled
        total_null = len(null_rows)
        total_failed = total_null - total_filled if total_null > total_filled else 0
        logger.info(
            f"_fill_valuation_gaps: 总计 {total_filled} 条 "
            f"(baostock={bs_filled}, 同花顺={hithink_filled}), "
            f"失败={total_failed}"
        )
        return {"status": "ok", "filled": total_filled, "failed": total_failed,
                "baostock_filled": bs_filled, "hithink_filled": hithink_filled}

    def sync_index_daily(self, force: bool = False) -> dict:
        """同步 6 大指数日线数据到 index_daily 表。

        指数包括：上证指数、上证50、沪深300、中证500、深证成指、深证综指。
        数据与 stock_daily 表完全隔离，存储在 index_daily 表中。

        Args:
            force: 是否强制拉取（忽略交易日判断）。

        Returns:
            {"status": "ok"/"skipped"/"error", "index_count": int, "error": ""}
        """
        if not force and not self.is_trade_day():
            logger.info("sync_index_daily: 非交易日，跳过")
            return {"status": "skipped", "index_count": 0, "error": ""}

        # 2026-08-18: 指数改用 mootdx（通达信）拉取，替代 baostock（用户确认）
        from mootdx.quotes import Quotes
        _mootdx = Quotes.factory(market='std', server=('180.153.18.170', 7709), timeout=10)

        today_str: str = date.today().strftime("%Y-%m-%d")
        index_count: int = 0

        try:
            for bs_code, name in self.INDEX_CODES.items():
                # 从本地获取最新日期
                last_date: str | None = None
                with sqlite3.connect(self.db_path) as conn:
                    row = conn.execute(
                        "SELECT MAX(date) FROM index_daily WHERE symbol = ?",
                        (bs_code,),
                    ).fetchone()
                    if row and row[0]:
                        last_date = row[0]

                start_date: str = last_date or self.start_date
                if last_date:
                    dt = datetime.strptime(last_date, "%Y-%m-%d")
                    start_date = (dt + timedelta(days=1)).strftime("%Y-%m-%d")

                if start_date > today_str:
                    continue

                data = None

                # 尝试 mootdx（优先，替代 baostock）
                source_used: str = ""
                try:
                    mtdx_code: str = bs_code.split(".")[1]  # sh.000001 -> 000001
                    mdf = _mootdx.index(symbol=mtdx_code, frequency=9, offset=30)
                    if mdf is not None and not mdf.empty:
                        out = pd.DataFrame({
                            "date": mdf["datetime"].astype(str).str[:10],
                            "open": mdf["open"], "high": mdf["high"],
                            "low": mdf["low"], "close": mdf["close"],
                            "volume": mdf["volume"], "amount": mdf["amount"],
                        })
                        out["pctChg"] = out["close"].pct_change().fillna(0.0)
                        out = out[out["date"].between(start_date, today_str)].copy()
                        if not out.empty:
                            data = out
                            source_used = "mootdx"
                except Exception as e:
                    logger.debug(f"sync_index_daily {name}: mootdx 异常 {e}")

                # baostock 不可用 → Tencent 降级
                if data is None:
                    logger.info(f"sync_index_daily {name}: baostock 不可用，切换 Tencent")
                    try:
                        tc_code = TencentSource.to_baostock_code(bs_code)
                        tc = TencentSource(request_interval=0.15)
                        tc_df = tc.get_daily(tc_code, 30)
                        if tc_df is not None and not tc_df.empty:
                            tc_df["date"] = tc_df["date"].astype(str)
                            mask = tc_df["date"].between(start_date, today_str)
                            idx_val = tc_df[mask].copy()
                            if not idx_val.empty:
                                for col in ["open", "high", "low", "close", "volume", "amount", "pctChg"]:
                                    if col not in idx_val.columns:
                                        idx_val[col] = 0.0
                                idx_val["symbol"] = bs_code
                                data = idx_val
                                source_used = "tencent"
                                logger.info(f"sync_index_daily {name}: Tencent 补 {len(data)} 条")
                    except Exception as tc_e:
                        logger.debug(f"sync_index_daily {name}: Tencent also failed {tc_e}")

                if data is None:
                    logger.warning(f"sync_index_daily {name}: 双数据源均失败，跳过")
                    continue

                data["symbol"] = bs_code
                n: int = self._write_index_to_db(data)
                if n > 0:
                    index_count += 1
                    logger.info(f"sync_index_daily: {name} 写入 {n} 条 [来源:{source_used}]")

                time.sleep(0.15)

            logger.info(f"sync_index_daily 完成: {index_count}/6 个指数")
            return {"status": "ok", "index_count": index_count, "error": ""}
        except Exception as e:
            import traceback
            logger.error(f"sync_index_daily 异常: {e}\n{traceback.format_exc()}")
            return {"status": "error", "index_count": index_count, "error": str(e)}

    # ── OHLCV 历史缺失补填 ──

    def _fill_ohlcv_gaps(self, days: int = 5) -> int:
        """用 Tencent 补填近 N 个交易日的 OHLCV 数据缺口。

        INSERT OR IGNORE 不覆盖已有 baostock 数据（含估值字段），
        确保技术指标计算所需的连续 K 线。

        Args:
            days: 检查最近多少个交易日（默认 5）。

        Returns:
            补填的记录总数。
        """
        report: dict = self.check_missing(days)
        if report.get("status") == "error":
            return 0

        missing: dict[str, list[str]] = report.get("missing_by_symbol", {})
        if not missing:
            logger.info("_fill_ohlcv_gaps: 数据完整，无需补填")
            return 0

        # 按缺失数量降序排列，最多处理 200 只（否则耗时过长）
        ranked = sorted(missing.items(), key=lambda kv: len(kv[1]), reverse=True)[:200]
        logger.info(
            f"_fill_ohlcv_gaps: {len(missing)} 只股票有缺失，本次补填前 {len(ranked)} 只"
        )

        import sqlite3
        import time as _time_module
        total_filled = 0
        t0 = _time_module.time()
        _last_progress = 0.0
        MAX_DURATION = 1800  # 30 分钟超时保护，防止卡死管线

        for sym, missing_dates in ranked:
            # ── 超时检查 ──
            elapsed = _time_module.time() - t0
            if elapsed > MAX_DURATION:
                logger.warning(
                    f"_fill_ohlcv_gaps: 已运行 {elapsed:.0f}s，超过 {MAX_DURATION}s 限制，"
                    f"提前终止（已处理 {total_filled} 条）"
                )
                break

            if not missing_dates:
                continue
            try:
                bs_code = self.engine._to_baostock_code(sym)
                tc_code = TencentSource.to_baostock_code(bs_code)
                tc_df = None

                # 先试 Tencent（含内部 Sina fallback）
                tc = TencentSource()
                tc_df = tc.get_daily(tc_code, days + 2)

                # Tencent 不可用时，试用独立 SinaSource（更稳定的连接）
                if tc_df is None or tc_df.empty:
                    try:
                        sina = SinaSource()
                        sina_df = sina.get_daily(tc_code, days + 2)
                        if sina_df is not None and not sina_df.empty:
                            tc_df = sina_df
                            logger.debug(f"_fill_ohlcv_gaps {sym}: 通过 SinaSource 补填")
                    except Exception:
                        pass

                if tc_df is None or tc_df.empty:
                    continue
                tc_df = tc_df.copy()
                tc_df["symbol"] = sym
                # 2026-09-19：原先写死 amount=0.0（0106 事故同类脏值，见 CLAUDE.md「amount 单位铁律」）——
                # 补缺路径同样要给出可信值：用 close×volume（本库约定单位=元）。
                if {"close", "volume"}.issubset(tc_df.columns):
                    tc_df["amount"] = (
                        pd.to_numeric(tc_df["close"], errors="coerce")
                        * pd.to_numeric(tc_df["volume"], errors="coerce")
                    )
                else:
                    tc_df["amount"] = float("nan")
                # 计算 pctChg（自算=实际前收口径，补缺路径可接受；主路径用腾讯快照标准昨收）
                # 首行无前收 → NaN 落库 NULL，不填 0 造假数据
                if "close" in tc_df.columns and len(tc_df) >= 2:
                    tc_df["pctChg"] = tc_df["close"].pct_change() * 100
                    tc_df["pctChg"] = tc_df["pctChg"].round(2)
                else:
                    tc_df["pctChg"] = float("nan")
                # 2026-09-19：不再写 turnover = 0.0（写 0 = 假装"真实换手率为 0"，
                # 022 侧换手类因子整块失效就是这类脏值造成的）。留 NULL，由消费端自行补算。
                tc_df["turnover"] = float("nan")
                tc_df["peTTM"] = None
                tc_df["pbMRQ"] = None
                tc_df["psTTM"] = None
                tc_df["pcfNcfTTM"] = None

                # 用 INSERT OR IGNORE 写缺失日期，不覆盖已有 baostock 数据
                cols = ["symbol", "date", "open", "high", "low", "close",
                        "volume", "amount", "pctChg", "turnover",
                        "peTTM", "pbMRQ", "psTTM", "pcfNcfTTM"]
                records = tc_df[cols].to_dict("records")
                with sqlite3.connect(self.db_path) as conn:
                    for rec in records:
                        if rec["date"] in missing_dates:
                            conn.execute(
                                """INSERT OR IGNORE INTO stock_daily
                                   (symbol, date, open, high, low, close, volume, amount,
                                    pctChg, turnover, peTTM, pbMRQ, psTTM, pcfNcfTTM)
                                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                                tuple(rec[c] for c in cols)
                            )
                            total_filled += 1
                    conn.commit()
            except Exception as e:
                logger.debug(f"_fill_ohlcv_gaps {sym}: {e}")
                continue

            # ── 每 30 秒进度日志（修复：原代码无任何中间日志）──
            now = _time_module.time()
            if now - _last_progress >= 30:
                _last_progress = now
                pct = (total_filled / (len(missing_dates) or 1)) * 100 if missing_dates else 0
                logger.info(
                    f"_fill_ohlcv_gaps 进度: {total_filled} 条已补填 "
                    f"({now - t0:.0f}s, 超时限制 {MAX_DURATION}s)"
                )

        logger.info(
            f"_fill_ohlcv_gaps: 完成，补填 {total_filled} 条记录"
            f"（耗时 {_time_module.time() - t0:.0f}s）"
        )
        return total_filled

    # ── 退市数据归档 ──

    def _archive_delisted_stocks(self) -> int:
        """将 stock_list 中已退市股票的数据从 stock_daily 移至 stock_daily_archive。

        退市股仍保留在 stock_list（标记 delisted_date），但其行情数据从主表中清理，
        确保 get_local_symbols()、策略计算和推送统计不再包含退市股。

        Returns:
            归档的股票数量。
        """
        import sqlite3

        try:
            with sqlite3.connect(self.db_path) as conn:
                # 查出 stock_list 中已退市、且 stock_daily 中仍有数据的股票
                rows = conn.execute(
                    "SELECT sl.symbol, sl.delisted_date FROM stock_list sl "
                    "WHERE sl.delisted_date IS NOT NULL "
                    "AND EXISTS (SELECT 1 FROM stock_daily sd WHERE sd.symbol = sl.symbol)"
                ).fetchall()

                if not rows:
                    return 0

                delisted_pairs = [(sym, dd) for sym, dd in rows]
                logger.info(
                    f"_archive_delisted_stocks: 发现 {len(delisted_pairs)} 只退市股票需归档: "
                    + ", ".join(sym for sym, _ in delisted_pairs[:10])
                    + ("..." if len(delisted_pairs) > 10 else "")
                )

                archived_count = 0
                for sym, delisted_date in delisted_pairs:
                    # 查出该股票在 stock_daily 中的记录数
                    cnt_row = conn.execute(
                        "SELECT COUNT(*) FROM stock_daily WHERE symbol = ?", (sym,)
                    ).fetchone()
                    record_count = cnt_row[0] if cnt_row else 0
                    if record_count == 0:
                        continue

                    # 迁移到归档表
                    conn.execute(
                        """INSERT OR IGNORE INTO stock_daily_archive
                           (symbol, date, open, high, low, close, volume, turnover,
                            amount, pctChg, peTTM, pbMRQ, psTTM, pcfNcfTTM, delisted_at)
                           SELECT symbol, date, open, high, low, close, volume, turnover,
                                  amount, pctChg, peTTM, pbMRQ, psTTM, pcfNcfTTM, ?
                           FROM stock_daily WHERE symbol = ?""",
                        (delisted_date, sym),
                    )
                    # 从主表删除
                    conn.execute("DELETE FROM stock_daily WHERE symbol = ?", (sym,))
                    archived_count += 1
                    logger.debug(
                        f"_archive_delisted_stocks: {sym} 已归档 "
                        f"({record_count} 条记录, delisted_at={delisted_date})"
                    )

                conn.commit()
                logger.info(
                    f"_archive_delisted_stocks: 完成，已归档 {archived_count} 只退市股票"
                )
                return archived_count

        except Exception as e:
            logger.error(f"_archive_delisted_stocks 异常: {e}")
            return 0

    # ── 完整同步管线 ──

    def run_full(self) -> dict:
        """完整同步管线。

        管线阶段：
        Phase 1:  sync_stock_list() — 同步股票列表，检测上市/退市
        Phase 1b: _archive_delisted_stocks() — 退市数据归档
        Phase 2:  sync_daily(force=False) — 增量日线同步（Tencent 主力，baostock 后备）
        Phase 2b: _fill_ohlcv_gaps(days=5) — OHLCV 历史缺失补填（Tencent）
        Phase 3:  _fill_valuation_gaps(days=5) — baostock 估值字段补充（可跳过）
        Phase 4:  sync_index_daily() — 6 大指数日线同步

        策略运行依赖的数据条件由 Phase 2+2b 满足（OHLCV+成交量+成交额+pctChg），
        Phase 2b 之后即可运行策略选股，Phase 3 为可选补充（暂未用到估值字段）。
        已运行超过 2h 则跳过 Phase 3，确保管线不阻塞。

        Returns:
            dict:
                - status (str): "ok" | "error"
                - phases (dict): 各阶段结果
                - error (str): 错误信息
        """
        t0: float = time.time()
        phases: dict[str, dict] = {}

        # Phase 1: 股票列表同步
        logger.info("run_full Phase 1: 股票列表同步")
        r1: dict = self.sync_stock_list()
        phases["stock_list"] = r1
        if r1.get("status") == "error":
            logger.error("run_full Phase 1 失败，终止管线")
            self._log_sync(
                {
                    "status": "error",
                    "error": "Phase 1 stock_list 失败",
                    "is_trade_day": True,
                    "stock_count": 0,
                    "api_status": r1.get("status", ""),
                    "coverage": 0.0,
                },
                time.time() - t0,
            )
            return {
                "status": "error",
                "phases": phases,
                "error": "Phase 1 stock_list 失败",
            }

        # Phase 1b: 退市数据归档（Phase 1 成功后清理退市股行情数据）
        archived = self._archive_delisted_stocks()
        if archived > 0:
            logger.info(f"Phase 1b 归档完成: {archived} 只退市股票已移入 stock_daily_archive")

        # Phase 2: 增量日线同步
        logger.info("run_full Phase 2: 增量日线同步")
        r2: dict = self.sync_daily(force=False)
        phases["daily_sync"] = r2
        if r2.get("status") == "error":
            logger.error("run_full Phase 2 失败，终止管线")
            self._log_sync(
                {
                    "status": "error",
                    "error": "Phase 2 sync_daily 失败",
                    "is_trade_day": r2.get("is_trade_day", True),
                    "stock_count": r2.get("stock_count", 0),
                    "api_status": "error",
                    "coverage": 0.0,
                },
                time.time() - t0,
            )
            return {
                "status": "error",
                "phases": phases,
                "error": "Phase 2 sync_daily 失败",
            }

        # Phase 2b: OHLCV 历史缺失补填（Tencent，确保技术指标所需 K 线完整）
        # 只检查最近 5 个交易日，用 Tencent 的 INSERT OR IGNORE 不覆盖已有 baostock 数据
        logger.info("run_full Phase 2b: OHLCV 缺失补填（Tencent）")
        self._fill_ohlcv_gaps(days=5)

        # Phase 2c: 价格跳变自检（2026-09-25 新增）
        # 抓"整行价格错乱"——这类事故行内自洽，check_missing 的 coverage 检查发现不了
        # （历史上 2024-01-02 / 2026-06-09 / 07-06 / 07-07 共约 5,200 行，
        #   均为 status=ok + coverage=1.0 静默入库，直到归因分析才被发现）。
        # 仅告警不阻断：阈值 30 已远离正常极端行情（每日 ≤14 行），误报概率极低；
        # 但生产连续性优先，是否阻断交由人工判断。
        logger.info("run_full Phase 2c: 价格跳变自检")
        try:
            r2c: dict = self.check_price_jumps(days=5)
        except Exception as e:
            logger.warning(f"Phase 2c 价格跳变自检异常（不影响同步）: {e}")
            r2c = {"status": "error", "error": str(e)}
        phases["price_jump_check"] = r2c

        # Phase 3: baostock 估值字段补充（peTTM/pbMRQ/psTTM/pcfNcfTTM）
        # 策略暂未用到估值字段，baostock 能拉就拉，不能拉跳过
        elapsed_before_baostock_fill = time.time() - t0
        # 2026-08-19: 默认跳过 baostock 估值回填（baostock 慢/限流频繁，行情不变，选股不用估值字段）。
        # DO_ESTIMATION=1 才回填（估值仅在有需要时手动补，避免每天被 baostock 拖死管线）。
        if os.environ.get("DO_ESTIMATION", "0") != "1" or elapsed_before_baostock_fill > 7200:
            logger.warning(
                f"run_full: 默认跳过 Phase 3 baostock 估值补充（DO_ESTIMATION=1 才回填；已运行 {elapsed_before_baostock_fill:.0f}s）"
            )
            r3 = {"status": "skipped", "filled": 0}
        else:
            logger.info("run_full Phase 3: baostock 估值字段补充")
            r3 = self._fill_valuation_gaps(days=5)
        phases["valuation_fill"] = r3

        # Phase 4: 指数日线同步
        logger.info("run_full Phase 5: 指数日线同步")
        r4: dict = self.sync_index_daily()
        phases["index_sync"] = r4

        # 汇总结果（Phase 2 已完成 → 数据已入库 → 整体为 ok）
        overall_status: str = "ok"
        error_msg: str = ""
        if r3.get("status") == "error":
            logger.warning(f"Phase 3 估值补充异常（不影响已有数据）: {r3.get('error')}")
        if r4.get("status") == "error":
            # 指数同步失败不视为整体失败
            logger.warning(f"Phase 4 指数同步失败（不影响选股）: {r4.get('error')}")

        duration: float = time.time() - t0
        self._log_sync(
            {
                "status": overall_status,
                "stock_count": r2.get("stock_count", 0),
                "is_trade_day": r2.get("is_trade_day", True),
                "api_status": "ok",
                "coverage": 1.0,
                "error": error_msg,
            },
            duration,
        )

        logger.info(
            f"run_full 完成: status={overall_status}, "
            f"phases={{stock_list: {r1.get('status')}, "
            f"daily: {r2.get('status')}, repair: {r3.get('status')}, "
            f"index: {r4.get('status')}}}"
        )
        return {
            "status": overall_status,
            "phases": phases,
            "error": error_msg,
        }

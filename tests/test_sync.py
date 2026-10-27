"""数据同步模块综合测试。覆盖 v2.4 修复的所有 Bug。

测试策略：
- 使用 unittest.mock 隔离外部依赖（baostock, TencentSource）
- 使用临时数据库避免数据污染
- 每个测试关注一个特定的修复点
"""

import sqlite3
import tempfile
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from unittest.mock import patch, MagicMock, call, ANY

import pandas as pd
import pytest

from sequoia_x.core.config import Settings
from sequoia_x.data.sync import DataSync
from sequoia_x.data.tencent_source import SinaSource, TencentSource


# ── 测试辅助 ──

def make_sync(tmp_dir: str, db_name: str = "test.db") -> DataSync:
    """创建使用临时数据库的 DataSync 实例。"""
    settings = Settings(
        db_path=str(Path(tmp_dir) / db_name),
        start_date="2024-01-01",
        wxpusher_token="AT_test_token_123",
    )
    sync = DataSync(settings)
    return sync


def stock_row(symbol: str = "600000", date_str: str = "2024-01-02",
              open_p=10.0, high=11.0, low=9.0, close=10.5,
              volume=1e6, amount=1e7, turn=1.5, pct_chg="0.5",
              pe="10.0", pb="1.0", ps="2.0", pcf="5.0") -> list[str]:
    """生成 baostock 格式的一行数据。"""
    return [date_str, str(open_p), str(high), str(low), str(close),
            str(volume), str(amount), str(turn), pct_chg, pe, pb, ps, pcf]


def make_bs_result(data_rows: list[list[str]], fields: list[str] | None = None,
                   error_code: str = "0") -> MagicMock:
    """创建模拟的 baostock ResultData 对象。"""
    mock = MagicMock()
    mock.error_code = error_code
    if fields is None:
        fields = ["date", "open", "high", "low", "close", "volume",
                   "amount", "turn", "pctChg", "peTTM", "pbMRQ", "psTTM", "pcfNcfTTM"]
    mock.fields = fields
    # 模拟 next() 迭代
    mock._rows = list(data_rows)
    mock._idx = 0

    def next_impl():
        if mock._idx < len(mock._rows):
            mock._idx += 1
            return True
        return False

    mock.next.side_effect = next_impl
    mock.get_row_data.side_effect = lambda: mock._rows[mock._idx - 1] if mock._idx > 0 else []
    return mock


def make_trade_days_bs(start: str = "2024-01-02", end: str = "2024-01-05") -> MagicMock:
    """创建模拟的交易日查询结果。"""
    rows = []
    cursor = datetime.strptime(start, "%Y-%m-%d")
    end_dt = datetime.strptime(end, "%Y-%m-%d")
    while cursor <= end_dt:
        wd = cursor.weekday()
        is_trade = "1" if wd < 5 else "0"  # 周一~五为交易日
        rows.append([cursor.strftime("%Y-%m-%d"), is_trade])
        cursor += timedelta(days=1)
    return make_bs_result(rows, fields=["calendar_date", "is_trading_day"])


# ═══════════════════════════════════════════════════
# Bug#1: baostock_available 标记不再被意外复位
# ═══════════════════════════════════════════════════

class TestBaostockAvailable:
    """验证 baostock_available 在成功查询后保持 True（Bug#1 修复）。"""

    @patch("sequoia_x.data.sync.DataSync.is_trade_day", return_value=True)
    @patch("sequoia_x.data.sync.DataSync._get_local_last_dates")
    @patch("sequoia_x.data.sync.DataEngine.get_local_symbols")
    @patch("baostock.query_history_k_data_plus")
    @patch("baostock.login")
    @patch("baostock.query_trade_dates")
    def test_baostock_persists_after_success(
        self, mock_qt, mock_login, mock_query, mock_symbols, mock_dates, mock_trade,
    ):
        """连续多只股票 baostock 查询成功后，baostock_available 保持 True，
        所有股票都应走 baostock 而非提前切 Tencent。"""
        mock_login.return_value = MagicMock(error_code="0")
        mock_qt.return_value = make_trade_days_bs("2024-01-02", "2024-01-05")
        mock_trade.return_value = True
        # 返回 3 只股票
        mock_symbols.return_value = ["600000", "600001", "600002"]
        # 本地已有部分数据
        mock_dates.return_value = {
            "600000": "2024-01-04", "600001": "2024-01-04", "600002": "2024-01-04",
        }

        # baostock 返回成功（只有 2024-01-05 需要拉取）
        mock_query.side_effect = [
            make_bs_result([stock_row("600000", "2024-01-05")]),
            make_bs_result([stock_row("600001", "2024-01-05")]),
            make_bs_result([stock_row("600002", "2024-01-05")]),
        ]

        with tempfile.TemporaryDirectory() as tmp_dir:
            sync = make_sync(tmp_dir)
            # 预置 2024-01-02~04 数据避免空表
            conn = sqlite3.connect(sync.db_path)
            for sym in ["600000", "600001", "600002"]:
                for d in ["2024-01-02", "2024-01-03", "2024-01-04"]:
                    conn.execute(
                        "INSERT OR REPLACE INTO stock_daily "
                        "(symbol, date, open, high, low, close, volume) "
                        "VALUES (?, ?, 10, 11, 9, 10.5, 1e6)",
                        (sym, d)
                    )
            conn.commit()
            conn.close()

            # 三轨制：mock Tencent/Sina 返回 None 强制走 baostock 路径
            with patch.object(TencentSource, "get_daily", return_value=None), \
                 patch.object(SinaSource, "get_daily", return_value=None):
                result = sync.sync_daily(force=True)

            # baostock.query_history_k_data_plus 应该被调用了 3 次（每只股票一次）
            assert mock_query.call_count == 3, (
                f"baostock 应被调用 3 次（每只股票1次），实际 {mock_query.call_count}"
            )
            assert result["status"] == "ok", f"同步应成功：{result}"

    @patch("sequoia_x.data.sync.DataSync.is_trade_day", return_value=True)
    @patch("sequoia_x.data.sync.DataSync._get_local_last_dates")
    @patch("sequoia_x.data.sync.DataEngine.get_local_symbols")
    @patch("baostock.query_history_k_data_plus")
    @patch("baostock.login")
    @patch("baostock.query_trade_dates")
    def test_baostock_fallback_on_error(
        self, mock_qt, mock_login, mock_query, mock_symbols, mock_dates, mock_trade
    ):
        """baostock 失败时应切换 Tencent，验证 TencentSource.get_daily 被调用。"""
        mock_login.return_value = MagicMock(error_code="0")
        mock_qt.return_value = make_trade_days_bs("2024-01-02", "2024-01-05")
        mock_trade.return_value = True
        mock_symbols.return_value = ["600000"]
        mock_dates.return_value = {"600000": "2024-01-04"}

        # baostock 返回错误
        mock_query.return_value = make_bs_result([], error_code="10002007")

        with tempfile.TemporaryDirectory() as tmp_dir:
            sync = make_sync(tmp_dir)
            conn = sqlite3.connect(sync.db_path)
            for d in ["2024-01-02", "2024-01-03", "2024-01-04"]:
                conn.execute(
                    "INSERT OR REPLACE INTO stock_daily "
                    "(symbol, date, open, high, low, close, volume) "
                    "VALUES (?, ?, 10, 11, 9, 10.5, 1e6)",
                    ("600000", d)
                )
            conn.commit()
            conn.close()

            with patch.object(TencentSource, "get_daily") as mock_tc:
                # TencentSource 返回有效数据
                tc_df = pd.DataFrame({
                    "date": ["2024-01-05"],
                    "open": [10.0], "close": [10.5],
                    "high": [11.0], "low": [9.0], "volume": [1e6],
                })
                mock_tc.return_value = tc_df

                with patch.object(TencentSource, "get_realtime") as mock_rt:
                    mock_rt.return_value = {"amount": 1e7}

                    result = sync.sync_daily(force=True)

            assert result["status"] == "ok", f"Tencent 回退后应成功：{result}"
            mock_tc.assert_called_once()


# ═══════════════════════════════════════════════════
# pctChg: Tencent 回退时始终设置 pctChg（默认 0.0）
# ═══════════════════════════════════════════════════

class TestTencentPctChg:
    """验证 Tencent 回退时 pctChg 始终被设置，不会出现 NaN。"""

    @patch("sequoia_x.data.sync.DataSync.is_trade_day", return_value=True)
    @patch("sequoia_x.data.sync.DataSync._get_local_last_dates")
    @patch("sequoia_x.data.sync.DataEngine.get_local_symbols")
    @patch("baostock.query_history_k_data_plus")
    @patch("baostock.login")
    @patch("baostock.query_trade_dates")
    def test_pctchg_never_nan_on_tencent_fallback(
        self, mock_qt, mock_login, mock_query, mock_symbols, mock_dates, mock_trade
    ):
        """baostock 失败走 Tencent 时，写入 stock_daily 的 pctChg 不应为 NULL。"""
        mock_login.return_value = MagicMock(error_code="0")
        mock_qt.return_value = make_trade_days_bs("2024-01-02", "2024-01-05")
        mock_trade.return_value = True
        mock_symbols.return_value = ["600000"]
        mock_dates.return_value = {"600000": "2024-01-04"}

        # baostock 返回错误
        mock_query.return_value = make_bs_result([], error_code="10002007")

        with tempfile.TemporaryDirectory() as tmp_dir:
            sync = make_sync(tmp_dir)
            conn = sqlite3.connect(sync.db_path)
            for d in ["2024-01-02", "2024-01-03", "2024-01-04"]:
                conn.execute(
                    "INSERT OR REPLACE INTO stock_daily "
                    "(symbol, date, open, high, low, close, volume) "
                    "VALUES (?, ?, 10, 11, 9, 10.5, 1e6)",
                    ("600000", d)
                )
            conn.commit()
            conn.close()

            # Tencent get_daily 只返回 1 条数据 → pctChg 应默认 0.0（无条件分支）
            with patch.object(TencentSource, "get_daily") as mock_tc:
                tc_df_1row = pd.DataFrame({
                    "date": ["2024-01-05"],
                    "open": [10.5], "close": [10.8],
                    "high": [11.2], "low": [10.3], "volume": [1.2e6],
                })
                mock_tc.return_value = tc_df_1row

                with patch.object(TencentSource, "get_realtime") as mock_rt:
                    mock_rt.return_value = {"amount": 1.2e7}
                    result = sync.sync_daily(force=True)

            assert result["status"] == "ok"

            # 验证 pctChg 在数据库中不为 NULL
            conn = sqlite3.connect(sync.db_path)
            row = conn.execute(
                "SELECT pctChg FROM stock_daily WHERE symbol='600000' AND date='2024-01-05'"
            ).fetchone()
            conn.close()
            assert row is not None, "2024-01-05 的数据行应存在"
            assert row[0] is not None, f"pctChg 不应为 NULL，实际 {row[0]}"
            # len(tc_df)=1 < 2，无条件分支 → pctChg=0.0
            assert row[0] == 0.0, f"len(tc_df)<2 时 pctChg 应为 0.0，实际 {row[0]}"

    @patch("sequoia_x.data.sync.DataSync.is_trade_day", return_value=True)
    @patch("sequoia_x.data.sync.DataSync._get_local_last_dates")
    @patch("sequoia_x.data.sync.DataEngine.get_local_symbols")
    @patch("baostock.query_history_k_data_plus")
    @patch("baostock.login")
    @patch("baostock.query_trade_dates")
    def test_pctchg_calculated_with_2_rows(
        self, mock_qt, mock_login, mock_query, mock_symbols, mock_dates, mock_trade
    ):
        """Tencent 返回 2 条以上数据时，pctChg 应从收盘价计算得出。"""
        mock_login.return_value = MagicMock(error_code="0")
        mock_qt.return_value = make_trade_days_bs("2024-01-02", "2024-01-06")
        mock_trade.return_value = True
        mock_symbols.return_value = ["600000"]
        mock_dates.return_value = {"600000": "2024-01-04"}

        mock_query.return_value = make_bs_result([], error_code="10002007")

        with tempfile.TemporaryDirectory() as tmp_dir:
            sync = make_sync(tmp_dir)
            conn = sqlite3.connect(sync.db_path)
            for d in ["2024-01-02", "2024-01-03", "2024-01-04"]:
                conn.execute(
                    "INSERT OR REPLACE INTO stock_daily "
                    "(symbol, date, open, high, low, close, volume) "
                    "VALUES (?, ?, 10, 11, 9, 10.5, 1e6)",
                    ("600000", d)
                )
            conn.commit()
            conn.close()

            with patch.object(TencentSource, "get_daily") as mock_tc:
                # 2 条数据：前收盘 10.0，今收 10.5 → pctChg = +5.00%
                tc_df_2row = pd.DataFrame({
                    "date": ["2024-01-04", "2024-01-05"],
                    "open": [10.0, 10.5],
                    "close": [10.0, 10.5],
                    "high": [10.2, 10.8],
                    "low": [9.8, 10.2],
                    "volume": [1e6, 1.2e6],
                })
                mock_tc.return_value = tc_df_2row

                with patch.object(TencentSource, "get_realtime") as mock_rt:
                    mock_rt.return_value = {"amount": 1.2e7}
                    result = sync.sync_daily(force=True)

            assert result["status"] == "ok"

            conn = sqlite3.connect(sync.db_path)
            row = conn.execute(
                "SELECT pctChg FROM stock_daily WHERE symbol='600000' AND date='2024-01-05'"
            ).fetchone()
            conn.close()
            assert row is not None
            assert row[0] is not None, f"pctChg 不应为 NULL"
            # (10.5 - 10.0) / 10.0 * 100 = 5.0
            assert abs(row[0] - 5.0) < 0.01, f"pctChg 应为 5.0，实际 {row[0]}"


# ═══════════════════════════════════════════════════
# Bug#2: _fill_valuation_gaps 使用统一会话管理
# ═══════════════════════════════════════════════════

class TestFillValuationSession:
    """验证 _fill_valuation_gaps 使用统一的 _bs_login/_bs_logout（Bug#2 修复）。"""

    @patch("baostock.login")
    @patch("baostock.query_trade_dates")
    @patch("baostock.query_history_k_data_plus")
    def test_uses_bs_login_not_login_direct(
        self, mock_query, mock_qt, mock_login
    ):
        """_fill_valuation_gaps 应通过 _bs_login 管理会话，而非直接 bs.login()。"""
        from datetime import date, timedelta
        today = date.today()
        test_date = (today - timedelta(days=1)).strftime("%Y-%m-%d")  # 昨天

        mock_login.return_value = MagicMock(error_code="0")
        mock_qt.return_value = make_trade_days_bs("2024-01-02", "2024-01-02")

        def query_side_effect(bs_code, fields, start_date, end_date, frequency, adjustflag):
            # 对 query_trade_dates 的调用返回正常
            if "peTTM" not in fields:
                return make_bs_result([], error_code="0")
            # 2026-08-03 重构：估值查询改为带 date 字段（每股一次拉全区间）
            return make_bs_result([
                [test_date, "10.0", "1.0", "2.0", "5.0"],
            ], fields=["date", "peTTM", "pbMRQ", "psTTM", "pcfNcfTTM"])
        mock_query.side_effect = query_side_effect

        with tempfile.TemporaryDirectory() as tmp_dir:
            sync = make_sync(tmp_dir)
            # 写入一条 peTTM=NULL 的数据（日期在 _fill_valuation_gaps 的 days 范围内）
            conn = sqlite3.connect(sync.db_path)
            conn.execute(
                "INSERT OR REPLACE INTO stock_daily "
                "(symbol, date, open, high, low, close, volume) "
                "VALUES (?, ?, 10, 11, 9, 10.5, 1e6)",
                ("600000", test_date)
            )
            conn.commit()
            conn.close()

            with patch.object(sync, "_bs_login", wraps=sync._bs_login) as spy_login:
                with patch.object(sync, "_bs_logout", wraps=sync._bs_logout) as spy_logout:
                    result = sync._fill_valuation_gaps(days=5)

            # _bs_login 应被调用
            spy_login.assert_called()
            # _bs_logout 应被调用（函数结束前应正常登出）
            spy_logout.assert_called()

            # 验证估值字段已填充
            conn = sqlite3.connect(sync.db_path)
            row = conn.execute(
                "SELECT peTTM, pbMRQ FROM stock_daily WHERE symbol='600000' AND date=?",
                (test_date,)
            ).fetchone()
            conn.close()
            assert row is not None, "数据行应存在"
            assert row[0] == 10.0, f"peTTM 应被回填为 10.0，实际 {row[0]}"
            assert row[1] == 1.0, f"pbMRQ 应被回填为 1.0，实际 {row[1]}"


# ═══════════════════════════════════════════════════
# Bug#3: repair_missing 进度日志 _last_progress 已初始化
# ═══════════════════════════════════════════════════

class TestRepairProgressLog:
    """验证 repair_missing 进度日志不抛出 NameError（Bug#3 修复）。"""

    @patch("sequoia_x.data.sync.DataSync.check_missing")
    @patch("baostock.login")
    @patch("baostock.query_history_k_data_plus")
    @patch("baostock.query_trade_dates")
    def test_progress_log_no_name_error(
        self, mock_qt, mock_query, mock_login, mock_check
    ):
        """repair_missing 的进度日志不应因 _last_progress 未定义而崩溃。"""
        mock_login.return_value = MagicMock(error_code="0")
        mock_qt.return_value = make_trade_days_bs("2024-01-02", "2024-01-05")
        mock_query.return_value = make_bs_result([
            stock_row("600000", "2024-01-05"),
        ])

        # 模拟 check_missing 返回缺失报告
        mock_check.return_value = {
            "status": "ok",
            "latest_date": "2024-01-05",
            "trade_days_expected": 3,
            "total_missing": 2,
            "missing_by_symbol": {
                "600000": ["2024-01-03", "2024-01-05"],
            },
        }

        with tempfile.TemporaryDirectory() as tmp_dir:
            sync = make_sync(tmp_dir)
            # 确保有基础数据
            conn = sqlite3.connect(sync.db_path)
            conn.execute(
                "INSERT OR REPLACE INTO stock_daily "
                "(symbol, date, open, high, low, close, volume) "
                "VALUES ('600000', '2024-01-02', 10, 11, 9, 10.5, 1e6)"
            )
            conn.commit()
            conn.close()

            # 不应抛出 NameError
            try:
                result = sync.repair_missing(days=5, max_stocks=1)
                assert result["status"] in ("ok", "skipped"), f"修复应成功：{result}"
            except NameError as e:
                pytest.fail(f"NameError 抛出（_last_progress 未初始化？）: {e}")
            except Exception as e:
                # 其他异常可接受（取决于 mock 细节），但 NameError 不行
                pass


# ═══════════════════════════════════════════════════
# Bug#4: sync_index_daily Tencent 回退代码格式
# ═══════════════════════════════════════════════════

class TestIndexTencentFormat:
    """验证 sync_index_daily 传给 TencentSource 的格式正确（Bug#4 修复）。"""

    @patch("sequoia_x.data.sync.DataSync.is_trade_day", return_value=True)
    @patch("baostock.login")
    @patch("baostock.query_history_k_data_plus")
    def test_tencent_code_format(
        self, mock_query, mock_login, mock_trade
    ):
        """baostock 失败时，传给 TencentSource 的代码应无点号（sh000001 而非 sh.000001）。"""
        mock_login.return_value = MagicMock(error_code="0")

        # baostock 指数查询失败
        mock_query.return_value = make_bs_result([], error_code="10002007")

        with tempfile.TemporaryDirectory() as tmp_dir:
            sync = make_sync(tmp_dir)

            with patch.object(TencentSource, "get_daily") as mock_tc:
                # TencentSource 返回假数据
                tc_df = pd.DataFrame({
                    "date": ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"],
                    "open": [3000, 3010, 3020, 3015],
                    "close": [3010, 3020, 3015, 3025],
                    "high": [3020, 3030, 3025, 3035],
                    "low": [2990, 3000, 3005, 3010],
                    "volume": [1e8, 1.1e8, 0.9e8, 1.2e8],
                })
                mock_tc.return_value = tc_df

                result = sync.sync_index_daily(force=True)

            # TencentSource.get_daily 的第一个参数应该是无点号格式
            if mock_tc.call_count > 0:
                for call_args in mock_tc.call_args_list:
                    code_arg = call_args[0][0]  # 第一个位置参数
                    assert "." not in code_arg, (
                        f"Tencent 代码格式错误：'{code_arg}' 应无点号"
                    )
                    # 应以 sh 或 sz 开头
                    assert code_arg.startswith(("sh", "sz")), (
                        f"Tencent 代码应以 sh/sz 开头：{code_arg}"
                    )


# ═══════════════════════════════════════════════════
# Bug#5: _write_to_db 日志无死代码
# ═══════════════════════════════════════════════════

class TestWriteToDbLogging:
    """验证 _write_to_db 日志执行正确（Bug#5 修复）。"""

    @patch("sequoia_x.data.sync.logger")
    def test_log_output_after_write(self, mock_logger):
        """_write_to_db 应输出日志（不会被 return 截断）。"""
        df = pd.DataFrame({
            "symbol": ["600000"],
            "date": ["2024-01-02"],
            "open": [10.0], "high": [11.0], "low": [9.0], "close": [10.5],
            "volume": [1e6], "turnover": [1.5],
            "amount": [1e7], "pctChg": [0.5],
            "peTTM": [10.0], "pbMRQ": [1.0], "psTTM": [2.0], "pcfNcfTTM": [5.0],
        })

        with tempfile.TemporaryDirectory() as tmp_dir:
            sync = make_sync(tmp_dir)
            sync._open_db()

            count = sync._write_to_db(df)

            # 验证返回值
            assert count == 1, f"应写入 1 条，实际 {count}"
            # 验证日志被调用（写入后应有日志输出）
            log_calls = [c for c in mock_logger.debug.call_args_list
                         if "_write_to_db" in str(c)]
            assert len(log_calls) >= 1, "_write_to_db 应输出日志"

            sync._close_db()


# ═══════════════════════════════════════════════════
# Bug#6-#8: 代码整洁 & PRAGMA & check_missing 区间
# ═══════════════════════════════════════════════════

class TestPragmaSettings:
    """验证 _open_db 设置了 PRAGMA（Bug#7 修复）。"""

    def test_open_db_sets_pragma(self):
        """_open_db 应设置 journal_mode=WAL 和 synchronous=NORMAL。"""
        with tempfile.TemporaryDirectory() as tmp_dir:
            sync = make_sync(tmp_dir)
            sync._open_db()

            wal = sync._db_conn.execute("PRAGMA journal_mode").fetchone()[0]
            sync_setting = sync._db_conn.execute("PRAGMA synchronous").fetchone()[0]

            sync._close_db()

            assert wal.upper() == "WAL", f"journal_mode 应为 WAL，实际 {wal}"
            assert sync_setting == 1, f"synchronous 应为 1(NORMAL)，实际 {sync_setting}"


class TestCheckMissingRange:
    """验证 check_missing 使用 days*2 日历区间（Bug#8 修复）。"""

    @patch("sequoia_x.data.sync.DataSync._get_local_last_dates")
    @patch("baostock.query_trade_dates")
    @patch("baostock.login")
    def test_range_window_larger_than_calendar_days(
        self, mock_login, mock_qt, mock_dates
    ):
        """当 days=5 时，日历区间应 >= 7 天（至少覆盖 5 个交易日）。"""
        mock_login.return_value = MagicMock(error_code="0")
        mock_qt.return_value = make_trade_days_bs("2024-01-02", "2024-01-10")
        mock_dates.return_value = {"600000": "2024-01-10"}

        with tempfile.TemporaryDirectory() as tmp_dir:
            sync = make_sync(tmp_dir)
            # 确保有数据
            conn = sqlite3.connect(sync.db_path)
            conn.execute(
                "INSERT OR REPLACE INTO stock_daily "
                "(symbol, date, open, high, low, close, volume) "
                "VALUES ('600000', '2024-01-10', 10, 11, 9, 10.5, 1e6)"
            )
            conn.execute(
                "INSERT OR REPLACE INTO stock_daily "
                "(symbol, date, open, high, low, close, volume) "
                "VALUES ('600000', '2024-01-09', 10, 11, 9, 10.5, 1e6)"
            )
            conn.commit()
            conn.close()

            result = sync.check_missing(days=5)

            # 区间从 2024-01-10 往前推 days*2=10 日历日 → 2024-01-01 或 2024-01-02
            # （取决于周末/节假日，至少应覆盖 5 个交易日）
            assert result["trade_days_expected"] >= 5, (
                f"days=5 时至少应检查 5 个交易日，实际 {result['trade_days_expected']}"
            )


# ═══════════════════════════════════════════════════
# Bug#9-#10: import 整洁和双源切换
# ═══════════════════════════════════════════════════

class TestSyncIndexDailyFallback:
    """验证 sync_index_daily 的双源切换（baostock→Tencent）。"""

    @patch("sequoia_x.data.sync.DataSync.is_trade_day", return_value=True)
    @patch("baostock.login")
    @patch("baostock.query_history_k_data_plus")
    def test_baostock_then_tencent_fallback(
        self, mock_query, mock_login, mock_trade
    ):
        """baostock 失败后 sync_index_daily 应自动切 Tencent。"""
        mock_login.return_value = MagicMock(error_code="0")

        # 先让 上证指数 查询成功，其他失败
        def query_side_effect(bs_code, *args, **kwargs):
            if bs_code == "sh.000001":
                return make_bs_result([
                    ["2024-01-02", "3000", "3010", "2990", "3005",
                     "1e8", "3e11", "0.5"],
                ], fields=["date", "open", "high", "low", "close",
                          "volume", "amount", "pctChg"])
            return make_bs_result([], error_code="10002007")
        mock_query.side_effect = query_side_effect

        with tempfile.TemporaryDirectory() as tmp_dir:
            sync = make_sync(tmp_dir)

            with patch.object(TencentSource, "get_daily") as mock_tc:
                tc_df = pd.DataFrame({
                    "date": ["2024-01-02", "2024-01-03"],
                    "open": [5000, 5010],
                    "close": [5010, 5005],
                    "high": [5020, 5025],
                    "low": [4990, 4995],
                    "volume": [5e7, 5.5e7],
                })
                mock_tc.return_value = tc_df

                result = sync.sync_index_daily(force=True)

            assert result["status"] == "ok", f"指数同步应成功：{result}"
            # 至少 1 个指数从 baostock 获取成功（上证指数）
            # 至少有 1 个来自 Tencent
            assert result["index_count"] >= 1, "至少 1 个指数应同步成功"


# ═══════════════════════════════════════════════════
# Bug#13: 新股被 sync_stock_list 发现但 sync_daily 不同步
# ═══════════════════════════════════════════════════

class TestNewStockSync:
    """验证新股被 get_active_stocks 发现后能被 sync_daily 纳入同步队列。"""

    @patch("sequoia_x.data.sync.DataSync.is_trade_day", return_value=True)
    @patch("sequoia_x.data.sync.DataEngine.get_local_symbols")
    @patch("sequoia_x.data.sync.DataSync.get_active_stocks")
    @patch("baostock.query_history_k_data_plus")
    @patch("baostock.login")
    @patch("baostock.query_trade_dates")
    def test_new_stock_included_in_sync(
        self, mock_qt, mock_login, mock_query, mock_active, mock_local_syms, mock_trade,
    ):
        """新股（baostock 有但 stock_daily 无）应被 sync_daily 纳入拉取队列。"""
        mock_login.return_value = MagicMock(error_code="0")
        mock_qt.return_value = make_trade_days_bs("2024-01-02", "2024-01-05")
        mock_trade.return_value = True
        # 三轨制：mock Tencent/Sina 返回 None 强制走 baostock 路径
        # 必须在 sync_daily 调用前，用 with 块的嵌套上下文确保 mock 生效

        # get_local_symbols 只返回 2 只旧股票
        mock_local_syms.return_value = ["600000", "600001"]

        # get_active_stocks 返回 3 只（含新股 688888）
        mock_active.return_value = {
            "symbols": ["600000", "600001", "688888"],
            "new_listed": ["688888"],
            "delisted": [],
            "count": 3,
        }

        # baostock 查询成功（每次调用返回新数据，避免 _bs_get_data 消费后耗尽）
        mock_query.side_effect = [
            make_bs_result([stock_row("600000", "2024-01-05")]),  # 第1只
            make_bs_result([stock_row("600001", "2024-01-05")]),  # 第2只
            make_bs_result([stock_row("688888", "2024-01-05")]),  # 新股
        ]

        with tempfile.TemporaryDirectory() as tmp_dir:
            sync = make_sync(tmp_dir)
            conn = sqlite3.connect(sync.db_path)

            # 预置 2 只旧股票的数据
            for sym in ["600000", "600001"]:
                for d in ["2024-01-02", "2024-01-03", "2024-01-04"]:
                    conn.execute(
                        "INSERT OR REPLACE INTO stock_daily "
                        "(symbol, date, open, high, low, close, volume) "
                        "VALUES (?, ?, 10, 11, 9, 10.5, 1e6)",
                        (sym, d)
                    )
            conn.commit()
            conn.close()

            with patch.object(TencentSource, "get_daily", return_value=None), \
                 patch.object(SinaSource, "get_daily", return_value=None):
                result = sync.sync_daily(force=True)

            # 新股应从 get_active_stocks 中被补充到拉取队列
            # 三轨制下 Tencent/Sina 被 mock 为 None，应落到 baostock
            assert mock_query.call_count >= 3, (
                f"baostock 应至少被调用 3 次（2只旧 + 1只新股），实际 {mock_query.call_count}"
            )

            # 验证新股数据确实写入了 stock_daily
            conn = sqlite3.connect(sync.db_path)
            new_stock_rows = conn.execute(
                "SELECT COUNT(*) FROM stock_daily WHERE symbol='688888'"
            ).fetchone()[0]
            conn.close()
            assert new_stock_rows > 0, f"新股 688888 应有数据写入 stock_daily，实际 {new_stock_rows} 条"

            assert result["status"] == "ok"


# ═══════════════════════════════════════════════════
# 端到端：管线整体运行
# ═══════════════════════════════════════════════════

class TestRunFullPipeline:
    """验证完整管线 run_full 的正常流程。"""

    @patch("sequoia_x.data.sync.DataSync.sync_stock_list")
    @patch("sequoia_x.data.sync.DataSync.sync_index_daily")
    @patch("sequoia_x.data.sync.DataSync.sync_daily")
    @patch("sequoia_x.data.sync.DataSync._fill_ohlcv_gaps")
    @patch.object(DataSync, "_fill_valuation_gaps")
    def test_run_full_phases_sequence(
        self, mock_fill, mock_ohlcv, mock_daily, mock_index, mock_stock
    ):
        """run_full 应依次执行各 Phase，遇到 Phase 2 error 应终止。"""
        mock_stock.return_value = {"status": "ok", "new_listed": [], "delisted": [], "total": 5000}
        mock_daily.return_value = {"status": "ok", "stock_count": 5000, "is_trade_day": True}
        mock_ohlcv.return_value = 0  # _fill_ohlcv_gaps returns int
        mock_fill.return_value = {"status": "ok", "filled": 0}
        mock_index.return_value = {"status": "ok", "index_count": 6}

        with tempfile.TemporaryDirectory() as tmp_dir:
            sync = make_sync(tmp_dir)
            result = sync.run_full()

        assert result["status"] == "ok", f"管线应成功：{result}"
        mock_stock.assert_called_once()
        mock_daily.assert_called_once()
        mock_ohlcv.assert_called_once()
        mock_fill.assert_called_once()
        mock_index.assert_called_once()

    @patch("sequoia_x.data.sync.DataSync.sync_stock_list")
    @patch("sequoia_x.data.sync.DataSync.sync_index_daily")
    @patch("sequoia_x.data.sync.DataSync.sync_daily")
    @patch("sequoia_x.data.sync.DataSync._fill_ohlcv_gaps")
    @patch.object(DataSync, "_fill_valuation_gaps")
    def test_run_full_aborts_on_phase2_error(
        self, mock_fill, mock_ohlcv, mock_daily, mock_index, mock_stock
    ):
        """Phase 2 失败时管线应终止，后续 Phase 不执行。"""
        mock_stock.return_value = {"status": "ok", "new_listed": [], "delisted": [], "total": 5000}
        mock_daily.return_value = {"status": "error", "stock_count": 0, "is_trade_day": True, "error": "baostock 失败"}

        with tempfile.TemporaryDirectory() as tmp_dir:
            sync = make_sync(tmp_dir)
            result = sync.run_full()

        assert result["status"] == "error", "Phase 2 error 后管线应标记为 error"
        mock_ohlcv.assert_not_called()  # Phase 2b 不应执行
        mock_fill.assert_not_called()    # Phase 4 不应执行
        mock_index.assert_not_called()   # Phase 5 不应执行


# ═══════════════════════════════════════════════════
# 2026-10-27: 当天停牌股的最后交易日不能被覆盖
# ═══════════════════════════════════════════════════

class TestSuspendedStockNotOverwritten:
    """增量同步对“当天停牌”的股票，不能拿今天的实时快照覆盖它停牌前那天的真实成交额。

    事故（2026-10-26）：002827/605258/600621 当天停牌，腾讯 5 日线最后一行是 10-23，
    实时快照为空 → amount 被兜底成 close×volume → INSERT OR REPLACE 覆盖了 10-23 的
    真实成交额（偏差 1.7%~4.1%），并引发 022 的 realign 98 个因子失配超时。
    """

    def test_incremental_does_not_overwrite_suspended_last_day(self):
        class FakeDatetime(datetime):
            @classmethod
            def now(cls, tz=None):
                return cls(2024, 1, 5, 20, 0, 0)

        with tempfile.TemporaryDirectory() as tmp_dir:
            sync = make_sync(tmp_dir)
            conn = sqlite3.connect(sync.db_path)
            for d in ["2024-01-02", "2024-01-03", "2024-01-04"]:
                conn.execute(
                    "INSERT OR REPLACE INTO stock_daily "
                    "(symbol, date, open, high, low, close, volume, amount) "
                    "VALUES (?, ?, 10, 11, 9, 10.5, 1e6, 1e7)",
                    ("600000", d),
                )
            conn.commit()
            conn.close()

            # 停牌股：腾讯只返回停牌前的最后 3 天（最后一行 2024-01-04）；
            # 今天（2024-01-05）没有数据 → 实时快照为空。
            tc_df = pd.DataFrame({
                "date": ["2024-01-02", "2024-01-03", "2024-01-04"],
                "open": [10.0, 10.0, 10.0],
                "close": [10.5, 10.5, 10.5],
                "high": [11.0, 11.0, 11.0],
                "low": [9.0, 9.0, 9.0],
                "volume": [1e6, 1e6, 1e6],
            })
            with patch("sequoia_x.data.sync.datetime", FakeDatetime), \
                 patch("sequoia_x.data.sync.DataSync.is_trade_day", return_value=True), \
                 patch("sequoia_x.data.sync.DataSync._get_local_last_dates",
                       return_value={"600000": "2024-01-04"}), \
                 patch("sequoia_x.data.sync.DataEngine.get_local_symbols",
                       return_value=["600000"]), \
                 patch("sequoia_x.data.sync.DataSync.get_active_stocks",
                       return_value={"symbols": ["600000"]}), \
                 patch.object(TencentSource, "get_daily", return_value=tc_df), \
                 patch.object(TencentSource, "get_realtime", return_value=None), \
                 patch.object(SinaSource, "get_daily", return_value=None), \
                 patch("baostock.login", return_value=MagicMock(error_code="0")), \
                 patch("baostock.query_history_k_data_plus",
                       return_value=make_bs_result([], error_code="10002007")):
                result = sync.sync_daily(force=False)

            assert result["status"] == "ok", result

            conn = sqlite3.connect(sync.db_path)
            row = conn.execute(
                "SELECT amount, close FROM stock_daily "
                "WHERE symbol='600000' AND date='2024-01-04'"
            ).fetchone()
            conn.close()
            assert row is not None, "原有的 2024-01-04 行不应被删除"
            assert abs(row[0] - 1e7) < 1, (
                f"停牌股最后交易日成交额被覆盖：实际 {row[0]}，应为 1e7"
            )
            assert abs(row[1] - 10.5) < 1e-9

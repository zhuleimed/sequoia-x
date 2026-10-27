#!/usr/bin/env python3
"""回填 2026-10-26 被覆盖的 3 只停牌股 2026-10-23 成交额（004 侧，一次性修复）。

背景（2026-10-27 定位）
----------------------
004 的 `sync_daily` 腾讯/Sina 分支取 `get_daily(code, 5).iloc[-1:]` 时**没有按 `start` 过滤**。
对当天停牌的股票，最后一行是它停牌前的最后一个交易日（2026-10-23）；而 `amount` 取自
**当天的实时快照**（停牌拿不到）→ `_write_to_db` 兜底成 `close × volume` → `INSERT OR REPLACE`
把 10-23 的真实成交额覆盖成了估算值。代码已在 `sequoia_x/data/sync.py` 修复（2026-10-27）；
本脚本只回填**已经被覆盖的 3 行**历史数据。

旧值来源
--------
022 的 `artifacts/market/amount_cache/*.parquet` 在 10-23 22:14 从 10-23 panel 导出。
这 3 只股票 10-26 停牌、不在新 panel 里，缓存**未被 10-26 的刷新覆盖**，因此保留了
10-23 的真实成交额（float32 存储，最大 ±16 元误差）。

004 腾讯源的 amount 在本期都是 10,000 元的整数倍，故按“最近的 10,000 元”还原：

| 股票   | 旧缓存（float32） | 还原值        | 被覆盖成（DB 里的 close×volume 精确值） |
|--------|------------------|---------------|------------------------------------------|
| 002827 | 650,600,000      | 650,600,000   | 677,187,927（51.80×13,073,126）          |
| 605258 | 523,089,984      | 523,090,000   | 535,153,908（41.19×12,992,326）          |
| 600621 | 1,231,180,032    | 1,231,180,000 | 1,252,638,515（14.90×84,069,699）        |

用法
----
默认 **dry-run**（只看不改）：
    /home/zhulei/anaconda3/envs/zhulei_py312/bin/python \
        scripts/repair_suspended_amount_20261027.py

确认无误后写库（默认先做整库备份）：
    ... scripts/repair_suspended_amount_20261027.py --apply
    ... scripts/repair_suspended_amount_20261027.py --apply --no-backup   # 跳过备份

安全阀
------
- 若某行当前 amount 不等于“被覆盖成”的已知估算值（±1 元），脚本会**拒绝写库**并打印原因
  —— 说明数据已被人改过，不要盲目覆盖。
- `--apply` 前默认用 `sqlite3.backup()` 做整库在线备份（约 1.8GB，几秒）。
- 单事务更新；每行 `rowcount` 必须为 1；前后值都写进 `logs/repair_...json`。
- 幂等：若已经是还原值 → 报“已还原”，跳过。
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / "data" / "sequoia_v2.db"

# (symbol, date, 还原值, 旧缓存 float32 值)
# 注意：DB 里“被覆盖成”的值不是 panel 的 float32 值，而是 close×volume 的 float64 精确值；
# 脚本用该行自己的 close×volume 自证（差 ≤1 元即认定是那次估算写入），不硬编码。
TARGETS: list[tuple[str, str, float, float]] = [
    ("002827", "2026-10-23", 650_600_000.0, 650_600_000.0),
    ("605258", "2026-10-23", 523_090_000.0, 523_089_984.0),
    ("600621", "2026-10-23", 1_231_180_000.0, 1_231_180_032.0),
]


def _fetch(conn: sqlite3.Connection, symbol: str, date: str) -> dict | None:
    conn.row_factory = sqlite3.Row
    row = conn.execute(
        "SELECT symbol, date, open, high, low, close, volume, amount "
        "FROM stock_daily WHERE symbol = ? AND date = ?",
        (symbol, date),
    ).fetchone()
    return dict(row) if row else None


def _backup(db_path: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dst = db_path.with_name(f"{db_path.name}.bak_{stamp}_pre_amountrepair")
    src = sqlite3.connect(str(db_path))
    out = sqlite3.connect(str(dst))
    try:
        src.backup(out)
    finally:
        out.close()
        src.close()
    print(f"✅ 已备份: {dst}（{dst.stat().st_size / 1e9:.2f} GB）")
    return dst


def main() -> int:
    ap = argparse.ArgumentParser(description="回填 10-26 被覆盖的 3 行 10-23 成交额")
    ap.add_argument("--db", type=Path, default=DEFAULT_DB, help="SQLite 库路径")
    ap.add_argument("--apply", action="store_true", help="真正写库（默认 dry-run）")
    ap.add_argument("--no-backup", action="store_true", help="apply 时不备份整库")
    args = ap.parse_args()

    db_path = args.db.expanduser().resolve()
    if not db_path.is_file():
        print(f"❌ 数据库不存在: {db_path}", file=sys.stderr)
        return 2

    conn = sqlite3.connect(str(db_path))
    try:
        rows: dict[tuple[str, str], dict] = {}
        problems: list[str] = []
        for symbol, date, restored, cache in TARGETS:
            row = _fetch(conn, symbol, date)
            if row is None:
                problems.append(f"{symbol} {date}: 行不存在")
                continue
            rows[(symbol, date)] = row
            cur = float(row["amount"])
            est = float(row["close"]) * float(row["volume"])  # 那次估算写入的自证值
            if abs(cur - restored) <= 1.0:
                print(f"✓ {symbol} {date}: 已是还原值 {cur:,.0f}（跳过）")
            elif abs(cur - est) <= 1.0:
                print(
                    f"→ {symbol} {date}: 当前 {cur:,.0f}（= close×volume {est:,.0f}）"
                    f"→ 还原 {restored:,.0f}（旧缓存 {cache:,.0f}，差 {restored - cache:+.0f}）"
                )
            else:
                problems.append(
                    f"{symbol} {date}: 当前 amount={cur:,.0f} 既不等于 close×volume "
                    f"{est:,.0f}，也不等于还原值 {restored:,.0f} —— 数据已被改过，拒绝覆盖"
                )

        if problems:
            print("\n❌ 拒绝执行：", file=sys.stderr)
            for p in problems:
                print(f"   - {p}", file=sys.stderr)
            return 3

        if not args.apply:
            print("\n（dry-run：未写库。确认无误后加 --apply）")
            return 0

        backup = None if args.no_backup else _backup(db_path)
        before = {f"{s}|{d}": r for (s, d), r in rows.items()}
        with conn:  # 单事务
            for symbol, date, _estimate, restored, _cache in TARGETS:
                cur = conn.execute(
                    "UPDATE stock_daily SET amount = ? WHERE symbol = ? AND date = ?",
                    (restored, symbol, date),
                )
                if cur.rowcount != 1:
                    raise RuntimeError(
                        f"更新行数异常 {cur.rowcount}（{symbol} {date}）——已回滚"
                    )

        after = {f"{s}|{d}": _fetch(conn, s, d) for s, d, *_ in TARGETS}
        for key, row in after.items():
            print(f"✅ {key}: amount={row['amount']:,.0f}")

        log_dir = ROOT / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / (
            f"repair_suspended_amount_20261027_{datetime.now():%Y%m%d_%H%M%S}.json"
        )
        log_path.write_text(
            json.dumps(
                {"db": str(db_path), "backup": str(backup) if backup else None,
                 "before": before, "after": after},
                ensure_ascii=False, indent=2, default=str,
            ),
            encoding="utf-8",
        )
        print(f"✅ 已写修复日志: {log_path}")
        return 0
    finally:
        conn.close()


if __name__ == "__main__":
    sys.exit(main())

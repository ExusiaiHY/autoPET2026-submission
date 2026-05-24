#!/usr/bin/env python3
"""Generate a timestamped worklog timeline item."""

from __future__ import annotations

import argparse
from datetime import datetime


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a timestamped worklog timeline item.")
    parser.add_argument("title", help="Worklog entry title")
    parser.add_argument(
        "--day-header",
        action="store_true",
        help="Also print a daily section scaffold for days that do not exist yet.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    now = datetime.now().astimezone()
    day = now.strftime("%Y-%m-%d")
    timezone = now.strftime("%z %Z")
    local_time = now.strftime("%H:%M:%S %z %Z")
    timestamp = now.strftime("%Y-%m-%d %H:%M:%S %z %Z")
    blocks: list[str] = []

    if args.day_header:
        blocks.append(
            f"""## {day} - 工作汇总

### 当日概览
- 记录时区: {timezone}
- 最新更新时间: {timestamp}
- 主线: 
- 数据状态: 

### 时间线"""
        )

    blocks.append(
        f"""#### {local_time} - {args.title}
- 变更: 
- 决策: 
- 验证: 未运行
- 下一步: """
    )

    print("\n\n".join(blocks))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

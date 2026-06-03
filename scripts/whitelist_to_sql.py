"""将旧白名单 JSON 转为 compass_admin_user INSERT 语句。

用法: uv run python scripts/whitelist_to_sql.py whitelist.json
      uv run python scripts/whitelist_to_sql.py whitelist.json -o init_users.sql

JSON 格式: [{"email": "ray.yang@shopee.com", "role": "full"}, ...]
角色映射: full → BE, algorithm → AE
"""
import argparse
import json
import sys
import time

ROLE_MAP = {"full": "BE", "algorithm": "AE"}


def main():
    parser = argparse.ArgumentParser(description="白名单 JSON → compass_admin_user INSERT SQL")
    parser.add_argument("json_file", help="白名单 JSON 文件路径")
    parser.add_argument("-o", "--output", help="输出 SQL 文件路径（不指定则输出到 stdout）")
    args = parser.parse_args()

    with open(args.json_file) as f:
        entries = json.load(f)

    now = int(time.time())
    values = []
    for item in entries:
        email = item["email"].strip().lower()
        user_name = email.split("@")[0]
        old_role = (item.get("role") or "full").strip().lower()
        role = ROLE_MAP.get(old_role, "AE")
        values.append(
            f"  ('{user_name}', '{email}', '{role}', 'active', {now}, {now})"
        )

    sql = (
        "INSERT INTO `compass_admin_user` "
        "(`user_name`, `email`, `user_role`, `account_status`, `ctime`, `mtime`)\nVALUES\n"
        + ",\n".join(values)
        + ";\n"
    )

    if args.output:
        with open(args.output, "w") as f:
            f.write(sql)
        print(f"wrote {len(values)} rows → {args.output}", file=sys.stderr)
    else:
        print(sql)


if __name__ == "__main__":
    main()

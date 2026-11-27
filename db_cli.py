"""Interactive SQL CLI & Database Management tool for Plant Crop Detection.

Usage:
    python db_cli.py --list-tables
    python db_cli.py --query "SELECT crop, count(*) FROM diseases GROUP BY crop;"
    python db_cli.py --recent-scans
    python db_cli.py --analytics
    python db_cli.py --interactive
"""
import sys
import argparse
import sqlite3
import database
import config as C


def print_table(columns, rows):
    """Print results in a clean, self-contained ASCII grid without external libraries."""
    if not rows:
        print("  (0 rows returned)")
        return

    # Calculate column widths based on contents and header length
    widths = {}
    for col in columns:
        max_val_len = max(len(str(r.get(col, ""))) for r in rows) if rows else 0
        widths[col] = max(len(str(col)), min(max_val_len, 45))

    # Format separator and lines
    sep = "+" + "+".join("-" * (widths[c] + 2) for c in columns) + "+"
    header = "|" + "|".join(f" {str(c)[:widths[c]]:<{widths[c]}} " for c in columns) + "|"

    print(sep)
    print(header)
    print(sep)
    for r in rows:
        row_str = "|" + "|".join(f" {str(r.get(c, ''))[:widths[c]]:<{widths[c]}} " for c in columns) + "|"
        print(row_str)
    print(sep)


def cmd_list_tables():
    conn = database.get_connection()
    cur = conn.cursor()
    cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name;")
    tables = cur.fetchall()
    print("\n📋 SQLite Tables in plant_crop.db:")
    for t in tables:
        cur.execute(f"SELECT COUNT(*) as cnt FROM \"{t['name']}\";")
        cnt = cur.fetchone()["cnt"]
        print(f"  • {t['name']:22s} ({cnt} records)")
    print()
    conn.close()


def cmd_query(sql):
    print(f"\n🔍 Executing SQL: {sql}\n")
    cols, rows, err = database.execute_custom_sql(sql)
    if err:
        print(f"❌ SQL Error: {err}\n")
        return
    print_table(cols, rows)
    print(f"Total rows: {len(rows)}\n")


def cmd_recent_scans(limit=15):
    print(f"\n🩺 Recent Diagnostic Scans (Last {limit}):\n")
    rows = database.get_recent_predictions(limit=limit)
    if not rows:
        print("No scans logged yet.")
        return
    cols = ["id", "timestamp", "crop", "disease_name", "confidence", "field_name", "status"]
    print_table(cols, rows)


def cmd_analytics():
    print("\n" + "=" * 70)
    print("📊 AGRICULTURAL SQL ANALYTICS REPORT")
    print("=" * 70)
    stats = database.get_sql_analytics()

    print(f"\nTotal Scans Logged: {stats['total_scans']}")

    print("\n1. Overall Foliage Health Breakdown:")
    for hr in stats["health_ratio"]:
        print(f"   • {hr['condition']:10s}: {hr['count']:3d} scans")

    print("\n2. Top Detected Pathologies:")
    for d in stats["top_diseases"]:
        print(f"   • {d['label']:35s} | Detections: {d['detections']:2d} | Avg Conf: {d['avg_confidence']}%")

    print("\n3. Inspections by Crop:")
    for c in stats["crop_stats"]:
        print(f"   • {c['crop']:18s} | Scans: {c['total_inspections']:2d} | Diseased: {c['diseased_count']:2d} | Avg Conf: {c['avg_conf']}%")

    print("\n4. Severity Distribution:")
    for s in stats["severity_stats"]:
        print(f"   • {s['severity']:12s}: {s['count']:2d} cases")
    print("=" * 70 + "\n")


def cmd_interactive():
    database.init_db()
    print("=" * 70)
    print("🌿 Plant Crop Detection - Interactive SQL Terminal")
    print(f"Database: {C.DB_PATH}")
    print("Type your SQL query and press Enter. Type 'exit' or 'quit' to quit.")
    print("Commands: 'tables' (list tables), 'schema <table>' (view table schema).")
    print("=" * 70 + "\n")

    conn = database.get_connection()
    while True:
        try:
            line = input("SQL> ").strip()
            if not line:
                continue
            if line.lower() in ("exit", "quit", "q"):
                break
            if line.lower() == "tables":
                cmd_list_tables()
                continue
            if line.lower().startswith("schema "):
                t_name = line.split(" ", 1)[1].strip()
                cur = conn.cursor()
                cur.execute(f"PRAGMA table_info(\"{t_name}\");")
                info = [dict(r) for r in cur.fetchall()]
                print_table(["cid", "name", "type", "notnull", "dflt_value", "pk"], info)
                continue

            cols, rows, err = database.execute_custom_sql(line)
            if err:
                print(f"❌ Error: {err}\n")
            else:
                print_table(cols, rows)
                print(f"({len(rows)} rows)\n")
        except (KeyboardInterrupt, EOFError):
            print("\nExiting SQL prompt.")
            break


def main():
    parser = argparse.ArgumentParser(description="Plant Crop Detection SQL Database Explorer")
    parser.add_argument("--list-tables", action="store_true", help="List all SQL tables and row counts")
    parser.add_argument("--query", type=str, help="Execute a raw SQL query string")
    parser.add_argument("--recent-scans", action="store_true", help="Display recent plant diagnostic audits")
    parser.add_argument("--analytics", action="store_true", help="Display aggregate SQL crop health analytics")
    parser.add_argument("--interactive", action="store_true", help="Launch interactive SQL REPL prompt")
    parser.add_argument("--limit", type=int, default=15, help="Limit number of rows")
    args = parser.parse_args()

    database.init_db()

    if args.list_tables:
        cmd_list_tables()
    elif args.query:
        cmd_query(args.query)
    elif args.recent_scans:
        cmd_recent_scans(args.limit)
    elif args.analytics:
        cmd_analytics()
    elif args.interactive or len(sys.argv) == 1:
        cmd_interactive()


if __name__ == "__main__":
    main()

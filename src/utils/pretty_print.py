try:
    from tabulate import tabulate
except ImportError:  # pragma: no cover
    tabulate = None


def print_table(title: str, rows: list[dict], headers: list[str]) -> None:
    print(title)
    print("-" * 80)
    if tabulate:
        print(tabulate([[row.get(header, "") for header in headers] for row in rows], headers=headers))
    else:
        print("\t".join(headers))
        for row in rows:
            print("\t".join(str(row.get(header, "")) for header in headers))
    print()

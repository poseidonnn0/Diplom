"""Разовый тест открытых счётчиков по явной команде. Ничего на диск не записывается."""
import argparse
import time

from .counters import COUNTERS
from .storage import MemorySeries, iso_utc
from .worker import friendly_error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("provider", choices=[c.code for c in COUNTERS])
    args = parser.parse_args()
    provider = next(c for c in COUNTERS if c.code == args.provider)
    series = MemorySeries()
    try:
        series.add(provider.fetch(int(time.time())), int(time.time()))
    except Exception as exc:
        parser.exit(1, friendly_error(exc) + "\n")
    for row, _ in series.rows:
        print(iso_utc(row.measured), row.label, row.value, "/", row.capacity, row.quality)


if __name__ == "__main__":
    main()

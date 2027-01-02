#!/usr/bin/env bash
# Run by hand once a year, after NHTSA publishes a new FARS year (no cron).
# On the VPS, from the repo root (the host has no Python; this runs in the image):
#   docker compose run --rm --build -e CRASHGAP_GIT_COMMIT=$(git rev-parse --short HEAD) --entrypoint bash crashgap deploy/refresh.sh
# Everything happens on a copy of the DB. The copy replaces the live file only
# after every step worked, so a failed refresh leaves the site as it was.
# All years are downloaded again, because NHTSA revises old ones too. A year
# that is not published yet is skipped.
# The dashboard reads the latest run per (family, fars_years), so both windows
# need both analyses.
set -euo pipefail
cd "$(dirname "$0")/.."

DB=data/crashgap.db
NEW=data/crashgap.refresh.db
# One refresh at a time. The kernel drops the lock when the script ends, however
# it ends. perl, because macOS has no flock(1). The lock file stays.
exec 9>data/refresh.lock
perl -MFcntl=:flock -e 'open F, ">&=9" and flock F, LOCK_EX | LOCK_NB or exit 1' \
    || { echo "Another refresh is running." >&2; exit 1; }
# Only after the lock: a refused run must not delete the first run's files.
trap 'rm -f "$NEW" "$NEW-journal"' EXIT
# A journal left by a killed run would be replayed into the fresh copy.
rm -f "$NEW" "$NEW-journal"
cp -p "$DB" "$NEW"

LAST_YEAR=$(($(date +%Y) - 1))
crashgap() { python -m crashgap.cli --db "$NEW" "$@"; }

crashgap ingest --years "2000-$LAST_YEAR" --force

# Newest ingested year (LAST_YEAR may not be out yet); windows follow it.
LAST=$(python -c 'import sqlite3, sys
print(sqlite3.connect(sys.argv[1]).execute("SELECT MAX(year) FROM person WHERE source = ?", ("fars",)).fetchone()[0])' "$NEW")

for years in "$((LAST - 9))-$LAST" "2000-$LAST"; do
    crashgap analyze --years "$years"
    crashgap analyze-v1 --years "$years"
done

# NASS-CDS ended in 2015 and never changes.
crashgap ingest-severity --ciss-years "2017-$LAST_YEAR" --nass-years none --force
crashgap analyze-v2

mv "$NEW" "$DB"
echo "Refresh done, the site now reads FARS up to $LAST."

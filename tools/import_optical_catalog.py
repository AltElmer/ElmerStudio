"""Inventory or import a private, checkpointed TracePro catalog into ElmerStudio."""
import argparse
import json
from pathlib import Path
import sys

from elmerstudio.core.optical_catalog import catalog_path, import_catalog
from elmerstudio.core.tracepro_import import open_database


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("--catalog", action="append", help="Exact catalog label. Repeat to include several catalogs.")
    parser.add_argument("--namespace", default="TracePro", help="Label that distinguishes independently maintained sources")
    parser.add_argument("--save", action="store_true", help="Write the native catalog. By default, preview only.")
    parser.add_argument("--replace", action="store_true", help="Replace records whose source snapshot changed")
    args = parser.parse_args()

    def progress(done, total):
        if done % 500 == 0 or done == total:
            print(f"{done:,}/{total:,} records checked", file=sys.stderr)

    with open_database(args.database) as database:
        selection = None
        if args.catalog:
            selection = {c: database.properties(c) for c in database.catalogs() if c.name in args.catalog}
            missing = set(args.catalog) - {c.name for c in selection}
            if missing:
                parser.error("Unknown catalog labels " + ", ".join(sorted(missing)))
        summary = import_catalog(database, selection=selection, namespace=args.namespace, dry_run=not args.save,
                                 replace=args.replace, progress=progress)
    print(json.dumps({"dry_run": not args.save, "native_path": str(catalog_path()), "counts": dict(summary)}, indent=2))


if __name__ == "__main__":
    main()

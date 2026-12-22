"""Standalone CLI: format approved LISTING.txt story fields into production PNGs."""
import argparse
import json
from story_card_production.stage import DEFAULT_OUTPUT_ROOT, run_stage


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('products', nargs='*', help='Category/Product ID, absolute product folder, or LISTING.txt path')
    parser.add_argument('--all', action='store_true', help='Process all product folders in LC listing output')
    parser.add_argument('--output-root', default=str(DEFAULT_OUTPUT_ROOT), help='Output root; defaults to the existing sibling LC listing output')
    parser.add_argument('--json', action='store_true', help='Print per-product validation results as JSON')
    args = parser.parse_args(argv)
    if args.all == bool(args.products):
        parser.error('Choose --all OR one or more product folders')
    try:
        results = run_stage(args.output_root, None if args.all else args.products)
    except (OSError, ValueError) as error:
        parser.exit(1, f'ERROR: {error}\n')
    if args.json:
        print(json.dumps(results, indent=2, ensure_ascii=True))
    else:
        for result in results:
            print(f"{result['status'].upper()}: {result['product_folder']} — {result.get('reason', result.get('output_path', ''))}")
            if result.get('existing_card_retained'):
                print('  Previous card retained; it does not represent a successful rendering of the current source.')
        print(f"{len(results)} product(s); {sum(r['status']=='failed' for r in results)} failed.")
    return int(any(result['status'] == 'failed' for result in results))


if __name__ == '__main__':
    raise SystemExit(main())

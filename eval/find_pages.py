"""
Find which pages contain some words. Use it to choose gold `terms` and to read the real answer in the PDF.

    python -m eval.find_pages ALFWorld WebShop
    python -m eval.find_pages "reflection tokens" --paper 2310.11511 --show
"""
import argparse

from eval.dataset import load_pages, normalize, pages_with_terms

parser = argparse.ArgumentParser()
parser.add_argument("terms", nargs="+")
parser.add_argument("--paper", help="text in the PDF file name, e.g. the arXiv id")
parser.add_argument("--show", action="store_true", help="print a short excerpt around the first term")
args = parser.parse_args()

pages = load_pages()
found = pages_with_terms(args.terms, args.paper, pages)
print(f"{len(found)} page(s) contain all of {args.terms}")
by_key = {(p["source"], p["page"]): p for p in pages}
for source, page in found[:40]:
    print(f"  {source}  p.{page}")
    if args.show:
        text = by_key[(source, page)]["norm"]
        at = text.find(normalize(args.terms[0]))
        print("     ..." + text[max(0, at - 150): at + 250] + "...")

"""
Check the dataset against YOUR PDFs before spending any API quota. No API key needed.

    python -m eval.validate_dataset

Answerable questions : every gold source must match a paper AND at least one page containing the terms.
Unanswerable questions: the check_terms must NOT appear together on any page, otherwise the corpus may
                        actually answer the question (surveys often describe Reflexion, Voyager, ...).
"""
from eval.dataset import load_dataset, load_pages, papers_matching, pages_with_terms

pages = load_pages()
problems = 0
for item in load_dataset():
    if item["type"] == "unanswerable":
        for terms in item.get("check_terms", []):
            leaks = pages_with_terms(terms, None, pages)
            if leaks:
                problems += 1
                shown = ", ".join(f"{s} p.{p}" for s, p in leaks[:4])
                print(f"WARN {item['id']} may be ANSWERABLE: {terms} appear together on {len(leaks)} page(s): {shown}")
                print("     -> open those pages. If they answer the question, rewrite it (ask for a detail they lack).")
            else:
                print(f"ok   {item['id']} (unanswerable): {terms} never appear together")
        continue
    for gold in item["gold_sources"]:
        papers = papers_matching(gold["paper"], pages)
        if not papers:
            problems += 1
            print(f"FIX  {item['id']}: no PDF in your corpus matches paper '{gold['paper']}'")
            continue
        found = pages_with_terms(gold["terms"], gold["paper"], pages)
        if not found:
            problems += 1
            print(f"FIX  {item['id']}: terms {gold['terms']} not found in {papers[0]}. "
                  f"Use `python -m eval.find_pages <word> --paper {gold['paper']}` to pick better terms.")
        else:
            print(f"ok   {item['id']}: {gold['paper']} -> pages {[p for _, p in found]}")

print(f"\n{problems} problem(s). Fix them in eval/dataset.json, then run this again.")

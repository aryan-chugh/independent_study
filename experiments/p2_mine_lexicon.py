"""Mine a keep/translate glossary from NPTEL human translations (Shiksha) and score it on the gold set.

    python experiments/p2_mine_lexicon.py --dataset <hf dataset id> --max-pairs 300000 --out runs/p2_lexicon

``--dataset`` defaults to searching the Hugging Face Hub for "shiksha". Any parquet / jsonl / json / tsv / csv
files in the repo are read; the English and Hindi columns are found by script, so the file layout does not
need to be known in advance. A local file can be given instead with ``--pairs file.tsv`` (two columns, en and hi).

Output: ``lexicon.json`` (per-term counts: kept in Latin, transliterated, translated; keep rate) and a trial row
comparing the mined decisions with the 26-sentence gold set (gold keep-terms vs gold translated words).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from isdub.core import bench  # noqa: E402
from isdub.p2_codemix.lexicon_mining import candidate_terms, mine  # noqa: E402
from isdub.p2_codemix.terms import DATA_DIR, glossary_terms  # noqa: E402

_DEV = re.compile(r"[ऀ-ॿ]")
_LAT = re.compile(r"[A-Za-z]")


def _share(s: str, pat) -> float:
    s = str(s)
    return len(pat.findall(s)) / max(1, len(s))


def iter_rows(path: str):
    ext = path.lower().rsplit(".", 1)[-1]
    if ext == "parquet":
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=4096):
            yield from batch.to_pylist()
    elif ext in ("jsonl", "json"):
        with open(path, encoding="utf-8") as f:
            head = f.read(1)
            f.seek(0)
            if head == "[":
                yield from json.load(f)
            else:
                for ln in f:
                    if ln.strip():
                        yield json.loads(ln)
    elif ext in ("tsv", "csv", "txt"):
        with open(path, encoding="utf-8", newline="") as f:
            for row in csv.reader(f, delimiter="\t" if ext != "csv" else ","):
                yield dict(enumerate(row))


EN_CODES = {0, "0", "eng_Latn", "en", "eng"}
HI_CODES = {3, "3", "hin_Deva", "hi", "hin"}


def pairs_from_rows(rows):
    """Yield (en, hi) from dict rows, picking columns by script on the first rows (nested dicts allowed).

    Shiksha is many-to-many over nine languages (``src_lang``/``tgt_lang`` class labels:
    eng_Latn=0 ... hin_Deva=3, mar_Deva=6 ...). Job 75157 mined without a language filter and
    mixed Marathi (also Devanagari) and Indic-Indic pairs into the counts; rows that carry
    language columns are now kept only when they are English -> Hindi.
    """
    en_key = hi_key = None
    for r in rows:
        if "src_lang" in r and "tgt_lang" in r and not (r["src_lang"] in EN_CODES and r["tgt_lang"] in HI_CODES):
            continue
        flat = {}
        for k, v in r.items():
            if isinstance(v, dict):
                flat.update({f"{k}.{k2}": v2 for k2, v2 in v.items()})
            else:
                flat[k] = v
        if en_key is None:
            texts = {k: v for k, v in flat.items() if isinstance(v, str) and len(v) > 10}
            en = [k for k, v in texts.items() if _share(v, _LAT) > 0.5]
            hi = [k for k, v in texts.items() if _share(v, _DEV) > 0.3]
            if not en or not hi:
                continue
            en_key, hi_key = en[0], hi[0]
            print(f"[mine] columns: en={en_key!r} hi={hi_key!r}", flush=True)
        e, h = flat.get(en_key), flat.get(hi_key)
        if isinstance(e, str) and isinstance(h, str):
            yield e, h


def hub_files(dataset: str | None, cache: str) -> list[str]:
    from huggingface_hub import HfApi, snapshot_download

    api = HfApi()
    if not dataset:
        found = [d.id for d in api.list_datasets(search="shiksha", limit=20)]
        print(f"[mine] hub search 'shiksha': {found}")
        if not found:
            raise SystemExit("no Shiksha dataset found on the Hub; pass --dataset or --pairs")
        dataset = found[0]
    files = api.list_repo_files(dataset, repo_type="dataset")
    want = [f for f in files if f.lower().rsplit(".", 1)[-1] in ("parquet", "jsonl", "json", "tsv", "csv")]
    hin = [f for f in want if re.search(r"(^|[^a-z])(hi|hin|hindi|en-hi|eng_hin|hin_deva)([^a-z]|$)", f.lower())]
    pick = hin or want
    print(f"[mine] {dataset}: {len(files)} files, using {len(pick)}: {pick[:6]}")
    local = snapshot_download(dataset, repo_type="dataset", allow_patterns=pick, cache_dir=cache)
    return sorted(p for p in glob.glob(os.path.join(local, "**", "*"), recursive=True) if os.path.isfile(p)
                  and p.lower().rsplit(".", 1)[-1] in ("parquet", "jsonl", "json", "tsv", "csv"))


_STOP = {"the", "this", "that", "these", "those", "with", "which", "what", "when", "where", "will", "would", "have",
         "from", "into", "they", "their", "there", "then", "than", "them", "very", "also", "each", "only", "just",
         "about", "here", "used", "using", "some", "such", "more", "most", "been", "being", "were", "your", "does"}


def gold_translated(items) -> set[str]:
    """Content words the gold reference translated: every source word of 4+ letters outside the keep terms.

    The gold set marks as ``keep`` every English term its reference leaves in Latin script,
    so the remaining content words are the ones the reference translated.
    """
    out = set()
    for it in items:
        src = it["src"].lower()
        for t in sorted(it["keep"], key=len, reverse=True):
            src = re.sub(r"(?<![a-z])" + re.escape(t.lower()) + r"(?:s|es)?(?![a-z])", " ", src)
        out |= {w for w in re.findall(r"[a-z]{4,}", src) if w not in _STOP}
    return out - {t.lower() for it in items for t in it["keep"]}


def gold_agreement(lexicon: dict, threshold: float, min_n: int) -> dict:
    """Mined keep decisions vs the gold set: precision/recall of 'keep' over gold-labelled terms."""
    with open(os.path.join(DATA_DIR, "eval_sentences.json"), encoding="utf-8") as f:
        items = json.load(f)["items"]
    gold_keep = {t.lower() for it in items for t in it["keep"]}
    gold_tr = gold_translated(items)
    covered = {t: e for t, e in lexicon.items() if e["n"] >= min_n and (t in gold_keep or t in gold_tr)}
    pred_keep = {t for t, e in covered.items() if e["keep_rate"] >= threshold}
    tp = len(pred_keep & gold_keep)
    fp = len(pred_keep & gold_tr)
    fn = len({t for t in covered if t in gold_keep} - pred_keep)
    return {"gold_keep_terms": len(gold_keep), "gold_translate_terms": len(gold_tr),
            "covered_keep": len({t for t in covered if t in gold_keep}),
            "covered_translate": len({t for t in covered if t in gold_tr}),
            "keep_precision": round(tp / (tp + fp), 3) if tp + fp else float("nan"),
            "keep_recall": round(tp / (tp + fn), 3) if tp + fn else float("nan")}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", help="Hugging Face dataset id (default: search 'shiksha')")
    ap.add_argument("--pairs", help="local parallel file instead of the Hub")
    ap.add_argument("--max-pairs", type=int, default=300_000)
    ap.add_argument("--threshold", type=float, default=0.6, help="keep a term if kept/transliterated this often")
    ap.add_argument("--min-n", type=int, default=5, help="minimum occurrences for a decision")
    ap.add_argument("--top", type=int, default=1500, help="corpus-derived candidate terms")
    ap.add_argument("--out", default="runs/p2_lexicon")
    ap.add_argument("--log", default="runs/p2_lexicon.jsonl")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)

    files = [args.pairs] if args.pairs else hub_files(args.dataset, os.path.join(args.out, "hub"))
    pairs = []
    for p in files:
        for e, h in pairs_from_rows(iter_rows(p)):
            pairs.append((e, h))
            if len(pairs) >= args.max_pairs:
                break
        if len(pairs) >= args.max_pairs:
            break
    print(f"[mine] {len(pairs)} sentence pairs from {len(files)} files")
    if not pairs:
        raise SystemExit("no en-hi pairs found")

    with open(os.path.join(DATA_DIR, "eval_sentences.json"), encoding="utf-8") as f:
        items = json.load(f)["items"]
    gold_terms = sorted({t for it in items for t in it["keep"]} | gold_translated(items))
    seed = list(dict.fromkeys(glossary_terms() + gold_terms))

    def run():
        terms = candidate_terms([e for e, _ in pairs], top=args.top, extra=seed)
        ev = mine(pairs, terms)
        return {t.lower(): e.to_dict() for t, e in ev.items() if e.n}

    lex, r = bench.run_trial("p2", "lexicon", run, lambda lx: {
        "n_pairs": len(pairs), "n_terms": len(lx),
        "n_keep": sum(e["keep_rate"] >= args.threshold and e["n"] >= args.min_n for e in lx.values()),
        **gold_agreement(lx, args.threshold, args.min_n)},
        variant="shiksha-mined", params={"threshold": args.threshold, "min_n": args.min_n,
                                         "dataset": args.dataset or "search"}, log_path=args.log)
    if lex:
        with open(os.path.join(args.out, "lexicon.json"), "w", encoding="utf-8") as f:
            json.dump(dict(sorted(lex.items(), key=lambda kv: -kv[1]["n"])), f, ensure_ascii=False, indent=1)
    print(bench.markdown_table([r]))


if __name__ == "__main__":
    main()

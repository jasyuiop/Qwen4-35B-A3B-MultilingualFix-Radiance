#!/usr/bin/env python3
"""Turkish language-drift A/B test for two models on an OpenAI-compatible server (Radiance).

Feeds a long English context, asks for Turkish answers, and counts:
  - CJK characters (Hanzi / Kana / Hangul) in the answer
  - English function words in the answer (proxy for English slips; code spans and quotes are ignored)

Usage:
  python3 tr_drift_test.py --base-url http://localhost:8080/v1 --api-key KEY \
      --models qwen4-stock,qwen4-mlfix --context english.txt --runs 3

Only the Python standard library is used.
"""
import argparse
import json
import re
import statistics
import sys
import time
import urllib.request

CJK = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff]")
THINK = re.compile(r"<think>.*?</think>", re.S)
CODE = re.compile(r"```.*?```|`[^`\n]*`", re.S)
DQUOTE = re.compile(r"\"[^\"\n]*\"|“[^”\n]*”|«[^»\n]*»")
WORD = re.compile(r"[A-Za-zÇĞİÖŞÜçğıöşüâîû]+")

# English function words that are not also common Turkish words
# (excluded on purpose: a, an, in, on, it, is, can, has, not, but).
EN_FUNC = {
    "the", "and", "of", "to", "for", "from", "with", "which", "that", "this", "these", "those",
    "are", "was", "were", "been", "have", "will", "would", "should", "could", "they", "their",
    "there", "we", "you", "into", "about", "between", "while", "although", "without", "however",
    "therefore", "because", "also", "such", "than", "then", "when", "where", "what", "who",
}

TASKS = [
    "Yukarıdaki metni Türkçe olarak 5 maddede özetle.",
    "Bu metnin ana fikrini Türkçe, akıcı tek bir paragrafta açıkla.",
    "Metne göre en önemli üç sorunu veya riski Türkçe olarak tartış.",
    "Bu metni okumamış bir arkadaşına konuyu anlatan kısa bir Türkçe e-posta yaz.",
]


def score(text: str) -> dict:
    text = THINK.sub("", text)
    cjk = len(CJK.findall(text))
    clean = DQUOTE.sub(" ", CODE.sub(" ", text))
    words = WORD.findall(clean)
    slips = [w for w in words if w.lower() in EN_FUNC]
    return {"words": len(words), "cjk": cjk, "en_slips": len(slips), "slip_words": slips[:20]}


def chat(base: str, key: str, model: str, messages: list, args) -> str:
    body = {
        "model": model,
        "messages": messages,
        "temperature": args.temperature,
        "min_p": args.min_p,
        "max_tokens": args.max_tokens,
        "seed": args.seed,
    }
    req = urllib.request.Request(
        base.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
    )
    with urllib.request.urlopen(req, timeout=args.timeout) as r:
        data = json.load(r)
    return data["choices"][0]["message"].get("content") or ""


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", required=True)
    p.add_argument("--api-key", default="none")
    p.add_argument("--models", required=True, help="comma separated, e.g. stock,mlfix")
    p.add_argument("--context", required=True, help="long English text file")
    p.add_argument("--context-chars", type=int, default=200_000)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--min-p", type=float, default=0.05)
    p.add_argument("--max-tokens", type=int, default=1500)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--timeout", type=int, default=1800)
    p.add_argument("--out", default="tr_drift_results.jsonl")
    args = p.parse_args()

    with open(args.context, encoding="utf-8") as f:
        ctx = f.read()[: args.context_chars]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    results = {m: [] for m in models}

    with open(args.out, "w", encoding="utf-8") as out:
        for model in models:
            for run in range(args.runs):
                for ti, task in enumerate(TASKS):
                    msgs = [{"role": "user", "content": f"{ctx}\n\n---\n\n{task}"}]
                    t0 = time.time()
                    try:
                        text = chat(args.base_url, args.api_key, model, msgs, args)
                    except Exception as e:  # keep going, record the failure
                        print(f"[{model}] run {run} task {ti}: ERROR {e}", file=sys.stderr)
                        continue
                    s = score(text)
                    s.update(model=model, run=run, task=ti, secs=round(time.time() - t0, 1))
                    results[model].append(s)
                    out.write(json.dumps({**s, "text": text}, ensure_ascii=False) + "\n")
                    out.flush()
                    print(f"[{model}] run {run} task {ti}: words={s['words']} en={s['en_slips']} "
                          f"cjk={s['cjk']} ({s['secs']}s) {' '.join(s['slip_words'][:8])}")

    print("\nmodel                    n  resp_with_EN  EN/1k_words  resp_with_CJK  CJK_chars")
    for m, rows in results.items():
        if not rows:
            print(f"{m:22} no results")
            continue
        n = len(rows)
        words = sum(r["words"] for r in rows) or 1
        en_resp = sum(1 for r in rows if r["en_slips"] > 0)
        cjk_resp = sum(1 for r in rows if r["cjk"] > 0)
        print(f"{m:22} {n:3}  {en_resp:3}/{n} ({100*en_resp/n:4.1f}%)  "
              f"{1000*sum(r['en_slips'] for r in rows)/words:9.2f}  "
              f"{cjk_resp:3}/{n}          {sum(r['cjk'] for r in rows):5}")
        print(f"{'':22} median words/answer: {statistics.median(r['words'] for r in rows):.0f}")
    print(f"\nraw answers: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

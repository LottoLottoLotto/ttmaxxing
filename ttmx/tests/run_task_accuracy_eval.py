#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Step 1 Task Accuracy Evaluation: Release vs BFP8 Default through `ttmx serve`.

Benchmarks (frozen SHA-256 JSONLs in /home/ttuser/work/scratch/task_eval/):
  1. Maths:   GSM8K test (N=200 fixed seed=20261221, exact numeric match)
  2. Coding:  HumanEval  (N=164 FULL set, executed strictly in --network none Docker sandbox)
  3. Inst:    IFEval     (N=200 fixed seed=20261221 over 24 deterministic verifiers)

All prompts run greedy (temperature=0.0, max_tokens=1024) through `ttmx serve`.
Supports `--pilot` (5 prompts/benchmark = 15 total) to measure exact runtime before full run,
and `--compare <rel_json> <bfp8_json>` for exact paired McNemar + 10,000-resample bootstrap CIs.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import random
import re
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path("/home/ttuser/work/nemochonk")
DATA_DIR = Path("/home/ttuser/work/scratch/task_eval")
SEED = 20261221


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. Dataset loaders (deterministic frozen subsets)
# ---------------------------------------------------------------------------

def load_gsm8k(n: int) -> Tuple[List[dict], str]:
    p = DATA_DIR / "gsm8k_test.jsonl"
    rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    rng = random.Random(SEED)
    idx = list(range(len(rows)))
    rng.shuffle(idx)
    sel = []
    for k in idx[:n]:
        r = rows[k]
        m = re.search(r"####\s*([^\n]+)", r["answer"])
        gold = m.group(1).strip() if m else ""
        sel.append({
            "id": f"gsm8k_{k}",
            "prompt": (
                "Solve the following math problem step by step. "
                "Put your final numerical answer on the last line in the exact format: #### <number>\n\n"
                f"{r['question']}"
            ),
            "gold": gold,
        })
    return sel, sha256_file(p)


def load_humaneval(n: int) -> Tuple[List[dict], str]:
    p = DATA_DIR / "humaneval.jsonl"
    rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    sel = []
    for r in rows[:n]:
        sel.append({
            "id": r["task_id"],
            "prompt": (
                "Complete the following Python function. "
                "Return ONLY the complete Python function inside a ```python ... ``` code block, with no extra explanation.\n\n"
                f"{r['prompt']}"
            ),
            "code_prompt": r["prompt"],
            "test": r["test"],
            "entry_point": r["entry_point"],
        })
    return sel, sha256_file(p)


def load_ifeval(n: int) -> Tuple[List[dict], str]:
    p = DATA_DIR / "ifeval.jsonl"
    rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    # Keep all 510 prompts with 100% deterministic verifiers (exclude language:response_language)
    det_rows = [r for r in rows if "language:response_language" not in r["instruction_id_list"]]
    rng = random.Random(SEED)
    idx = list(range(len(det_rows)))
    rng.shuffle(idx)
    sel = []
    for k in idx[:n]:
        r = det_rows[k]
        sel.append({
            "id": f"ifeval_{r['key']}",
            "prompt": r["prompt"],
            "instruction_id_list": r["instruction_id_list"],
            "kwargs": r["kwargs"],
        })
    return sel, sha256_file(p)


# ---------------------------------------------------------------------------
# 2. Scorers (GSM8K numeric, HumanEval --network none Docker, IFEval 24 verifiers)
# ---------------------------------------------------------------------------

def _parse_num(s: str) -> Optional[Decimal]:
    s = s.strip().replace(",", "").replace("$", "").replace("%", "").rstrip(".")
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    if not m:
        return None
    try:
        return Decimal(m.group(0))
    except InvalidOperation:
        return None


def score_gsm8k(content: str, gold: str) -> Tuple[bool, str]:
    g = _parse_num(gold)
    m = re.findall(r"####\s*([^\n]+)", content)
    pred_str = m[-1].strip() if m else ""
    p = _parse_num(pred_str)
    if p is None:
        nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", content)
        if nums:
            pred_str = nums[-1]
            p = _parse_num(pred_str)
    ok = (p is not None and g is not None and p == g)
    return ok, pred_str


def extract_python_code(content: str, code_prompt: str, entry_point: str = "") -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", content, re.DOTALL)
    code = m.group(1) if m else content
    if "def " in code:
        # Prepend prompt's own imports + helper definitions preceding def <entry_point>(
        # (fixes HumanEval/38 encode_cyclic, HumanEval/50 encode_shift, and any task with helpers).
        if entry_point:
            ep_idx = code_prompt.find(f"def {entry_point}(")
            if ep_idx > 0:
                prefix = code_prompt[:ep_idx].rstrip()
                if prefix:
                    return prefix + "\n\n" + code
        return code
    return code_prompt + code


def score_humaneval_sandbox(items_and_outputs: List[Tuple[dict, str]]) -> List[bool]:
    """Run all HumanEval tests strictly inside a --network none Docker container."""
    with tempfile.TemporaryDirectory(prefix="he_sandbox_") as tmp:
        td = Path(tmp)
        tasks_file = td / "tasks.json"
        runner_file = td / "run_tests.py"
        payload = []
        for item, content in items_and_outputs:
            code = extract_python_code(content, item["code_prompt"], entry_point=item.get("entry_point", ""))
            # Include imports from code_prompt if model omitted them
            header_lines = []
            for ln in item["code_prompt"].splitlines():
                if ln.startswith(("import ", "from ")):
                    header_lines.append(ln)
            full_code = "\n".join(header_lines) + "\n" + code + "\n\n" + item["test"] + f"\n\ncheck({item['entry_point']})\n"
            payload.append({"id": item["id"], "code": full_code})
        tasks_file.write_text(json.dumps(payload), encoding="utf-8")
        runner_file.write_text(
            "import json, subprocess, sys\n"
            "tasks = json.load(open('/work/tasks.json'))\n"
            "out = []\n"
            "for t in tasks:\n"
            "    try:\n"
            "        r = subprocess.run([sys.executable, '-c', t['code']], timeout=5, capture_output=True)\n"
            "        out.append(r.returncode == 0)\n"
            "    except Exception:\n"
            "        out.append(False)\n"
            "print(json.dumps(out))\n",
            encoding="utf-8",
        )
        res = subprocess.run(
            [
                "docker", "run", "--rm",
                "--network", "none",
                "--memory=512m",
                "--cpus=2",
                "--pids-limit=64",
                "-v", f"{tmp}:/work:ro",
                "python:3.10-slim",
                "python3", "/work/run_tests.py",
            ],
            capture_output=True, text=True, timeout=600,
        )
        if res.returncode != 0:
            raise RuntimeError(f"HumanEval sandbox failed: {res.stderr[:500]}")
        return json.loads(res.stdout.strip().splitlines()[-1])


def _rel_ok(actual: int, target: int, relation: str) -> bool:
    r = (relation or "at least").lower()
    if "less" in r:
        return actual < target
    if "at most" in r:
        return actual <= target
    return actual >= target


def _verify_one_ifeval(resp: str, prompt: str, iid: str, kw: dict) -> bool:
    txt = resp.strip()
    words = re.findall(r"\b\w+\b", txt)
    sents = [s.strip() for s in re.split(r"[.!?]+(?:\s+|$)", txt) if s.strip()]
    if iid == "punctuation:no_comma":
        return "," not in txt
    if iid == "length_constraints:number_words":
        return _rel_ok(len(words), int(kw["num_words"]), kw.get("relation", "at least"))
    if iid == "length_constraints:number_sentences":
        return _rel_ok(len(sents), int(kw["num_sentences"]), kw.get("relation", "at least"))
    if iid == "length_constraints:number_paragraphs":
        paras = [p.strip() for p in re.split(r"\n\s*\*\*\*\s*\n", txt) if p.strip()]
        return len(paras) == int(kw["num_paragraphs"])
    if iid == "length_constraints:nth_paragraph_first_word":
        paras = [p.strip() for p in re.split(r"\n\s*\n", txt) if p.strip()]
        n_p = int(kw["num_paragraphs"])
        nth = int(kw["nth_paragraph"])
        fw = kw["first_word"].lower()
        if len(paras) != n_p or nth < 1 or nth > len(paras):
            return False
        pw = re.findall(r"\b\w+\b", paras[nth - 1])
        return bool(pw and pw[0].lower() == fw)
    if iid == "keywords:forbidden_words":
        low = txt.lower()
        return all(not re.search(rf"\b{re.escape(w.lower())}\b", low) for w in kw["forbidden_words"])
    if iid == "keywords:existence":
        low = txt.lower()
        return all(re.search(rf"\b{re.escape(w.lower())}\b", low) is not None for w in kw["keywords"])
    if iid == "keywords:frequency":
        cnt = len(re.findall(rf"\b{re.escape(kw['keyword'].lower())}\b", txt.lower()))
        return _rel_ok(cnt, int(kw["frequency"]), kw.get("relation", "at least"))
    if iid == "keywords:letter_frequency":
        cnt = txt.lower().count(kw["letter"].lower())
        return _rel_ok(cnt, int(kw["let_frequency"]), kw.get("let_relation", "at least"))
    if iid == "detectable_format:number_highlighted_sections":
        hs = re.findall(r"\*[^*\n]+\*", txt)
        return len(hs) >= int(kw["num_highlights"])
    if iid == "detectable_format:title":
        return bool(re.search(r"<<[^<>\n]+>>", txt))
    if iid == "detectable_format:number_bullet_lists":
        bs = re.findall(r"^\s*[\*\-]\s+\S+", txt, re.MULTILINE)
        return len(bs) == int(kw["num_bullets"])
    if iid == "detectable_format:json_format":
        s = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.DOTALL).strip()
        try:
            json.loads(s)
            return True
        except Exception:
            return False
    if iid == "detectable_format:multiple_sections":
        spl = kw["section_spliter"]
        cnt = len(re.findall(rf"\b{re.escape(spl)}\s+\d+", txt, re.IGNORECASE))
        return cnt >= int(kw["num_sections"])
    if iid == "detectable_format:constrained_response":
        low = txt.lower()
        return any(opt in low for opt in ("my answer is yes.", "my answer is no.", "my answer is maybe."))
    if iid == "detectable_content:number_placeholders":
        phs = re.findall(r"\[[^\[\]\n]+\]", txt)
        return len(phs) >= int(kw["num_placeholders"])
    if iid == "detectable_content:postscript":
        mk = kw["postscript_marker"]
        return bool(re.search(re.escape(mk).replace(r"\.", r"\.?\s*"), txt, re.IGNORECASE))
    if iid == "change_case:english_lowercase":
        return txt == txt.lower()
    if iid == "change_case:english_capital":
        return txt == txt.upper()
    if iid == "change_case:capital_word_frequency":
        caps = [w for w in words if w.isalpha() and w.isupper()]
        return _rel_ok(len(caps), int(kw["capital_frequency"]), kw.get("capital_relation", "at least"))
    if iid == "startend:quotation":
        return len(txt) >= 2 and txt[0] == '"' and txt[-1] == '"'
    if iid == "startend:end_checker":
        ep = kw["end_phrase"].strip().lower()
        return txt.lower().rstrip('" ').endswith(ep)
    if iid == "combination:repeat_prompt":
        pt = kw["prompt_to_repeat"].strip().lower()
        return txt.lower().startswith(pt)
    if iid == "combination:two_responses":
        parts = [p.strip() for p in txt.split("******") if p.strip()]
        return len(parts) == 2 and parts[0].lower() != parts[1].lower()
    return False


def score_ifeval(content: str, item: dict) -> Tuple[bool, int, int]:
    hits = 0
    total = len(item["instruction_id_list"])
    for iid, kw in zip(item["instruction_id_list"], item["kwargs"]):
        if _verify_one_ifeval(content, item["prompt"], iid, kw or {}):
            hits += 1
    return (hits == total), hits, total


# ---------------------------------------------------------------------------
# 3. HTTP client & paired statistics
# ---------------------------------------------------------------------------

def query_one(base_url: str, prompt: str, max_tokens: int = 1024, timeout: float = 420.0) -> dict:
    payload = json.dumps({
        "model": "nemochonk",
        "reasoning_effort": "medium", "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "prefix_reuse": False,
    }).encode("utf-8")
    req = urllib.request.Request(f"{base_url}/v1/chat/completions", data=payload, headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = json.loads(r.read().decode("utf-8"))
    choice = body["choices"][0]
    msg = choice["message"]
    comp_toks = int(body.get("usage", {}).get("completion_tokens", 0))
    fin_reason = choice.get("finish_reason") or ""
    truncated = (fin_reason == "length") or (comp_toks >= max_tokens)
    return {
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or "",
        "completion_tokens": comp_toks,
        "finish_reason": fin_reason,
        "truncated": bool(truncated),
        "wall_s": round(time.perf_counter() - t0, 3),
    }


def mcnemar_exact_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Two-sided exact binomial test p = 2 * sum_{i=0..k} C(n, i) * 0.5^n
    s = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * s)


def paired_stats(rel_flags: List[bool], bfp8_flags: List[bool], n_boot: int = 10000) -> dict:
    assert len(rel_flags) == len(bfp8_flags)
    n = len(rel_flags)
    both_pass = sum(1 for a, b in zip(rel_flags, bfp8_flags) if a and b)
    rel_only = sum(1 for a, b in zip(rel_flags, bfp8_flags) if a and not b)
    bfp8_only = sum(1 for a, b in zip(rel_flags, bfp8_flags) if not a and b)
    both_fail = sum(1 for a, b in zip(rel_flags, bfp8_flags) if not a and not b)
    rel_acc = (both_pass + rel_only) / max(n, 1)
    bfp8_acc = (both_pass + bfp8_only) / max(n, 1)
    delta = bfp8_acc - rel_acc
    diffs = [(1 if b else 0) - (1 if a else 0) for a, b in zip(rel_flags, bfp8_flags)]
    rng = random.Random(SEED)
    boots = []
    for _ in range(n_boot):
        s = sum(diffs[rng.randrange(n)] for _ in range(n))
        boots.append(s / n)
    boots.sort()
    ci_lo = boots[int(0.025 * n_boot)]
    ci_hi = boots[int(0.975 * n_boot)]
    # Minimum detectable difference at 80% power, two-sided alpha=0.05 (paired McNemar approx):
    # MDE = (1.96 + 0.84) * sqrt(p_disc / n) where p_disc = (rel_only + bfp8_only) / n
    p_disc = (rel_only + bfp8_only) / max(n, 1)
    mde_80 = 2.80 * math.sqrt(max(p_disc, 1.0 / max(n, 1)) / max(n, 1))
    return {
        "n": n,
        "release_acc": round(rel_acc, 4),
        "bfp8_acc": round(bfp8_acc, 4),
        "delta_bfp8_minus_rel": round(delta, 4),
        "ci95_delta": [round(ci_lo, 4), round(ci_hi, 4)],
        "mde_80pct_power_pp": round(mde_80 * 100.0, 2),
        "contingency": {"both_pass": both_pass, "rel_only": rel_only, "bfp8_only": bfp8_only, "both_fail": both_fail},
        "agreement_pct": round(100.0 * (both_pass + both_fail) / max(n, 1), 2),
        "mcnemar_exact_p": round(mcnemar_exact_p(rel_only, bfp8_only), 4),
    }


def check_pids_empty() -> bool:
    for i in range(4):
        p = Path(f"/proc/driver/tenstorrent/{i}/pids")
        if p.exists() and p.read_text().strip():
            return False
    return True


def run_build(args) -> int:
    n_gsm = 5 if args.pilot else args.n_gsm8k
    n_he = 5 if args.pilot else args.n_humaneval
    n_if = 5 if args.pilot else args.n_ifeval
    gsm_items, gsm_sha = load_gsm8k(n_gsm)
    he_items, he_sha = load_humaneval(n_he)
    if_items, if_sha = load_ifeval(n_if)

    proc = None
    log_f = None
    out_path = Path(args.out)
    log_path = out_path.with_suffix(".log")
    base_url = args.base_url
    if not base_url:
        assert check_pids_empty(), "ABORT: device pids non-empty!"
        port = args.port
        base_url = f"http://127.0.0.1:{port}"
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT)
        log_f = open(log_path, "w", encoding="utf-8")
        proc = subprocess.Popen(
            [
                "/home/ttuser/work/venvs/nemochonk-cpu/bin/python",
                "-m", "ttmx.cli", "serve",
                "--model", "nemochonk",
                "--precision", args.build,
                "--port", str(port),
                "--max-seq-len", "33024",
                "--max-num-seqs", str(args.concurrency),
            ],
            env=env, stdout=log_f, stderr=subprocess.STDOUT,
        )
        for _ in range(300):
            if proc.poll() is not None:
                raise RuntimeError(f"ttmx serve exited prematurely rc={proc.returncode}; see {log_path}")
            try:
                with urllib.request.urlopen(f"{base_url}/health", timeout=2.0) as r:
                    if json.loads(r.read().decode("utf-8")).get("status") == "ok":
                        break
            except Exception:
                time.sleep(1.0)
        else:
            raise TimeoutError("ttmx serve did not become healthy")

    t0 = time.perf_counter()
    try:
        def _eval_batch(items: List[dict], label: str, max_toks: int) -> List[dict]:
            tb0 = time.perf_counter()
            outs: List[Optional[dict]] = [None] * len(items)
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
                futs = {ex.submit(query_one, base_url, it["prompt"], max_toks): i for i, it in enumerate(items)}
                done = 0
                for f in concurrent.futures.as_completed(futs):
                    i = futs[f]
                    outs[i] = f.result()
                    done += 1
                    if done % 25 == 0 or done == len(items):
                        print(f"[{args.build} {label}] {done}/{len(items)} ({time.perf_counter() - tb0:.1f}s)", flush=True)
            return outs  # type: ignore[return-value]

        gsm_outs = _eval_batch(gsm_items, "gsm8k", args.max_tokens_gsm8k)
        he_outs = _eval_batch(he_items, "humaneval", args.max_tokens_humaneval)
        if_outs = _eval_batch(if_items, "ifeval", args.max_tokens_ifeval)
    finally:
        if proc is not None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=90)
            except subprocess.TimeoutExpired:
                # Never SIGKILL a card process (hung-device risk); report and let operator recover.
                print(f"[WARN] ttmx serve pid={proc.pid} did not exit within 90s of SIGTERM; NOT sending SIGKILL", flush=True)
            if log_f is not None:
                log_f.close()
            time.sleep(2.0)

    gen_s = time.perf_counter() - t0

    # Persist raw generations BEFORE scoring so a scoring crash never loses card time
    raw_path = out_path.with_suffix(".raw.json")
    raw_path.write_text(json.dumps({
        "build": args.build,
        "pilot": bool(args.pilot),
        "concurrency": args.concurrency,
        "max_tokens": {"gsm8k": args.max_tokens_gsm8k, "humaneval": args.max_tokens_humaneval, "ifeval": args.max_tokens_ifeval},
        "seed": SEED,
        "dataset_sha256": {"gsm8k": gsm_sha, "humaneval": he_sha, "ifeval": if_sha},
        "gen_wall_s": round(gen_s, 2),
        "gsm8k_raw": [{"id": it["id"], **o} for it, o in zip(gsm_items, gsm_outs)],
        "humaneval_raw": [{"id": it["id"], **o} for it, o in zip(he_items, he_outs)],
        "ifeval_raw": [{"id": it["id"], **o} for it, o in zip(if_items, if_outs)],
    }, indent=2) + "\n", encoding="utf-8")

    # Score GSM8K (truncated answer is strictly a fail)
    gsm_rows = []
    for it, o in zip(gsm_items, gsm_outs):
        ok, pred = score_gsm8k(o["content"], it["gold"])
        if o["truncated"]:
            ok = False
        gsm_rows.append({
            "id": it["id"], "pass": ok, "truncated": o["truncated"], "finish_reason": o["finish_reason"],
            "gold": it["gold"], "pred": pred, "tokens": o["completion_tokens"],
            "content": o["content"], "reasoning": o["reasoning"],
        })

    # Score HumanEval strictly inside --network none Docker container (truncated answer is strictly a fail)
    he_flags = score_humaneval_sandbox(list(zip(he_items, [o["content"] for o in he_outs])))
    he_rows = []
    for it, o, ok in zip(he_items, he_outs, he_flags):
        passed = bool(ok) and (not o["truncated"])
        he_rows.append({
            "id": it["id"], "pass": passed, "truncated": o["truncated"], "finish_reason": o["finish_reason"],
            "tokens": o["completion_tokens"], "content": o["content"], "reasoning": o["reasoning"],
        })

    # Score IFEval (truncated answer is strictly a fail)
    if_rows = []
    if_inst_hits = 0
    if_inst_tot = 0
    for it, o in zip(if_items, if_outs):
        ok, hits, tot = score_ifeval(o["content"], it)
        if o["truncated"]:
            ok = False
            hits = 0
        if_inst_hits += hits
        if_inst_tot += tot
        if_rows.append({
            "id": it["id"], "pass": ok, "truncated": o["truncated"], "finish_reason": o["finish_reason"],
            "inst_hits": hits, "inst_total": tot, "tokens": o["completion_tokens"],
            "content": o["content"], "reasoning": o["reasoning"],
        })

    res = {
        "build": args.build,
        "pilot": bool(args.pilot),
        "concurrency": args.concurrency,
        "max_tokens": {"gsm8k": args.max_tokens_gsm8k, "humaneval": args.max_tokens_humaneval, "ifeval": args.max_tokens_ifeval},
        "seed": SEED,
        "dataset_sha256": {"gsm8k": gsm_sha, "humaneval": he_sha, "ifeval": if_sha},
        "gen_wall_s": round(gen_s, 2),
        "total_completion_tokens": sum(r["tokens"] for r in gsm_rows + he_rows + if_rows),
        "summary": {
            "gsm8k": {"n": len(gsm_rows), "pass": sum(r["pass"] for r in gsm_rows), "truncated": sum(r["truncated"] for r in gsm_rows), "acc": round(sum(r["pass"] for r in gsm_rows) / max(len(gsm_rows), 1), 4)},
            "humaneval": {"n": len(he_rows), "pass": sum(r["pass"] for r in he_rows), "truncated": sum(r["truncated"] for r in he_rows), "acc": round(sum(r["pass"] for r in he_rows) / max(len(he_rows), 1), 4)},
            "ifeval_prompt": {"n": len(if_rows), "pass": sum(r["pass"] for r in if_rows), "truncated": sum(r["truncated"] for r in if_rows), "acc": round(sum(r["pass"] for r in if_rows) / max(len(if_rows), 1), 4)},
            "ifeval_inst": {"hits": if_inst_hits, "total": if_inst_tot, "acc": round(if_inst_hits / max(if_inst_tot, 1), 4)},
        },
        "gsm8k": gsm_rows,
        "humaneval": he_rows,
        "ifeval": if_rows,
    }
    out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"build": args.build, "gen_wall_s": res["gen_wall_s"], "total_tokens": res["total_completion_tokens"], "summary": res["summary"]}, indent=2), flush=True)
    return 0


def compare_builds(rel_path: Path, bfp8_path: Path, out_path: Path) -> int:
    rel = json.loads(rel_path.read_text(encoding="utf-8"))
    bfp = json.loads(bfp8_path.read_text(encoding="utf-8"))
    out: Dict[str, Any] = {
        "release_file": str(rel_path),
        "bfp8_file": str(bfp8_path),
        "benchmarks_all": {},
        "benchmarks_excl_truncated": {},
    }
    all_r, all_b = [], []
    nt_r, nt_b = [], []
    for k in ("gsm8k", "humaneval", "ifeval"):
        assert [x["id"] for x in rel[k]] == [y["id"] for y in bfp[k]], f"ID mismatch on {k}"
        rf = [bool(x["pass"]) for x in rel[k]]
        bf = [bool(x["pass"]) for x in bfp[k]]
        rt_cnt = sum(1 for x in rel[k] if x.get("truncated"))
        bt_cnt = sum(1 for x in bfp[k] if x.get("truncated"))
        exact_txt = sum(1 for x, y in zip(rel[k], bfp[k]) if x["content"] == y["content"])
        st = paired_stats(rf, bf)
        st["release_truncated"] = rt_cnt
        st["bfp8_truncated"] = bt_cnt
        st["exact_text_match_pct"] = round(100.0 * exact_txt / max(len(rf), 1), 2)
        out["benchmarks_all"][k] = st
        all_r.extend(rf)
        all_b.extend(bf)

        rf_nt = [bool(x["pass"]) for x, y in zip(rel[k], bfp[k]) if not x.get("truncated") and not y.get("truncated")]
        bf_nt = [bool(y["pass"]) for x, y in zip(rel[k], bfp[k]) if not x.get("truncated") and not y.get("truncated")]
        out["benchmarks_excl_truncated"][k] = paired_stats(rf_nt, bf_nt)
        nt_r.extend(rf_nt)
        nt_b.extend(bf_nt)
    out["aggregate_all"] = paired_stats(all_r, all_b)
    out["aggregate_excl_truncated"] = paired_stats(nt_r, nt_b)
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)
    return 0


def rescore_humaneval_file(in_path: Path, out_path: Path) -> int:
    """Offline rescore of HumanEval from saved completions using prompt helper prepending."""
    data = json.loads(in_path.read_text(encoding="utf-8"))
    he_rows = data["humaneval"]
    he_items, _ = load_humaneval(len(he_rows))
    assert [it["id"] for it in he_items] == [r["id"] for r in he_rows], "HumanEval ID mismatch"
    old_pass = sum(1 for r in he_rows if r["pass"])
    new_flags = score_humaneval_sandbox(list(zip(he_items, [r["content"] for r in he_rows])))
    flipped = []
    for r, ok in zip(he_rows, new_flags):
        new_p = bool(ok) and (not bool(r.get("truncated", False)))
        if new_p != bool(r["pass"]):
            flipped.append({"id": r["id"], "old": bool(r["pass"]), "new": new_p})
        r["pass"] = new_p
    new_pass = sum(1 for r in he_rows if r["pass"])
    data["summary"]["humaneval"]["pass"] = new_pass
    data["summary"]["humaneval"]["acc"] = round(new_pass / max(len(he_rows), 1), 4)
    data["humaneval_rescore_delta"] = {
        "old_pass": old_pass,
        "old_acc": round(old_pass / max(len(he_rows), 1), 4),
        "new_pass": new_pass,
        "new_acc": round(new_pass / max(len(he_rows), 1), 4),
        "flipped": flipped,
    }
    out_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"file": str(out_path), **data["humaneval_rescore_delta"]}, indent=2), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", choices=("bfp8", "release"), default="bfp8")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--n-gsm8k", type=int, default=200)
    ap.add_argument("--n-humaneval", type=int, default=164)
    ap.add_argument("--n-ifeval", type=int, default=200)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max-tokens-gsm8k", type=int, default=1024)
    ap.add_argument("--max-tokens-humaneval", type=int, default=1536)
    ap.add_argument("--max-tokens-ifeval", type=int, default=2048)
    ap.add_argument("--port", type=int, default=8015)
    ap.add_argument("--base-url", type=str, default="")
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--compare", nargs=2, metavar=("REL_JSON", "BFP8_JSON"))
    ap.add_argument("--rescore-humaneval", type=str, default="")
    args = ap.parse_args()
    if args.rescore_humaneval:
        in_p = Path(args.rescore_humaneval)
        out_p = Path(args.out) if args.out else in_p.with_name(in_p.stem + "_rescored.json")
        return rescore_humaneval_file(in_p, out_p)
    if args.compare:
        out_p = Path(args.out) if args.out else (ROOT / "raw" / "task_accuracy_paired.json")
        return compare_builds(Path(args.compare[0]), Path(args.compare[1]), out_p)
    if not args.out:
        tag = "pilot" if args.pilot else "full"
        args.out = str(ROOT / "raw" / f"task_accuracy_{tag}_{args.build}.json")
    return run_build(args)


if __name__ == "__main__":
    raise SystemExit(main())

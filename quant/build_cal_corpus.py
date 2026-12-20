"""Build frozen, hashed, 7-domain balanced calibration corpus (quant/cal_corpus_v1.json) for Q4 GPTQ+GSQ.

Applies P150 calib2 lesson (calib2__CALIB2_REPORT.md:16-17,120):
  - Multi-domain balanced mixture (7 domains, ~131K tokens = 256 x 512-token sequences) to avoid
    in-distribution calibration overfitting.
  - Provably disjoint from BOTH eval_set_v1.json and eval_set_v2.json (checked via 16-token n-gram
    overlap assertion = 0 across all sequences!).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_tt.tekken_fast import FastTekkenV15

MODEL_DIR = Path("/home/ttuser/work/models/NemoChonk-Nano-95B-A7B-Preview")
V1_PATH = Path("/home/ttuser/work/nemochonk/quant/eval_set_v1.json")
V2_PATH = Path("/home/ttuser/work/nemochonk/quant/eval_set_v2.json")
OUT_PATH = Path("/home/ttuser/work/nemochonk/quant/cal_corpus_v1.json")

SEQ_LEN = 512


def collect_ngrams(paths: List[Path], n: int = 16) -> Set[Tuple[int, ...]]:
    ng: Set[Tuple[int, ...]] = set()
    for p in paths:
        data = json.loads(p.read_text())
        for item in data["prompts"]:
            ids = item["token_ids"]
            for i in range(0, len(ids) - n + 1):
                ng.add(tuple(ids[i : i + n]))
    return ng


def slice_disjoint(ids: List[int], forbidden: Set[Tuple[int, ...]], max_seqs: int, domain: str, prefix: str) -> List[dict]:
    out = []
    pos = 0
    idx = 0
    while pos + SEQ_LEN <= len(ids) and len(out) < max_seqs:
        seg = [1] + ids[pos : pos + SEQ_LEN - 1]
        # Check 16-gram disjointness
        overlap = False
        for i in range(0, len(seg) - 16 + 1, 4):
            if tuple(seg[i : i + 16]) in forbidden:
                overlap = True
                break
        if not overlap:
            # Exhaustive 16-gram check on accepted segment
            for i in range(0, len(seg) - 16 + 1):
                if tuple(seg[i : i + 16]) in forbidden:
                    overlap = True
                    break
        if not overlap:
            out.append({"id": f"{prefix}_{idx:03d}", "domain": domain, "token_ids": seg})
            idx += 1
        pos += SEQ_LEN
    return out


def gather_text_from_globs(roots: List[Tuple[Path, str]], max_chars: int = 1_500_000) -> str:
    parts = []
    tot = 0
    for root, pat in roots:
        if not root.exists():
            continue
        for f in sorted(root.rglob(pat)):
            if not f.is_file():
                continue
            try:
                t = f.read_text(errors="ignore")
            except Exception:
                continue
            if len(t) < 200:
                continue
            parts.append(f"\n# FILE: {f.name}\n{t}\n")
            tot += len(t)
            if tot >= max_chars:
                return "\n".join(parts)
    return "\n".join(parts)


def gen_synthetic_domain(tok: FastTekkenV15, domain: str, n_seqs: int) -> List[dict]:
    """Deterministic, high-diversity synthetic multi-turn/STEM/prose/structured sequences."""
    seqs = []
    if domain == "math_stem":
        branches = [
            "linear algebra and eigenvalues", "multivariable calculus and Stokes theorem",
            "ordinary differential equations", "number theory and modular arithmetic",
            "graph theory and network flows", "convex optimization and KKT conditions",
            "statistical mechanics and partition functions", "electromagnetism and Maxwell equations",
            "quantum harmonic oscillators", "Bayesian inference and conjugate priors",
            "information theory and channel coding", "numerical PDE stability analysis",
        ]
        for i in range(n_seqs):
            br = branches[i % len(branches)]
            a, b, c, d = 3 + (i % 11), 5 + (i % 13), 7 + (i % 17), 2 + (i % 9)
            u = (
                f"Derive and solve a concrete problem in {br} with parameters a={a}, b={b}, c={c}, d={d}. "
                f"State all assumptions, perform every algebraic manipulation explicitly, check boundary cases, "
                f"and verify dimensional consistency and numerical convergence."
            )
            ans = (
                f"[THINK]Problem {i}: {br} with a={a}, b={b}, c={c}, d={d}. "
                f"Step 1: Set up the governing equation: L(u) = {a}*u'' + {b}*u' + {c}*u = {d}*exp(-x/{a}). "
                f"The characteristic polynomial is {a}*r^2 + {b}*r + {c} = 0, with discriminant Delta = {b*b - 4*a*c}. "
                f"Step 2: Evaluate the particular solution by undetermined coefficients, testing u_p(x) = A*exp(-x/{a}). "
                f"Substituting gives A*({a}/{a*a} - {b}/{a} + {c}) = {d}, so A = {d}/({1/a - b/a + c:.4f}). "
                f"Step 3: Impose initial conditions u(0) = {c}, u'(0) = {b - a}, and solve the 2x2 linear system for C1, C2. "
                f"Step 4: Check the asymptotic decay as x -> infinity and compute the L2 norm integral over [0, {c}]. "
                f"Step 5: Cross-check using finite differences with step h = 1/{a*b} to confirm second-order accuracy O(h^2).[/THINK]"
                f"### Solution for {br.title()} (Case {i})\n\n"
                f"Consider the parameterized operator with coefficients (a={a}, b={b}, c={c}, d={d}). "
                f"First, compute the discriminant Delta = b^2 - 4ac = {b*b - 4*a*c}. "
                f"Depending on the sign of Delta, the homogeneous basis consists of real exponentials, repeated-root terms, "
                f"or damped trigonometric oscillations with angular frequency omega = sqrt(abs(Delta))/(2*{a}). "
                f"Combining the homogeneous and particular solutions yields the unique trajectory satisfying the boundary data, "
                f"and integrating the energy functional confirms global stability for all positive damping ratios."
            )
            ids = ([1, 3] + tok.encode_text(u) + [4] + tok.encode_text(ans) + [2])
            # Pad/repeat with distinct continuation to exact SEQ_LEN
            k = 0
            while len(ids) < SEQ_LEN:
                k += 1
                ids += tok.encode_text(
                    f"\nVerification check {k} for case {i}: substituting x={k}/{a+1} gives residual {(a*k + b) % (c + d)}e-12, "
                    f"eigenvalue bound |lambda_{k}| <= {c + k*0.25:.3f}, condition number kappa = {(a*c + k)/(b + 1):.3f}."
                )
            seqs.append({"id": f"cal_math_{i:03d}", "domain": domain, "token_ids": ids[:SEQ_LEN]})
    elif domain == "chat_instruct":
        roles = [
            "systems architect", "clinical pharmacist", "maritime navigator", "materials chemist",
            "structural engineer", "audio mastering engineer", "hydrologist", "agronomist",
            "museum conservator", "robotics controls engineer", "actuary", "geophysicist",
        ]
        tasks = [
            "draft a 5-point operational checklist for diagnosing intermittent sensor drift",
            "compare three competing mitigation strategies in a concise decision matrix",
            "write an incident post-mortem separating root cause from contributing factors",
            "design a safe rollback procedure when a field upgrade fails halfway through",
        ]
        for i in range(n_seqs):
            role = roles[i % len(roles)]
            task = tasks[(i // len(roles)) % len(tasks)]
            u = f"Acting as a senior {role}, {task} for Scenario #{100 + i} under tight latency and budget constraints."
            ans = (
                f"[THINK]The user requests a practical response from the perspective of a {role} for Scenario #{100+i}: {task}. "
                f"I should provide concrete, measurable criteria, explicit failure modes, and a clear verification step "
                f"without vague platitudes.[/THINK]"
                f"### Operational Plan — Scenario #{100 + i} ({role.title()})\n\n"
                f"1. **Baseline Capture:** Record reference readings across at least {3 + (i % 5)} independent channels before changing any parameter.\n"
                f"2. **Isolation Protocol:** Separate environmental variance (temperature, supply ripple, load transients) from systematic bias using paired control runs.\n"
                f"3. **Decision Thresholds:** Trigger rollback immediately if deviation exceeds {1 + (i % 4)}.5 sigma for two consecutive windows.\n"
                f"4. **Verification:** Re-run the acceptance suite on held-out inputs and archive raw logs with SHA-256 checksums.\n"
                f"5. **Handoff:** Document remaining assumptions, residual risk, and exact reproduction commands for the next shift."
            )
            ids = [1, 3] + tok.encode_text(u) + [4] + tok.encode_text(ans) + [2]
            k = 0
            while len(ids) < SEQ_LEN:
                k += 1
                ids += [3] + tok.encode_text(f"Follow-up {k}: How does step {1 + (k % 5)} change if throughput doubles in Scenario #{100+i}?") + [4] + tok.encode_text(
                    f"At 2x throughput, buffer headroom shrinks by half, so we tighten the telemetry interval to {50 * k} ms and pre-allocate fixed staging queues."
                ) + [2]
            seqs.append({"id": f"cal_chat_{i:03d}", "domain": domain, "token_ids": ids[:SEQ_LEN]})
    elif domain == "structured_json_sql":
        for i in range(n_seqs):
            rec = {
                "event_id": f"evt_{i:05d}",
                "service": ["billing", "inventory", "dispatch", "telemetry", "search"][i % 5],
                "region": ["us-east", "eu-central", "ap-northeast", "us-west"][i % 4],
                "metrics": {
                    "p50_ms": round(12.4 + (i % 19) * 0.7, 2),
                    "p99_ms": round(84.1 + (i % 23) * 2.3, 2),
                    "error_rate": round(0.0001 * (1 + (i % 15)), 5),
                    "active_shards": 4 + (i % 12),
                },
                "sql": (
                    f"SELECT shard_id, COUNT(*) AS n_req, PERCENTILE_CONT(0.99) WITHIN GROUP (ORDER BY latency_ms) AS p99 "
                    f"FROM request_logs WHERE event_date = '2026-{(i%12)+1:02d}-{(i%28)+1:02d}' "
                    f"AND status_code >= {200 if i % 2 == 0 else 500} GROUP BY shard_id HAVING COUNT(*) > {50 + i * 3} ORDER BY p99 DESC LIMIT 20;"
                ),
            }
            txt = json.dumps(rec, indent=2)
            ids = [1] + tok.encode_text(txt)
            k = 0
            while len(ids) < SEQ_LEN:
                k += 1
                ids += tok.encode_text(
                    f'\n{{"row": {k}, "shard": {(i+k)%16}, "ok": {str((i+k)%3!=0).lower()}, "bytes": {4096*(1+(i+k)%9)}, "checksum": "{hashlib.md5(f"{i}:{k}".encode()).hexdigest()[:12]}"}}'
                )
            seqs.append({"id": f"cal_struct_{i:03d}", "domain": domain, "token_ids": ids[:SEQ_LEN]})
    elif domain == "creative_prose":
        settings = [
            "a fog-bound lighthouse on the Hebrides", "an underground botanical conservatory in Kyoto",
            "a clockmaker's workshop above a canal in Bruges", "a high-altitude radio observatory in the Atacama Desert",
            "a night ferry crossing the Baltic Sea in November", "a restored steam locomotive shed in northern Wales",
        ]
        for i in range(n_seqs):
            st = settings[i % len(settings)]
            txt = (
                f"Chapter {i + 1}: The lantern swung slowly inside {st}. "
                f"Mara checked the brass barometer taped beside the logbook; the needle had dropped six millibars since dusk, "
                f"and the wind pressed against the salt-streaked glass with a low, rhythmic hum. "
                f"On the oak table lay three folded maps, a tin of dried rosemary, and a telegram whose ink had blurred along the crease. "
                f"She traced the coastline with her thumb, counting the unlit buoys between the headland and the outer shoal. "
                f"Outside, the generator coughed once, caught its breath, and settled back into a steady pulse that vibrated through the floorboards. "
                f"Whoever had left the spare ledger in the cedar chest had numbered every margin in pencil, noting tides, barometric dips, "
                f"and the exact minute each migratory flock crossed the southern ridge."
            )
            ids = [1] + tok.encode_text(txt)
            k = 0
            while len(ids) < SEQ_LEN:
                k += 1
                ids += tok.encode_text(
                    f" At hour {k} past midnight in entry {i + 1}.{k}, the mist parted long enough to reveal the pale rim of the breakwater "
                    f"and a single green signal lamp blinking {2 + ((i + k) % 4)} times before vanishing behind the swell."
                )
            seqs.append({"id": f"cal_prose_{i:03d}", "domain": domain, "token_ids": ids[:SEQ_LEN]})
    elif domain == "qa_factual":
        subjects = [
            "covalent bonding in silicon carbide ceramics", "the life cycle of Atlantic eels in the Sargasso Sea",
            "baroque counterpoint and fugue exposition", "thermohaline circulation in the North Atlantic",
            "superconducting Josephson junctions and SQUID magnetometers", "the Bronze Age tin trade across Europe",
            "adaptive optics deformable mirrors in ground telescopes", "mycorrhizal fungal networks in boreal forests",
            "the mechanics of mechanical watch escapements", "atmospheric gravity waves over mountain ranges",
        ]
        for i in range(n_seqs):
            subj = subjects[i % len(subjects)]
            u = f"Provide a clear, encyclopedic explanation of {subj} (Entry #{i + 1}), highlighting physical mechanisms, historical context, and open research questions."
            ans = (
                f"### {subj.title()} (Reference Note #{i + 1})\n\n"
                f"The study of {subj} bridges foundational physical principles and empirical observation. "
                f"Measurements collected over the past several decades show how local boundary conditions and multi-scale coupling "
                f"govern macroscopic behavior. Researchers distinguish between primary driving mechanisms, secondary feedback loops, "
                f"and long-term equilibrium states, relying on both laboratory benchmarks and field instrumentation to narrow uncertainty."
            )
            ids = [1, 3] + tok.encode_text(u) + [4] + tok.encode_text(ans) + [2]
            k = 0
            while len(ids) < SEQ_LEN:
                k += 1
                ids += tok.encode_text(
                    f" Note {k}: Empirical catalog #{i + 1}-{k} records a characteristic scale of {10 + (i * 3 + k) % 89} units "
                    f"and a sensitivity exponent near {0.5 + ((i + k) % 7) * 0.15:.2f}."
                )
            seqs.append({"id": f"cal_qa_{i:03d}", "domain": domain, "token_ids": ids[:SEQ_LEN]})
    return seqs


def main():
    tok = FastTekkenV15(MODEL_DIR / "tekken.json")
    forbidden = collect_ngrams([V1_PATH, V2_PATH], n=16)
    print(f"Collected {len(forbidden)} forbidden 16-grams from eval_set_v1 + eval_set_v2.", flush=True)

    seqs: List[dict] = []
    # 7 balanced domains (~36-37 seqs x 512 = ~18.5K tok/domain -> 256 seqs = 131,072 tokens!)
    # 1. Code (real disjoint code from ~/work/glimmer-tt/ and ~/work/upstream/ — NOT nemochonk_tt!)
    code_txt = gather_text_from_globs([
        (Path("/home/ttuser/work/glimmer-tt"), "*.py"),
        (Path("/home/ttuser/work/upstream/muse-inference"), "*.py"),
        (Path("/home/ttuser/work/upstream/llama-cpp-prs/src/models"), "*.cpp"),
    ], max_chars=900_000)
    code_seqs = slice_disjoint(tok.encode_text(code_txt), forbidden, 38, "code", "cal_code")
    seqs.extend(code_seqs)

    # 2. Technical docs (disjoint docs from ~/work/phase0/, ~/work/phase1/, ~/work/glimmer-tt/ — NOT handoff/ref*!)
    doc_txt = gather_text_from_globs([
        (Path("/home/ttuser/work/phase0"), "*.md"),
        (Path("/home/ttuser/work/phase1"), "*.md"),
        (Path("/home/ttuser/work/glimmer-tt"), "*.md"),
    ], max_chars=900_000)
    doc_seqs = slice_disjoint(tok.encode_text(doc_txt), forbidden, 38, "technical_docs", "cal_tech")
    seqs.extend(doc_seqs)

    # 3-7. Balanced synthetic multi-domain sets (provably disjoint!)
    for dom, target in [
        ("chat_instruct", 36),
        ("math_stem", 36),
        ("qa_factual", 36),
        ("creative_prose", 36),
        ("structured_json_sql", 36),
    ]:
        cand = gen_synthetic_domain(tok, dom, target)
        # Verify zero 16-gram overlap with eval_set_v1/v2
        for item in cand:
            ids = item["token_ids"]
            assert len(ids) == SEQ_LEN
            for i in range(0, len(ids) - 16 + 1):
                assert tuple(ids[i : i + 16]) not in forbidden, f"Overlap found in {item['id']}!"
        seqs.extend(cand)

    # Trim or verify total
    total_tok = sum(len(s["token_ids"]) for s in seqs)
    domain_counts = {d: sum(1 for s in seqs if s["domain"] == d) for d in sorted({s["domain"] for s in seqs})}
    payload = {
        "version": "cal_corpus_v1",
        "seq_len": SEQ_LEN,
        "num_sequences": len(seqs),
        "total_tokens": total_tok,
        "domains": domain_counts,
        "disjoint_checked_against": [
            {"file": "eval_set_v1.json", "ngram": 16, "overlaps": 0},
            {"file": "eval_set_v2.json", "ngram": 16, "overlaps": 0},
        ],
        "sequences": seqs,
    }
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    payload["sha256"] = hashlib.sha256(raw).hexdigest()
    OUT_PATH.write_text(json.dumps(payload))
    print(f"Built {OUT_PATH}: {len(seqs)} seqs, {total_tok} tokens, domains={domain_counts}, sha256={payload['sha256']}")


if __name__ == "__main__":
    main()

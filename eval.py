import json
import re
import time
from pathlib import Path
import pymupdf
from graph import run_query
from ingest import PDF_DIR

CITATION_RE = re.compile(r"\[([^,\]]+\.pdf)\s*,\s*Page\s*(\d+)\]", re.IGNORECASE)
WORD_RE = re.compile(r"[a-zA-Z0-9\u0900-\u097F]{3,}")

STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "are", "was",
    "were", "have", "has", "had", "not", "but", "you", "your", "can",
    "will", "per", "under", "into", "also", "only", "hai", "hain",
    "liye", "mein", "aur", "kya", "kitna", "kitni", "kaise", "kaun",
}

ABSTENTION_MARKERS = (
    "not mentioned",
    "not in the",
    "not provided",
    "no information",
    "nahi diya",
    "nahi hai",
    "nahi milti",
    "shamil nahi",
    "uplabdh nahi",
    "उल्लेख नहीं",
    "मौजूद नहीं",
    "नहीं दी गई",
)


TEST_CASES = [
    {
        "id": "pmk_amount",
        "type": "answerable",
        "question": "PM Kisan me ek saal me kitna paisa aur kitni kist milti hai?",
        "expected_source": "pm_kisan_guidelines.pdf",
        "expected_terms": ["6000", "6,000", "2000", "2,000"],
    },
    {
        "id": "pmk_family_def",
        "type": "answerable",
        "question": "PM Kisan guidelines me landholder farmer family ki definition kya hai?",
        "expected_source": "pm_kisan_guidelines.pdf",
        "expected_terms": ["husband", "wife", "minor"],
    },
    {
        "id": "pmk_aadhaar",
        "type": "answerable",
        "question": "Kya PM Kisan ke liye Aadhaar card zaroori hai?",
        "expected_source": "pm_kisan_guidelines.pdf",
        "expected_terms": ["aadhaar"],
    },
    {
        "id": "pmk_exclusion",
        "type": "answerable",
        "question": "PM Kisan me kaunse log ya categories ineligible (excluded) hain?",
        "expected_source": "pm_kisan_guidelines.pdf",
        "expected_terms": ["income tax", "constitutional", "exclusion"],
    },
    {
        "id": "pmk_installment_gap",
        "type": "answerable",
        "question": "PM Kisan ki teen kisten har kitne mahine me aati hain?",
        "expected_source": "pm_kisan_guidelines.pdf",
        "expected_terms": ["four", "4", "month"],
    },
    {
        "id": "ab_70_cover",
        "type": "answerable",
        "question": "70 saal se upar ke senior citizens ke liye Ayushman Bharat me kitna health cover milta hai?",
        "expected_source": "ayushman_70_plus.pdf",
        "expected_terms": ["5 lakh", "5,00,000"],
    },
    {
        "id": "ab_70_income",
        "type": "answerable",
        "question": "Kya 70 saal ya usse upar ke senior citizens ke liye AB PM-JAY me income limit hai?",
        "expected_source": "ayushman_70_plus.pdf",
        "expected_terms": ["irrespective", "income", "70"],
    },
    {
        "id": "ab_70_existing_family",
        "type": "answerable",
        "question": "Agar parivar pehle se AB PM-JAY me covered hai to 70+ senior citizen ko kitna extra top-up cover milta hai?",
        "expected_source": "ayushman_70_plus.pdf",
        "expected_terms": ["top-up", "5 lakh"],
    },
    {
        "id": "ab_70_ekyc",
        "type": "answerable",
        "question": "70+ senior citizens ke Ayushman card ke liye Aadhaar e-KYC kaise hota hai?",
        "expected_source": "ayushman_70_plus.pdf",
        "expected_terms": ["aadhaar", "kyc"],
    },
    {
        "id": "ab_70_other_scheme",
        "type": "answerable",
        "question": "CGHS ya ECHS wale 70+ senior citizens ke liye Ayushman Bharat me kya option hai?",
        "expected_source": "ayushman_70_plus.pdf",
        "expected_terms": ["cghs", "echs"],
    },
    {
        "id": "oos_passport",
        "type": "unanswerable",
        "question": "Tatkal passport banwane ki sarkari fees kitni hai?",
        "expected_source": None,
        "expected_terms": [],
    },
    {
        "id": "oos_driving_license",
        "type": "unanswerable",
        "question": "UP me learning driving license ke liye online slot kaise book karein?",
        "expected_source": None,
        "expected_terms": [],
    },
]


def load_pdf_pages() -> dict[tuple[str, int], str]:
    pages: dict[tuple[str, int], str] = {}
    for pdf_path in sorted(PDF_DIR.glob("*.pdf")):
        with pymupdf.open(pdf_path) as doc:
            for page_no, page in enumerate(doc, start=1):
                pages[(pdf_path.name.lower(), page_no)] = page.get_text("text").lower()
    return pages


def content_tokens(text: str) -> set[str]:
    return {
        tok.lower()
        for tok in WORD_RE.findall(text)
        if tok.lower() not in STOPWORDS
    }


def evaluate(pause_s: float = 2.0) -> dict:
    pdf_pages = load_pdf_pages()

    answerable_total = 0
    retrieval_hits = 0
    reciprocal_ranks = []
    term_hits = 0

    total_citations = 0
    retrieved_match_citations = 0
    page_supported_citations = 0

    unanswerable_total = 0
    abstention_hits = 0
    latencies = []
    details = []

    for idx, case in enumerate(TEST_CASES, start=1):
        print(f"[{idx}/{len(TEST_CASES)}] Evaluating {case['id']}...")
        result = run_query(case["question"], history=[])
        answer = result.get("final_answer", "")
        docs = result.get("docs", [])
        latency = float(result.get("latency_s", 0.0))
        latencies.append(latency)

        retrieved_pairs = {
            (str(d.get("source", "")).lower(), int(d.get("page", 0)))
            for d in docs
            if str(d.get("page", "")).isdigit()
        }

        case_retrieved_ok = 0
        case_supported_ok = 0
        matches = list(CITATION_RE.finditer(answer))
        prev_end = 0
        for m in matches:
            src = m.group(1).lower()
            page_no = int(m.group(2))
            claim_span = answer[prev_end : m.start()]
            prev_end = m.end()

            total_citations += 1
            if (src, page_no) in retrieved_pairs:
                retrieved_match_citations += 1
                case_retrieved_ok += 1

            raw_page = pdf_pages.get((src, page_no), "")
            claim_words = content_tokens(claim_span)
            if raw_page and claim_words:
                overlap = sum(1 for w in claim_words if w in raw_page) / len(claim_words)
                if overlap >= 0.25:
                    page_supported_citations += 1
                    case_supported_ok += 1

        row = {
            "id": case["id"],
            "type": case["type"],
            "mode": result.get("mode", ""),
            "latency_s": latency,
            "citations_total": len(matches),
            "citations_in_retrieved": case_retrieved_ok,
            "citations_page_supported": case_supported_ok,
        }

        if case["type"] == "answerable":
            answerable_total += 1
            target = case["expected_source"].lower()
            first_rank = next(
                (
                    rank
                    for rank, d in enumerate(docs, start=1)
                    if str(d.get("source", "")).lower() == target
                ),
                0,
            )
            hit = first_rank > 0
            retrieval_hits += int(hit)
            reciprocal_ranks.append(1.0 / first_rank if hit else 0.0)

            ans_low = answer.lower()
            term_ok = any(t.lower() in ans_low for t in case["expected_terms"])
            term_hits += int(term_ok)

            row["retrieval_hit"] = hit
            row["first_hit_rank"] = first_rank or None
            row["expected_term_found"] = term_ok
        else:
            unanswerable_total += 1
            ans_low = answer.lower()
            abstained = any(marker in ans_low for marker in ABSTENTION_MARKERS)
            abstention_hits += int(abstained)
            row["abstained"] = abstained

        details.append(row)
        if idx < len(TEST_CASES) and pause_s > 0:
            time.sleep(pause_s)

    summary = {
        "total_cases": len(TEST_CASES),
        "retrieval_hit_rate_at_5_pct": round(
            100.0 * retrieval_hits / max(answerable_total, 1), 1
        ),
        "mrr_at_5": round(
            sum(reciprocal_ranks) / max(len(reciprocal_ranks), 1), 3
        ),
        "expected_term_match_pct": round(
            100.0 * term_hits / max(answerable_total, 1), 1
        ),
        "citation_in_context_pct": round(
            100.0 * retrieved_match_citations / max(total_citations, 1), 1
        )
        if total_citations
        else 0.0,
        "citation_page_supported_pct": round(
            100.0 * page_supported_citations / max(total_citations, 1), 1
        )
        if total_citations
        else 0.0,
        "total_citations_checked": total_citations,
        "abstention_rate_pct": round(
            100.0 * abstention_hits / max(unanswerable_total, 1), 1
        ),
        "avg_latency_s": round(sum(latencies) / max(len(latencies), 1), 2),
    }

    report = {"summary": summary, "cases": details}
    Path("eval_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    out = evaluate()
    s = out["summary"]
    print("\n=== RAG Benchmark v2 Summary ===")
    print(f"Retrieval Hit@5        : {s['retrieval_hit_rate_at_5_pct']}%")
    print(f"MRR@5                  : {s['mrr_at_5']}")
    print(f"Expected Term Match    : {s['expected_term_match_pct']}%")
    print(
        f"Citation In-Context    : {s['citation_in_context_pct']}% "
        f"({s['total_citations_checked']} citations)"
    )
    print(f"Citation Page-Supported: {s['citation_page_supported_pct']}%")
    print(f"Abstention Rate        : {s['abstention_rate_pct']}%")
    print(f"Avg Latency            : {s['avg_latency_s']}s")
    print("Saved detailed report to eval_report.json")

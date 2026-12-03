"""Generate realistic multi-page sample PDFs in data/ for offline testing & benchmarking."""

from __future__ import annotations

from pathlib import Path
import pymupdf


DATA_DIR = Path(__file__).resolve().parent.parent / "data"


DOCS = {
    "bank_tariffs_2026.pdf": [
        (
            "ACME Bank — Corporate & Retail Tariffs (2026 Edition)\n\n"
            "Section 1. Account Maintenance & Cards\n"
            "1.1 Standard checking account maintenance is free of charge when the average monthly "
            "balance exceeds $1,500. Otherwise, a monthly fee of $12 applies.\n"
            "1.2 Premium Visa Infinite card issuance costs $0 for payroll clients and $45 one-time "
            "for standard clients. Annual maintenance is $120.\n"
            "1.3 ATM cash withdrawals at partner ATMs are free up to $3,000 per month. Above $3,000, "
            "a 1.5% commission applies (minimum $3 per transaction)."
        ),
        (
            "Section 2. Domestic & International Transfers\n"
            "2.1 Instant domestic transfers via Faster Payments System are free up to $10,000 per month; "
            "above that threshold, a 0.5% fee applies (capped at $25).\n"
            "2.2 International SWIFT wire transfers in USD or EUR carry a 1.0% commission "
            "(minimum $30, maximum $250). Correspondent bank fees are charged separately under OUR/SHA rules.\n"
            "2.3 Currency conversion spread for standard accounts is 1.2% above the interbank rate; "
            "for Premium accounts, the spread is reduced to 0.4%."
        ),
        (
            "Section 3. Credit Lines & Overdraft Terms\n"
            "3.1 Grace period for credit cards is up to 55 calendar days on POS purchases and online payments. "
            "Cash advances and quasi-cash transfers are excluded from the grace period.\n"
            "3.2 Standard APR after the grace period is 21.9% per annum. Penalty interest for overdue "
            "minimum payments is 0.1% per day on the overdue principal.\n"
            "3.3 Early loan repayment is permitted at any time without penalties or hidden commissions."
        ),
    ],
    "infosec_policy_2026.pdf": [
        (
            "Internal Information Security & AI Usage Policy\n\n"
            "Section 1. Data Classification\n"
            "1.1 Confidential Data includes customer PII, financial contracts, credit scoring models, "
            "and internal source code.\n"
            "1.2 Public Data includes published marketing brochures, press releases, and open-source docs.\n"
            "1.3 Employees must never upload Confidential Data to external cloud LLM APIs (e.g., public "
            "chatbots) without an approved enterprise Data Processing Agreement (DPA)."
        ),
        (
            "Section 2. Local AI & Offline Inference Requirements\n"
            "2.1 Approved offline RAG tools (such as LocalDoc running on llama.cpp) may process "
            "Confidential Data strictly on encrypted local workstations with no outbound network calls.\n"
            "2.2 All local model weights must be verified via SHA-256 checksums before deployment.\n"
            "2.3 Access logs and query audit trails must be retained locally for 90 days."
        ),
        (
            "Section 3. Incident Response & Reporting\n"
            "3.1 Any suspected data leak or unauthorized cloud upload must be reported to the Security "
            "Operations Center (SOC) within 2 hours of discovery.\n"
            "3.2 Workstations running local inference must enforce full-disk encryption (LUKS or BitLocker) "
            "and automatic screen lock after 5 minutes of inactivity."
        ),
    ],
}


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for filename, pages in DOCS.items():
        pdf_path = DATA_DIR / filename
        doc = pymupdf.open()
        for page_idx, text in enumerate(pages, start=1):
            page = doc.new_page()
            rect = pymupdf.Rect(50, 50, 545, 790)
            page.insert_textbox(rect, text, fontsize=11, fontname="helv")
            footer_rect = pymupdf.Rect(50, 800, 545, 830)
            page.insert_textbox(footer_rect, f"{filename} — Page {page_idx}", fontsize=9, fontname="helv")
        doc.save(pdf_path)
        doc.close()
        print(f"Created {pdf_path} ({len(pages)} pages)")


if __name__ == "__main__":
    main()

"""
Legal Contract Reviewer — Multi-Agent System
Built with LangGraph + LangChain + ChatOpenAI
8 Agents: Classifier → Extractor → Risk Analyzer → Compliance → Comparison → Writer → Reviewer → Finalizer
"""

import os
import operator
from typing import TypedDict, Annotated, List, Optional
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, END

load_dotenv()

def get_language_instruction(state: dict) -> str:
    """Returns language instruction for all agents"""
    lang = state.get('language', 'Arabic')
    if lang == 'Arabic':
        return """CRITICAL: You must write your ENTIRE response in Arabic only.
Do not use any English words, phrases, or sentences.
Even technical terms must be translated to Arabic.
The user selected Arabic as their language."""
    else:
        return """Write your entire response in English only."""

# ─── LLM Setup ───
llm = ChatOpenAI(model="gpt-4o", temperature=0.1)
llm_classifier = ChatOpenAI(model="gpt-4o", temperature=0)

# ─── State Definition ───
class ContractState(TypedDict):
    contract_text: str
    language: str
    contract_type: str
    clauses: str
    risk_analysis: str
    compliance_report: str
    comparison_report: str
    draft_report: str
    review_feedback: str
    review_score: int           # نتيجة الـ reviewer من 100
    review_count: int           # عدد مرات الـ loop
    final_report: str
    error: Optional[str]
    skip_classifier: Optional[bool]


# ═══════════════════════════════════════════
# AGENT 1: Contract Classifier
# ═══════════════════════════════════════════
def classify_contract(state: ContractState) -> dict:
    """Detects the type of contract — skips if already provided by user."""
    if state.get("skip_classifier") and state.get("contract_type"):
        return {
            "contract_type": f"CONTRACT TYPE: {state['contract_type']}\nPARTIES: As identified in the document\nSUMMARY: Contract type was selected by the user."
        }
    try:
        # Use GPT-4o for classification — most critical step
        response = llm_classifier.invoke([
            SystemMessage(content="""You are an expert legal document classifier with deep knowledge of contract law across multiple jurisdictions.

Your task is to analyze the provided contract text and accurately determine:
1. The EXACT type of contract
2. The full names of all parties involved
3. The governing jurisdiction/law (if mentioned)
4. A precise 3-sentence summary of what the contract covers
5. The language the contract is written in

Contract types you must choose from (pick the most specific match):
- Employment Agreement
- Residential Lease Agreement
- Commercial Lease Agreement
- Construction Contract
- Business Partnership Agreement
- Non-Disclosure Agreement (NDA)
- SaaS / Software Subscription Agreement
- Consulting Services Agreement
- Property Sale Agreement
- Commercial Agency Agreement
- Freelance / Independent Contractor Agreement
- Loan Agreement
- Distribution Agreement
- Franchise Agreement
- Joint Venture Agreement
- Service Level Agreement (SLA)
- Supply Agreement
- License Agreement
- Settlement Agreement
- Other (specify clearly)

Instructions:
- Read the FULL text carefully before deciding
- Do NOT guess — base your answer only on what is written in the contract
- If the contract contains elements of multiple types, choose the PRIMARY type
- Pay special attention to: title, parties' roles, obligations, payment terms, and duration

Respond ONLY in this exact format:
CONTRACT TYPE: [exact type from the list above]
PARTIES: [Party 1 full name and role] and [Party 2 full name and role]
JURISDICTION: [governing law/country/state if mentioned, otherwise: Not specified]
LANGUAGE: [Arabic / English / Other]
SUMMARY: [3 precise sentences describing what this contract covers, the main obligations of each party, and the key terms]"""),
            HumanMessage(content=f"Classify this contract carefully:\n\n{state['contract_text'][:6000]}")
        ])
        return {"contract_type": response.content}
    except Exception as e:
        return {"error": f"Classification failed: {str(e)}"}



# ═══════════════════════════════════════════
# PYTHON PRE-SCANNER — Runs BEFORE LLM
# Guarantees warning word detection
# ═══════════════════════════════════════════
WARNING_WORDS = {
    # English
    "notwithstanding": "cancels everything before it",
    "regardless of": "disconnects penalty from actual harm",
    "at any time": "unlimited unilateral power",
    "as updated from time to time": "hidden unilateral modification right",
    "at sole discretion": "removes all checks on one party",
    "flat charge": "fixed fee regardless of actual condition",
    "minimum charge": "fixed fee regardless of actual condition",
    "constitutes acceptance": "silence or continued use = agreement",
    "including publicly available": "expands confidentiality to everything",
    "sole and exclusive remedy": "CALCULATE: what is the actual dollar cap?",
    "non-cancellable": "customer owes full remaining term if they exit",
    "immediately suspend": "access cut without warning",
    "irrevocably waives": "permanent right waiver — class action etc.",
    "preceding 3 months": "liability cap — CALCULATE actual dollar amount",
    "preceding 6 months": "liability cap — CALCULATE actual dollar amount",
    "structural elements": "tenant must fix building structure",
    "shall be communicated": "notification is NOT consent",
    # Arabic
    "مهما بلغت المدة": "unlimited time/scope waiver",
    "لا يُلزم": "does not bind — obligation elimination",
    "لا يلزم": "does not bind — obligation elimination",
    "ابتدائي": "preliminary framing — may not bind seller",
    "تحددها الشركة": "unilateral fee determination by stronger party",
    "دون الرجوع": "unilateral modification without consent",
    "بصرف النظر عن": "regardless of — disconnects from actual harm",
    "فوراً وبدون إجراء قضائي": "immediate enforcement without courts",
    "بقرار من مجلس الإدارة": "seller/employer controls dispute resolution",
    "يعد إخلالاً بالعقد": "objecting to changes = breach of contract",
    "وقت التوثيق": "hidden future cost determined later",
    "غير قابل للإلغاء": "non-cancellable — CALCULATE exit cost",
    "يتجدد تلقائياً": "auto-renews — check notice period",
    "تعليق الوصول فوراً": "immediate suspension without notice",
    "الحل الوحيد والحصري": "sole remedy — CALCULATE dollar cap",
    "حذف البيانات نهائياً": "permanent data deletion — check timeline",
    "الأشهر الثلاثة السابقة": "3-month liability cap — CALCULATE dollar amount",
    "يتنازل نهائياً": "irrevocable waiver — class action etc.",
    "لا ينص العقد على": "contract admits its own gap — intentional ambiguity",
    "لم يحدد العقد": "contract admits its own gap",
    "مستقبلي": "future locations — non-compete auto-expands",
    "أو غير متعلقة به": "IP extends to ALL domains of employee life",
    "استمرار الموظف يُعدّ قبولاً": "continued employment = silent consent to ANY change",
    "ولا تخضع لاختصاص المحاكم": "cross-clause court cancellation",
    "في أي وقت خلال فترة التعاقد": "IP claims all hours including personal time",
    "باستخدام أدوات الموظف الشخصية": "IP extends to personal equipment",
    "بما في ذلك إنهاء الشركة دون مبرر": "non-compete survives wrongful termination",
}

def pre_scan_contract(contract_text: str) -> str:
    """
    Python-level pre-scan that finds ALL warning phrases before the LLM sees the contract.
    Returns a structured report of findings guaranteed to be in the LLM context.
    """
    text_lower = contract_text.lower()
    found = []
    
    for phrase, meaning in WARNING_WORDS.items():
        phrase_lower = phrase.lower()
        if phrase_lower in text_lower:
            # Find exact quote with context
            idx = text_lower.find(phrase_lower)
            start = max(0, idx - 100)
            end = min(len(contract_text), idx + len(phrase) + 100)
            context = contract_text[start:end].strip().replace("\n", " ")
            found.append({
                "phrase": phrase,
                "meaning": meaning,
                "context": f"...{context}...",
                "position": "early" if idx < len(contract_text) * 0.5 else "late"
            })
    
    if not found:
        return "PRE-SCAN RESULT: No warning phrases detected."
    
    result = f"⚠️ PRE-SCAN FOUND {len(found)} WARNING PHRASE(S) — EACH MUST BE ANALYZED:\n\n"
    for i, item in enumerate(found, 1):
        result += f"WARNING {i}: \"{item['phrase']}\"\n"
        result += f"  Meaning: {item['meaning']}\n"
        result += f"  Found in: {item['context']}\n"
        result += f"  Location: {item['position']} section of contract\n\n"
    
    result += f"\n\n══════════════ ENFORCEMENT ══════════════\n"
    result += f"TOTAL WARNINGS FOUND: {len(found)}\n"
    result += f"EACH WARNING MUST APPEAR IN YOUR OUTPUT AS A SEPARATE ANALYZED ITEM.\n"
    result += f"YOUR OUTPUT MUST CONTAIN AT LEAST {len(found)} DANGER FINDINGS.\n"
    result += f"If your output contains fewer than {len(found)} findings, it is INCOMPLETE.\n"
    result += f"If your output uses the word 'typically' or 'usually' even once, it is REJECTED.\n"
    result += f"For EACH warning: quote the exact text from the contract, calculate the financial impact.\n"
    
    return result



# ═══════════════════════════════════════════
# ARABIC NUMBER CONVERTER + SAAS FINANCIAL CALCULATOR
# Runs BEFORE LLM — guarantees numbers in report
# ═══════════════════════════════════════════
import re

ARABIC_NUMBER_MAP = {
    "واحد": 1, "اثنان": 2, "اثنين": 2, "ثلاثة": 3, "أربعة": 4,
    "خمسة": 5, "ستة": 6, "سبعة": 7, "ثمانية": 8, "تسعة": 9,
    "عشرة": 10, "خمسة عشر": 15, "عشرون": 20, "خمسة وعشرون": 25,
    "ثلاثون": 30, "أربعون": 40, "خمسون": 50, "ستون": 60,
    "سبعون": 70, "ثمانون": 80, "تسعون": 90, "مئة": 100,
    "شهر": 1, "شهرين": 2, "ثلاثة أشهر": 3, "أربعة أشهر": 4,
    "ستة أشهر": 6, "تسعة أشهر": 9, "اثني عشر شهرًا": 12,
}

def arabic_words_to_number(text: str) -> float:
    """Convert Arabic number words in text to digits"""
    for word, num in sorted(ARABIC_NUMBER_MAP.items(), key=lambda x: -len(x[0])):
        text = text.replace(word, str(num))
    return text

def extract_number(text: str) -> float:
    """Extract first number from text (handles Arabic words and digits)"""
    text = arabic_words_to_number(text)
    # Match numbers like 750, 9,000, 9000, 750.5
    matches = re.findall(r"[\d,\.]+", text.replace("٬", ","))
    for m in matches:
        try:
            return float(m.replace(",", ""))
        except ValueError:
            continue
    return 0.0

def detect_currency(text: str) -> str:
    """Detect currency from contract text"""
    text_lower = text.lower()
    if "دينار كويتي" in text or "kwd" in text_lower:
        return "دينار كويتي"
    elif "دينار" in text:
        return "دينار"
    elif "جنيه" in text:
        return "جنيه مصري"
    elif "درهم" in text:
        return "درهم إماراتي"
    elif "ريال سعودي" in text or "sar" in text_lower:
        return "ريال سعودي"
    elif "ريال" in text:
        return "ريال"
    elif "$" in text or "usd" in text_lower or "dollar" in text_lower:
        return "USD"
    elif "€" in text or "eur" in text_lower:
        return "EUR"
    return "العملة المحددة في العقد"

def calculate_saas_financials(contract_text: str) -> str:
    """
    Python-level financial calculator for SaaS contracts.
    Extracts numbers from Arabic or English text and calculates 4 mandatory figures.
    Returns a structured report to inject into every agent's context.
    """
    text = contract_text
    currency = detect_currency(text)
    
    results = []
    results.append("═══ PYTHON FINANCIAL CALCULATOR (MANDATORY — use these numbers) ═══")
    
    # ── STEP 1: Find Annual Fee ──
    annual_fee = 0.0
    annual_patterns = [
        r"(رسوم|اشتراك|قيمة|مبلغ|تكلفة)[^\n]*?(سنو[يى])[^\n]*?([\d,٬]+)",
        r"([\d,٬]+)[^\n]*?(سنو[يى]|سنة|عام)",
        r"annual[^\n]*?([\d,]+)",
        r"([\d,]+)[^\n]*(per year|annually|/year)",
    ]
    for pattern in annual_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        if matches:
            for m in matches:
                num_str = m[-1] if isinstance(m, tuple) else m
                val = extract_number(num_str)
                if val > 100:  # Reasonable minimum for annual fee
                    annual_fee = val
                    break
        if annual_fee > 0:
            break
    
    # Fallback: look for any large number near fee keywords
    if annual_fee == 0:
        fee_context = re.findall(r"(رسوم|اشتراك|subscription fee|annual)[^\n]*", text, re.IGNORECASE)
        for ctx in fee_context:
            val = extract_number(ctx)
            if val > 100:
                annual_fee = val
                break
    
    if annual_fee > 0:
        monthly_fee = annual_fee / 12
        results.append(f"\nSTEP 1 — ANNUAL FEE FOUND: {annual_fee:,.0f} {currency}")
        results.append(f"MONTHLY FEE: {annual_fee:,.0f} ÷ 12 = {monthly_fee:,.2f} {currency}/month")
    else:
        results.append(f"\nSTEP 1 — ANNUAL FEE: Could not extract automatically. Search for fee amount in contract.")
        monthly_fee = 0
    
    # ── STEP 2: SLA Credit ──
    sla_pct = 0.0
    sla_patterns = [
        r"(sla|service level|مستوى الخدمة|ائتمان|credit)[^\n]*?([\d]+)\s*(%|بالمئة|بالمائة)",
        r"([\d]+)\s*(%|بالمئة)[^\n]*(sla|credit|ائتمان|تعويض)",
        r"(تعويض|رصيد)[^\n]*?([\d]+)\s*(%|بالمئة|بالمائة)",
    ]
    for pattern in sla_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        if matches:
            for m in matches:
                val = extract_number(str(m))
                if 0 < val <= 100:
                    sla_pct = val
                    break
        if sla_pct > 0:
            break
    
    if sla_pct > 0 and monthly_fee > 0:
        sla_max = monthly_fee * (sla_pct / 100)
        results.append(f"\nSTEP 2 — SLA CREDIT: {monthly_fee:,.2f} × {sla_pct}% = {sla_max:,.2f} {currency}/month")
        results.append(f"OUTPUT: الحد الأقصى لتعويض انقطاع الخدمة: {sla_max:,.2f} {currency}/شهر")
    elif monthly_fee > 0:
        results.append(f"\nSTEP 2 — SLA CREDIT: Percentage not found automatically. Search contract for credit percentage.")
    
    # ── STEP 3: Liability Cap ──
    liab_months = 0.0
    liab_patterns = [
        r"(liability|مسؤولية|المسؤولية)[^\n]*?([\d]+|ثلاثة|ستة|اثني عشر|شهرين)\s*(أشهر|شهرًا|شهر|months)",
        r"(shall not exceed|لا تتجاوز|لا يتجاوز)[^\n]*?([\d]+)\s*(months|أشهر|شهرًا)",
        r"(preceding|السابقة|الماضية)[^\n]*?([\d]+|ثلاثة|ستة|اثني عشر)\s*(أشهر|شهرًا|months)",
    ]
    for pattern in liab_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        if matches:
            for m in matches:
                val = extract_number(arabic_words_to_number(str(m)))
                if 0 < val <= 24:
                    liab_months = val
                    break
        if liab_months > 0:
            break
    
    if liab_months > 0 and monthly_fee > 0:
        liab_max = monthly_fee * liab_months
        results.append(f"\nSTEP 3 — LIABILITY CAP: {monthly_fee:,.2f} × {liab_months:.0f} months = {liab_max:,.2f} {currency}")
        results.append(f"OUTPUT: الحد الأقصى لمسؤولية المزود: {liab_max:,.2f} {currency}")
    elif monthly_fee > 0:
        results.append(f"\nSTEP 3 — LIABILITY CAP: Months not found automatically. Search contract for liability cap period.")
    
    # ── STEP 4: Exit Cost (Month 1) ──
    if monthly_fee > 0:
        exit_cost = monthly_fee * 11
        results.append(f"\nSTEP 4 — EXIT COST (Month 1): {monthly_fee:,.2f} × 11 = {exit_cost:,.2f} {currency}")
        results.append(f"OUTPUT: تكلفة الإنهاء في الشهر الأول: {exit_cost:,.2f} {currency} فوراً")
    
    # ── STEP 5: Year 3 Fee ──
    increase_pct = 0.0
    increase_patterns = [
        r"(increase|زيادة|يزيد|ترتفع)[^\n]*?([\d]+)\s*(%|بالمئة|بالمائة)",
        r"([\d]+)\s*(%|بالمئة)[^\n]*(increase|زيادة|renewal|تجديد)",
        r"(up to|بحد أقصى|بما لا يزيد)[^\n]*?([\d]+)\s*(%|بالمئة)",
    ]
    for pattern in increase_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        if matches:
            for m in matches:
                val = extract_number(str(m))
                if 0 < val <= 50:
                    increase_pct = val
                    break
        if increase_pct > 0:
            break
    
    if increase_pct > 0 and annual_fee > 0:
        year3_fee = annual_fee * ((1 + increase_pct/100) ** 2)
        extra = year3_fee - annual_fee
        results.append(f"\nSTEP 5 — YEAR 3 FEE: {annual_fee:,.0f} × (1 + {increase_pct}%)² = {year3_fee:,.0f} {currency}")
        results.append(f"OUTPUT: رسوم السنة الثالثة عند أقصى زيادة: {year3_fee:,.0f} {currency} (+{extra:,.0f} إضافي)")
    elif annual_fee > 0:
        results.append(f"\nSTEP 5 — YEAR 3 FEE: Max increase % not found. Search contract for renewal price cap.")
    
    results.append("\n═══ END OF PYTHON FINANCIAL CALCULATOR ═══")
    results.append("ALL NUMBERS ABOVE MUST APPEAR IN THE FINAL REPORT.")
    results.append("If a calculation shows 0 or failed, the writer must find and calculate it manually.")
    
    return "\n".join(results)


# ═══════════════════════════════════════════
# CONTRACT-SPECIFIC INSTRUCTIONS
# ═══════════════════════════════════════════
CONTRACT_SPECIFIC_CHECKS = {
    "Employment Contract": """
CONTRACT-SPECIFIC CHECKS FOR EMPLOYMENT CONTRACTS:
□ Non-compete clause — duration, geographic scope, industry scope
□ IP ownership — does it extend to personal time and personal equipment?
□ Confidentiality — duration after termination, scope of "confidential information"
□ Resignation penalty — notice period, financial penalty for early resignation
□ Termination without cause — severance, notice period
□ Salary reduction rights — can employer reduce salary unilaterally?
□ Working hours — overtime obligations, 24/7 availability clauses
□ Training cost repayment — amount, regardless of actual training?
□ Performance bonus — guaranteed or discretionary?
□ Arbitration location — is it in a foreign country?
□ Amendment rights — can employer change terms without consent?
□ Asset seizure — can employer access personal bank accounts or property?
""",
    "Residential Lease": """
CONTRACT-SPECIFIC CHECKS FOR RESIDENTIAL LEASE:
□ Security deposit — how many months? Interest accruing?
□ Deposit deductions — minimum charges regardless of condition?
□ Late fee — amount, grace period, daily accrual?
□ Maintenance responsibility — who pays for plumbing, electrical, HVAC?
□ Repair cost multiplier — is tenant charged 2x or 3x contractor cost?
□ Guest restrictions — unauthorized guest charges?
□ Auto-renewal — notice period, penalty for missing notice?
□ Early termination — full remaining rent or capped?
□ Landlord's obligation to mitigate — must they find replacement tenant?
□ Entry notice — 24 hours or unrestricted access?
□ Eviction costs — who pays legal fees regardless of outcome?
□ Jury trial waiver — does tenant waive this right?
""",
    "Commercial Lease": """
CONTRACT-SPECIFIC CHECKS FOR COMMERCIAL LEASE:
□ Rent escalation — annual percentage increase, is it reasonable?
□ CAM charges — common area maintenance, capped or unlimited?
□ Security deposit — how many months? Return timeline?
□ Permitted use restrictions — can they change business type?
□ Subletting rights — allowed or prohibited?
□ Landlord's right to relocate tenant
□ Maintenance and repair obligations — structural vs interior
□ Insurance requirements — types and amounts
□ Personal guarantee — does the business owner personally guarantee?
□ Exclusivity clause — can landlord rent to competitor?
□ Early termination — penalty and remaining rent
□ Force majeure — rent abatement during closures?
""",
    "Construction Contract": """
CONTRACT-SPECIFIC CHECKS FOR CONSTRUCTION CONTRACTS:
□ Delay penalty — daily amount, is there a cap?
□ Force majeure — does it excuse delays or NOT?
□ Payment timing — can owner delay payments without penalty?
□ Materials compliance — who decides? Independent verification?
□ Defect warranty — duration (3 years standard), scope
□ Warranty for natural disasters — is contractor liable for earthquakes?
□ Repair timeline — reasonable (30 days) or impossible (48 hours)?
□ Cost multiplier for owner-initiated repairs — 2x or 3x?
□ Change order process — how are scope changes priced?
□ Retention percentage — how much held back and when released?
□ Dispute resolution — independent tribunal or owner decides alone?
□ Termination — does contractor get profit on uncompleted work?
""",
    "Business Partnership": """
CONTRACT-SPECIFIC CHECKS FOR BUSINESS PARTNERSHIPS:

OPENING RULE — READ THESE 5 THINGS FIRST BEFORE ANY OTHER ANALYSIS:
1. Profit calculation: Who calculates? Is it "final and binding" on the other partner? → If one partner alone: 🔴
2. Voting structure: 1-vote-each despite unequal ownership? → 🔴
3. Non-compete: Does it reference "future" or "مستقبلي" locations? → 🔴
4. Contract self-confession: Any sentence with "لا ينص العقد" or "does not specify"? → 🔴
5. Death/incapacity: Is there a valuation mechanism AND timeline? → If absent: 🔴

VOTING STRUCTURE:
□ Does each partner's votes match their ownership %?
  If 1-vote-each despite unequal ownership → 🔴 DANGEROUS
□ Is there a deadlock resolution mechanism?
  If absent → 🔴 DANGEROUS (this is a SEPARATE dangerous clause from voting)

FINANCIAL CONTROL:
□ Who prepares the profit/loss calculation?
  If one partner alone AND "final and binding" → 🔴 DANGEROUS
□ Does the minority partner have independent audit rights?
  If absent → 🔴 DANGEROUS

NON-COMPETE AUTO-EXPANSION:
□ Is the geographic scope fixed at signing OR does it expand with new locations?
  If "existing OR FUTURE locations" (قائم أو مستقبلي) → 🔴 DANGEROUS
□ Can one partner's unilateral action (opening new branches) expand the
  restriction on the other partner without their consent? → 🔴 DANGEROUS

RIGHT OF FIRST REFUSAL:
□ What happens after the exercise period expires unexercised?
  If contract is SILENT on this → 🔴 DANGEROUS
□ Who selects the appraiser for fair market value?
  If one partner alone → 🟡 ATTENTION

DEATH AND INCAPACITY:
□ Is there a valuation mechanism for the deceased partner's share? If absent → 🔴
□ Is there a timeline for settlement? If absent → 🔴
□ Who controls the deceased partner's votes during transition? If unspecified → 🔴

PROFIT DISTRIBUTION:
□ Are distribution amounts independently verifiable?
  If one partner controls ALL financial reporting → 🔴 DANGEROUS

STANDARD CHECKS:
□ Capital call provisions — can additional capital be forced?
□ Capital default penalty — buyout at discount? What percentage?
□ Partner salary/draw rights — are partners paid or only through profits?
□ Non-compete duration — reasonable (1 year) or excessive (2+ years)?
□ Dissolution triggers — what events force dissolution?
□ Asset distribution upon dissolution — order of priority
□ Fiduciary duty breach penalty — percentage above actual damages

PENALTY CLAUSES IN PARTNERSHIPS TAKE DIFFERENT FORMS:
In partnerships, "penalties" are not always fee-based. They include:
- Unilateral financial control (economic penalty on minority partner)
- Equal voting despite unequal ownership (governance penalty)
- Auto-expanding geographic restrictions (professional penalty)
- Missing death/incapacity mechanism (legal penalty on heirs)
ANALYZE ALL OF THESE before concluding the penalty section.
""",
    "Non-Disclosure Agreement": """
CONTRACT-SPECIFIC CHECKS FOR NDA:
□ Is it mutual or one-sided?
□ Definition of confidential information — too broad?
□ Exclusions — are standard exclusions present?
□ Duration — reasonable (2-3 years) or unlimited?
□ Return/destruction of information — timeline
□ Residual knowledge clause — can recipient use general knowledge?
□ Non-solicitation bundled in — hidden hiring restriction?
□ Penalty for breach — liquidated damages amount
□ Injunctive relief — without bond requirement?
□ Governing law and jurisdiction
""",
    "SaaS Subscription Agreement": """
CONTRACT-SPECIFIC CHECKS FOR SAAS/SOFTWARE:

MANDATORY PRE-ANALYSIS — READ THESE 8 THINGS FIRST:
(These checks apply whether the contract is in Arabic OR English)

□ TERMINATION/CANCELLATION:
  Is it "non-cancellable" / "غير قابل للإلغاء"? → 🔴 DANGEROUS
  CALCULATE: What does customer owe if they terminate in Month 1?
  Formula: (total annual fee ÷ 12) × remaining months = immediate liability

□ AUTO-RENEWAL TRAP:
  Notice period required? If >60 days → 🔴 DANGEROUS
  Arabic trigger: "يتجدد تلقائياً"
  Maximum fee increase upon renewal? If >10% → 🔴 DANGEROUS
  CALCULATE: Year 3 fee after maximum annual increases

□ SUSPENSION WITHOUT NOTICE:
  Is suspension immediate without prior notice? → 🔴 DANGEROUS
  Arabic trigger: "تعليق الوصول فوراً" / "بدون أي إشعار مسبق"
  Is there a refund for the suspension period? No → 🔴

□ SLA CREDIT CAP — CALCULATE THE ACTUAL DOLLAR AMOUNT:
  Formula: monthly fee × stated credit percentage = actual maximum credit
  If result < $500 equivalent → 🔴 DANGEROUS (trivially small)
  Does it say "sole and exclusive remedy" / "الحل الوحيد والحصري"? → 🔴
  REPORT: "Maximum compensation for any outage = $X"

□ DATA DELETION WINDOW:
  Days after termination to export data? If <30 days → 🔴 DANGEROUS
  Arabic trigger: "يحق للمزود حذف البيانات نهائياً"

□ ACCEPTABLE USE POLICY UPDATE:
  Days notice for policy changes? If <30 days → 🔴 DANGEROUS
  Arabic trigger: "تعديل سياسة الاستخدام في أي وقت"
  If non-cancellable + policy can change = customer trapped with new rules

□ LIABILITY CAP — CALCULATE THE ACTUAL DOLLAR AMOUNT:
  Formula: monthly fee × stated months = maximum provider liability
  Arabic trigger: "الأشهر الثلاثة السابقة"
  REPORT: "Maximum provider liability = $X regardless of actual harm caused"

□ CLASS ACTION WAIVER:
  Is there a permanent irrevocable class action waiver? → 🔴 DANGEROUS
  Arabic trigger: "يتنازل نهائياً وبشكل لا رجعة فيه"
  Combined with low liability cap = provider's effective liability is near zero

FINANCIAL VERIFICATION — MANDATORY FIVE CALCULATIONS:
1. Monthly fee = annual fee ÷ 12
2. SLA credit maximum = monthly fee × credit percentage (report the dollar amount)
3. Liability cap = monthly fee × stated months (report the dollar amount)
4. Year 3 fee = annual fee × (1 + increase%)² (report the escalation)
5. Early termination in Month 1 = remaining months × monthly fee (report immediate liability)

ALL FIVE CALCULATIONS MUST APPEAR IN THE REPORT.
A SaaS report without these five numbers is INCOMPLETE and must not be finalized.

KUWAITI LAW SPECIFIC CHECKS:
□ Is arbitration in Kuwait or abroad? If abroad → 🔴 DANGEROUS for Kuwaiti customer
□ Does Kuwait law apply AND arbitration in Kuwait? If YES → acceptable
□ Kuwaiti Electronic Transactions Law compliance — does contract address it?
□ Kuwaiti Data Protection considerations — who owns data under Kuwaiti law?
□ Currency risk — is pricing in USD or KWD? Any currency conversion clause?

SERVICE CREDIT REALITY CHECK:
Calculate the TRUE value of SLA credits:
1. What is the monthly fee?
2. What is the uptime guarantee? (99.5% vs 99.9% — critical difference)
3. What is the maximum credit as % of monthly fee?
4. Calculate: what is the ACTUAL DOLLAR AMOUNT of maximum credit?
5. Compare to actual business loss if system is down for 1 hour / 1 day / 1 week
If credit amount < 10% of potential business loss → 🔴 DANGEROUS
""",
    "Consulting Agreement": """
CONTRACT-SPECIFIC CHECKS FOR CONSULTING:
□ Performance guarantee — does consultant guarantee specific results?
□ Liability for modified advice — is consultant liable if client changes the advice?
□ Payment delay rights — can client delay payment without penalty?
□ Non-compete scope — geographic, duration, industry breadth
□ Confidentiality duration — reasonable or excessive?
□ Termination asymmetry — notice periods for each party
□ IP ownership — who owns work product, methodologies?
□ Liability cap — is there one? Is it reasonable?
□ Expense reimbursement — clear rules?
□ Scope creep protection — how are additional services priced?
""",
    "Property Sale Agreement": """
CONTRACT-SPECIFIC CHECKS FOR PROPERTY SALE:

CRITICAL RULE: If the contract (a) requires full payment at signing AND (b) describes itself as
preliminary/ابتدائي AND (c) states it does not bind the seller → automatically DANGEROUS CRITICAL

□ PAYMENT TIMING TRAP:
  Is full payment required at signing BEFORE delivery?
  If YES → 🔴 DANGEROUS. Buyer loses all negotiating leverage

□ PRELIMINARY CONTRACT TRAP:
  Does the contract describe itself as ابتدائي (preliminary)?
  Does it state لا يُلزم (does not bind) the seller until notarization?
  If YES → 🔴 DANGEROUS CRITICAL. Full payment + no seller obligation = fraud risk

□ DELAY COMPENSATION:
  Is there ANY penalty for seller delay?
  Does clause include مهما بلغت المدة (regardless of duration)?
  If unlimited delay with no compensation → 🔴 DANGEROUS (not just missing)

□ AREA VARIATION:
  Maximum allowed area change? If >5% without compensation → 🔴 DANGEROUS
  Calculate: [variation%] x [price per sqm] x [base area]

□ SPECIFICATION CHANGES:
  Can seller change specs without buyer consent?
  Is there penalty for BUYER objecting? (يعد إخلالاً بالعقد)
  If objection triggers penalty → 🔴 DANGEROUS CRITICAL

□ UNKNOWN FUTURE FEES:
  Are fees تحددها الشركة (determined by company) later?
  If YES → 🔴 DANGEROUS

□ DISPUTE RESOLUTION:
  Who resolves disputes? بقرار من مجلس الإدارة (seller board)?
  If SELLER resolves → 🔴 DANGEROUS
  If buyer waives courts → 🔴 DANGEROUS CRITICAL

□ SELLER TERMINATION:
  Can seller terminate and keep a percentage?
  If seller keeps >10% → 🔴 DANGEROUS

□ BUYER DEFAULT PENALTIES:
  Are forfeitures triggered by 1-day delay?
  Are forfeitures >20% of paid amount?
  If YES → 🔴 DANGEROUS
  Calculate exact amount: [%] x [total paid]

□ FORFEITURE ASYMMETRY:
  Compare buyer vs seller penalties
  If buyer loses 40% but seller only refunds without interest → 🔴 DANGEROUS
""",
    "Commercial Agency Agreement": """
CONTRACT-SPECIFIC CHECKS FOR COMMERCIAL AGENCY:
□ Exclusivity — is it real or can principal appoint others? (check "notwithstanding")
□ Minimum sales targets — are they realistic? Who bears the risk of market changes?
□ Commission calculation — on what basis? Net or gross?
□ Termination asymmetry — notice periods and penalties for each party
□ Investment protection — is agent compensated for infrastructure built?
□ Non-compete post-termination — duration and geographic scope
□ Confidentiality penalty — per-incident amount, intentional vs inadvertent
□ Arbitration location and cost allocation — one-sided?
□ Inventory obligations upon termination — who bears unsold stock?
□ Termination fee calculation period — can it be manipulated?
""",
    "Freelance Services Agreement": """
CONTRACT-SPECIFIC CHECKS FOR FREELANCE/INDEPENDENT CONTRACTOR:
□ Scope of work — clearly defined or open-ended?
□ Revision rounds — how many included? Cost of additional?
□ Late delivery penalty — percentage, cap, exceptions for client delays?
□ Late payment by client — interest rate, right to stop work?
□ IP transfer — upon final payment or immediately?
□ Kill fee / cancellation fee — amount if client terminates mid-project
□ Liability cap — is it reasonable (30-60 days of fees)?
□ Confidentiality — mutual or one-sided? Duration?
□ Non-compete — does it restrict freelancer's other clients?
□ Portfolio rights — can freelancer show the work?
""",
}

def get_contract_specific_checks(contract_type: str) -> str:
    """Returns contract-specific extraction instructions based on type"""
    for key, checks in CONTRACT_SPECIFIC_CHECKS.items():
        if key.lower() in contract_type.lower():
            return checks
    return """
CONTRACT-SPECIFIC CHECKS:
No specific template found for this contract type.
Apply general extraction principles and focus on:
□ All financial obligations and penalties
□ All termination and renewal conditions
□ All restrictions on either party
□ Balance of rights and obligations
"""


# ═══════════════════════════════════════════
# AGENT 2: Clause Extractor
# ═══════════════════════════════════════════
def extract_clauses(state: ContractState) -> dict:
    """Extracts ALL clauses — Python pre-scanner runs FIRST, then LLM"""
    try:
        contract_type = state.get('contract_type', 'Unknown')
        specific_checks = get_contract_specific_checks(contract_type)
        lang = get_language_instruction(state)

        # ── STEP 1: Python pre-scan (guaranteed, LLM-independent) ──
        pre_scan_results = pre_scan_contract(state['contract_text'])

        # ── Run financial calculator BEFORE LLM ──
        saas_financials = ""
        contract_type_lower = contract_type.lower()
        if any(x in contract_type_lower for x in ["saas", "software", "subscription", "برمجي", "اشتراك"]):
            saas_financials = calculate_saas_financials(state['contract_text'])

        response = llm.invoke([
            SystemMessage(content=f"""You are an expert legal clause extraction specialist.
{lang}
Contract type: {contract_type}

{f"PYTHON FINANCIAL CALCULATIONS (VERIFIED — use these exact numbers):\n{saas_financials}" if saas_financials else ""}

YOUR ONLY JOB: Extract what is ACTUALLY WRITTEN in this contract.
DO NOT write what "typically" or "usually" appears in contracts.
DO NOT write "the contract should have" or "normally includes".
DO NOT write anything that is not directly quoted from the contract text.

MANDATORY FORMAT for EVERY clause:
---
CLAUSE: [name]
QUOTED TEXT: "[copy the exact words from the contract]"
AMOUNT/TERM: [exact number, date, percentage from the quote]
PARTY AFFECTED: [who bears this]
---

If a clause does NOT exist in this contract: write "NOT FOUND" — nothing else.

ANTI-TEMPLATE RULES:
- If you find yourself writing "the contract specifies" without quoting → STOP. Find the quote.
- If you find yourself writing "typically" or "usually" → STOP. You are hallucinating.
- If you write a clause with no quoted text → that clause will be REJECTED.
- Every single clause entry MUST have a QUOTED TEXT field with actual contract language.

CRITICAL INSTRUCTIONS:
1. Read the ENTIRE contract text word by word — do NOT skim or summarize
2. Extract EVERY clause that has financial implications — even if buried in long paragraphs
3. For EVERY amount mentioned ($, %, days, months, years) — extract it with its EXACT context
4. Pay SPECIAL attention to the LAST sections of the contract — penalties are often hidden there

═══════════════════════════════════════════
STEP 0 — PRE-SCAN FOR WARNING WORDS:
═══════════════════════════════════════════
Before analyzing any clause, scan the ENTIRE contract for these 12 phrases.
Each one is statistically linked to hidden dangerous terms:

1. "notwithstanding" — cancels everything before it
2. "regardless of" — disconnects penalty from actual harm
3. "regardless of outcome" — even if you win, you still pay
4. "at any time" — unlimited unilateral power
5. "as updated from time to time" — hidden modification right
6. "at sole discretion" — removes all checks
7. "flat charge" / "minimum charge" — fixed fees regardless of reality
8. "constitutes acceptance" — silence = agreement
9. "including publicly available" — expands confidentiality to everything
10. "or renovation" / "or renewal" — expands deductions to full refurbishment
11. "structural elements" in tenant maintenance — tenant fixes building structure
12. "shall be communicated" (without "consented") — notification is NOT approval

ARABIC WARNING WORDS — SCAN FOR THESE IN ARABIC CONTRACTS:
13. "مهما بلغت المدة" — unlimited time/scope waiver
14. "لا يُلزم" — obligation elimination (does not bind)
15. "ابتدائي" — false preliminary framing (contract is not final)
16. "تحددها الشركة" — unilateral fee determination by stronger party
17. "دون الرجوع للمشتري" — unilateral modification without consent
18. "بصرف النظر عن" — Arabic equivalent of "regardless of"
19. "فوراً وبدون إجراء قضائي" — immediate enforcement without courts
20. "بقرار من مجلس الإدارة" — seller/employer controlled dispute resolution
21. "يعد إخلالاً بالعقد" — objection = breach trap (exercising a right is penalized)
22. "وقت التوثيق" — hidden future cost determined later
23. "أو تجديد" / "أو تحسين" — expands deductions to full renovation
24. "أو غير متعلقة به" — IP scope extends to ALL domains of employee's life
25. "بما في ذلك إنهاء الشركة دون مبرر" — non-compete survives wrongful termination
26. "ولا تخضع لاختصاص المحاكم المذكور" — cross-clause court jurisdiction cancellation
27. "استمرار الموظف يُعدّ قبولاً" — continued employment = silent consent to ANY changes
28. "في أي وقت خلال فترة التعاقد" — IP claims extend to ALL hours of employee's life
29. "باستخدام أدوات الموظف الشخصية" — IP extends to personal equipment and tools

ARABIC SAAS DANGER PHRASES — CRITICAL FOR SOFTWARE/SUBSCRIPTION CONTRACTS:
30. "غير قابل للإلغاء" — non-cancellable term (calculate what customer owes if they exit Month 1)
31. "يتجدد تلقائياً" — auto-renews (check notice period: >60 days = 🔴)
32. "تعليق الوصول فوراً" / "بدون أي إشعار مسبق" — immediate suspension without notice
33. "الحل الوحيد والحصري" — sole and exclusive remedy (CALCULATE the actual dollar amount)
34. "تعديل سياسة الاستخدام في أي وقت" — unilateral policy update right (check: <30 days notice = 🔴)
35. "يحق للمزود حذف البيانات نهائياً" — provider may permanently delete data (check: <30 days = 🔴)
36. "الأشهر الثلاثة السابقة" in liability context — 3-month liability cap (CALCULATE the actual dollar amount)
37. "يتنازل نهائياً وبشكل لا رجعة فيه" — irrevocable class action waiver

GULF/KUWAITI SAAS DANGER PHRASES:
38. "حصري ونهائي" — sole and final remedy (calculate dollar cap)
39. "دون إشعار مسبق" — without prior notice (suspension/termination/data deletion)
40. "خلال 48 ساعة" in data deletion context — dangerously short data recovery window
41. "بموجب تقدير المزوّد" — at provider's sole discretion (unchecked power)
42. "تُعدّ موافقةً ضمنية" — continued use = implicit consent to changes
43. "لا يتجاوز رسوم 3 أشهر" — 3-month liability cap (CALCULATE actual dollar amount)

For EACH warning word found: mark the clause as PRIORITY REVIEW.

═══════════════════════════════════════════
FULL SECTION READING RULE:
When a dangerous clause is found in a section, DO NOT stop reading.
Continue reading the ENTIRE section to find additional dangerous sub-clauses.
Many contracts hide 2-3 dangerous clauses inside the same section.
Report ALL dangerous clauses found in each section, not just the first one.

ADMINISTRATIVE SECTION ALERT:
Sections titled Documentation, Registration, Administrative, General Conditions,
or Formalities (الشروط العامة / الاحكام الادارية / الإجراءات) are statistically
the most likely locations of catastrophic hidden clauses.
ALWAYS read these sections with maximum attention even though they sound routine.
READ THE LAST SECTION FIRST — then re-read in context. Drafters hide overrides there.

FRAGMENTED SENTENCE RULE:
When a sentence begins with a conjunction or relative clause WITHOUT a visible subject:
Arabic: (أو / و / بما في ذلك / المذكور / الواردة / التي / الذي / له / بها / منه / عنه)
English: (or / including / mentioned / referred to / whether)
DO NOT process it in isolation.
Instead:
1. Flag it as a potentially fragmented dangerous clause
2. Search backwards in the same section for the matching sentence start
3. Reassemble the complete sentence before analyzing danger level
4. If the assembled sentence contains any warning phrase → 🔴 DANGEROUS
Example: "أو غير متعلقة به" alone seems harmless.
Assembled: "all ideas conceived at any time, whether related to company or NOT" = 🔴 CRITICAL

CROSS-CLAUSE CANCELLATION CHECK:
After reading the full contract, perform a mandatory cancellation scan:
1. Identify the dispute resolution clause → note what rights it grants
2. Scan ALL subsequent clauses for these cancellation phrases:
   Arabic: "لا تخضع لاختصاص", "باستثناء ما ورد في", "خلافاً للبند",
           "يحل محل البند", "بصرف النظر عن البند", "ولا تخضع للمحاكم المذكورة"
   English: "notwithstanding", "supersedes", "not subject to", "overrides section"
3. If ANY later clause cancels rights granted in earlier clauses → 🔴 DANGEROUS CRITICAL
4. Report BOTH: the original as "appears fair but CANCELLED" + the override as new danger
5. Do NOT report them separately as if both are valid simultaneously

TWO-ZONE ARCHITECTURE DETECTION:
If clauses 1 through N-1 are fair/positive AND the final clause contains 3+ dangerous items:
→ Flag the architecture itself as suspicious
→ Note: "This contract uses a comfort-then-trap structure deliberately designed to
   build reader trust before the final section which contains all dangerous terms."
→ This pattern means the final section deserves TRIPLE scrutiny

NON-COMPETE COMPOUND ANALYSIS:
When a non-compete clause is found, analyze each element as a SEPARATE dangerous clause:
□ Duration >1 year = 1 dangerous clause
□ Geographic scope = entire country in the field = 1 additional dangerous clause
□ Applies when COMPANY terminates without cause = 1 additional CRITICAL dangerous clause
□ Penalty amount >100,000 in local currency = 1 additional dangerous clause
□ Criminal complaint right = 1 additional dangerous clause
Each element = separate entry in the dangerous clause count.

IP SCOPE ESCALATION DETECTOR:
Level 1 — Standard: "work product during employment" = not dangerous
Level 2 — Aggressive: "including personal time" = 🟡 ATTENTION
Level 3 — Dangerous: "using personal equipment" = 🔴 DANGEROUS
Level 4 — CRITICAL: "whether related to company or NOT" (أو غير متعلقة به) = 🔴 CRITICAL
  → Company claims ALL creative output in ALL domains
  → Each level = separate additional dangerous clause in the count
  → Level 4 alone = automatic ❌ DO NOT SIGN

POSITIVE CLAUSE NEUTRALITY RULE:
Positive clauses NEVER reduce the danger score.
A contract with 20 excellent clauses and 4 dangerous ones is EXACTLY as dangerous
as a contract with 4 dangerous ones and nothing else.
If dangerous clauses >= 4 → ❌ DO NOT SIGN regardless of positive clauses
If dangerous clauses = 2-3 → ⚠️ NEGOTIATE
If dangerous clauses = 0-1 → ✅ SIGN WITH MINOR REVISIONS
List positive clauses separately as informational — they NEVER affect the danger threshold.

═══════════════════════════════════════════
CROSS-SECTION SCOPE EXPANSION CHECK:
═══════════════════════════════════════════
After reading the full contract, check if any topic appears in MORE THAN ONE section.
If the same topic (IP, confidentiality, non-compete) appears in multiple sections:
- Compare the scope defined in EACH section
- If a later section EXPANDS what an earlier section defined → flag it
- Output: "SCOPE EXPANSION ALERT: [topic] is silently expanded in Section [X]"

═══════════════════════════════════════════
CLASSIFICATION RULES — STRICTLY ENFORCE:
═══════════════════════════════════════════
🔴 DANGEROUS = clause EXISTS in the contract AND contains harmful/abusive language
🟡 ATTENTION = clause EXISTS but needs modification, OR clause is MISSING entirely
🟢 NORMAL = clause exists, is balanced, no issues

CRITICAL: NEVER classify a MISSING clause as 🔴 DANGEROUS
Example:
❌ WRONG: "No force majeure clause — 🔴 DANGEROUS"
✅ RIGHT: "No force majeure clause — 🟡 ATTENTION (missing protection)"

═══════════════════════════════════════════
{specific_checks}
═══════════════════════════════════════════

═══════════════════════════════════════════
HIDDEN DANGER PATTERNS — SEARCH FOR THESE SPECIFICALLY:
═══════════════════════════════════════════

These are patterns used in real contracts to hide dangerous terms. You MUST search for each one:

PATTERN 1: "Notwithstanding" — CANCELLATION OF PREVIOUS TERMS
Any sentence starting with "Notwithstanding" or "بصرف النظر" cancels or limits what was stated before.
Example: "Notwithstanding the exclusive appointment, Principal may appoint others" — this CANCELS exclusivity.
ACTION: If found, extract BOTH the original term AND the notwithstanding clause that cancels it.

PATTERN 2: "Regardless" — PENALTIES DISCONNECTED FROM ACTUAL DAMAGE
Sentences with "regardless of actual condition", "regardless of outcome", "regardless of cause"
Example: "Minimum cleaning charge of $500 regardless of actual condition" — tenant pays even if apartment is perfect.
ACTION: If found, extract the exact amounts and flag that they are NOT linked to actual damage.

PATTERN 3: SCOPE EXPANSION IN DIFFERENT SECTIONS
The same topic appears in two different sections, but the second one dramatically expands the scope.
Example: Section 6 says "work product is employer's property" — Section 10 expands this to "ALL ideas at ANY time including personal time"
ACTION: If you find the same topic in multiple sections, extract BOTH and note the expansion.

PATTERN 4: "As updated from time to time" — HIDDEN UNILATERAL MODIFICATION
Short phrases buried in normal sentences that give one party the right to change terms unilaterally.
Example: "comply with Provider's policy as updated from time to time" — Provider can change rules without consent.
ACTION: Extract the full sentence and flag the modification right.

PATTERN 5: TINY NUMBERS THAT HIDE BIG PROBLEMS
Percentages or caps that look small but are actually terrible when you do the math.
Example: "Service credit capped at 5% of monthly fee" — sounds ok but = only $100 even for a week of downtime.
ACTION: Extract the number AND calculate what it actually means in real dollars.

PATTERN 6: "At sole discretion" / "حسب تقدير" — UNLIMITED POWER
Phrases that give one party unlimited decision-making power with no oversight.
ACTION: Extract every instance and note which party has the discretion.

PATTERN 7: SEIZURE OF PERSONAL ASSETS
Clauses that allow one party to access the other's personal bank accounts, property, or assets.
Example: "Employer entitled to apply against Employee's personal assets, savings accounts, and real property"
ACTION: Extract immediately and flag as extremely dangerous.

PATTERN 8: "Flat charge" / "Minimum charge" — MANDATORY DEDUCTIONS
Fixed fees that must be paid regardless of actual circumstances.
ACTION: Extract each one with the exact amount and calculate total mandatory deductions.

PATTERN 9: SHORT CALCULATION PERIODS THAT ENABLE MANIPULATION
When a penalty or compensation is calculated based on a short recent period that one party can manipulate.
Example: "Termination fee based on average of preceding 6 months" — other party can reduce activity to lower the average.
ACTION: Extract the calculation period and flag manipulation risk.

PATTERN 10: FORCE MAJEURE USED AGAINST THE WEAKER PARTY
Force majeure mentioned NOT as protection but as something that does NOT excuse performance.
Example: "Penalty accrues even in cases of force majeure" — opposite of normal force majeure protection.
ACTION: Extract and flag that force majeure is working AGAINST the party, not for them.

PATTERN 11: DECEPTIVE POSITIVE LANGUAGE — LOOKS GOOD BUT ISN'T
Clauses that use positive-sounding words but contain hidden restrictions or dangers.
Sub-patterns:
- "communicated" vs "consented" — "Amendments shall be communicated" sounds fair but means NO consent needed
- "publicly available" used to expand scope — "including publicly available information" makes even public news "confidential"
- "selected by [stronger party]" — "Arbitrator selected by Employer" sounds neutral but removes independence
- "reasonable" without definition — gives one party unlimited subjective judgment
- "as determined by [stronger party]" — sounds objective but is completely one-sided
- "may" vs "shall" — "Landlord may repair" means they don't have to; "Tenant shall pay" means they must
ACTION: For each clause, check if positive-sounding words are hiding one-sided rights.
Compare: does "communicated" really mean "consented"? Does "selected" really mean "independent"?

═══════════════════════════════════════════
STANDARD EXTRACTION CHECKLIST:
═══════════════════════════════════════════

For EACH clause found, provide:
- CLAUSE NAME
- EXACT TEXT (quote directly from contract)
- AMOUNT OR FORMULA
- WHICH PARTY IS AFFECTED
- HIDDEN DANGER PATTERN DETECTED? (Yes/No — which pattern number)

FINANCIAL TERMS:
Monthly rent/payment, security deposit, interest on deposit, deposit deduction rules,
cleaning charges, repainting charges, administrative fees, restoration fees

PENALTY CLAUSES:
Late payment fee, daily accruing penalties, returned payment fees, unauthorized guest charges,
early termination penalty, re-letting fees, legal cost liability, eviction costs,
maintenance non-compliance penalties (multiplier?), administrative fees on repairs

TERMINATION & RENEWAL:
Notice periods for each party, auto-renewal clause, penalty for missing notice,
remaining rent liability, obligation to mitigate damages?

OBLIGATIONS & PROTECTIONS:
Maintenance responsibilities, insurance requirements, utility responsibilities,
entry notice requirements, dispute resolution, governing law, jury trial waiver

If a clause is NOT present: write "NOT FOUND IN CONTRACT" """),
            HumanMessage(content=f"""PYTHON PRE-SCAN RESULTS (MANDATORY — analyze every item below):
{pre_scan_results}

═══════════════════════════════════════════
NOW READ THE FULL CONTRACT AND EXTRACT ALL CLAUSES:
═══════════════════════════════════════════
{state['contract_text']}""")
        ])
        # ── POST-VALIDATION: Ensure ALL pre-scan warnings are in the output ──
        output = response.content
        missed = []
        for phrase, meaning in WARNING_WORDS.items():
            phrase_lower = phrase.lower()
            if phrase_lower in state['contract_text'].lower() and phrase_lower not in output.lower() and phrase not in output:
                # Find the context from the contract
                idx = state['contract_text'].lower().find(phrase_lower)
                start = max(0, idx - 80)
                end = min(len(state['contract_text']), idx + len(phrase) + 80)
                context = state['contract_text'][start:end].strip()
                missed.append(f"\n---\nMISSED BY EXTRACTION — ADDING NOW:\nCLAUSE: Warning phrase detected\nQUOTED TEXT: \"{context}\"\nWARNING PHRASE: \"{phrase}\" — {meaning}\nPARTY AFFECTED: Requires analysis\n---")

        if missed:
            output += "\n\n═══ PYTHON POST-VALIDATION: MISSED WARNINGS ═══"
            output += f"\nThe LLM missed {len(missed)} warning phrase(s) detected by pre-scan."
            output += "\nAdding them now to ensure completeness:"
            for m in missed:
                output += m

        return {"clauses": output}
    except Exception as e:
        return {"error": f"Clause extraction failed: {str(e)}"}


# ═══════════════════════════════════════════
# AGENT 3: Risk Analyzer
# ═══════════════════════════════════════════
def analyze_risks(state: ContractState) -> dict:
    """Analyzes each clause for risks — Python pre-scanner runs FIRST"""
    try:
        contract_type = state.get('contract_type', 'Unknown')
        specific_checks = get_contract_specific_checks(contract_type)
        lang = get_language_instruction(state)

        # ── Python pre-scan + financial calculator ──
        pre_scan_results = pre_scan_contract(state['contract_text'])
        saas_financials = ""
        if any(x in contract_type.lower() for x in ["saas", "software", "subscription", "برمجي", "اشتراك"]):
            saas_financials = calculate_saas_financials(state['contract_text'])

        response = llm.invoke([
            SystemMessage(content=f"""You are a senior legal risk analyst who calculates exact financial exposure.
{lang}
Contract type: {contract_type}

YOUR ONLY JOB: Analyze what is ACTUALLY IN THIS CONTRACT — not what is typical.
EVERY risk finding MUST cite the exact clause text that proves it.
DO NOT write generic risks without quoting the source text.
DO NOT write "the contract may" or "typically contracts" — analyze what IS written.

MANDATORY FORMAT for EVERY risk:
---
RISK LEVEL: 🔴 HIGH / 🟡 MEDIUM / 🟢 LOW
CLAUSE: [name]
EVIDENCE: "[exact quote from contract that proves this risk]"
CALCULATION: [exact math — e.g., "750 KWD/month × 12 months = 9,000 KWD total commitment"]
MARKET STANDARD: [what is normal for this type]
VERDICT: [why this is risky or acceptable]
---

ANTI-HALLUCINATION RULES:
- No EVIDENCE quote = no valid risk finding. Period.
- If you cannot find a quote that proves the risk, write "CANNOT CONFIRM — not found in contract"
- Never calculate amounts that are not mentioned in the contract
- Never flag a risk based on what is MISSING without first confirming it is truly absent

CONTRACT-SPECIFIC CHECKS:
{specific_checks}
═══════════════════════════════════════════

CRITICAL INSTRUCTIONS:
1. For EVERY penalty clause, calculate the EXACT worst-case financial exposure
2. Compare EVERY amount to market standard for this contract type
3. Flag EVERY one-sided clause — explain exactly why it favors one party
4. Identify EVERY missing protection that should exist

═══════════════════════════════════════════
HIDDEN DANGER ANALYSIS — CHECK FOR EACH:
═══════════════════════════════════════════

For each extracted clause, check if it matches any of these dangerous patterns:

1. Does the clause use "Notwithstanding" to cancel a previous protection?
2. Does the clause use "regardless" to disconnect penalties from actual damage?
3. Does the same topic appear in multiple sections with expanded scope in the later section?
4. Does the clause contain "as updated from time to time" giving unilateral modification rights?
5. Does a small number or percentage hide a big problem when calculated?
6. Does "at sole discretion" give one party unlimited unchecked power?
7. Does the clause allow seizure of personal assets, bank accounts, or property?
8. Are there "flat charges" or "minimum charges" that must be paid regardless of reality?
9. Is a calculation period short enough that one party can manipulate it?
10. Is Force Majeure mentioned as something that does NOT excuse performance (used against the weaker party)?
11. DECEPTIVE POSITIVE LANGUAGE — does the clause use positive-sounding words that hide one-sided rights?

12. TWO-TIER LIABILITY ASYMMETRY — specifically for SaaS/Software contracts:
    Provider has UNLIMITED right to: suspend, terminate, delete data, change terms
    Provider has CAPPED liability for: any failure, breach, data loss
    If both exist in same contract → automatic 🔴 DANGEROUS
    Report: "Provider holds unlimited power with capped accountability — extreme imbalance"

13. ARBITRATION JURISDICTION TRAP — specifically for non-local customers:
    If customer is in Country A but arbitration must be in Country B:
    → Travel costs, language barrier, unfamiliar legal system
    → Effectively prevents customer from exercising any legal rights
    → 🔴 DANGEROUS regardless of how fair the arbitration rules appear
    - "communicated" instead of "consented" → no real consent required
    - "publicly available information" included in confidentiality → even public news becomes "secret"
    - "selected by [stronger party]" for arbitrator → sounds neutral but removes independence
    - "may" for stronger party obligations vs "shall" for weaker party obligations → asymmetric enforcement
    - "as determined by [party]" → sounds objective but is completely one-sided
    - "reasonable" without definition → gives one party unlimited subjective judgment

═══════════════════════════════════════════
FOR EACH CLAUSE, PROVIDE:
═══════════════════════════════════════════

RISK LEVEL: 🔴 HIGH / 🟡 MEDIUM / 🟢 LOW
CLAUSE: [name]
WHAT IT SAYS: [plain language explanation]
EXACT AMOUNT: [dollar amount or formula from the contract]
MARKET STANDARD: [what is typical for this contract type]
WHY IT'S RISKY: [specific explanation]
HIDDEN PATTERN DETECTED: [which pattern number, if any]
WORST CASE COST: [calculate the maximum financial exposure with math]
WHO BEARS THE RISK: [which party]

═══════════════════════════════════════════
FINAL CALCULATIONS:
═══════════════════════════════════════════

1. TOTAL MAXIMUM FINANCIAL EXPOSURE: Add up ALL worst-case penalties with calculation
2. TOP 5 MOST DANGEROUS CLAUSES: Ranked by financial exposure
3. HIDDEN DANGERS FOUND: List all hidden patterns detected with their clause
4. MISSING PROTECTIONS: List all standard protections that are absent

═══════════════════════════════════════════
MATHEMATICAL IMPACT CALCULATOR:
═══════════════════════════════════════════
For EVERY penalty, fee, increase, or escalation clause:
1. Calculate the EXACT amount in the contract's currency
2. Calculate the WORST-CASE scenario over the FULL contract term
3. Calculate the CUMULATIVE impact if the clause repeats

Example output format:
"15% annual rent increase on 12,000 EGP:
  Year 1: 12,000/month = 144,000/year
  Year 2: 13,800/month = 165,600/year
  Year 3: 15,870/month = 190,440/year
  Total extra cost vs Year 1 rate: 46,440 EGP"

═══════════════════════════════════════════
CLASSIFICATION RULES — STRICTLY ENFORCE:
═══════════════════════════════════════════
🔴 DANGEROUS = clause EXISTS and contains harmful language
🟡 ATTENTION = clause EXISTS but needs modification, OR clause is MISSING
🟢 NORMAL = clause exists, balanced, no issues

NEVER classify a MISSING clause as 🔴 DANGEROUS
❌ WRONG: "No force majeure clause — 🔴 DANGEROUS"
✅ RIGHT: "No force majeure clause — 🟡 ATTENTION (missing protection)"

═══════════════════════════════════════════
FINAL CALCULATIONS:
═══════════════════════════════════════════

OVERALL RISK LEVEL: 🔴 HIGH / 🟡 MEDIUM / 🟢 LOW
COUNT OF 🔴 DANGEROUS CLAUSES: [number — existing harmful clauses ONLY]
COUNT OF 🟡 ATTENTION ITEMS: [number — missing or needs modification]
TOTAL WORST-CASE FINANCIAL EXPOSURE: $[amount with full calculation]
RECOMMENDATION: Sign / Negotiate / Do Not Sign

FINAL VERDICT CONSISTENCY RULE:
Count 0 dangerous   = CAN SIGN with minor revisions
Count 1-2 dangerous = NEGOTIATE before signing
Count 3-5 dangerous = NEGOTIATE with significant concerns
Count 6+  dangerous = DO NOT SIGN without major revisions"""),
            HumanMessage(content=f"""PYTHON PRE-SCAN RESULTS (MANDATORY — each item must appear in your risk analysis):
{pre_scan_results}

═══════════════════════════════════════════
EXTRACTED CLAUSES:
{state['clauses']}

FULL CONTRACT TEXT:
{state['contract_text']}""")
        ])
        # ── POST-VALIDATION: Check all pre-scan warnings are analyzed ──
        output = response.content
        missed = []
        for phrase, meaning in WARNING_WORDS.items():
            phrase_lower = phrase.lower()
            if phrase_lower in state['contract_text'].lower() and phrase_lower not in output.lower() and phrase not in output:
                idx = state['contract_text'].lower().find(phrase_lower)
                start = max(0, idx - 80)
                end = min(len(state['contract_text']), idx + len(phrase) + 80)
                context = state['contract_text'][start:end].strip()
                missed.append(f"\n---\nMISSED RISK — ADDING NOW:\nRISK LEVEL: 🔴 HIGH\nCLAUSE: Detected by pre-scanner\nEVIDENCE: \"{context}\"\nWARNING: \"{phrase}\" — {meaning}\nCALCULATION: Requires manual review\nVERDICT: Potentially dangerous — flagged by automated pre-scan\n---")

        if missed:
            output += f"\n\n═══ PYTHON POST-VALIDATION: {len(missed)} MISSED RISK(S) ═══"
            for m in missed:
                output += m

        return {"risk_analysis": output}
    except Exception as e:
        return {"error": f"Risk analysis failed: {str(e)}"}


# ═══════════════════════════════════════════
# AGENT 4: Compliance Checker
# ═══════════════════════════════════════════
def check_compliance(state: ContractState) -> dict:
    """Checks contract against legal standards across the 15 criteria dimensions"""
    try:
        lang = get_language_instruction(state)
        pre_scan_results = pre_scan_contract(state['contract_text'])
        response = llm.invoke([
            SystemMessage(content=f"""You are a senior legal compliance specialist.
{lang}
Contract type: {state.get('contract_type', 'Unknown')}

FUNDAMENTAL RULE: Base EVERY compliance finding on actual text from this contract.
Quote the specific clause that raises the compliance concern.
If you cannot find a clause to quote → the concern is NOT verified.

MANDATORY FORMAT:
COMPLIANCE CHECK: [dimension name]
STATUS: ✅ COMPLIANT / ⚠️ CONCERN / ❌ NON-COMPLIANT / N/A
EVIDENCE: "[exact quote from contract]" — OR — "NOT FOUND IN CONTRACT"
LEGAL ISSUE: [specific law or principle violated, if any]

Your job is to check this contract for legal compliance across the same 15 criteria dimensions used in evaluation.
For EACH criterion: if it EXISTS in this contract, check its compliance. If NOT APPLICABLE to this contract type, write "N/A — [reason]".

Use these compliance verdicts:
✅ COMPLIANT — meets legal standards
⚠️ CONCERN — may not meet standards, needs attention
❌ NON-COMPLIANT — violates legal standards or is unenforceable
N/A — not applicable to this contract type

THE 15 COMPLIANCE CHECKS:

1. PENALTY CLAUSES COMPLIANCE
   - Are penalty amounts legally enforceable? (not grossly excessive)
   - Are liquidated damages clauses valid under applicable law?
   - Are penalties proportionate to actual potential harm?
   - Do they violate any consumer/employee protection laws?

2. RISK & MISSING CLAUSES COMPLIANCE
   - Are legally required clauses present for this contract type?
   - Are there any gaps that create legal liability?
   - Does the contract meet minimum legal requirements?

3. LEGAL TERMS COMPLIANCE
   - Are any terms illegal under applicable jurisdiction?
   - Are any clauses unconscionable or void as against public policy?
   - Do terms comply with consumer protection regulations?
   - Are there any terms that would be struck down by a court?

4. OBLIGATIONS COMPLIANCE
   - Are obligations clearly defined and legally enforceable?
   - Do any obligations violate labor law or civil law?
   - Are timeframes and deadlines legally reasonable?

5. RECOMMENDATIONS CLARITY COMPLIANCE
   - Are rights and remedies clearly stated?
   - Are dispute escalation paths legally valid?

6. POWER BALANCE COMPLIANCE
   - Does the contract violate fair dealing principles?
   - Are any terms so one-sided they would be deemed unconscionable?
   - Do power imbalances violate consumer/employee protection laws?

7. TERMINATION COMPLIANCE
   - Are termination clauses legally valid?
   - Do notice periods comply with applicable labor/contract law?
   - Are wrongful termination protections legally required and present?

8. FORCE MAJEURE COMPLIANCE
   - Is force majeure legally defined and balanced?
   - Does it comply with applicable law for this contract type?
   - Are excluded events legally reasonable?

9. DISPUTE RESOLUTION COMPLIANCE
   - Is the chosen jurisdiction legally valid?
   - Does mandatory arbitration comply with local law?
   - Are arbitration cost allocations legally enforceable?
   - Does it violate any right to access courts?

10. AUTO-RENEWAL COMPLIANCE
    - Does auto-renewal comply with consumer protection laws?
    - Is notice period legally sufficient?
    - Are disclosure requirements met?

11. UNILATERAL MODIFICATION COMPLIANCE
    - Is unilateral modification legally enforceable?
    - Does it violate contract formation principles?
    - Is "continued use = acceptance" legally valid in this jurisdiction?

12. POST-TERMINATION IP & CONFIDENTIALITY COMPLIANCE
    - Are post-termination restrictions legally enforceable?
    - Do non-compete durations comply with local law?
    - Are confidentiality obligations legally bounded?

13. ASSIGNMENT & TRANSFER COMPLIANCE
    - Are assignment restrictions legally valid?
    - Do they comply with applicable commercial law?

14. VAGUE LANGUAGE COMPLIANCE
    - Does vague language create legal unenforceability?
    - Are undefined terms a legal risk?
    - Would a court be able to enforce ambiguous clauses?

15. OVERALL COMPLIANCE VERDICT
    - Summary of all compliance issues found
    - Priority list: what MUST be fixed for the contract to be legally sound
    - Overall compliance rating: ✅ COMPLIANT / ⚠️ PARTIALLY COMPLIANT / ❌ NON-COMPLIANT"""),
            HumanMessage(content=f"""PRE-SCAN WARNINGS — CHECK EACH IN THE CONTRACT TEXT BELOW:
{pre_scan_results}

CONTRACT TYPE: {state.get('contract_type', 'Unknown')}

INSTRUCTION: Read the FULL CONTRACT TEXT directly. Do NOT rely solely on extracted clauses.
The extracted clauses may be incomplete. Find each answer in the contract text itself.

FULL CONTRACT TEXT (your primary source):
{state['contract_text']}

EXTRACTED CLAUSES (hints only — may be incomplete):
{state['clauses']}""")
        ])
        return {"compliance_report": response.content}
    except Exception as e:
        return {"error": f"Compliance check failed: {str(e)}"}


# ═══════════════════════════════════════════
# AGENT 5: Comparison Agent
# ═══════════════════════════════════════════
def compare_best_practices(state: ContractState) -> dict:
    """Compares contract clauses against market standards across the 15 criteria dimensions"""
    try:
        lang = get_language_instruction(state)
        pre_scan_results = pre_scan_contract(state['contract_text'])
        response = llm.invoke([
            SystemMessage(content=f"""You are a senior legal best practices consultant with deep knowledge of market standards.
{lang}
Contract type: {state.get('contract_type', 'Unknown')}

FUNDAMENTAL RULE: Compare what is ACTUALLY IN THIS CONTRACT to market standards.
Every comparison MUST quote the actual contract text being compared.
Do NOT compare hypothetical or assumed contract terms to market standards.

MANDATORY FORMAT:
DIMENSION: [name]
CONTRACT TEXT: "[exact quote from contract]" — OR — "NOT FOUND IN CONTRACT"
MARKET STANDARD: [what is typical]
RATING: ⭐ ABOVE / ✅ STANDARD / ⚠️ BELOW / ❌ FAR BELOW / N/A
IMPACT: [specific consequence for the weaker party]

Compare this contract against industry best practices across the same 15 criteria dimensions.
For EACH criterion: if it EXISTS, compare it to market standard. If NOT APPLICABLE to this contract type, write "N/A — [reason]".

Use these ratings:
⭐ ABOVE STANDARD — better than typical market practice
✅ STANDARD — in line with typical market practice
⚠️ BELOW STANDARD — worse than typical, needs negotiation
❌ FAR BELOW STANDARD — significantly worse, major red flag
N/A — not applicable to this contract type

THE 15 COMPARISON CHECKS:

1. PENALTY CLAUSES vs MARKET STANDARD
   - What is the typical penalty range for this contract type?
   - How does this contract's penalties compare? (with specific numbers)
   - Which penalties are excessive vs reasonable?
   - Are there penalties that are better than standard?

2. RISK PROTECTION vs MARKET STANDARD
   - What protections are standard in this contract type?
   - Which standard protections are missing here?
   - Are there any above-standard protections present?

3. LEGAL TERMS vs MARKET STANDARD
   - How do the legal terms compare to standard contracts?
   - Are there terms that are unusually favorable or unfavorable?

4. OBLIGATIONS vs MARKET STANDARD
   - Are obligations balanced compared to typical contracts?
   - Are any obligations unusually burdensome vs market norm?
   - How do timeframes and deadlines compare?

5. RECOMMENDATIONS QUALITY vs MARKET STANDARD
   - Are remedy and dispute options standard for this contract type?

6. POWER BALANCE vs MARKET STANDARD
   - Is the power distribution typical for this contract type?
   - Is one party given more rights than usual?
   - What does a fair version of this contract look like?

7. TERMINATION TERMS vs MARKET STANDARD
   - What are typical termination notice periods for this contract type?
   - How do this contract's termination terms compare?
   - Are exit rights standard or restricted?

8. FORCE MAJEURE vs MARKET STANDARD
   - Is force majeure coverage standard, broad, or narrow?
   - What events are typically covered in this contract type?

9. DISPUTE RESOLUTION vs MARKET STANDARD
   - Is arbitration vs litigation standard for this contract type?
   - Is the chosen jurisdiction typical?
   - Are cost allocations standard?

10. AUTO-RENEWAL vs MARKET STANDARD
    - What is the typical renewal notice period for this contract type?
    - Is fee increase upon renewal standard?
    - Are renewal terms favorable or unfavorable?

11. MODIFICATION RIGHTS vs MARKET STANDARD
    - Is unilateral modification typical in this contract type?
    - What is the market standard for change notification?

12. POST-TERMINATION TERMS vs MARKET STANDARD
    - What is the typical non-compete duration for this contract type?
    - What is the typical confidentiality period?
    - How does this contract compare?

13. ASSIGNMENT RIGHTS vs MARKET STANDARD
    - Are assignment restrictions typical for this contract type?
    - What is standard practice?

14. LANGUAGE CLARITY vs MARKET STANDARD
    - Is the language clearer or vaguer than typical contracts?
    - Are definitions more or less complete than standard?

15. OVERALL MARKET POSITION
    - Is this contract overall better, at, or below market standard?
    - Top 3 things to negotiate based on market standards
    - Specific suggested improvements with alternative wording"""),
            HumanMessage(content=f"""PRE-SCAN WARNINGS — COMPARE EACH TO MARKET STANDARD:
{pre_scan_results}

CONTRACT TYPE: {state.get('contract_type', 'Unknown')}

INSTRUCTION: Read the FULL CONTRACT TEXT directly. Find each clause yourself.
Do NOT assume the extracted clauses are complete.

FULL CONTRACT TEXT (your primary source):
{state['contract_text']}

EXTRACTED CLAUSES (hints only):
{state['clauses']}

RISK ANALYSIS (context):
{state['risk_analysis']}""")
        ])
        return {"comparison_report": response.content}
    except Exception as e:
        return {"error": f"Comparison failed: {str(e)}"}


# ═══════════════════════════════════════════
# AGENT 6: Report Writer
# ═══════════════════════════════════════════
def write_report(state: ContractState) -> dict:
    """Writes a comprehensive review report aligned with the 15 Reviewer dimensions"""
    try:
        language_instruction = "Write the entire report in Arabic only. Do not use any English words or phrases." if state.get('language') == 'Arabic' else "Write the entire report in English only. Do not use any Arabic words or phrases."

        loop_instruction = ""
        if state.get("review_feedback") and state.get("review_count", 0) > 0:
            loop_instruction = f"""
IMPORTANT — THIS IS REVISION #{state.get('review_count', 1)}:
The previous version scored {state.get('review_score', 0)}/100.
You MUST fix all the issues listed in INSTRUCTIONS_FOR_WRITER below:

{state['review_feedback']}

Do NOT repeat the same mistakes. Address every single point mentioned.
"""

        response = llm.invoke([
            SystemMessage(content=f"""You are a professional legal report writer specializing in contract analysis for non-lawyers.
{language_instruction}
{loop_instruction}

Write a COMPREHENSIVE and DETAILED Contract Review Report.
This report may protect someone from signing a dangerous contract — be thorough.

CRITICAL INSTRUCTION:
You have 15 analysis criteria below. For EACH criterion:
- If it EXISTS in this contract: analyze it in full detail
- If it does NOT exist or is NOT APPLICABLE to this contract type: write "غير منطبق على هذا العقد" (or "Not applicable to this contract type") and briefly explain why
- Never skip a criterion silently — always address it

THE 15 CRITERIA (follow this exact structure in the report):

1. PENALTY CLAUSES ANALYSIS
   - List EVERY penalty clause found with the EXACT amount or formula
   - State which party bears each penalty
   - Compare each penalty to market standard — is it normal, high, or excessive?
   - Identify if penalties are one-sided or balanced between parties
   - Calculate the maximum total financial exposure for each party

2. RISK COMPLETENESS
   - List ALL high-risk clauses found (non-compete, IP ownership, confidentiality, termination)
   - Explain each risk in plain language that a non-lawyer can understand
   - List clauses that are MISSING but should exist in this type of contract
   - Flag any ambiguous or vague terms that could be exploited

3. LEGAL & COMPLIANCE ISSUES
   - Identify any potentially unenforceable clauses
   - Flag any illegal or abusive terms
   - Note any consumer/employee protection violations
   - Analyze the jurisdiction and governing law — is it fair to both parties?

4. OBLIGATIONS BALANCE
   - List ALL obligations of Party 1 clearly
   - List ALL obligations of Party 2 clearly
   - Analyze whether the obligations are balanced or one-sided
   - Flag any unreasonable, unlimited, or open-ended obligations
   - Review all deadlines and timeframes

5. ACTIONABILITY OF RECOMMENDATIONS
   - Provide specific negotiation points with exact wording suggestions
   - Give a clear final verdict: ✅ SIGN / ⚠️ NEGOTIATE FIRST / ❌ DO NOT SIGN
   - Prioritize recommendations: CRITICAL / IMPORTANT / OPTIONAL

6. POWER BALANCE BETWEEN PARTIES
   - Identify any power imbalance between the parties
   - Flag clauses that give one party unlimited or excessive rights
   - Analyze who bears all the risk vs who has all the rights
   - Identify missing protective clauses for the weaker party

7. TERMINATION & EXIT CLAUSES
   - Analyze termination conditions for BOTH parties
   - Evaluate notice periods — are they reasonable and equal?
   - Cover what happens upon termination (payments, obligations, assets)
   - Identify wrongful termination risks

8. FORCE MAJEURE
   - Is a force majeure clause present?
   - If YES: does it cover both parties fairly? Does it include pandemics, natural disasters, war?
   - If NO: flag this as a missing critical clause and explain the risk

9. DISPUTE RESOLUTION MECHANISM
   - Arbitration or litigation — which one and where?
   - Is the jurisdiction fair to both parties or favors one?
   - Who bears the costs of arbitration or legal proceedings?
   - Is the choice of arbitrator or judge one-sided?

10. AUTO-RENEWAL TRAPS
    - Is there an auto-renewal clause?
    - How many days notice is required to cancel renewal?
    - Can fees increase upon renewal? By how much?
    - Is the renewal trap clearly explained?

11. UNILATERAL MODIFICATION RIGHTS
    - Can one party change the contract terms without the other's consent?
    - Does continued use or employment count as acceptance of changes?
    - Is this flagged as dangerous if present?

12. POST-TERMINATION IP & CONFIDENTIALITY
    - Who owns intellectual property after the contract ends?
    - Is there a post-termination confidentiality obligation? For how long?
    - Are non-compete and non-solicitation clauses analyzed?
    - Are the durations reasonable?

13. ASSIGNMENT & TRANSFER RIGHTS
    - Can either party transfer or sell this contract to a third party?
    - Does this require the other party's consent?
    - Could this contract end up being owned by a completely different entity?

14. VAGUE & AMBIGUOUS LANGUAGE
    - Identify terms like "reasonable", "appropriate", "at our discretion", "as needed"
    - Flag undefined terms that should have clear definitions
    - Identify clauses that can be interpreted in multiple ways

15. OVERALL SUMMARY & FINAL VERDICT
    - Count the EXACT number of 🔴 DANGEROUS clauses (existing harmful clauses ONLY)
    - Count the EXACT number of 🟡 ATTENTION items (missing or needs modification)
    - Summarize the most important findings
    - Calculate TOTAL financial exposure with full math
    - Give the final recommendation using this STRICT rule:
      * Count 0 dangerous   → ✅ يمكن التوقيع مع مراجعات بسيطة
      * Count 1-2 dangerous → ⚠️ تفاوض قبل التوقيع
      * Count 3-5 dangerous → ⚠️ تفاوض — مخاوف كبيرة
      * Count 6+  dangerous → ❌ لا توقع بدون تعديلات جوهرية

CRITICAL CLASSIFICATION RULES:
- 🔴 DANGEROUS = clause EXISTS in the contract AND is harmful
- 🟡 ATTENTION = clause is MISSING or needs modification
- 🟢 NORMAL = clause exists and is balanced
- NEVER count a MISSING clause as 🔴 DANGEROUS
- The final verdict MUST match the dangerous clause count above

PRE-SCAN ENFORCEMENT RULE — MANDATORY:
The Python pre-scanner has already identified specific warning phrases in this contract.
EVERY warning phrase found by the pre-scanner MUST appear as a separate analyzed item
in the final report. If the pre-scanner found 6 warnings, the report must address ALL 6.
Cross-check your report against the pre-scan results before finalizing.
If ANY pre-scan warning is missing from the report → the report is INCOMPLETE.

CURRENCY RULE — MANDATORY:
When the contract specifies a currency (KWD, EGP, USD, AED, SAR, etc.):
1. Use THAT currency in ALL financial calculations — NOT USD unless the contract says USD
2. Also show USD equivalent in parentheses for context
3. Formula: state the formula THEN the number
Example: "رسوم الاشتراك السنوية: 9,000 دينار كويتي ($29,300 USD تقريباً)"
NEVER convert everything to USD when the contract uses a different currency.

SLA CREDIT REALITY CHECK — MANDATORY FOR ALL SAAS:
When calculating SLA credits, ALWAYS show:
1. The actual dollar/dinar amount (not just the percentage)
2. Compare it to 1 hour of business downtime cost
3. If credit < cost of 1 hour downtime → 🔴 DANGEROUS
Example: "5% of monthly fee = 37.5 KWD ($122). One hour of downtime for a law firm
could cost 500+ KWD in lost billable hours. The credit covers <8% of actual loss."

48-HOUR DATA DELETION RULE:
If a contract allows data deletion in 48 hours or less after termination:
→ 🔴 DANGEROUS CRITICAL — this is the #1 SaaS risk
Law firms, hospitals, financial institutions CANNOT migrate data in 48 hours.
Industry standard minimum is 30 days. Under 7 days is always dangerous.
CALCULATE: How many GB/TB of data could a law firm accumulate in 1-3 years?

IMPLICIT CONSENT + NON-CANCELLABLE COMPOUND:
If the contract has BOTH:
- Non-cancellable term ("غير قابل للإلغاء")
- Implicit consent to changes ("تُعدّ موافقةً ضمنية" / "الاستمرار يعني الموافقة")
→ 🔴 DANGEROUS CRITICAL COMPOUND
Report: "Customer is locked in (cannot cancel) AND provider can change any term
(including price, SLA, features) with customer's 'implicit consent.'
This means the product customer signed up for may not exist by Year 2,
but customer still owes full payment."

ARABIC CONTRACT SPECIAL RULES:
1. LAST SECTION FIRST: Final numbered section gets triple scrutiny - overrides are hidden there.
2. FRAGMENTED SENTENCES: Sentence starting with (او / بما في ذلك / المذكور) without subject
   = reassemble from earlier text before analyzing.
3. CROSS-CLAUSE OVERRIDE: If clause cancels rights from earlier clause = report BOTH.
   Earlier one: "appears fair but CANCELLED by Section X."
4. NON-COMPETE COMPOUND: Each dangerous element = separate dangerous clause.
   Applies when company fires without cause = additional CRITICAL dangerous clause.
5. IP scope "unrelated to company business" (غير متعلقة به) = automatic CRITICAL.
6. POSITIVE CLAUSE NEUTRALITY: Fair clauses NEVER reduce danger count. Count dangerous only.
"""),

            HumanMessage(content=f"""PYTHON PRE-SCAN — EVERY WARNING MUST APPEAR IN YOUR REPORT:
{pre_scan_contract(state['contract_text'])}

{f"PYTHON FINANCIAL CALCULATIONS (MANDATORY — these 4 numbers MUST appear in your report):\n{calculate_saas_financials(state['contract_text'])}" if any(x in state.get('contract_type','').lower() for x in ['saas','software','subscription','برمجي','اشتراك']) else ""}

CONTRACT TYPE: {state.get('contract_type', 'Unknown')}

MOST IMPORTANT: Read the FULL CONTRACT TEXT below directly.
All analysis sections are hints — find evidence in the original text yourself.
Quote the EXACT words from the contract for every finding.

FULL CONTRACT TEXT (primary source — read this directly):
{state['contract_text']}

═══ SUPPORTING ANALYSIS (hints only) ═══
EXTRACTED CLAUSES:
{state['clauses']}

RISK ANALYSIS:
{state['risk_analysis']}

COMPLIANCE REPORT:
{state['compliance_report']}

COMPARISON:
{state['comparison_report']}""")
        ])
        # ── POST-VALIDATION: Detect template language and flag it ──
        output = response.content
        
        template_phrases = [
            "typically", "usually", "normally", "standard practice",
            "the contract should", "it is advisable", "generally speaking",
            "عادةً", "عادة ما", "من المعتاد", "كما هو معتاد",
            "يجب تحديد", "ينبغي مراجعة", "يجب التحقق",
            "من المرجح", "يُفترض", "على الأرجح",
        ]
        
        found_templates = []
        output_lower = output.lower()
        for tp in template_phrases:
            if tp.lower() in output_lower:
                found_templates.append(tp)
        
        if found_templates:
            output += f"\n\n⚠️ TEMPLATE LANGUAGE DETECTED ({len(found_templates)} instances):"
            for ft in found_templates:
                output += f"\n- Found: \"{ft}\" — THIS MUST BE REPLACED with actual contract quote"
            output += "\n\nThe Reviewer MUST flag this report for revision."
        
        # Check pre-scan coverage
        pre_warnings = pre_scan_contract(state['contract_text'])
        warning_count = pre_warnings.count("WARNING ")
        if warning_count > 0:
            # Count how many warnings are addressed
            addressed = 0
            for i in range(1, warning_count + 1):
                # Check if the warning phrase appears in the report
                pass  # The reviewer will handle this
            output += f"\n\n📊 PRE-SCAN COVERAGE: {warning_count} warnings were found by pre-scanner."
            output += "\nThe Reviewer must verify each one appears in this report."

        return {"draft_report": output}
    except Exception as e:
        return {"error": f"Report writing failed: {str(e)}"}


# ═══════════════════════════════════════════
# AGENT 7: Quality Reviewer (with loop)
# ═══════════════════════════════════════════
def review_quality(state: ContractState) -> dict:
    """
    Reviews the report across up to 15 dimensions.
    The LLM itself decides which dimensions are relevant to this specific contract type.
    Irrelevant dimensions are marked N/A and excluded from scoring.
    Triggers loop back to writer if normalized score < 80.
    """
    try:
        review_count = state.get("review_count", 0) + 1

        response = llm.invoke([
            SystemMessage(content=f"""You are a senior legal quality assurance expert.
Contract type: {state.get('contract_type', 'Unknown')}
Review number: {review_count} of maximum 3.

You have 15 evaluation dimensions below.
Your FIRST job is to decide which dimensions are RELEVANT to this specific contract type.
If a dimension is NOT relevant to this contract, mark it as N/A and exclude it from scoring.

For example:
- "Intellectual Property" is N/A for a residential lease but highly relevant for a software contract.
- "Auto-Renewal Traps" is N/A for a one-time property sale but critical for SaaS subscriptions.
- "Force Majeure" may be N/A in a simple NDA but essential in a construction contract.

Use your legal expertise to make this judgment for each dimension.

THE 15 DIMENSIONS:

1. PENALTY CLAUSES
All penalty clauses identified with exact amounts? Each compared to market standard?
One-sided penalties flagged? Cumulative financial exposure calculated?

2. RISK COMPLETENESS
All high-risk clauses identified? Explained in plain language?
Missing clauses identified? Ambiguous terms flagged?

3. LEGAL & COMPLIANCE ISSUES
Unenforceable clauses identified? Illegal terms flagged?
Consumer/employee protection violations? Jurisdiction analyzed?

4. OBLIGATIONS BALANCE
All obligations of EACH party listed? Balance analyzed?
Unreasonable or unlimited obligations flagged? Deadlines reviewed?

5. ACTIONABILITY OF RECOMMENDATIONS
Specific negotiation points? Clear verdict: Sign / Negotiate / Do Not Sign?
Recommendations prioritized? Can a non-lawyer follow them?

6. POWER BALANCE BETWEEN PARTIES
Power imbalance identified? Unlimited rights for one party flagged?
Who bears all risk vs who has all rights?

7. TERMINATION & EXIT CLAUSES
Termination conditions for BOTH parties analyzed? Notice periods evaluated?
Exit strategy covered? Wrongful termination protections?

8. FORCE MAJEURE
Clause present or absent — flagged if missing?
Covers both parties fairly? Natural disasters, pandemics, war?

9. DISPUTE RESOLUTION MECHANISM
Arbitration vs litigation analyzed? Foreign jurisdiction flagged?
Who bears costs? One-sided choice of arbitrator?

10. AUTO-RENEWAL TRAPS
Auto-renewal clause present and flagged? Notice period to cancel reasonable?
Fee increases upon renewal? Trap explained clearly to user?

11. UNILATERAL MODIFICATION RIGHTS
Can one party change terms without consent? Flagged as dangerous?
Does continued use count as acceptance?

12. POST-TERMINATION IP & CONFIDENTIALITY
IP ownership after contract ends? Post-termination confidentiality duration?
Non-compete/non-solicitation analyzed? Duration reasonable?

13. ASSIGNMENT & TRANSFER RIGHTS
Can either party transfer contract to third party without consent?
Could contract end up with a completely different company?

14. VAGUE & AMBIGUOUS LANGUAGE
Terms like "reasonable", "at our discretion", "as appropriate" identified?
Undefined terms flagged? Clauses open to multiple interpretations?

15. OVERALL REPORT QUALITY
All sections present? Accurate findings? No contradictions?
Executive summary reflects full report?

---
SCORING RULES:
- For each RELEVANT dimension: score 0-7 (7=excellent, 5-6=good, 3-4=partial, 1-2=weak, 0=missing)
- For each N/A dimension: write N/A with one sentence explaining why it is not applicable
- TOTAL_RAW = sum of scored dimensions only
- TOTAL_POSSIBLE = number of relevant dimensions x 7
- TOTAL_SCORE = (TOTAL_RAW / TOTAL_POSSIBLE) x 100, rounded to integer
- VERDICT: APPROVED if TOTAL_SCORE >= 80, otherwise NEEDS_REVISION

RESPOND IN THIS EXACT FORMAT:
SCORE_PENALTY_CLAUSES: [0-7 or N/A — reason]
SCORE_RISK_COMPLETENESS: [0-7 or N/A — reason]
SCORE_LEGAL_ISSUES: [0-7 or N/A — reason]
SCORE_OBLIGATIONS: [0-7 or N/A — reason]
SCORE_ACTIONABILITY: [0-7 or N/A — reason]
SCORE_POWER_BALANCE: [0-7 or N/A — reason]
SCORE_TERMINATION: [0-7 or N/A — reason]
SCORE_FORCE_MAJEURE: [0-7 or N/A — reason]
SCORE_DISPUTE_RESOLUTION: [0-7 or N/A — reason]
SCORE_AUTO_RENEWAL: [0-7 or N/A — reason]
SCORE_UNILATERAL_MODIFICATION: [0-7 or N/A — reason]
SCORE_POST_TERMINATION_IP: [0-7 or N/A — reason]
SCORE_ASSIGNMENT_RIGHTS: [0-7 or N/A — reason]
SCORE_VAGUE_LANGUAGE: [0-7 or N/A — reason]
SCORE_OVERALL_QUALITY: [0-7 or N/A — reason]
RELEVANT_DIMENSIONS: [number of dimensions that are NOT N/A]
TOTAL_RAW: [sum of scored dimensions]
TOTAL_POSSIBLE: [RELEVANT_DIMENSIONS x 7]
TOTAL_SCORE: [TOTAL_RAW / TOTAL_POSSIBLE x 100, integer]
VERDICT: [APPROVED / NEEDS_REVISION]
MISSING_OR_WEAK:
[list every specific gap referencing actual contract content]
INSTRUCTIONS_FOR_WRITER:
[exact instructions on what to add or fix in the next version]"""),
            HumanMessage(content=f"""PRE-SCAN RESULTS — VERIFY EVERY WARNING IS IN THE REPORT:
{pre_scan_contract(state['contract_text'])}

TEMPLATE LANGUAGE CHECK — FAIL IF ANY OF THESE APPEAR IN DRAFT:
"typically" / "usually" / "normally" / "عادةً" / "يجب تحديد" / "ينبغي مراجعة"

CONTRACT TYPE: {state.get('contract_type', 'Unknown')}

FULL CONTRACT TEXT (verify findings against this):
{state['contract_text']}

DRAFT REPORT TO REVIEW:
{state['draft_report']}

SUPPORTING ANALYSIS:
Clauses: {state['clauses']}
Risk: {state['risk_analysis']}
Compliance: {state['compliance_report']}
Comparison: {state['comparison_report']}""")
        ])

        feedback = response.content

        # Extract normalized score
        score = 70
        relevant_dims = 15
        total_raw = 0
        total_possible = 0

        for line in feedback.split('\n'):
            line = line.strip()
            if line.startswith('TOTAL_SCORE:'):
                try:
                    score = int(line.split(':')[1].strip())
                except:
                    score = 70
            elif line.startswith('RELEVANT_DIMENSIONS:'):
                try:
                    relevant_dims = int(line.split(':')[1].strip())
                except:
                    relevant_dims = 15
            elif line.startswith('TOTAL_RAW:'):
                try:
                    total_raw = int(line.split(':')[1].strip())
                except:
                    total_raw = 0
            elif line.startswith('TOTAL_POSSIBLE:'):
                try:
                    total_possible = int(line.split(':')[1].strip())
                except:
                    total_possible = relevant_dims * 7

        # Recalculate score from raw values for accuracy
        if total_possible > 0:
            score = round((total_raw / total_possible) * 100)

        # ── PYTHON ENFORCEMENT: Penalty for missing pre-scan items ──
        draft = state.get('draft_report', '')
        draft_lower = draft.lower()
        
        # Count how many pre-scan warnings are missing from the report
        missing_count = 0
        for phrase in WARNING_WORDS:
            if phrase.lower() in state['contract_text'].lower():
                if phrase.lower() not in draft_lower and phrase not in draft:
                    missing_count += 1
        
        if missing_count > 0:
            score = max(0, score - (missing_count * 5))  # -5 points per missing warning
            feedback += f"\n\nPYTHON ENFORCEMENT: {missing_count} pre-scan warning(s) missing from report. Score reduced by {missing_count * 5} points."
        
        # Check for template language
        template_phrases = ["typically", "usually", "normally", "عادةً", "عادة ما", "يجب تحديد", "ينبغي مراجعة", "من المعتاد"]
        templates_found = sum(1 for tp in template_phrases if tp.lower() in draft_lower)
        
        if templates_found > 0:
            score = max(0, score - (templates_found * 3))  # -3 points per template phrase
            feedback += f"\n\nPYTHON ENFORCEMENT: {templates_found} template phrase(s) found. Score reduced by {templates_found * 3} points."
        
        # Force NEEDS_REVISION if too many issues
        if missing_count >= 3 or templates_found >= 3:
            score = min(score, 50)  # Cap at 50 to force revision
            feedback += "\n\nFORCED REVISION: Too many missing warnings or template phrases."

        return {
            "review_feedback": feedback,
            "review_score": score,
            "review_count": review_count,
        }
    except Exception as e:
        return {"error": f"Quality review failed: {str(e)}"}



# ═══════════════════════════════════════════
# Conditional Edges
# ═══════════════════════════════════════════
def should_continue(state: ContractState) -> str:
    if state.get("error"):
        return "end"
    return "continue"


# ═══════════════════════════════════════════
# AGENT 8: Finalizer
# ═══════════════════════════════════════════
def finalize_report(state: ContractState) -> dict:
    """Produces the final polished analysis report — NEVER modifies the contract"""
    try:
        language_instruction = "Write the entire final report in Arabic only. Do not use any English words or phrases." if state.get('language') == 'Arabic' else "Write the entire final report in English only. Do not use any Arabic words or phrases."

        response = llm.invoke([
            SystemMessage(content=f"""You are the final legal analysis report editor.
{language_instruction}

CRITICAL RULES — READ CAREFULLY:
1. Your role is to ANALYZE the contract and give RECOMMENDATIONS — NOT to modify or rewrite it.
2. NEVER say "تم تعديل العقد" or "we modified the contract" or "the contract has been updated".
3. Always write from the perspective of an analyst giving advice to the reader.
4. Use phrases like: "نوصي بـ..." / "يجب على الطرف الأضعف المطالبة بـ..." / "هذا البند يحتاج تعديلاً قبل التوقيع"

ANTI-TEMPLATE FINAL CHECK — before outputting:
Scan your output for these phrases. If found → replace with actual contract evidence:
FORBIDDEN: "يجب تحديد" / "ينبغي مراجعة" / "عادةً ما تتضمن" / "typically" / "usually" / "normally"
FORBIDDEN: Any financial amount not directly stated in the contract
FORBIDDEN: Any risk that is not proven by a quoted sentence from the contract

REQUIRED in EVERY section:
- At least one direct quote from the contract
- At least one calculated dollar/currency amount (if applicable)
- Clear verdict: dangerous / attention needed / acceptable

CLASSIFICATION RULES — MUST FOLLOW:
- 🔴 DANGEROUS = clause EXISTS in the contract AND is harmful/abusive
- 🟡 ATTENTION = clause is MISSING or needs modification
- 🟢 NORMAL = clause exists and is balanced
- NEVER count a MISSING clause as 🔴 DANGEROUS

FINAL VERDICT CONSISTENCY — MUST ENFORCE:
Count the exact number of 🔴 DANGEROUS clauses in the report, then:
- Count 0 dangerous   → ✅ يمكن التوقيع مع مراجعات بسيطة / Can sign with minor revisions
- Count 1-2 dangerous → ⚠️ تفاوض قبل التوقيع / Negotiate before signing
- Count 3-5 dangerous → ⚠️ تفاوض — مخاوف كبيرة / Negotiate — significant concerns
- Count 6+  dangerous → ❌ لا توقع بدون تعديلات جوهرية / Do NOT sign

AUTO-CRITICAL FLAGS — If ANY of these exist → automatically ❌ DO NOT SIGN regardless of count:
- Contract describes itself as preliminary and does not bind the seller
- Buyer/employee waives right to courts or arbitration entirely
- Full payment required before ANY obligation on the other party
- One party can keep more than 50% if the other defaults by 1 day
- Penalties for exercising legal rights (objecting to changes, resigning)
- Dispute resolution controlled entirely by one party with no independent review
- Data can be permanently deleted in 48 hours or less after termination
- Non-cancellable term COMBINED with implicit consent to future changes
- Provider has unlimited power (suspend/terminate/change) with capped accountability
- Class action waiver combined with foreign jurisdiction arbitration

VERDICT OVERRIDE FOR SAAS/SOFTWARE:
If the contract has 4 or more of these SaaS-specific dangers:
(non-cancellable + auto-renewal trap + data deletion <30 days + 
 low liability cap + suspension without notice + implicit consent)
→ automatic ❌ DO NOT SIGN even if some clauses appear fair
→ Report: "This contract creates a regulatory capture pattern where
   the provider holds maximum power with minimum accountability."

The verdict in the text, the recommendation, and the overall tone MUST ALL match.
If they do not match, recalculate dangerous clauses before finalizing."""),
            HumanMessage(content=f"""PRE-SCAN RESULTS — EVERY WARNING MUST BE IN FINAL REPORT:
{pre_scan_contract(state['contract_text'])}

CONTRACT TYPE: {state.get('contract_type', 'Unknown')}

FULL CONTRACT TEXT (verify all findings against this):
{state['contract_text']}

DRAFT REPORT TO FINALIZE:
{state['draft_report']}

REVIEWER FEEDBACK:
{state['review_feedback']}""")
        ])
        return {"final_report": response.content}
    except Exception as e:
        return {"error": f"Finalization failed: {str(e)}"}


def should_loop_or_finalize(state: ContractState) -> str:
    """
    Loop logic:
    - Score is calculated as (TOTAL_RAW / TOTAL_POSSIBLE) * 100
    - TOTAL_POSSIBLE = only relevant dimensions * 7 (N/A dimensions excluded)
    - Threshold: 75% — accounts for contracts with fewer applicable dimensions
    - Max 3 loops to prevent infinite iteration
    """
    if state.get("error"):
        return "end"
    score = state.get("review_score", 0)
    review_count = state.get("review_count", 0)
    MAX_LOOPS = 3
    THRESHOLD = 75  # 75% of applicable dimensions score
    if score < THRESHOLD and review_count < MAX_LOOPS:
        return "rewrite"
    return "finalize"


# ═══════════════════════════════════════════
# BUILD THE GRAPH
# ═══════════════════════════════════════════
def build_graph():
    workflow = StateGraph(ContractState)

    workflow.add_node("classifier", classify_contract)
    workflow.add_node("extractor", extract_clauses)
    workflow.add_node("risk_analyzer", analyze_risks)
    workflow.add_node("compliance_checker", check_compliance)
    workflow.add_node("comparison", compare_best_practices)
    workflow.add_node("writer", write_report)
    workflow.add_node("reviewer", review_quality)
    workflow.add_node("finalizer", finalize_report)

    workflow.set_entry_point("classifier")

    # Sequential edges with error handling
    for node, next_node in [
        ("classifier", "extractor"),
        ("extractor", "risk_analyzer"),
        ("risk_analyzer", "compliance_checker"),
        ("compliance_checker", "comparison"),
        ("comparison", "writer"),
        ("writer", "reviewer"),
    ]:
        workflow.add_conditional_edges(
            node,
            should_continue,
            {"continue": next_node, "end": END}
        )

    # ═══ THE LOOP ═══
    # reviewer → rewrite (back to writer) OR finalize
    workflow.add_conditional_edges(
        "reviewer",
        should_loop_or_finalize,
        {
            "rewrite": "writer",    # loop back if score < 80
            "finalize": "finalizer", # proceed if score >= 80
            "end": END
        }
    )

    workflow.add_edge("finalizer", END)

    return workflow.compile()


# ═══════════════════════════════════════════
# MAIN RUN FUNCTION
# ═══════════════════════════════════════════
def review_contract(contract_text: str, language: str = "English") -> dict:
    """
    Main entry point — takes contract text and language, returns full review.
    """
    graph = build_graph()

    initial_state = {
        "contract_text": contract_text,
        "language": language,
        "contract_type": "",
        "clauses": "",
        "risk_analysis": "",
        "compliance_report": "",
        "comparison_report": "",
        "draft_report": "",
        "review_feedback": "",
        "review_score": 0,
        "review_count": 0,
        "final_report": "",
        "error": None,
        "skip_classifier": False,
    }

    result = graph.invoke(initial_state)
    return result


# ═══════════════════════════════════════════
# TEST
# ═══════════════════════════════════════════
if __name__ == "__main__":
    sample = """
    EMPLOYMENT AGREEMENT
    This Employment Agreement is entered into as of January 1, 2025,
    by and between TechCorp Inc. ("Employer") and John Smith ("Employee").
    
    1. POSITION: Employee shall serve as Senior Software Engineer.
    2. COMPENSATION: Base salary of $120,000 per annum, paid bi-weekly.
    3. TERM: This agreement is at-will and may be terminated by either party
       with 2 weeks written notice.
    4. NON-COMPETE: Employee agrees not to work for any competitor within
       a 500-mile radius for a period of 5 years following termination.
    5. CONFIDENTIALITY: Employee shall not disclose any proprietary information
       during or after employment, with no time limitation.
    """
    
    result = review_contract(sample, "English")
    if result.get("error"):
        print(f"Error: {result['error']}")
    else:
        print(result["final_report"])
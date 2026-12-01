"""
Legal Contract Reviewer — Streamlit Web UI
Arabic-first UI with Contract Type selection
"""

import streamlit as st
import time
from io import BytesIO

# ─── Page Config ───
st.set_page_config(
    page_title="مراجع العقود القانونية | مدعوم بالذكاء الاصطناعي",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ─── Custom CSS ───
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    .stApp { font-family: 'Inter', sans-serif; }
    .hero { text-align: center; padding: 2rem 1rem 1.5rem; }
    .contract-type-badge {
        display: inline-block; background: #eef2ff; color: #4f46e5;
        border: 1px solid #c7d2fe; border-radius: 20px;
        padding: 0.3rem 1rem; font-size: 0.9rem; font-weight: 600;
        margin: 0.5rem 0;
    }
    .report-container {
        background: #ffffff; border: 1px solid #e5e7eb;
        border-radius: 16px; padding: 2rem; margin-top: 1rem; line-height: 1.8;
    }
    .stat-card { background: #f8fafc; border: 1px solid #e5e7eb; border-radius: 12px; padding: 1rem; text-align: center; }
    .stat-number { font-size: 1.8rem; font-weight: 700; }
    .stat-label { font-size: 0.82rem; color: #6b7280; margin-top: 0.2rem; }
    #MainMenu {visibility: hidden;} footer {visibility: hidden;}
    .stDeployButton {display: none;} header[data-testid="stHeader"] {display: none;}
    .stButton > button { border-radius: 10px; font-weight: 600; padding: 0.6rem 2rem; transition: all 0.2s; }
</style>
""", unsafe_allow_html=True)


# ─── Contract Types ───
CONTRACT_TYPES = {
    "💼 عقد توظيف": "Employment Contract",
    "🏠 عقد إيجار سكني": "Residential Lease",
    "🏪 عقد إيجار تجاري": "Commercial Lease",
    "🏗️ عقد مقاولات وبناء": "Construction Contract",
    "🤝 عقد شراكة تجارية": "Business Partnership",
    "🔒 اتفاقية سرية (NDA)": "Non-Disclosure Agreement",
    "💻 عقد خدمات برمجية (SaaS)": "SaaS Subscription Agreement",
    "📋 عقد خدمات استشارية": "Consulting Agreement",
    "🏡 عقد بيع عقار": "Property Sale Agreement",
    "📦 عقد وكالة تجارية": "Commercial Agency Agreement",
    "🛠️ عقد خدمات مستقلة (فريلانس)": "Freelance Services Agreement",
    "📄 نوع آخر — اكتشف تلقائياً": "auto",
}


# ─── Session State ───
for key, val in {
    "review_result": None,
    "processing": False,
    "selected_type_label": list(CONTRACT_TYPES.keys())[0],
    "selected_type_value": list(CONTRACT_TYPES.values())[0],
    "selected_language": "Arabic",
    "file_bytes": None,
    "file_name": "",
}.items():
    if key not in st.session_state:
        st.session_state[key] = val


# ═══════════════════════════════════════════
# HERO
# ═══════════════════════════════════════════
st.markdown('''<div class="hero">
<p style="font-size:2.4rem; font-weight:700; color:#1a1a2e; margin-bottom:0.2rem;">AI-Powered Legal Contract Reviewer</p>
<p style="font-size:2.4rem; font-weight:700; color:#1a1a2e; margin-top:0;">⚖️ مراجعة العقود القانونية المدعومة بالذكاء الاصطناعي</p>
</div>''', unsafe_allow_html=True)

st.markdown("---")


# ═══════════════════════════════════════════
# UPLOAD + CONTRACT TYPE + LANGUAGE
# ═══════════════════════════════════════════
if not st.session_state.review_result and not st.session_state.processing:

    # Language Selection
    col_lang1, col_lang2 = st.columns([0.08, 0.92])
    with col_lang1:
        st.markdown("<p style='font-size:1.8rem; margin-top:0.3rem;'>🌐</p>", unsafe_allow_html=True)
    with col_lang2:
        selected_language = st.selectbox(
            label="لغة التقرير",
            options=["العربية", "English"],
            index=0,
        )
    language_value = "Arabic" if selected_language == "العربية" else "English"

    st.markdown("")

    # Contract Type
    col_icon, col_select = st.columns([0.08, 0.92])
    with col_icon:
        st.markdown("<p style='font-size:1.8rem; margin-top:0.3rem;'>📁</p>", unsafe_allow_html=True)
    with col_select:
        selected_label = st.selectbox(
            label="نوع العقد / Contract Type",
            options=list(CONTRACT_TYPES.keys()),
            index=None,
            placeholder="اختر نوع العقد... / Select contract type...",
        )
    selected_value = CONTRACT_TYPES.get(selected_label, None)

    if selected_value and selected_value != "auto":
        st.caption("✅ سيتم توجيه التحليل مباشرةً بناءً على نوع العقد المحدد.")
    elif selected_value == "auto":
        st.caption("🔍 سيحدد الذكاء الاصطناعي نوع العقد تلقائياً من محتوى الملف.")

    st.markdown("")

    uploaded_file = st.file_uploader("📄 تحميل الملف (PDF) / Upload PDF", type=["pdf"])

    if uploaded_file:
        file_size = uploaded_file.size / 1024
        st.info(f"📎 {uploaded_file.name} ({file_size:.1f} KB)")

        st.markdown("")
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            if not selected_value:
                st.warning("⚠️ اختر نوع العقد أولاً / Please select contract type first.")
            elif st.button("🚀 ابدأ المراجعة / Start Review", use_container_width=True, type="primary"):
                st.session_state.selected_type_label = selected_label
                st.session_state.selected_type_value = selected_value
                st.session_state.selected_language = language_value
                st.session_state.processing = True
                st.session_state.file_bytes = uploaded_file.read()
                st.session_state.file_name = uploaded_file.name
                st.rerun()

else:
    uploaded_file = None


# ═══════════════════════════════════════════
# PROCESSING
# ═══════════════════════════════════════════
if st.session_state.processing:

    file_bytes = st.session_state.get("file_bytes", None)
    if not file_bytes:
        st.error("❌ حدث خطأ في رفع الملف. حاول مرة أخرى.")
        st.session_state.processing = False
        st.stop()

    contract_type_value = st.session_state.selected_type_value
    contract_type_label = st.session_state.selected_type_label
    skip_classifier = contract_type_value != "auto"

    with st.spinner("جاري استخراج النص من الملف..."):
        try:
            import PyPDF2
            import subprocess
            import tempfile
            import os

            # Save to temp file for pdftotext
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(file_bytes)
                tmp_path = tmp.name

            # Method 1: pdftotext (better Arabic support)
            try:
                result = subprocess.run(
                    ["pdftotext", "-layout", tmp_path, "-"],
                    capture_output=True, text=True, timeout=30
                )
                contract_text = result.stdout.strip()
            except Exception:
                contract_text = ""

            # Method 2: Fallback to PyPDF2
            if not contract_text:
                reader = PyPDF2.PdfReader(BytesIO(file_bytes))
                contract_text = ""
                for page in reader.pages:
                    contract_text += page.extract_text() or ""
                contract_text = contract_text.strip()

            # Cleanup
            try:
                os.unlink(tmp_path)
            except Exception:
                pass

            # Readability check
            if contract_text:
                readable = sum(1 for c in contract_text if c.isalpha() or c.isdigit() or c in ' ،,.:؟?!()%-')
                total = len(contract_text.replace(' ', '').replace('\n', ''))
                readability = readable / total if total > 0 else 0
                if readability < 0.3:
                    contract_text = ""

        except Exception as e:
            st.error(f"❌ خطأ في قراءة الملف: {str(e)}")
            st.session_state.processing = False
            st.stop()

    if not contract_text:
        st.error("""❌ لم نتمكن من قراءة محتوى هذا الملف.

**السبب المحتمل:** الملف يحتوي على نص عربي محفوظ بـ encoding غير صحيح (مثل Helvetica font).

**الحل:**
1. افتح الـ PDF في أي برنامج (Adobe, Preview, Chrome)
2. اختار كل النص (Cmd+A أو Ctrl+A)
3. انسخه (Cmd+C أو Ctrl+C)
4. الصقه في ملف .txt جديد
5. ارفع الملف الجديد""")
        st.session_state.processing = False
        st.stop()

    st.markdown("---")
    st.markdown("### ⚙️ جاري تحليل العقد...")
    progress_bar = st.progress(0)
    status_placeholder = st.empty()

    from legal_contract_reviewer import build_graph

    initial_contract_type = contract_type_value if skip_classifier else ""

    state = {
        "contract_text": contract_text,
        "language": st.session_state.get("selected_language", "Arabic"),
        "contract_type": initial_contract_type,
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
        "skip_classifier": skip_classifier,
    }

    node_to_index = {
        "classifier": 0, "extractor": 1, "risk_analyzer": 2,
        "compliance_checker": 3, "comparison": 4, "writer": 5,
        "reviewer": 6, "finalizer": 7,
    }

    STATUS_MESSAGES = {
        "classifier":         "🔍 جاري تحديد نوع العقد...",
        "extractor":          "📋 جاري استخراج بنود العقد...",
        "risk_analyzer":      "⚠️ جاري تحليل المخاطر...",
        "compliance_checker": "✅ جاري فحص الامتثال القانوني...",
        "comparison":         "📊 جاري المقارنة بالمعايير...",
        "writer":             "✍️ جاري كتابة التقرير...",
        "reviewer":           "🔍 جاري مراجعة جودة التقرير...",
        "finalizer":          "🏁 جاري إنهاء التقرير...",
    }

    graph = build_graph()
    error_occurred = False

    if skip_classifier:
        progress_bar.progress(1 / len(node_to_index))
        status_placeholder.info("📁 نوع العقد محدد مسبقاً — جاري استخراج البنود...")

    try:
        for event in graph.stream(state):
            for node_name, node_output in event.items():
                if node_name in node_to_index:
                    idx = node_to_index[node_name]

                    if node_name == "classifier" and skip_classifier:
                        state.update(node_output)
                        continue

                    if node_output.get("error"):
                        status_placeholder.error(f"❌ حدث خطأ: {node_output['error']}")
                        error_occurred = True
                        break

                    progress_bar.progress((idx + 1) / len(node_to_index))
                    status_placeholder.info(STATUS_MESSAGES.get(node_name, "جاري التحليل..."))
                    state.update(node_output)
            if error_occurred:
                break

    except Exception as e:
        st.error(f"❌ خطأ: {str(e)}")
        error_occurred = True

    if not error_occurred:
        progress_bar.progress(1.0)
        st.session_state.review_result = state
        st.session_state.processing = False
        st.success("✅ تمت المراجعة بنجاح!")
        time.sleep(1)
        st.rerun()
    else:
        st.session_state.processing = False


# ═══════════════════════════════════════════
# RESULTS
# ═══════════════════════════════════════════
if st.session_state.review_result:
    result = st.session_state.review_result
    final_report = result.get("final_report", "")

    st.markdown("---")

    # ── Verdict Banner ──
    final_lower = final_report.lower()

    # Auto-critical flags
    is_auto_critical = any(phrase in final_lower for phrase in [
        "does not bind", "لا يُلزم", "لا يلزم",
        "preliminary", "ابتدائي",
        "fraud risk", "خطر احتيال",
        "dangerous critical", "خطير للغاية",
        "total loss", "خسارة كاملة",
        "do not sign", "لا توقع", "لا تُوقّع",
        "regulatory capture", "maximum power with minimum accountability",
        "data deleted in 48", "حذف البيانات خلال 48",
        "لا يُنصح بالتوقيع",
    ])

    is_negotiate = any(phrase in final_lower for phrase in [
        "negotiate", "تفاوض", "⚠️", "يحتاج تعديلات",
        "negotiate first", "تفاوض قبل التوقيع", "تفاوض أولاً",
        "partially compliant", "جزئياً"
    ])

    is_do_not_sign = any(phrase in final_lower for phrase in [
        "do not sign", "لا توقع", "لا تُوقّع", "لا يُنصح بالتوقيع",
        "عالي الخطورة", "high risk"
    ])

    is_sign = any(phrase in final_lower for phrase in [
        "✅ sign", "✅ يمكن التوقيع", "يمكن التوقيع", "safe to sign",
        "can sign", "مقبول ويمكن"
    ])

    if is_auto_critical or (is_do_not_sign and not is_negotiate):
        verdict_color = "#fef2f2"
        verdict_border = "#ef4444"
        verdict_icon = "❌"
        verdict_text = "لا يُنصح بالتوقيع على هذا العقد دون تعديلات جوهرية"
        verdict_label = "عقد عالي الخطورة"
        verdict_label_color = "#ef4444"
    elif is_sign and not is_negotiate and not is_do_not_sign:
        verdict_color = "#f0fdf4"
        verdict_border = "#22c55e"
        verdict_icon = "✅"
        verdict_text = "العقد يبدو معقولاً ومتوازناً بشكل عام"
        verdict_label = "عقد مقبول"
        verdict_label_color = "#16a34a"
    else:
        verdict_color = "#fffbeb"
        verdict_border = "#f59e0b"
        verdict_icon = "⚠️"
        verdict_text = "يحتاج العقد إلى مراجعة ومفاوضة قبل التوقيع"
        verdict_label = "عقد يحتاج تعديلات"
        verdict_label_color = "#d97706"

    st.markdown(f'''
    <div style="background:{verdict_color}; border:2px solid {verdict_border};
                border-radius:16px; padding:1.5rem 2rem; margin-bottom:1.5rem; text-align:center;">
        <div style="font-size:2.5rem;">{verdict_icon}</div>
        <div style="font-size:1.3rem; font-weight:700; color:{verdict_label_color}; margin:0.3rem 0;">{verdict_label}</div>
        <div style="font-size:1rem; color:#374151;">{verdict_text}</div>
    </div>
    ''', unsafe_allow_html=True)

    st.markdown("")

    # ── Full Report ──
    st.markdown("---")
    st.markdown("### 📄 تقرير المراجعة الكامل")
    st.markdown(f'<div class="report-container">{final_report if final_report else "لم يتم إنشاء تقرير."}</div>', unsafe_allow_html=True)

    # ── Details Tabs ──
    st.markdown("---")
    with st.expander("🔎 تفاصيل التحليل المتقدم"):
        tabs = st.tabs(["البنود المستخرجة", "تحليل المخاطر", "الامتثال", "مقارنة المعايير"])
        with tabs[0]: st.markdown(result.get("clauses", "—"))
        with tabs[1]: st.markdown(result.get("risk_analysis", "—"))
        with tabs[2]: st.markdown(result.get("compliance_report", "—"))
        with tabs[3]: st.markdown(result.get("comparison_report", "—"))

    # ── New Review Button ──
    st.markdown("---")
    col_n1, col_n2, col_n3 = st.columns([1, 2, 1])
    with col_n2:
        if st.button("🔄 مراجعة عقد جديد / New Review", use_container_width=True, type="secondary"):
            for key in ["review_result", "processing", "file_bytes", "file_name"]:
                st.session_state[key] = None if key in ["review_result", "file_bytes", "file_name"] else False
            st.session_state.selected_type_label = list(CONTRACT_TYPES.keys())[0]
            st.session_state.selected_type_value = list(CONTRACT_TYPES.values())[0]
            st.session_state.selected_language = "Arabic"
            st.rerun()
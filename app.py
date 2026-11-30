from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Health Risk Predictor", page_icon="🩺", layout="wide")

TEXT = {
    "title": ("Health Risk Predictor", "التنبؤ بالحالة الصحية"),
    "subtitle": ("Diabetes, heart disease and hypertension", "السكر وأمراض القلب والضغط"),
    "disclaimer": ("Student machine-learning project. It is not a medical diagnosis.",
                   "مشروع تعليمي للتعلم الآلي، وليس تشخيصًا طبيًا."),
    "predict_tab": ("🔍 Prediction", "🔍 التوقع"),
    "dash_tab": ("📊 Dashboard", "📊 لوحة المعلومات"),
    "analysis_tab": ("🧪 Analysis", "🧪 التحليل"),
    "personal": ("Personal information", "البيانات الشخصية"),
    "labs": ("Lab tests", "التحاليل"),
    "pressure": ("Blood pressure and lifestyle", "الضغط ونمط الحياة"),
    "predict": ("Predict", "اعرض النتيجة"),
    "result": ("Predicted condition", "الحالة المتوقعة"),
    "probability": ("Probability of each disease", "احتمال كل مرض"),
    "all_classes": ("Probability of each class", "احتمال كل حالة"),
    "patients": ("Patients", "عدد المرضى"),
    "healthy": ("Healthy", "سليم"),
    "diabetes": ("Diabetes", "السكر"),
    "heart": ("Heart disease", "أمراض القلب"),
    "hypertension": ("Hypertension", "الضغط"),
    "overview": ("Training data overview", "نظرة عامة على بيانات التدريب"),
    "distribution": ("Class distribution", "توزيع الحالات"),
    "prevalence": ("Healthy and diseases", "السليم والأمراض"),
    "rate_by": ("Disease rate (%) by", "نسبة المرض (%) حسب"),
    "means": ("Average value per class", "متوسط القيمة لكل حالة"),
    "choose": ("Choose a feature", "اختر عاملًا"),
    "overlap": ("A patient with several diseases is counted in each one.",
                "المريض الذي لديه أكثر من مرض يُحسب في كل منها."),
    "performance": ("Model performance on unseen data", "أداء الموديل على بيانات جديدة"),
    "accuracy": ("Accuracy", "الدقة"),
    "macro_f1": ("Macro F1", "متوسط F1"),
    "balanced": ("Balanced accuracy", "الدقة المتوازنة"),
    "confusion": ("Confusion matrix (share of each actual class)", "مصفوفة الالتباس (نسبة من كل حالة حقيقية)"),
    "predicted": ("Predicted", "المتوقع"),
    "actual": ("Actual", "الحقيقي"),
    "per_class": ("Scores per class", "النتائج لكل حالة"),
    "importance": ("Most important features", "أهم العوامل"),
    "weak": ("Rare conditions, especially with heart disease, are often missed.",
             "الحالات النادرة، خصوصًا المصحوبة بمرض القلب، كثيرًا ما لا يكتشفها الموديل."),
    "batch": ("Analyze a patient file", "حلّل ملف مرضى"),
    "upload": ("Upload a CSV with these columns", "ارفع ملف CSV بهذه الأعمدة"),
    "missing": ("Missing columns", "أعمدة ناقصة"),
    "bad_values": ("The file has empty or unknown values.", "الملف به قيم فارغة أو غير معروفة."),
    "download": ("Download results", "تحميل النتائج"),
}

FEATURE_NAMES = {
    "age": ("Age", "السن"),
    "bmi": ("BMI", "مؤشر كتلة الجسم"),
    "HbA1c_level": ("HbA1c", "السكر التراكمي"),
    "glucose": ("Glucose", "الجلوكوز"),
    "cholesterol": ("Cholesterol", "الكوليسترول"),
    "triglycerides": ("Triglycerides", "الدهون الثلاثية"),
    "systolic_bp": ("Systolic pressure", "الضغط الانقباضي"),
    "diastolic_bp": ("Diastolic pressure", "الضغط الانبساطي"),
    "gender": ("Gender", "النوع"),
    "smoking": ("Smoking", "التدخين"),
    "family_history": ("Family history", "تاريخ مرضي بالعائلة"),
    "physical_activity": ("Physical activity", "النشاط البدني"),
}
VALUES = {
    "Female": "أنثى", "Male": "ذكر", "Never": "لم يدخن", "Former": "مدخن سابق",
    "Current": "مدخن حاليًا", "No": "لا", "Yes": "نعم", "Low": "منخفض",
    "Moderate": "متوسط", "High": "مرتفع",
}
TEXT.update({
    "home": ("Home", "الرئيسية"),
    "predict_nav": ("Prediction", "التوقع"),
    "dash_nav": ("Dashboard", "لوحة المعلومات"),
    "analysis_nav": ("Analysis", "التحليل"),
    "about": ("About", "عن المشروع"),
    "brand": ("PulseCheck", "نبض"),
    "dark": ("Dark mode", "الوضع الليلي"),
    "headline": ("Check three health risks from one short form", "افحص ثلاثة مخاطر صحية من نموذج واحد قصير"),
    "lead": ("Enter 12 measurements and see the model's estimate for diabetes, heart disease and hypertension.",
             "أدخل 12 قياسًا لترى تقدير الموديل للسكر وأمراض القلب والضغط."),
    "start": ("Start a prediction", "ابدأ التوقع"),
    "explore": ("Explore the data", "استكشف البيانات"),
    "records": ("records studied", "سجل تمت دراسته"),
    "inputs": ("inputs per patient", "مدخلًا لكل مريض"),
    "acc_short": ("accuracy on unseen data", "دقة على بيانات جديدة"),
    "how": ("How it works", "كيف يعمل"),
    "step1": ("Enter measurements", "أدخل القياسات"),
    "step1d": ("Personal details, lab results, blood pressure and lifestyle.",
               "البيانات الشخصية ونتائج التحاليل والضغط ونمط الحياة."),
    "step2": ("The model compares", "الموديل يقارن"),
    "step2d": ("It matches your values against patterns learned from training records.",
               "يقارن قيمك بالأنماط التي تعلمها من سجلات التدريب."),
    "step3": ("Read the estimate", "اقرأ التقدير"),
    "step3d": ("You get the most likely condition and a probability for each disease.",
               "تحصل على الحالة الأرجح واحتمال كل مرض."),
    "examples": ("Fill the form with an average profile:", "املأ النموذج بمتوسط قيم فئة:"),
    "reset": ("Reset", "إعادة ضبط"),
    "empty": ("Fill in the form and press Predict to see the result here.",
              "املأ النموذج واضغط اعرض النتيجة لتظهر هنا."),
    "likelihood": ("estimated probability", "احتمال تقديري"),
    "report_dl": ("Download this result", "تحميل هذه النتيجة"),
    "template": ("Download an empty CSV template", "تحميل قالب CSV فارغ"),
    "about_text": ("A machine-learning course project. A gradient boosting model is trained on a combined health dataset and served with Streamlit.",
                   "مشروع لمادة التعلم الآلي. موديل Gradient Boosting مدرب على مجموعة بيانات صحية مجمعة ومعروض باستخدام Streamlit."),
    "limits": ("Limitations", "حدود المشروع"),
    "limits_text": ("The data comes from different sources that did not all record the same diseases. Do not use the result for medical decisions.",
                    "البيانات من مصادر مختلفة لم تسجل كلها نفس الأمراض. لا تستخدم النتيجة في أي قرار طبي."),
})
CODES = {"DI": "diabetes", "HT": "heart", "HY": "hypertension"}
FORM_GROUPS = {
    "personal": ["age", "gender", "bmi", "family_history"],
    "labs": ["HbA1c_level", "glucose", "cholesterol", "triglycerides"],
    "pressure": ["systolic_bp", "diastolic_bp", "smoking", "physical_activity"],
}
PAGES = ["home", "predict_nav", "dash_nav", "analysis_nav", "about"]
THEMES = {
    False: dict(bg="#F3F7F8", surface="#FFFFFF", ink="#0B2230", muted="#556B77", line="#D8E3E7",
                accent="#0E7C7B", on_accent="#FFFFFF", healthy="#0E7C7B", diabetes="#C26A00",
                heart="#C0264A", hypertension="#4A45C4"),
    True: dict(bg="#081720", surface="#0F232F", ink="#E6F1F3", muted="#93ABB6", line="#21404F",
               accent="#2DD4BF", on_accent="#05201D", healthy="#2DD4BF", diabetes="#F5A524",
               heart="#FB7185", hypertension="#A5B4FC"),
}
APP_DIR = Path(__file__).parent


@st.cache_resource
def load_bundle():
    return joblib.load(APP_DIR / "app_model.pkl")


ss = st.session_state
ss.setdefault("page", "home")
ss.setdefault("form_values", {})
ss.setdefault("form_version", 0)


def t(key):
    return TEXT[key][AR]


def feature(name):
    return FEATURE_NAMES[name][AR]


def value(v):
    return VALUES.get(v, v) if AR else v


def class_name(code):
    if code == "N":
        return t("healthy")
    return " + ".join(t(CODES[p]) for p in code.split("_"))


# ---------------------------------------------------------------- navbar
with st.container(key="navbar"):
    brand_col, nav_col, lang_col, theme_col = st.columns([1.3, 4.4, 1.7, 1.2], vertical_alignment="center")
    with lang_col:
        language = st.radio("Language", ["English", "العربية"], horizontal=True, key="language",
                            label_visibility="collapsed")
    AR = language == "العربية"
    with theme_col:
        DARK = st.toggle("🌙", key="dark", help=t("dark"))
    brand_col.markdown(f'<div class="brand">♥ {t("brand")}</div>', unsafe_allow_html=True)
    with nav_col:
        ss.page = st.radio("Navigation", PAGES, index=PAGES.index(ss.page), format_func=t, horizontal=True,
                           key=f"nav_{AR}_{ss.page}", label_visibility="collapsed",
                           on_change=lambda: ss.update(page=ss[f"nav_{AR}_{ss.page}"]))

C = THEMES[DARK]

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@400;500;600;700&display=swap');
:root {__VARS__}
.stApp {background: var(--bg); color: var(--ink);}
.stApp, .stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp input, .stApp button
  {font-family: 'IBM Plex Sans Arabic', sans-serif;}
.stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp li {color: var(--ink);}
header[data-testid="stHeader"] {display: none;}
#MainMenu, footer, .stAppDeployButton {display: none;}
.block-container {max-width: 1180px; padding-top: 1.2rem; padding-bottom: 3rem;}

.st-key-navbar {background: var(--surface); border: 1px solid var(--line); border-radius: 16px; padding: 10px 18px;}
.brand {font-weight: 700; font-size: 1.25rem; color: var(--accent); white-space: nowrap;}
.st-key-navbar div[role="radiogroup"] {gap: 4px;}
.st-key-navbar div[role="radiogroup"] label {padding: 6px 10px; border-radius: 9px; margin: 0;}
.st-key-navbar div[role="radiogroup"] label > div:first-child:not(:has([data-testid="stMarkdownContainer"])),
.st-key-navbar div[role="radiogroup"] label > div > div:first-child:not([data-testid="stMarkdownContainer"]) {display: none;}
.st-key-navbar div[role="radiogroup"] label:has(input:checked) {background: var(--accent);}
.st-key-navbar div[role="radiogroup"] label:has(input:checked) p {color: var(--on_accent); font-weight: 600;}
.st-key-navbar label:has(input:focus-visible) {outline: 2px solid var(--accent); outline-offset: 2px;}

.hero {padding: 56px 8px 10px; max-width: 760px;}
.hero h1 {font-size: clamp(2rem, 4.6vw, 3.4rem); line-height: 1.2; font-weight: 700; padding: 0;}
.hero p {color: var(--muted); font-size: 1.15rem; max-width: 60ch;}
.ecg {width: 100%; height: 110px; display: block; direction: ltr;}
.ecg path {fill: none; stroke: var(--accent); stroke-width: 2.5; stroke-linejoin: round;
           stroke-dasharray: 2600; animation: draw 2.4s ease-out both;}
@keyframes draw {from {stroke-dashoffset: 2600;} to {stroke-dashoffset: 0;}}
@media (prefers-reduced-motion: reduce) {.ecg path {animation: none;}}

.facts {display: flex; flex-wrap: wrap; gap: 48px; padding: 18px 8px; border-block: 1px solid var(--line); margin: 18px 0 8px;}
.facts b {display: block; font-size: 1.9rem;}
.facts span {color: var(--muted);}
.steps {display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 28px; padding: 0 8px;}
.step {border-top: 3px solid var(--accent); padding-top: 12px;}
.step h3 {font-size: 1.1rem; padding: 0;}
.step p {color: var(--muted);}

.verdict {background: var(--surface); border: 1px solid var(--line); border-inline-start: 8px solid var(--tone);
          border-radius: 14px; padding: 22px 26px; margin: 10px 0;}
.verdict h2 {padding: 0; font-size: 1.8rem; color: var(--tone);}
.verdict p {margin: 4px 0 0; color: var(--muted);}

[data-testid="stForm"] {background: var(--surface); border: 1px solid var(--line); border-radius: 18px; padding: 24px;}
[data-testid="stForm"] h3 {font-size: 1.1rem;}
[data-testid="stMetric"] {background: var(--surface); border: 1px solid var(--line); border-radius: 12px; padding: 14px 18px;}
[data-testid="stMetric"] * {color: var(--ink);}
.stApp div[data-baseweb="select"] > div, .stApp div[data-baseweb="input"], .stApp div[data-baseweb="base-input"],
.stApp input, [data-testid="stNumberInputContainer"], [data-testid="stNumberInput"] button
  {background: var(--bg) !important; color: var(--ink) !important; border-color: var(--line) !important;}
div[data-baseweb="select"] * {color: var(--ink) !important;}
.react-aria-ComboBox [role="group"] {background: var(--bg) !important; border-color: var(--line) !important;}
.react-aria-ComboBox input, .react-aria-ComboBox button {background: transparent !important; color: var(--ink) !important;}
div:has(> [role="listbox"]), [role="listbox"] {background: var(--surface) !important;}
[role="option"], [role="option"] * {color: var(--ink) !important;}
[role="option"][data-focused], [role="option"]:hover {background: var(--bg) !important;}
div[data-baseweb="popover"] ul, div[data-baseweb="popover"] li, [data-testid="stSelectboxVirtualDropdown"]
  {background: var(--surface) !important; color: var(--ink) !important;}
.stButton button, .stDownloadButton button, [data-testid="stFileUploader"] button
  {background: var(--surface); color: var(--ink); border: 1px solid var(--line); border-radius: 10px;}
.stButton button p, .stDownloadButton button p {color: inherit;}
.stButton button:hover, .stDownloadButton button:hover {border-color: var(--accent); color: var(--accent);}
.stApp button[kind^="primary"] {background: var(--accent); border-color: var(--accent); color: var(--on_accent);}
.stApp button[kind^="primary"] p {color: var(--on_accent); font-weight: 600;}
.stApp button[kind^="primary"]:hover {color: var(--on_accent); filter: brightness(1.08);}
[data-testid="stFileUploaderDropzone"] {background: var(--surface); border: 1px dashed var(--line);}
[data-testid="stFileUploader"] * {color: var(--ink);}

.table-wrap {overflow-x: auto;}
table.report {width: 100%; border-collapse: collapse; background: var(--surface);}
table.report th, table.report td {padding: 9px 12px; border: 0; border-bottom: 1px solid var(--line); text-align: start;}
.chips span {display: inline-block; direction: ltr; border: 1px solid var(--line); border-radius: 8px;
             padding: 3px 10px; margin: 0 4px 8px 0; font-size: .85rem; background: var(--surface);}
.foot {color: var(--muted); border-top: 1px solid var(--line); margin-top: 40px; padding-top: 14px; font-size: .9rem;}
@media (max-width: 640px) {.facts {gap: 20px;} .hero {padding-top: 24px;}}
__RTL__
</style>
"""
RTL = """.block-container {direction: rtl; text-align: right;}
.js-plotly-plot {direction: ltr;}"""
variables = "".join(f"--{name}: {color};" for name, color in C.items())
st.markdown(CSS.replace("__VARS__", variables).replace("__RTL__", RTL if AR else ""), unsafe_allow_html=True)

if not (APP_DIR / "app_model.pkl").exists():
    st.error("app_model.pkl not found. Run project_final.ipynb first.")
    st.stop()

bundle = load_bundle()
model, classes, dash = bundle["model"], bundle["classes"], bundle["dashboard"]
features = bundle["numeric"] + list(bundle["categorical"])


def html(content):
    st.markdown(content, unsafe_allow_html=True)


def show(fig, key, height=380):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color=C["ink"], family="IBM Plex Sans Arabic"))
    fig.update_xaxes(gridcolor=C["line"], zerolinecolor=C["line"])
    fig.update_yaxes(gridcolor=C["line"], zerolinecolor=C["line"], automargin=True)
    fig.update_xaxes(automargin=True)
    st.plotly_chart(fig, key=key, theme=None, config={"displayModeBar": False})


def go_to(page):
    ss.page = page


def summary_counts(codes):
    parts = codes.str.split("_")
    counts = {"healthy": int((codes == "N").sum())}
    for code, name in CODES.items():
        counts[name] = int(parts.apply(lambda p: code in p).sum())
    return counts


def count_cards(counts, total):
    for column, (name, count) in zip(st.columns(4), counts.items()):
        column.metric(f"{t(name)} · {count / total:.1%}", f"{count:,}")


def count_bar(counts, key):
    fig = go.Figure(go.Bar(x=[t(n) for n in counts], y=list(counts.values()),
                           marker_color=[C[n] for n in counts],
                           text=[f"{v:,}" for v in counts.values()], textposition="outside"))
    show(fig, key)


# ------------------------------------------------------------------ pages
def home_page():
    beat = "l60 0 l12 -12 l12 12 l24 0 l10 12 l14 -62 l16 86 l12 -36 l30 0 l18 -18 l18 18 l74 0 "
    html(f"""<div class="hero"><h1>{t("headline")}</h1><p>{t("lead")}</p></div>
<svg class="ecg" viewBox="0 0 1200 110" preserveAspectRatio="none" aria-hidden="true"><path d="M0 70 {beat * 4}"/></svg>""")
    a, b, _ = st.columns([1.3, 1.3, 4])
    a.button(t("start"), type="primary", on_click=go_to, args=("predict_nav",))
    b.button(t("explore"), on_click=go_to, args=("dash_nav",))
    html(f"""<div class="facts">
<div><b>{dash["rows"]:,}</b><span>{t("records")}</span></div>
<div><b>{len(features)}</b><span>{t("inputs")}</span></div>
<div><b>{bundle["metrics"]["accuracy"]:.1%}</b><span>{t("acc_short")}</span></div></div>""")
    st.subheader(t("how"))
    html('<div class="steps">' + "".join(
        f"<div class='step'><h3>{i}. {t(f'step{i}')}</h3><p>{t(f'step{i}d')}</p></div>" for i in (1, 2, 3)) + "</div>")


def fill_form(code):
    """Load the average values of one class (None clears the form)."""
    if code is None:
        ss.form_values = {}
        ss.pop("result", None)
    else:
        ss.form_values = dash["numeric_means"].loc[code].to_dict()
        ss.pop("result", None)
    ss.form_version += 1


def predict_page():
    st.subheader(t("predict_nav"))
    st.write(t("examples"))
    shown = [c for c in ["N", "DI", "HY", "DI_HY", "HT"] if c in dash["numeric_means"].index]
    with st.container(horizontal=True):
        for code in shown:
            st.button(class_name(code), key=f"ex_{code}", on_click=fill_form, args=(code,))
        st.button(t("reset"), on_click=fill_form, args=(None,))

    values = {}
    suffix = f"{AR}_{ss.form_version}"
    with st.form(f"patient_{AR}"):
        for column, (title, names) in zip(st.columns(3, gap="large"), FORM_GROUPS.items()):
            column.subheader(t(title))
            for name in names:
                if name in bundle["categorical"]:
                    options = bundle["categorical"][name]
                    values[name] = column.selectbox(
                        feature(name), options, format_func=value,
                        index=options.index(ss.form_values.get(name, options[0])), key=f"{name}_{suffix}")
                else:
                    s = bundle["stats"][name]
                    start = min(max(float(ss.form_values.get(name, s["median"])), float(s["min"])), float(s["max"]))
                    values[name] = column.number_input(
                        feature(name), min_value=float(s["min"]), max_value=float(s["max"]),
                        value=start, key=f"{name}_{suffix}")
        submitted = st.form_submit_button(t("predict"), type="primary")

    if submitted:
        ss.form_values = values
        ss.result = values

    if "result" not in ss:
        st.caption(t("empty"))
        return

    row = pd.DataFrame([ss.result])[features]
    proba = pd.Series(model.predict_proba(row)[0], index=classes)
    best = proba.idxmax()
    tone = C["healthy"] if best == "N" else C[CODES[best.split("_")[0]]]
    html(f"""<div class="verdict" style="--tone:{tone}"><p>{t("result")}</p>
<h2>{class_name(best)}</h2><p>{proba[best]:.0%} {t("likelihood")}</p></div>""")

    st.subheader(t("probability"))
    disease = {name: float(sum(v for c, v in proba.items() if code in c.split("_")))
               for code, name in CODES.items()}
    for column, (name, p) in zip(st.columns(3), disease.items()):
        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=p * 100, number={"suffix": "%", "valueformat": ".0f"},
            title={"text": t(name)},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": C[name]}, "bgcolor": C["surface"],
                   "bordercolor": C["line"]}))
        with column:
            show(gauge, f"gauge_{name}", 240)

    st.subheader(t("all_classes"))
    ordered = proba.sort_values()
    fig = go.Figure(go.Bar(x=ordered.values * 100, y=[class_name(c) for c in ordered.index],
                           orientation="h", marker_color=C["accent"]))
    fig.update_xaxes(title="%")
    show(fig, "class_proba", 340)

    report = row.assign(prediction=class_name(best), **{f"p_{n}": round(p, 3) for n, p in disease.items()})
    st.download_button(t("report_dl"), report.to_csv(index=False).encode("utf-8-sig"),
                       "result.csv", "text/csv")


def dashboard_page():
    st.subheader(t("overview"))
    st.metric(t("patients"), f"{dash['rows']:,}")
    counts = {"healthy": dash["healthy"], **dash["disease_counts"]}
    count_cards(counts, dash["rows"])
    st.caption(t("overlap"))

    left, right = st.columns(2, gap="large")
    with left:
        st.markdown(f"**{t('prevalence')}**")
        count_bar(counts, "prevalence")
    with right:
        st.markdown(f"**{t('distribution')}**")
        class_counts = pd.Series(dash["class_counts"])
        fig = px.pie(names=[class_name(c) for c in class_counts.index], values=class_counts.values,
                     hole=0.6, color_discrete_sequence=px.colors.qualitative.Safe)
        fig.update_traces(textposition="inside")
        show(fig, "class_pie")

    group = st.selectbox(t("rate_by"), list(dash["by"]), format_func=feature, key=f"group_by_{AR}")
    table = dash["by"][group]
    fig = go.Figure()
    for name in CODES.values():
        fig.add_bar(name=t(name), x=[value(i) for i in table.index], y=table[name], marker_color=C[name])
    fig.update_layout(barmode="group", yaxis_title="%")
    show(fig, "rates")

    numeric = st.selectbox(t("choose"), bundle["numeric"], format_func=feature, key=f"mean_of_{AR}")
    means = dash["numeric_means"][numeric].sort_values()
    st.markdown(f"**{t('means')}: {feature(numeric)}**")
    fig = go.Figure(go.Bar(x=[class_name(c) for c in means.index], y=means.values,
                           marker_color=C["accent"], text=means.round(1), textposition="outside"))
    show(fig, "means")


def analysis_page():
    st.subheader(t("performance"))
    metrics = bundle["metrics"]
    a, b, c = st.columns(3)
    a.metric(t("accuracy"), f"{metrics['accuracy']:.1%}")
    b.metric(t("macro_f1"), f"{metrics['macro_f1']:.2f}")
    c.metric(t("balanced"), f"{metrics['balanced_accuracy']:.1%}")
    st.caption(t("weak"))

    names = [class_name(code) for code in classes]
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown(f"**{t('confusion')}**")
        fig = px.imshow(bundle["confusion"], x=names, y=names, text_auto=".2f", aspect="auto",
                        color_continuous_scale=[C["surface"], C["accent"]],
                        labels=dict(x=t("predicted"), y=t("actual")))
        show(fig, "confusion", 520)
    with right:
        st.markdown(f"**{t('importance')}**")
        imp = bundle["importance"]
        fig = go.Figure(go.Bar(x=imp.values, y=[feature(f) for f in imp.index],
                               orientation="h", marker_color=C["accent"]))
        show(fig, "importance", 520)

    st.markdown(f"**{t('per_class')}**")
    report = bundle["report"][["precision", "recall", "f1-score", "support"]].copy()
    report.index = names
    report["support"] = report["support"].astype(int)
    html('<div class="table-wrap">' + report.to_html(classes="report", border=0, float_format="%.2f") + "</div>")

    st.subheader(t("batch"))
    st.write(t("upload"))
    html('<div class="chips">' + "".join(f"<span>{f}</span>" for f in features) + "</div>")
    st.download_button(t("template"), ",".join(features) + "\n", "template.csv", "text/csv")
    uploaded = st.file_uploader("CSV", type="csv", key="csv")
    if not uploaded:
        return
    raw = pd.read_csv(uploaded)
    missing = [f for f in features if f not in raw.columns]
    if missing:
        st.error(f"{t('missing')}: {', '.join(missing)}")
        return
    numbers = raw[bundle["numeric"]].apply(pd.to_numeric, errors="coerce")
    valid = (len(raw) > 0 and not numbers.isna().any().any()
             and all(raw[col].isin(allowed).all() for col, allowed in bundle["categorical"].items()))
    if not valid:
        st.error(t("bad_values"))
        return
    codes = pd.Series(model.predict(raw[features].assign(**numbers)), index=raw.index)
    counts = summary_counts(codes)
    count_cards(counts, len(raw))
    count_bar(counts, "batch_counts")
    result = raw.assign(prediction=codes.map(class_name))
    st.download_button(t("download"), result.to_csv(index=False).encode("utf-8-sig"),
                       "predictions.csv", "text/csv")


def about_page():
    st.subheader(t("about"))
    st.write(t("about_text"))
    st.subheader(t("limits"))
    st.write(t("limits_text"))
    st.write(t("weak"))


{"home": home_page, "predict_nav": predict_page, "dash_nav": dashboard_page,
 "analysis_nav": analysis_page, "about": about_page}[ss.page]()
html(f'<div class="foot">{t("disclaimer")}</div>')
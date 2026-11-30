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
    # جديد: ملاحظة الفيتشرز التلقائية
    "auto_note": (
        "To keep the form simple, only 8 key factors are requested. "
        "Cholesterol, triglycerides, diastolic pressure and physical activity "
        "are filled automatically from the training data (median / most common value).",
        "لتبسيط النموذج، يُطلب فقط 8 عوامل رئيسية. الكوليسترول والدهون الثلاثية "
        "والضغط الانبساطي والنشاط البدني يتم ملؤها تلقائيًا من بيانات التدريب "
        "(الوسيط / القيمة الأكثر شيوعًا)."),
    "auto_badge": ("auto-filled", "تلقائي"),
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
CODES = {"DI": "diabetes", "HT": "heart", "HY": "hypertension"}
COLORS = {"healthy": "#0F766E", "diabetes": "#D97706", "heart": "#BE123C", "hypertension": "#4338CA"}

# =====================================================================
# 🔽 الفيتشرز اللي اليوزر يدخلها (قلّلها أو زوّدها من هنا)
# =====================================================================
INPUT_FEATURES = [
    "age", "gender", "bmi",          # شخصية
    "HbA1c_level", "glucose",        # تحاليل
    "systolic_bp", "smoking", "family_history",  # ضغط ونمط حياة
]
# الفيتشرز اللي هتتملى أوتوماتيك من بيانات التدريب (median / first option)
AUTO_FEATURES = [
    "cholesterol", "triglycerides", "diastolic_bp", "physical_activity",
]
# تقسيم الفورم للعرض
FORM_GROUPS = {
    "personal": ["age", "gender", "bmi"],
    "labs": ["HbA1c_level", "glucose"],
    "pressure": ["systolic_bp", "smoking", "family_history"],
}
# =====================================================================


@st.cache_resource
def load_bundle():
    return joblib.load(Path(__file__).parent / "app_model.pkl")


# Language switch at the top
_, lang_col = st.columns([4, 1])
language = lang_col.radio("Language / اللغة", ["English", "العربية"], horizontal=True, key="language")
AR = language == "العربية"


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


st.markdown("""
<style>
.block-container {padding-top: 2.5rem; max-width: 1200px;}
div[data-testid="stMetric"] {background: #fff; border: 1px solid #E2E8EA; border-radius: 14px; padding: 14px 18px;}
.hero {background: linear-gradient(120deg, #0F766E, #134E4A); color: #fff; padding: 26px 30px;
       border-radius: 18px; margin-bottom: 14px;}
.hero h1 {color: #fff; margin: 0; padding: 0; font-size: 2rem;}
.hero p {margin: 6px 0 0; opacity: .85;}
.auto-chip {display:inline-block; background:#EEF2FF; color:#4338CA; font-size:.7rem;
            padding:2px 8px; border-radius: 10px; margin-inline-start:6px; vertical-align: middle;}
</style>""", unsafe_allow_html=True)
if AR:
    st.markdown("""
<style>
.block-container {direction: rtl; text-align: right;}
.js-plotly-plot, div[data-testid="stDataFrame"], div[data-testid="stCode"] {direction: ltr;}
</style>""", unsafe_allow_html=True)

st.markdown(f'<div class="hero"><h1>🩺 {t("title")}</h1><p>{t("subtitle")}</p></div>', unsafe_allow_html=True)
st.caption(t("disclaimer"))

if not (Path(__file__).parent / "app_model.pkl").exists():
    st.error("app_model.pkl not found. Run: python train_app_model.py")
    st.stop()

bundle = load_bundle()
model, classes, dash = bundle["model"], bundle["classes"], bundle["dashboard"]
features = bundle["numeric"] + list(bundle["categorical"])


def default_for(name):
    """Default value for an auto-filled feature."""
    if name in bundle["categorical"]:
        return bundle["categorical"][name][0]      # أول خيار (القيمة الشائعة)
    return bundle["stats"][name]["median"]          # الوسيط من بيانات التدريب


def build_full_row(partial):
    """ركّب صف كامل بالـ features كلها (المُدخلة + التلقائية) بالترتيب الصحيح."""
    row = dict(partial)
    for f in AUTO_FEATURES:
        row[f] = default_for(f)
    return pd.DataFrame([row])[features]


def show(fig, key, height=380):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, key=key)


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
    names = [t(n) for n in counts]
    fig = go.Figure(go.Bar(x=names, y=list(counts.values()), marker_color=[COLORS[n] for n in counts],
                           text=[f"{v:,}" for v in counts.values()], textposition="outside"))
    show(fig, key)


predict_tab, dash_tab, analysis_tab = st.tabs([t("predict_tab"), t("dash_tab"), t("analysis_tab")])


# ============================ PREDICTION ============================
with predict_tab:
    st.info(t("auto_note"))

    values = {}
    previous = st.session_state.get("patient_values", {})
    with st.form(f"patient_{AR}"):
        for column, (title, names) in zip(st.columns(3), FORM_GROUPS.items()):
            column.subheader(t(title))
            for name in names:
                if name in bundle["categorical"]:
                    options = bundle["categorical"][name]
                    values[name] = column.selectbox(
                        feature(name), options, format_func=value,
                        index=options.index(previous.get(name, options[0])),
                        key=f"{name}_{AR}")
                else:
                    s = bundle["stats"][name]
                    values[name] = column.number_input(
                        feature(name), min_value=float(s["min"]), max_value=float(s["max"]),
                        value=float(previous.get(name, s["median"])),
                        key=f"{name}_{AR}")
        submitted = st.form_submit_button(t("predict"), type="primary")

    if submitted:
        st.session_state["patient_values"] = values

    # اعرض الفيتشرز اللي اتوماتيك (للشفافية فقط)
    st.markdown(
        " ".join(
            f'<span class="auto-chip">{feature(f)} · {t("auto_badge")}</span>'
            for f in AUTO_FEATURES
        ),
        unsafe_allow_html=True,
    )

    if "patient_values" in st.session_state:
        row = build_full_row(st.session_state["patient_values"])
        proba = pd.Series(model.predict_proba(row)[0], index=classes)
        best = proba.idxmax()
        message = f"**{t('result')}: {class_name(best)}** ({proba[best]:.0%})"
        (st.success if best == "N" else st.warning)(message)

        st.subheader(t("probability"))
        for column, (code, name) in zip(st.columns(3), CODES.items()):
            p = float(sum(v for c, v in proba.items() if code in c.split("_")))
            gauge = go.Figure(go.Indicator(
                mode="gauge+number", value=p * 100,
                number={"suffix": "%", "valueformat": ".0f"},
                title={"text": t(name)},
                gauge={"axis": {"range": [0, 100]}, "bar": {"color": COLORS[name]}}))
            with column:
                show(gauge, f"gauge_{name}", 250)

        st.subheader(t("all_classes"))
        ordered = proba.sort_values()
        fig = go.Figure(go.Bar(x=ordered.values * 100, y=[class_name(c) for c in ordered.index],
                               orientation="h", marker_color="#0F766E"))
        fig.update_xaxes(title="%")
        show(fig, "class_proba", 340)


# ============================= DASHBOARD ============================
with dash_tab:
    st.subheader(t("overview"))
    st.metric(t("patients"), f"{dash['rows']:,}")
    counts = {"healthy": dash["healthy"], **dash["disease_counts"]}
    count_cards(counts, dash["rows"])
    st.caption(t("overlap"))

    left, right = st.columns(2)
    with left:
        st.markdown(f"**{t('prevalence')}**")
        count_bar(counts, "prevalence")
    with right:
        st.markdown(f"**{t('distribution')}**")
        class_counts = pd.Series(dash["class_counts"])
        fig = px.pie(names=[class_name(c) for c in class_counts.index],
                     values=class_counts.values, hole=0.55)
        fig.update_traces(textposition="inside")
        show(fig, "class_pie")

    group = st.selectbox(t("rate_by"), list(dash["by"]),
                         format_func=feature, key=f"group_by_{AR}")
    table = dash["by"][group]
    fig = go.Figure()
    for name in CODES.values():
        fig.add_bar(name=t(name), x=[value(i) for i in table.index],
                    y=table[name], marker_color=COLORS[name])
    fig.update_layout(barmode="group", yaxis_title="%")
    show(fig, "rates")

    numeric = st.selectbox(t("choose"), bundle["numeric"],
                           format_func=feature, key=f"mean_of_{AR}")
    means = dash["numeric_means"][numeric].sort_values()
    st.markdown(f"**{t('means')}: {feature(numeric)}**")
    fig = go.Figure(go.Bar(x=[class_name(c) for c in means.index], y=means.values,
                           marker_color="#0F766E", text=means.round(1),
                           textposition="outside"))
    show(fig, "means")


# ============================= ANALYSIS =============================
with analysis_tab:
    st.subheader(t("performance"))
    metrics = bundle["metrics"]
    a, b, c = st.columns(3)
    a.metric(t("accuracy"), f"{metrics['accuracy']:.1%}")
    b.metric(t("macro_f1"), f"{metrics['macro_f1']:.2f}")
    c.metric(t("balanced"), f"{metrics['balanced_accuracy']:.1%}")
    st.info(t("weak"))

    names = [class_name(c_) for c_ in classes]
    left, right = st.columns([3, 2])
    with left:
        st.markdown(f"**{t('confusion')}**")
        fig = px.imshow(bundle["confusion"], x=names, y=names, text_auto=".2f",
                        color_continuous_scale="Teal",
                        labels=dict(x=t("predicted"), y=t("actual")), aspect="auto")
        show(fig, "confusion", 520)
    with right:
        st.markdown(f"**{t('importance')}**")
        imp = bundle["importance"]
        fig = go.Figure(go.Bar(x=imp.values, y=[feature(f) for f in imp.index],
                               orientation="h", marker_color="#0F766E"))
        show(fig, "importance", 520)

    st.markdown(f"**{t('per_class')}**")
    report = bundle["report"][["precision", "recall", "f1-score", "support"]].copy()
    report.index = names
    st.dataframe(report.round(2))

    st.divider()
    st.subheader(t("batch"))
    st.write(t("upload"))
    # ملف الرفع يحتاج فقط أعمدة الفورم
    st.code(", ".join(INPUT_FEATURES))
    uploaded = st.file_uploader("CSV", type="csv", key="csv")
    if uploaded:
        raw = pd.read_csv(uploaded)
        missing = [f for f in INPUT_FEATURES if f not in raw.columns]
        valid = (
            not missing
            and len(raw) > 0
            and not raw[INPUT_FEATURES].isna().any().any()
        )
        if valid:
            valid = all(
                raw[col].isin(allowed).all()
                for col, allowed in bundle["categorical"].items()
                if col in INPUT_FEATURES
            )
        if missing:
            st.error(f"{t('missing')}: {', '.join(missing)}")
        elif not valid:
            st.error(t("bad_values"))
        else:
            full = raw[INPUT_FEATURES].copy()
            for f in AUTO_FEATURES:
                full[f] = default_for(f)
            codes = pd.Series(model.predict(full[features]), index=raw.index)
            counts = summary_counts(codes)
            count_cards(counts, len(raw))
            count_bar(counts, "batch_counts")
            result = raw.assign(prediction=codes.map(class_name))
            st.download_button(
                t("download"),
                result.to_csv(index=False).encode("utf-8-sig"),
                "predictions.csv", "text/csv",
            )
"""BatteryInsight: explainable EV battery health and risk website."""
import json, time
import joblib, numpy as np, pandas as pd, streamlit as st
import plotly.express as px, plotly.graph_objects as go
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, mean_squared_error, r2_score
from common import *
from xai import shap_values, lime_explainer, lime_weights

st.set_page_config(page_title="BatteryInsight", page_icon="🔋", layout="wide")
COL = {"Low": "#34d399", "Medium": "#fbbf24", "High": "#f87171"}
ACCENT, MUTED = "#2dd4bf", "#8b9ab5"
OUT = ROOT / "outputs"

st.markdown("""<style>
.block-container{padding-top:2.2rem;max-width:1280px}
[data-testid="stSidebar"]{border-right:1px solid #22304d}
[data-testid="stSidebar"] [data-testid="stRadio"],[data-testid="stSidebar"] [role="radiogroup"],[data-testid="stSidebar"] [data-testid="stElementContainer"]:has([role="radiogroup"]){width:100%}
[data-testid="stSidebar"] [role="radiogroup"] label{width:100%;padding:.55rem .8rem;border-radius:10px;margin:0 0 .15rem 0}
[data-testid="stSidebar"] [role="radiogroup"] label:hover{background:#1c2942}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked){background:#16393f;box-shadow:inset 3px 0 0 #2dd4bf}
[data-testid="stSidebar"] [role="radiogroup"] label>div>div:first-child:not(:has(p)){display:none}
.brand{font-size:1.5rem;font-weight:800}.brand span{color:#2dd4bf}
.sub{color:#8b9ab5;font-size:.95rem}
[data-testid="stMarkdownContainer"] p.title{font-size:2.1rem;font-weight:800;margin:0;line-height:1.3}
.card{background:linear-gradient(160deg,#16213a,#111a2e);border:1px solid #22304d;border-radius:14px;padding:1rem 1.2rem;margin-bottom:.8rem}
.card .l{color:#8b9ab5;font-size:.74rem;text-transform:uppercase;letter-spacing:.07em}
.card .v{font-size:1.8rem;font-weight:750;line-height:1.35}
.card .n{color:#8b9ab5;font-size:.8rem}
.banner{border-radius:12px;padding:.9rem 1.2rem;border:1px solid;margin:.4rem 0 .8rem;font-weight:600}
.stButton button,.stDownloadButton button{border-radius:10px}
</style>""", unsafe_allow_html=True)

@st.cache_resource
def load_bundle():
    return joblib.load(ROOT / "models" / "models.joblib")
@st.cache_data
def load_all():
    return load_data()
if not (ROOT / "models" / "models.joblib").exists():
    st.error("Models are not trained yet. In the terminal run:  python run_all.py"); st.stop()
B = load_bundle(); data = load_all()
train, test = split_cells(data)

@st.cache_resource
def get_lime():
    return lime_explainer(B["risk"], train)

def predict(d):
    d = add_features(d)
    p = B["risk"].predict_proba(d[FEATURES])
    out = d.copy()
    out["soh_pred"] = np.clip(B["soh"].predict(d[FEATURES]), 70, 100)   # keep to a physical range
    out["risk"] = [RISK[i] for i in p.argmax(1)]
    out["confidence"] = p.max(1) * 100
    out["high_prob"] = p[:, 2] * 100
    out["cycles_left"] = B["life"].predict(d[FEATURES]).round()
    return out

@st.cache_data
def test_predictions():
    return predict(test)

def head(title, text):
    st.markdown(f'<p class="title">{title}</p><p class="sub">{text}</p>', unsafe_allow_html=True)
def card(col, label, value, note="", color="#e6edf7"):
    col.markdown(f'<div class="card"><div class="l">{label}</div><div class="v" style="color:{color}">{value}</div>'
                 f'<div class="n">{note}&nbsp;</div></div>', unsafe_allow_html=True)
def style(fig, h=320, title=None):
    fig.update_layout(height=h, template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=50 if title else 20, b=10), title=dict(text=title or "", font=dict(size=15)),
        legend=dict(orientation="h", y=-.28, title=None), font=dict(color="#c9d5ea"))
    fig.update_xaxes(gridcolor="#22304d", zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor="#22304d", zeroline=False, automargin=True)
    return fig
def chart(where, fig, key=None):
    where.plotly_chart(fig, theme=None, key=key, config={"displayModeBar": False})
def bars(names, values, colors, title, xtitle, h=360):
    fig = go.Figure(go.Bar(x=values, y=names, orientation="h", marker_color=colors))
    fig.update_xaxes(title=xtitle); fig.update_yaxes(autorange="reversed")
    return style(fig, h, title)

def gauge(value, risk):
    fig = go.Figure(go.Indicator(mode="gauge+number", value=float(value),
        number={"suffix": "%", "valueformat": ".1f", "font": {"size": 44}},
        title={"text": "State of Health", "font": {"size": 15, "color": MUTED}},
        gauge={"axis": {"range": [70, 100]}, "bar": {"color": COL[risk], "thickness": .35}, "borderwidth": 0,
               "bgcolor": "#1c2942", "threshold": {"line": {"color": "white", "width": 3}, "value": 85}}))
    fig = style(fig, 265); fig.update_layout(margin=dict(l=35, r=35, t=60, b=10))
    return fig

def summary(row, key):
    text = {"Low": "Healthy. Continue routine monitoring.", "Medium": "Ageing. Plan an inspection.",
            "High": "High risk. Inspect this battery as a priority."}[row.risk]
    c = COL[row.risk]
    st.markdown(f'<div class="banner" style="border-color:{c};background:{c}1f;color:{c}">{text}</div>', unsafe_allow_html=True)
    a, b = st.columns([1.1, 1.3]); chart(a, gauge(row.soh_pred, row.risk), f"g{key}")
    x, y = b.columns(2)
    card(x, "Risk level", row.risk, f"{row.confidence:.0f}% model probability", c)
    card(y, "Estimated cycles left", f"{row.cycles_left:.0f}", f"until {EOL_SOH:.0f}% health (estimate)")
    card(x, "Cycle number", f"{row.cycle:.0f}", f"protocol {row.protocol}")
    card(y, "CV / CC time ratio", f"{row.cv_cc_time_ratio:.2f}", "charging behaviour")

def pick_reading(key):
    a, b = st.columns([1, 2.2])
    cell = a.selectbox("Unseen test cell", B["test_cells"], key=key + "c")
    d = test[test.cell == cell]
    cycle = b.slider("Cycle", 1, int(d.cycle.max()), int(d.cycle.max() * .7), key=key + cell)
    return d[d.cycle == cycle], d

# ---------- Sidebar ----------
st.sidebar.markdown('<div class="brand">🔋 Battery<span>Insight</span></div><p class="sub">Explainable EV battery health and risk</p>', unsafe_allow_html=True)
page = st.sidebar.radio("Navigation", ["📊  Overview", "📡  Live monitor", "🔍  Explainable AI", "📁  Batch prediction", "🧠  Model performance", "🗂️  Data and method"], label_visibility="collapsed")
st.sidebar.divider()
st.sidebar.caption("Trained on real laboratory data: XJTU battery dataset (2024). Live monitoring replays recorded cycles.")

if "Overview" in page:
    head("Fleet overview", "A simulated fleet built from test cells, each at a different point in its recorded life. None was used in training.")
    stages = np.random.default_rng(4).permutation(np.linspace(.25, 1, len(B["test_cells"])))
    snapshot = [test[test.cell == c].iloc[[int(f * (test.cell == c).sum()) - 1]] for c, f in zip(B["test_cells"], stages)]
    fleet = predict(pd.concat(snapshot)).sort_values("soh_pred")
    n = fleet.risk.value_counts()
    a, b, c, d = st.columns(4)
    card(a, "Test cells", len(fleet), f"of {data.cell.nunique()} real cells")
    card(b, "Average health", f"{fleet.soh_pred.mean():.1f}%", "predicted, current snapshot", ACCENT)
    card(c, "High risk", n.get("High", 0), "inspect first", COL["High"])
    card(d, "Medium or low", n.get("Medium", 0) + n.get("Low", 0), "lower priority", COL["Medium"])
    x, y = st.columns([1.6, 1])
    curves = test_predictions()
    fig = px.line(curves, x="cycle", y="soh_pred", color="protocol", line_group="cell", hover_name="cell",
                  labels={"cycle": "Cycle", "soh_pred": "Predicted health (%)"})
    fig.update_traces(line_width=1.3); fig.add_hline(y=85, line_dash="dash", line_color=COL["High"])
    chart(x, style(fig, 390, "Predicted health over life"))
    avg = fleet.groupby("protocol").soh_pred.mean().sort_values()
    fig = go.Figure(go.Bar(x=avg.index, y=avg.values, marker_color=ACCENT, text=avg.round(1), textposition="outside"))
    fig.update_yaxes(range=[70, 100]); chart(y, style(fig, 390, "Current health by protocol (%)"))
    st.subheader("Inspection priority")
    pick = st.segmented_control("Show", ["All", "High", "Medium", "Low"], default="All")
    t = fleet if pick in (None, "All") else fleet[fleet.risk == pick]
    t = t[["cell", "protocol", "cycle", "soh_pred", "risk", "high_prob", "cycles_left"]]
    st.dataframe(t, hide_index=True, column_config={"cell": "Cell", "protocol": "Protocol", "cycle": "Current cycle", "risk": "Risk",
        "soh_pred": st.column_config.ProgressColumn("Health", min_value=0, max_value=100, format="%.1f%%"),
        "high_prob": st.column_config.NumberColumn("High-risk probability", format="%.0f%%"),
        "cycles_left": st.column_config.NumberColumn("Cycles left (est.)", format="%d")})
    st.download_button("⬇ Export list", t.to_csv(index=False), "inspection_priority.csv")

elif "Live" in page:
    head("Live monitor", "Replays a test cell's recorded cycles through the trained models.")
    a, b, c = st.columns([2, 2, 1])
    cell = a.selectbox("Unseen test cell", B["test_cells"])
    speed = b.select_slider("Playback speed", ["Slow", "Normal", "Fast"], "Normal")
    c.write(""); c.write(""); start = c.button("▶ Start stream", type="primary", width="stretch")
    d = predict(test[test.cell == cell].reset_index(drop=True))
    area = st.empty()
    def frame(i):
        row, h = d.iloc[i], d.iloc[:i + 1]
        with area.container():
            st.progress((i + 1) / len(d), text=f"{cell}  ·  cycle {row.cycle} of {len(d)}")
            summary(row, f"live{i}")
            x, y = st.columns(2)
            f1 = go.Figure([go.Scatter(x=h.cycle, y=h.soh, name="Measured", line=dict(color=MUTED, width=1)),
                            go.Scatter(x=h.cycle, y=h.soh_pred, name="Predicted", line=dict(color=ACCENT, width=3))])
            f1.update_xaxes(range=[0, len(d)]); f1.update_yaxes(range=[min(d.soh.min(), d.soh_pred.min()) - 1, 100])
            chart(x, style(f1, 310, "State of Health (%)"), f"a{i}")
            f2 = go.Figure(go.Scatter(x=h.cycle, y=h.high_prob, fill="tozeroy", line=dict(color=COL["High"])))
            f2.update_xaxes(range=[0, len(d)]); f2.update_yaxes(range=[0, 105])
            chart(y, style(f2, 310, "High-risk probability (%)"), f"b{i}")
    if start:
        step = max(1, len(d) // {"Slow": 150, "Normal": 70, "Fast": 30}[speed])
        for i in sorted(set(range(0, len(d), step)) | {len(d) - 1}):
            frame(i); time.sleep(.2)
    else:
        frame(len(d) // 2)

elif "Explainable" in page:
    head("Explainable AI", "Why did the model decide this? Explanations for one reading, and for the model as a whole.")
    local, whole, whatif = st.tabs(["Explain one reading (local)", "Explain the model (global)", "What-if sensitivity"])
    with local:
        reading, history = pick_reading("x")
        row = predict(reading).iloc[0]; label = RISK.index(row.risk)
        summary(row, "xai")
        values, _, names = shap_values(B["risk"], reading)
        s = pd.Series(values[0, :, label] * 100, index=names)
        s = s.reindex(s.abs().sort_values(ascending=False).index).head(8)
        weights = lime_weights(get_lime(), B["risk"], reading, label)
        support = [n for n, v in s.items() if v > 0][:3]
        if support:
            st.info(f"**In plain words:** the model rates this reading **{row.risk} risk** mainly because of: {', '.join(support)}.")
        x, y = st.columns(2)
        chart(x, bars(s.index, s.values, [ACCENT if v > 0 else "#fb7185" for v in s.values], f"SHAP: support for '{row.risk}'", "percentage points"))
        chart(y, bars([n for n, _ in weights], [w * 100 for _, w in weights], [ACCENT if w > 0 else "#fb7185" for _, w in weights], f"LIME: support for '{row.risk}'", "local weight × 100"))
        lime_top = []
        for text, _ in weights:
            hit = [n for n in names if n in text]
            if hit: lime_top.append(max(hit, key=len))
        shared = sorted(set(s.head(5).index) & set(lime_top[:5]))
        st.caption(f"Teal supports the predicted class, pink argues against it. SHAP and LIME share {len(shared)} of their top 5 features"
                   + (f": {', '.join(shared)}." if shared else ". Treat this explanation with caution."))
        st.caption("Inputs are scaled before modelling, so numbers inside LIME conditions are scaled values.")
        report = "\n".join(["BATTERY EXPLANATION REPORT", f"Cell: {row.cell}   Cycle: {row.cycle}",
            f"Predicted health: {row.soh_pred:.1f}%   Measured: {row.soh:.1f}%", f"Risk: {row.risk} ({row.confidence:.0f}% probability)",
            f"Estimated cycles left: {row.cycles_left:.0f}", "", "Top SHAP contributions (percentage points):"] + [f"- {n}: {v:+.1f}" for n, v in s.items()])
        st.download_button("⬇ Download explanation report", report, "explanation_report.txt")
    with whole:
        if not (OUT / "shap_global.csv").exists():
            st.warning("Run python explain.py to create global explanations.")
        else:
            g = pd.read_csv(OUT / "shap_global.csv"); level = st.segmented_control("Risk class", RISK, default="High") or "High"
            top = g.sort_values(level, ascending=False).head(10)
            imp = pd.read_csv(OUT / "permutation_importance.csv").replace("protocol", "Charging protocol").head(10)
            x, y = st.columns(2)
            chart(x, bars(top.feature, top[level] * 100, ACCENT, f"Mean |SHAP| for {level} risk", "percentage points", 420))
            chart(y, bars(imp.feature, imp.importance, "#818cf8", "Permutation importance (all classes)", "drop in macro F1", 420))
            st.caption("SHAP shows how much each input moves predictions. Permutation importance shows how much accuracy falls when an input is shuffled. Correlated inputs share credit, so neither proves cause.")
            st.markdown("**SHAP summary for High risk** (each dot is one reading, colour is the input value)")
            st.image(str(OUT / "shap_high_risk.png"), width=760)
    with whatif:
        reading, history = pick_reading("w")
        k = st.selectbox("Vary one input", ["cycle"] + SENSOR, index=SENSOR.index("CV charge time") + 1, format_func=nice)
        sim = pd.concat([reading] * 60, ignore_index=True)
        pool = data[data.protocol == reading.protocol.iloc[0]][k]
        sim[k] = np.linspace(pool.quantile(.01), pool.quantile(.99), 60); sim = predict(sim)
        x, y = st.columns(2)
        for col, field, title, color in [(x, "soh_pred", "Predicted health (%)", ACCENT), (y, "high_prob", "High-risk probability (%)", COL["High"])]:
            fig = go.Figure(go.Scatter(x=sim[k], y=sim[field], line=dict(color=color, width=3)))
            fig.add_vline(x=float(reading[k].iloc[0]), line_dash="dot", line_color=MUTED, annotation_text="current")
            fig.update_xaxes(title=nice(k)); chart(col, style(fig, 320, title))
        st.caption("Other inputs stay fixed, which may create combinations that do not occur in real cells. This is model sensitivity, not cause and effect.")

elif "Batch" in page:
    head("Batch prediction", "Upload charging features for many cycles and download the predictions.")
    st.download_button("⬇ Download sample CSV", test[RAW].sample(30, random_state=1).to_csv(index=False), "sample_readings.csv")
    f = st.file_uploader("Upload CSV", type="csv", help="Required columns: " + ", ".join(RAW))
    if not f:
        st.info("Download the sample file and upload it here to try this page.")
    else:
        try:
            d = pd.read_csv(f); missing = [c for c in RAW if c not in d.columns]
            if missing: st.error("Missing columns: " + ", ".join(missing))
            elif d.empty: st.error("The file has no rows.")
            else:
                d[["cycle"] + SENSOR] = d[["cycle"] + SENSOR].apply(pd.to_numeric)
                unknown = sorted(set(d.protocol) - set(data.protocol))
                if unknown: st.warning(f"Protocols not seen in training: {unknown}. Predictions may be unreliable.")
                out = predict(d); n = out.risk.value_counts()
                a, b, c, e = st.columns(4)
                card(a, "Readings", len(out)); card(b, "Average health", f"{out.soh_pred.mean():.1f}%", color=ACCENT)
                card(c, "High risk", n.get("High", 0), color=COL["High"]); card(e, "Medium risk", n.get("Medium", 0), color=COL["Medium"])
                show = out[["protocol", "cycle", "soh_pred", "risk", "confidence", "cycles_left"]]
                st.dataframe(show.round(1), hide_index=True)
                st.download_button("⬇ Download predictions", out.to_csv(index=False), "predictions.csv", type="primary")
        except Exception as ex:
            st.error(f"Could not process this file. Check that values are numeric. ({ex})")

elif "performance" in page:
    head("Model performance", f"Measured on {test.cell.nunique()} cells that were never used for training.")
    p = test_predictions(); truth = risk_label(p.soh); guess = p.risk.map(RISK.index)
    a, b, c, d = st.columns(4)
    card(a, "Risk accuracy", f"{accuracy_score(truth, guess):.1%}", "deployed Random Forest", ACCENT)
    card(b, "Risk macro F1", f"{f1_score(truth, guess, average='macro'):.3f}", "fairer score: classes are imbalanced")
    card(c, "Health RMSE", f"{mean_squared_error(p.soh, p.soh_pred) ** .5:.2f}", f"{B['soh_name']}, R² {r2_score(p.soh, p.soh_pred):.3f}")
    card(d, "Cycles-left error", f"±{B['life_metrics']['mae']:.0f}", f"mean absolute, R² {B['life_metrics']['r2']:.2f}")
    t1, t2, t3, t4 = st.tabs(["Classification", "Regression", "Tuning", "Trust checks"])
    def compare(file, metric, title, ascending):
        t = pd.read_csv(OUT / file).sort_values(metric, ascending=ascending)
        fig = bars(t.model, t[metric], [ACCENT] + ["#3b4a6b"] * (len(t) - 1), title, metric.upper(), 390)
        fig.update_traces(text=t[metric].round(3), textposition="outside", cliponaxis=False)
        fig.update_xaxes(range=[0, t[metric].max() * 1.18]); chart(st, fig)
        st.dataframe(t, hide_index=True)
    with t1:
        compare("classification_results.csv", "f1", "Macro F1 by model (higher is better)", False)
        fig = px.imshow(confusion_matrix(truth, guess, labels=[0, 1, 2]), x=RISK, y=RISK, text_auto=True,
                        color_continuous_scale=["#131c31", "#0f766e"], labels=dict(x="Predicted", y="Actual"))
        fig.update_coloraxes(showscale=False); chart(st, style(fig, 360, "Confusion matrix: deployed model"))
    with t2: compare("regression_results.csv", "rmse", "Health RMSE by model (lower is better)", True)
    with t3:
        st.dataframe(pd.read_csv(OUT / "tuning_results.csv"), hide_index=True)
        st.caption("The deployed settings are the ones with the best cross-validation score on training cells.")
    with t4:
        p = p.assign(correct=(truth == guess) * 100)
        by = p.groupby("protocol").correct.mean().sort_values()
        bins = pd.cut(p.confidence, [0, 60, 70, 80, 90, 100.01], labels=["≤60", "60-70", "70-80", "80-90", "90-100"])
        cal = p.groupby(bins, observed=True).correct.mean()
        x, y = st.columns(2)
        for col, s, title in [(x, by, "Accuracy by protocol (%)"), (y, cal, "Accuracy by model probability (%)")]:
            fig = go.Figure(go.Bar(x=s.index.astype(str), y=s.values, marker_color=ACCENT, text=s.round(0), textposition="outside"))
            fig.update_yaxes(range=[0, 112]); chart(col, style(fig, 330, title))
        st.caption("A trustworthy model should work across protocols and be right more often when it reports a higher probability.")

else:
    head("Data and method", "Where the data comes from and how it is processed.")
    q = json.loads((OUT / "data_quality.json").read_text())
    a, b, c, d = st.columns(4)
    card(a, "Real cells", q["cells"], "18650 NCM, 2000 mAh"); card(b, "Cycle records", f"{q['rows']:,}", "one row per cycle")
    card(c, "Missing values", q["missing"], "missing or invalid, median filled"); card(d, "Extreme values", q["outlier_values"], "capped using training limits")
    st.markdown(f"""
**Source:** XJTU battery dataset (2024), Xi'an Jiaotong University, CC BY 4.0. [Dataset](https://zenodo.org/records/10963339) · [Paper](https://www.nature.com/articles/s41467-024-48779-z)

**Pipeline:** charging features → feature engineering → outlier capping, imputation, robust scaling, one-hot encoding → SMOTE on training folds → models → SHAP and LIME

**Targets:** health = measured capacity ÷ {RATED_AH} Ah. Risk: Low above 90%, Medium 85 to 90%, High 85% or below (project definitions). Capacity is never used as an input.

**Split:** by cell, within each protocol: {train.cell.nunique()} cells train, {test.cell.nunique()} cells test.

**Limits:** one cell type tested in a laboratory. Results do not show how a full EV pack behaves on the road.""")
    x, y = st.columns(2)
    count = pd.Series(risk_label(data.soh)).value_counts().sort_index()
    fig = go.Figure(go.Bar(x=RISK, y=count.values, marker_color=[COL[r] for r in RISK])); chart(x, style(fig, 320, "Records per risk class"))
    fs = pd.read_csv(OUT / "feature_selection.csv").head(10)
    chart(y, bars(fs.feature, fs.mutual_information, ACCENT, "Feature selection: mutual information", "score", 320))
    pca = pd.read_csv(OUT / "pca.csv")
    fig = go.Figure(go.Scatter(x=pca.component, y=pca.cumulative_variance * 100, mode="lines+markers", line=dict(color=ACCENT)))
    fig.update_xaxes(title="Principal components"); chart(st, style(fig, 300, "PCA: cumulative variance explained (%)"))
